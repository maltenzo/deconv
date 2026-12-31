"""Reference.save / Reference.load: the loaded reference must give exactly the same estimates and metrics.

Equality is exact (check_exact=True), not approximate: the loaded tables are bit-identical to the saved ones and the
methods are deterministic, so any difference, however small, means something was not restored (a dtype, the row or
gene order, `_umis`), and a tolerance would hide it.
"""

import json

import numpy as np
import pandas as pd
import pyarrow as pa
import pytest
from sklearn.decomposition import TruncatedSVD

from deconv import Metacells, Reference, evaluation, methods, synthetic
from deconv._reference_io import FORMAT_VERSION


def _metacells(ref):
    """Metacells of the synthetic atlas on a small latent space, with a made-up maturity column."""
    c = ref.cells
    lat = TruncatedSVD(n_components=3, random_state=0).fit_transform(c.X.log1p())
    mc = Metacells.build(c.X, c.genes, c.cell_type, lat, cells_per_metacell=60, min_cells=50)
    mc.meta['maturity'] = mc.meta['z0'].groupby(mc.meta['cell_type']).rank(pct=True)
    return mc


@pytest.fixture(scope='module')
def full():
    """Synthetic reference with every optional part: cells, metacells (with maturity), groups and exclude."""
    r = synthetic.reference(n_genes=300, cells_per_type=150, n_markers=15)
    return r.replace(metacells=_metacells(r), exclude={'G0000', 'G0015', 'G0031'})


@pytest.fixture(scope='module')
def bulk(full):
    return synthetic.mixtures(full, n=3, noise=0.1, seed=1)[0]


VARIANTS = {
    'full_common': lambda r: r,
    'full_all': lambda r: r.replace(cpm_over='all'),
    # _umis recomputed over the remaining samples; metacells dropped by with_samples, so passed again
    'with_samples': lambda r: r.with_samples(['m1', 'm2']).replace(metacells=r.metacells, cpm_over='all'),
    # _umis kept over all genes while by_sample has fewer: only right if _umis is saved
    'restricted': lambda r: r.replace(cpm_over='all').restrict(r.genes[:250]),
    'bare': lambda r: r.replace(cells=None, metacells=None, groups=None, exclude=frozenset()),
}


def _outcome(method, ref, bulk):
    try:
        return method.estimate(ref, bulk)
    except Exception as e:      # a method that cannot run (no cells, no metacells) must fail the same way
        return f"{type(e).__name__}: {e}"


def _assert_same_reference(a, b):
    pd.testing.assert_frame_equal(a.by_sample, b.by_sample, check_exact=True)
    pd.testing.assert_series_equal(a.n_cells, b.n_cells, check_exact=True, check_names=False)
    pd.testing.assert_series_equal(a._umis, b._umis, check_exact=True)
    pd.testing.assert_index_equal(a.cell_types, b.cell_types, exact=True)
    assert (a.exclude, a.min_cells, a.groups, a.cpm_over) == (b.exclude, b.min_cells, b.groups, b.cpm_over)
    assert (a.cells is None) == (b.cells is None) and (a.metacells is None) == (b.metacells is None)
    if a.cells is not None:
        assert a.cells.X.dtype == b.cells.X.dtype and a.cells.X.shape == b.cells.X.shape
        assert (a.cells.X != b.cells.X).nnz == 0
        pd.testing.assert_index_equal(a.cells.genes, b.cells.genes, exact=True)
        for k in ('cell_type', 'sample'):
            x, y = getattr(a.cells, k), getattr(b.cells, k)
            assert x.dtype == y.dtype and np.array_equal(x, y)
    if a.metacells is not None:
        pd.testing.assert_frame_equal(a.metacells.meta, b.metacells.meta, check_exact=True)
        pd.testing.assert_frame_equal(a.metacells.cpm, b.metacells.cpm, check_exact=True)
        assert b.metacells._incidence == {}


@pytest.mark.parametrize('variant', list(VARIANTS))
def test_round_trip_gives_identical_estimates(full, bulk, variant, tmp_path):
    ref = VARIANTS[variant](full)
    ref.save(tmp_path / 'ref')
    loaded = Reference.load(tmp_path / 'ref')
    _assert_same_reference(ref, loaded)
    before, after = methods.catalog(), methods.catalog()
    for name in before:
        a, b = _outcome(before[name], ref, bulk), _outcome(after[name], loaded, bulk)
        if isinstance(a, str):
            assert a == b, name
        else:
            assert isinstance(b, pd.DataFrame), (name, b)
            pd.testing.assert_frame_equal(a, b, check_exact=True, obj=name)
    if variant == 'full_common':     # every method actually ran on the full reference
        assert all(isinstance(_outcome(m, ref, bulk), pd.DataFrame) for m in methods.catalog().values())


def test_round_trip_gives_identical_metrics(ref, tmp_path):
    """Metrics that use groups (rmse_groups) and metacell maturity (sections) on the test atlas."""
    ref.save(tmp_path / 'ref')
    loaded = Reference.load(tmp_path / 'ref')
    _assert_same_reference(ref, loaded)
    results = []
    for r in (ref, loaded):
        bench = evaluation.profile_mixtures(r, n=4, noise=0.1)
        _, sections = evaluation.maturity_sections(r, n=5)
        results.append(evaluation.compare({'nnls': methods.NNLS(genes='all'),
                                           'graph': methods.MetacellGraph(lam=0.1, genes='all')},
                                          [bench, sections], r, verbose=False))
    a, b = results
    assert not a.errors and not b.errors
    assert 'rmse_groups' in a.by_sample and 'spearman' in a.by_sample
    pd.testing.assert_frame_equal(a.by_sample, b.by_sample, check_exact=True)


def test_layout_and_metadata(full, tmp_path):
    full.save(tmp_path / 'ref', provenance={'min_cells': 50, 'atlas': 'synthetic'})
    d = tmp_path / 'ref'
    files = {str(p.relative_to(d)) for p in d.rglob('*') if p.is_file()}
    assert files == {'metadata.json', 'by_sample.parquet', 'umis.parquet', 'cells/X.npz', 'cells/cells.parquet',
                     'cells/genes.parquet', 'metacells/meta.parquet', 'metacells/cpm.parquet'}
    meta = json.loads((d / 'metadata.json').read_text())
    assert meta['format_version'] == FORMAT_VERSION
    assert meta['samples'] == [str(s) for s in full.samples] and sorted(meta['samples']) == ['m1', 'm2', 'm3']
    assert meta['n_samples'] == 3 and meta['has_cells'] and meta['has_metacells']
    assert meta['exclude'] == ['G0000', 'G0015', 'G0031'] and meta['groups'] == full.groups
    assert meta['provenance'] == {'min_cells': 50, 'atlas': 'synthetic'}
    bs = pd.read_parquet(d / 'by_sample.parquet')
    assert list(bs.columns[:3]) == ['sample', 'cell_type', 'n_cells'] and list(bs.columns[3:]) == list(full.genes)
    assert list(pd.read_parquet(d / 'metacells/meta.parquet').columns[:3]) == ['metacell', 'cell_type', 'n_cells']


def test_bare_reference_metadata(full, tmp_path):
    full.replace(cells=None, metacells=None, groups=None, exclude=()).save(tmp_path / 'ref')
    meta = json.loads((tmp_path / 'ref' / 'metadata.json').read_text())
    assert meta['groups'] is None and meta['exclude'] == [] and not meta['has_cells'] and not meta['has_metacells']
    assert not (tmp_path / 'ref' / 'cells').exists() and not (tmp_path / 'ref' / 'metacells').exists()


def test_labels_that_look_like_numbers_survive(tmp_path):
    genes = ['0001', '1e5', '1.0', 'NaN', 'NA', 'null', 'True', '007', 'G1', ' x ']
    rng = np.random.default_rng(0)
    X = rng.poisson(3, (60, len(genes)))
    cell_types = np.repeat(['01', '1', '1.0'], 20)
    samples = np.tile(['001', '1', 'nan'], 20)
    ref = Reference.from_counts(X, genes, cell_types, samples, keep_cells=True, min_cells=5,
                                groups={'01': '2', '1': '2', '1.0': 'NA'}, exclude={'0001', 'NaN'})
    ref.save(tmp_path / 'ref')
    loaded = Reference.load(tmp_path / 'ref')
    _assert_same_reference(ref, loaded)
    assert list(loaded.genes) == genes and all(isinstance(g, str) for g in loaded.genes)
    assert list(loaded.samples) == list(ref.samples) == ['001', '1', 'nan']


def test_refuses_newer_or_bad_format_version(full, tmp_path):
    d = tmp_path / 'ref'
    full.replace(cells=None, metacells=None).save(d)
    f = d / 'metadata.json'
    meta = json.loads(f.read_text())
    for bad, msg in [(FORMAT_VERSION + 1, 'newer'), ('1', 'not an integer'), (None, 'not an integer'),
                     (0, 'unknown')]:
        f.write_text(json.dumps(meta | {'format_version': bad}))
        with pytest.raises(ValueError, match=msg):
            Reference.load(d)
    f.write_text(json.dumps({k: v for k, v in meta.items() if k != 'has_cells'}))
    with pytest.raises(ValueError, match='has_cells'):
        Reference.load(d)


@pytest.mark.parametrize('missing', ['metadata.json', 'by_sample.parquet', 'umis.parquet', 'cells/X.npz',
                                     'cells/genes.parquet', 'metacells/cpm.parquet'])
def test_refuses_incomplete_directory(full, tmp_path, missing):
    d = tmp_path / 'ref'
    full.save(d)
    (d / missing).unlink()
    with pytest.raises(FileNotFoundError, match=missing.split('/')[-1]):
        Reference.load(d)


def test_save_refuses_non_empty_dir_unless_overwrite(full, tmp_path):
    d = tmp_path / 'ref'
    full.save(d)
    with pytest.raises(FileExistsError, match='overwrite'):
        full.save(d)
    bare = full.replace(cells=None, metacells=None)
    bare.save(d, overwrite=True)                     # replaces it, and drops the old cells/ and metacells/
    assert not (d / 'cells').exists() and not (d / 'metacells').exists()
    assert Reference.load(d).cells is None
    other = tmp_path / 'other'
    other.mkdir()
    (other / 'notes.txt').write_text('keep me')
    with pytest.raises(FileExistsError, match='does not look like'):
        bare.save(other, overwrite=True)
    assert (other / 'notes.txt').read_text() == 'keep me'


def test_save_refuses_reserved_or_non_string_names(full, tmp_path):
    clash = full.by_sample.rename(columns={'G0001': 'n_cells'})
    with pytest.raises(ValueError, match='n_cells'):
        Reference(clash, full.n_cells, min_cells=50).save(tmp_path / 'a')
    ints = full.by_sample.set_axis(range(full.by_sample.shape[1]), axis=1)
    with pytest.raises(TypeError, match='strings'):
        Reference(ints, full.n_cells, min_cells=50).save(tmp_path / 'b')
    with pytest.raises(TypeError, match='groups'):
        full.replace(groups={'Cortex': 1}).save(tmp_path / 'c')
    assert not any((tmp_path / n).exists() for n in 'abc')   # nothing written when the check fails


def _saved(full, d):
    """A saved reference with cells and metacells, and the bytes of its files, to check that nothing changed."""
    full.save(d)
    return {p.relative_to(d): p.read_bytes() for p in d.rglob('*') if p.is_file()}


def _unchanged(d, before):
    return {p.relative_to(d): p.read_bytes() for p in d.rglob('*') if p.is_file()} == before


def test_refused_save_leaves_previous_reference_intact(full, tmp_path):
    d = tmp_path / 'ref'
    before = _saved(full, d)
    samples = full.by_sample.index.get_level_values('sample')
    ints = full.by_sample.set_axis(
        pd.MultiIndex.from_arrays([pd.Index(samples).map({s: i for i, s in enumerate(samples.unique())}),
                                   full.by_sample.index.get_level_values('cell_type')], names=['sample', 'cell_type']))
    with pytest.raises(TypeError, match='sample labels'):
        Reference(ints, full.n_cells.to_numpy(), min_cells=50).save(d, overwrite=True)
    meta0 = full.metacells.meta.rename(columns={'z0': 0})
    with pytest.raises(TypeError, match='metacells.meta column names'):
        full.replace(metacells=Metacells(meta0, full.metacells.cpm)).save(d, overwrite=True)
    # a column of mixed types passes the label checks and fails in pyarrow: still before the directory is touched
    mixed = full.metacells.meta.assign(note=['a'] * (len(full.metacells.meta) - 1) + [1])
    with pytest.raises((pa.ArrowInvalid, pa.ArrowTypeError)):
        full.replace(metacells=Metacells(mixed, full.metacells.cpm)).save(d, overwrite=True)
    assert _unchanged(d, before)
    _assert_same_reference(full, Reference.load(d))


def test_overwrite_recovers_a_half_written_directory(full, tmp_path):
    d = tmp_path / 'ref'
    full.save(d)
    (d / 'metadata.json').unlink()                      # what a save that failed halfway leaves
    with pytest.raises(FileExistsError, match='overwrite'):
        full.save(d)
    full.save(d, overwrite=True)
    _assert_same_reference(full, Reference.load(d))


def test_overwrite_refuses_unknown_files_inside_subdirectories(full, tmp_path):
    d = tmp_path / 'ref'
    before = _saved(full, d)
    (d / 'cells' / 'notes.txt').write_text('keep me')
    with pytest.raises(FileExistsError, match='notes.txt'):
        full.save(d, overwrite=True)
    (d / 'cells' / 'notes.txt').unlink()
    (d / 'metacells' / 'sub').mkdir()
    with pytest.raises(FileExistsError, match='sub'):
        full.save(d, overwrite=True)
    (d / 'metacells' / 'sub').rmdir()
    assert _unchanged(d, before)                        # nothing was deleted by the refused overwrites


def test_overwrite_never_follows_symlinks(full, tmp_path):
    outside = tmp_path / 'outside'
    outside.mkdir()
    (outside / 'X.npz').write_text('not part of the reference')
    d = tmp_path / 'ref'
    full.replace(cells=None).save(d)
    (d / 'cells').symlink_to(outside, target_is_directory=True)
    full.save(d, overwrite=True)                       # the link is removed as a link, its target is untouched
    assert (outside / 'X.npz').read_text() == 'not part of the reference'
    assert (d / 'cells').is_dir() and not (d / 'cells').is_symlink()
    _assert_same_reference(full, Reference.load(d))
    # a staged input: the whole directory is a symlink to another task's output
    staged = tmp_path / 'staged'
    staged.symlink_to(d, target_is_directory=True)
    before = {p.relative_to(d): p.read_bytes() for p in d.rglob('*') if p.is_file()}
    with pytest.raises(FileExistsError, match='symlink'):
        full.replace(cells=None).save(staged, overwrite=True)
    assert _unchanged(d, before)


def test_groups_as_series_are_saved(full, tmp_path):
    groups = pd.Series(full.groups)
    full.replace(groups=groups).save(tmp_path / 'ref')
    assert Reference.load(tmp_path / 'ref').groups == dict(full.groups)


def test_has_cells_must_be_boolean(full, tmp_path):
    d = tmp_path / 'ref'
    full.replace(cells=None, metacells=None).save(d)
    f = d / 'metadata.json'
    meta = json.loads(f.read_text())
    for k in ('has_cells', 'has_metacells'):
        f.write_text(json.dumps(meta | {k: 'false'}))
        with pytest.raises(ValueError, match=k):
            Reference.load(d)


def test_loaded_tables_keep_their_memory_layout(full, tmp_path):
    # read straight into the layout the tables are kept in: no extra copy on load, and the wide tables are read
    # a few columns at a time (chunk=7 here, so several chunks)
    from deconv import _reference_io
    full.save(tmp_path / 'ref')
    r = Reference.load(tmp_path / 'ref')
    assert r.by_sample.to_numpy().flags.f_contiguous
    assert r.metacells.cpm.to_numpy().flags.c_contiguous
    _, genes, values = _reference_io._read_wide(tmp_path / 'ref' / 'metacells' / 'cpm.parquet', ['metacell'],
                                                order='C', chunk=7)
    assert values.flags.c_contiguous
    np.testing.assert_array_equal(values, full.metacells.cpm[genes].to_numpy())
