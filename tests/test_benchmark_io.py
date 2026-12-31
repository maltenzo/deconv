"""Benchmark.save / Benchmark.load / Benchmark.from_files: a loaded benchmark must give exactly the same metrics.

Equality is exact, as in test_reference_io: floats are written to the TSV with their shortest round-trip repr and the
bulk goes through parquet, so any difference means something was not restored.
"""

import gzip
import json

import numpy as np
import pandas as pd
import pytest

from deconv import Reference, evaluation, methods
from deconv.evaluation import Benchmark, read_ground_truth
from deconv.evaluation._benchmark_io import FORMAT_VERSION

# --- benchmarks of the four kinds, built from the session-scoped `ref` (never modified) --------------------------


@pytest.fixture(scope='module')
def profiles(ref):
    return evaluation.profile_mixtures(ref, n=6, noise=0.1, seed=3)


@pytest.fixture(scope='module')
def cells(ref):
    return evaluation.cell_mixtures(ref, ['m3'], n=4, cells_per_mixture=500, seed=1)[1]


@pytest.fixture(scope='module')
def sections(ref):
    return evaluation.maturity_sections(ref, n=6)[1]


@pytest.fixture(scope='module')
def expected(profiles, ref):
    # the group with the most RNA in each mixture, and a second group for one sample
    g = evaluation.metrics.to_groups(profiles.truth, ref.groups)
    exp = {s: [g[s].idxmax()] for s in g.columns}
    exp['mixture_0'] = exp['mixture_0'] + [g['mixture_0'].drop(exp['mixture_0']).idxmax()]
    return Benchmark('facs', profiles.bulk, 'expected', expected=exp, notes='sorted populations',
                     extra={'source': 'test', 'n': 6})


@pytest.fixture(scope='module')
def pairs(profiles):
    return Benchmark('protoplasts', profiles.bulk, 'pairs',
                     pairs={'p1': (['mixture_0', 'mixture_1'], ['mixture_2']), 'p2': (['mixture_3'], ['mixture_4'])})


@pytest.fixture(scope='module')
def order(profiles):
    """An 'order' benchmark scored with −frac_meristem (no metacell weights), with two series."""
    return Benchmark('tip_up', profiles.bulk, 'order',
                     order={'r1': ['mixture_5', 'mixture_0', 'mixture_3'], 'r2': ['mixture_1', 'mixture_2']})


def _assert_same_benchmark(a, b, reference=True):
    assert (a.name, a.kind, a.notes, a.extra) == (b.name, b.kind, b.notes, b.extra)
    pd.testing.assert_frame_equal(a.bulk, b.bulk, check_exact=True, check_names=False)
    if a.truth is None:
        assert b.truth is None
    else:
        pd.testing.assert_frame_equal(a.truth, b.truth, check_exact=True, check_names=False)
    assert a.expected == b.expected and a.order == b.order
    assert (None if a.pairs is None else {k: (list(x), list(y)) for k, (x, y) in a.pairs.items()}) == b.pairs
    if a.true_maturity is None:
        assert b.true_maturity is None
    else:
        pd.testing.assert_series_equal(a.true_maturity, b.true_maturity, check_exact=True, check_names=False,
                                       check_index_type=False)
    if reference:
        assert (a.reference is None) == (b.reference is None)
        if a.reference is not None:
            pd.testing.assert_frame_equal(a.reference.by_sample, b.reference.by_sample, check_exact=True)
            assert a.reference.groups == b.reference.groups
            assert (a.reference.metacells is None) == (b.reference.metacells is None)


def _metrics(bench, ref):
    return evaluation.compare({'nnls': methods.NNLS(genes='all'), 'graph': methods.MetacellGraph(lam=0.1, genes='all')},
                              [bench], ref, verbose=False)


KINDS = ['profiles', 'cells', 'sections', 'expected', 'pairs', 'order']


@pytest.mark.parametrize('which', KINDS)
def test_round_trip_gives_identical_benchmark_and_metrics(which, request, ref, tmp_path):
    bench = request.getfixturevalue(which)
    bench.save(tmp_path / 'b')
    loaded = Benchmark.load(tmp_path / 'b')
    _assert_same_benchmark(bench, loaded)
    a, b = _metrics(bench, ref), _metrics(loaded, ref)
    assert set(a.errors) == set(b.errors)
    assert 'nnls' in set(a.by_sample['method'])                 # the metrics were actually computed
    pd.testing.assert_frame_equal(a.by_sample, b.by_sample, check_exact=True)
    for k in a.estimates:
        pd.testing.assert_frame_equal(a.estimates[k], b.estimates[k], check_exact=True)
    if which == 'sections':                                     # metacell maturity, from the saved reference
        assert set(a.by_sample['readout']) == {'metacell_maturity', '-frac_meristem'}
        assert not a.errors


LAYOUT = {
    'profiles': ({'benchmark.json', 'bulk.parquet', 'truth.tsv'}, ['sample', 'cell_type', 'fraction']),
    'cells': ({'benchmark.json', 'bulk.parquet', 'truth.tsv', 'reference/metadata.json',
               'reference/by_sample.parquet', 'reference/umis.parquet', 'reference/cells/X.npz',
               'reference/cells/cells.parquet', 'reference/cells/genes.parquet'}, ['sample', 'cell_type', 'fraction']),
    'sections': ({'benchmark.json', 'bulk.parquet', 'order.tsv', 'true_maturity.tsv', 'reference/metadata.json',
                  'reference/by_sample.parquet', 'reference/umis.parquet', 'reference/cells/X.npz',
                  'reference/cells/cells.parquet', 'reference/cells/genes.parquet', 'reference/metacells/meta.parquet',
                  'reference/metacells/cpm.parquet'}, ['series', 'position', 'sample']),
    'expected': ({'benchmark.json', 'bulk.parquet', 'expected.tsv'}, ['sample', 'group']),
    'pairs': ({'benchmark.json', 'bulk.parquet', 'pairs.tsv'}, ['pair', 'condition', 'sample']),
}


@pytest.mark.parametrize('which', list(LAYOUT))
def test_layout_and_metadata(which, request, tmp_path):
    bench = request.getfixturevalue(which)
    d = tmp_path / 'b'
    bench.save(d, provenance={'seed': 3, 'n_mixtures': 6}, reference_provenance={'held_out': ['m3']})
    files, columns = LAYOUT[which]
    assert {str(p.relative_to(d)) for p in d.rglob('*') if p.is_file()} == files
    meta = json.loads((d / 'benchmark.json').read_text())
    assert meta['format_version'] == FORMAT_VERSION and meta['kind'] == bench.kind and meta['name'] == bench.name
    assert meta['ground_truth'] == f'{bench.kind}.tsv' and meta['samples'] == list(bench.bulk.columns)
    assert meta['n_genes'] == bench.bulk.shape[0] and meta['notes'] == bench.notes and meta['extra'] == bench.extra
    assert meta['provenance'] == {'seed': 3, 'n_mixtures': 6}
    assert meta['has_reference'] == (bench.reference is not None)
    assert meta['has_true_maturity'] == (bench.true_maturity is not None)
    if bench.reference is not None:
        assert json.loads((d / 'reference/metadata.json').read_text())['provenance'] == {'held_out': ['m3']}
    gt = pd.read_csv(d / meta['ground_truth'], sep='\t', dtype=str)
    assert list(gt.columns) == columns
    pd.testing.assert_frame_equal(gt, bench.ground_truth_table().astype(str))
    bulk = pd.read_parquet(d / 'bulk.parquet')
    assert list(bulk.columns) == ['gene'] + list(bench.bulk.columns)


def test_ground_truth_tables_are_long(pairs, sections, expected, tmp_path):
    assert pairs.ground_truth_table().values.tolist() == [
        ['p1', 'A', 'mixture_0'], ['p1', 'A', 'mixture_1'], ['p1', 'B', 'mixture_2'],
        ['p2', 'A', 'mixture_3'], ['p2', 'B', 'mixture_4']]
    assert sections.ground_truth_table().values.tolist() == [['simulated', k, f'section_{k}'] for k in range(1, 7)]
    t = expected.ground_truth_table()
    assert list(t.columns) == ['sample', 'group'] and len(t) == expected.bulk.shape[1] + 1


def test_labels_that_look_like_numbers_survive(tmp_path):
    genes = ['0001', '1e5', '1.0', 'NaN', 'NA', 'null', 'True', ' x ']
    samples = ['1', '01', '1.0', 'NA']
    bulk = pd.DataFrame(np.arange(32, dtype=float).reshape(8, 4), index=genes, columns=samples)
    truth = pd.DataFrame([[.5, 1., 0., .25], [.5, 0., 1., .75]], index=['2', 'nan'], columns=samples)
    benches = [Benchmark('007', bulk, 'truth', truth=truth),
               Benchmark('x', bulk, 'expected', expected={s: ['NA', '0'] for s in samples}),
               Benchmark('x', bulk, 'pairs', pairs={'1': (['01'], ['1.0', 'NA'])}),
               Benchmark('x', bulk, 'order', order={'0': ['NA', '1', '01']},
                         true_maturity=pd.Series([.1, .2, .3], index=['NA', '1', '01']))]
    for i, bench in enumerate(benches):
        bench.save(tmp_path / str(i))
        loaded = Benchmark.load(tmp_path / str(i))
        _assert_same_benchmark(bench, loaded)
        assert list(loaded.bulk.index) == genes and list(loaded.bulk.columns) == samples
        assert all(isinstance(g, str) for g in loaded.bulk.index)
    assert list(Benchmark.load(tmp_path / '0').truth.index) == ['2', 'nan']


# --- reading hand-written ground truth (real bulks: EDITH's samplesheet `truth` column) -----------------------------

@pytest.fixture
def real_bulk():
    return pd.DataFrame(np.ones((3, 3)), index=['AT1G01010', 'AT1G01020', 'AT1G01030'], columns=['wt_1', 'wt_2', '003'])


def test_from_files_reads_hand_written_tables(real_bulk, tmp_path):
    path = tmp_path / 'bulk.parquet'
    real_bulk.rename_axis('gene').to_parquet(path)          # PREPARE_BULK style: genes as the pandas index
    (tmp_path / 'truth.tsv').write_text('sample\tcell_type\tfraction\tcomment\n'
                                        'wt_1\tCortex\t0.7\tfrom FACS\nwt_1\tStele\t0.3\t\n'
                                        'wt_2\tStele\t1\t\n003\tCortex\t0.5\t\n003\t0001\t0.5\t\n')
    b = Benchmark.from_files('bulk_b', path, tmp_path / 'truth.tsv', 'truth')
    pd.testing.assert_frame_equal(b.bulk, real_bulk, check_names=False)
    expected = pd.DataFrame([[.7, 0., .5], [.3, 1., 0.], [0., 0., .5]], index=['Cortex', 'Stele', '0001'],
                            columns=['wt_1', 'wt_2', '003'])
    pd.testing.assert_frame_equal(b.truth, expected)       # an omitted (sample, cell type) is 0
    assert all(isinstance(x, str) for x in [*b.truth.index, *b.truth.columns])

    (tmp_path / 'order.csv').write_text('series,position,sample\nr,10,wt_2\nr,2.5,003\nr,30,wt_1\n')
    assert read_ground_truth(tmp_path / 'order.csv', 'order') == {'r': ['003', 'wt_2', 'wt_1']}
    with gzip.open(tmp_path / 'pairs.tsv.gz', 'wt') as f:
        f.write('pair\tcondition\tsample\nq\tB\twt_1\nq\tA\twt_2\nq\tA\t003\n')
    assert read_ground_truth(tmp_path / 'pairs.tsv.gz', 'pairs') == {'q': (['wt_2', '003'], ['wt_1'])}
    (tmp_path / 'expected.tsv').write_text('\ufeffsample\tgroup\nwt_1\tstele\nwt_2\tstele\n003\tNA\n003\tcortex\n')
    b = Benchmark.from_files('x', real_bulk, tmp_path / 'expected.tsv', 'expected')
    assert b.expected == {'wt_1': ['stele'], 'wt_2': ['stele'], '003': ['NA', 'cortex']}


@pytest.mark.parametrize('kind, text, match', [
    ('truth', 'sample\tcell_type\nwt_1\tA\n', "missing \\['fraction'\\]"),
    ('truth', 'sample\tcell_type\tfraction\n', 'no rows'),
    ('truth', 'sample\tcell_type\tfraction\nwt_1\tA\tNA\n', 'must be a number'),
    ('truth', 'sample\tcell_type\tfraction\nwt_1\tA\t-0.1\n', 'negative'),
    ('truth', 'sample\tcell_type\tfraction\nwt_1\tA\t.5\nwt_1\tA\t.5\n', 'duplicated'),
    ('truth', 'sample\tcell_type\tfraction\nwt_1\t\t1\n', 'empty `cell_type` in data row'),
    ('expected', 'sample\tgroup\nwt_1\tx\nwt_1\tx\n', 'duplicated'),
    ('pairs', 'pair\tcondition\tsample\np\tA\twt_1\np\tC\twt_2\n', 'A or B'),
    ('pairs', 'pair\tcondition\tsample\np\tA\twt_1\np\tA\twt_2\n', 'each condition'),
    ('pairs', 'pair\tcondition\tsample\np\tA\twt_1\np\tB\twt_1\n', 'duplicated'),
    ('order', 'series\tposition\tsample\nr\t1\twt_1\nr\t1\twt_2\n', 'duplicated'),
    ('order', 'series\tposition\tsample\nr\tfirst\twt_1\n', 'must be a number'),
])
def test_read_ground_truth_refuses_bad_tables(kind, text, match, tmp_path):
    (tmp_path / 'gt.tsv').write_text(text)
    with pytest.raises(ValueError, match=match):
        read_ground_truth(tmp_path / 'gt.tsv', kind)


@pytest.mark.parametrize('kind, text, match', [
    ('truth', 'sample\tcell_type\tfraction\nwt_1\tA\t1\nwt_2\tA\t1\n', "no rows for bulk sample\\(s\\) \\['003'\\]"),
    ('expected', 'sample\tgroup\nwt_1\tx\n', 'no rows for bulk sample'),
    ('pairs', 'pair\tcondition\tsample\np\tA\twt_1\np\tB\twt_9\n', "not in the bulk: \\['wt_9'\\]"),
    ('order', 'series\tposition\tsample\nr\t1\twt_1\nr\t2\tWT_2\n', "not in the bulk: \\['WT_2'\\]"),
])
def test_from_files_checks_the_ground_truth_matches_the_bulk(real_bulk, kind, text, match, tmp_path):
    (tmp_path / 'gt.tsv').write_text(text)
    with pytest.raises(ValueError, match=match):
        Benchmark.from_files('x', real_bulk, tmp_path / 'gt.tsv', kind)


def test_from_files_missing_files(real_bulk, tmp_path):
    with pytest.raises(FileNotFoundError, match='ground-truth'):
        Benchmark.from_files('x', real_bulk, tmp_path / 'nope.tsv', 'truth')
    with pytest.raises(FileNotFoundError, match='bulk'):
        Benchmark.from_files('x', tmp_path / 'nope.parquet', tmp_path / 'nope.tsv', 'truth')
    with pytest.raises(ValueError, match='kind'):
        read_ground_truth(tmp_path / 'nope.tsv', 'ground_truth')


# --- what save refuses, and loading damaged directories -------------------------------------------------------------

def test_save_refuses_bad_benchmarks(real_bulk, tmp_path):
    truth = pd.DataFrame([[1.0, 1.0, 1.0]], index=['A'], columns=real_bulk.columns)
    cases = [
        (Benchmark('x', real_bulk.set_axis([0, 1, 2], axis=1), 'truth', truth=truth), TypeError, 'strings'),
        (Benchmark('x', real_bulk, 'truth', truth=truth.set_axis([1], axis=0)), TypeError, 'strings'),
        (Benchmark('x', real_bulk, 'truth', truth=truth.replace(1.0, np.nan)), ValueError, 'finite'),
        (Benchmark('x', real_bulk, 'truth', truth=truth[['wt_1']]), ValueError, 'no rows for bulk'),
        (Benchmark('x', real_bulk.rename(columns={'003': 'gene'}), 'truth',
                   truth=truth.rename(columns={'003': 'gene'})), ValueError, "'gene'"),
        (Benchmark('x', real_bulk, 'expected', expected={s: 'stele' for s in real_bulk}), TypeError, 'list'),
        (Benchmark('x', real_bulk, 'expected', expected={s: [] for s in real_bulk}), ValueError, 'empty'),
        (Benchmark('x', real_bulk, 'pairs', pairs={'p': ['wt_1', 'wt_2', '003']}), TypeError, 'condition A'),
        (Benchmark('x', real_bulk, 'pairs', pairs={'p': (['wt_1'], ['wt_1'])}), ValueError, 'both conditions'),
        (Benchmark('x', real_bulk, 'order', order={'r': ['wt_1', 'wt_1']}), ValueError, 'duplicated'),
        (Benchmark('x', real_bulk, 'order', order={'r': ['wt_1']}, extra={'f': np.float64}), TypeError, 'JSON'),
        (Benchmark('x', real_bulk, 'order', order={'r': ['wt_1']}, true_maturity=pd.Series([1.0], index=['zz'])),
         ValueError, 'not in the bulk'),
    ]
    for i, (bench, err, match) in enumerate(cases):
        with pytest.raises(err, match=match):
            bench.save(tmp_path / str(i))
        assert not (tmp_path / str(i)).exists(), i               # nothing written when the check fails


def test_sets_of_expected_groups_are_saved_sorted(real_bulk, tmp_path):
    Benchmark('x', real_bulk, 'expected', expected={s: {'b', 'a'} for s in real_bulk}).save(tmp_path / 'b')
    assert Benchmark.load(tmp_path / 'b').expected == {s: ['a', 'b'] for s in real_bulk}


def test_refuses_newer_or_bad_format_version(pairs, tmp_path):
    d = tmp_path / 'b'
    pairs.save(d)
    f = d / 'benchmark.json'
    meta = json.loads(f.read_text())
    for bad, msg in [(FORMAT_VERSION + 1, 'newer'), ('1', 'not an integer'), (None, 'not an integer'),
                     (True, 'not an integer'), (0, 'unknown')]:
        f.write_text(json.dumps(meta | {'format_version': bad}))
        with pytest.raises(ValueError, match=msg):
            Benchmark.load(d)
    f.write_text(json.dumps({k: v for k, v in meta.items() if k != 'kind'}))
    with pytest.raises(ValueError, match='kind'):
        Benchmark.load(d)
    f.write_text(json.dumps(meta | {'kind': 'verdad'}))
    with pytest.raises(ValueError, match='kind'):
        Benchmark.load(d)
    f.write_text(json.dumps(meta | {'has_reference': 'false'}))
    with pytest.raises(ValueError, match='has_reference'):
        Benchmark.load(d)


@pytest.mark.parametrize('missing', ['benchmark.json', 'bulk.parquet', 'order.tsv', 'true_maturity.tsv',
                                     'reference/metadata.json', 'reference'])
def test_refuses_incomplete_directory(sections, tmp_path, missing):
    d = tmp_path / 'b'
    sections.save(d)
    p = d / missing
    if p.is_dir():
        import shutil
        shutil.rmtree(p)
    else:
        p.unlink()
    with pytest.raises(FileNotFoundError, match=missing.split('/')[-1]):
        Benchmark.load(d)


def test_load_without_reference(cells, tmp_path):
    cells.save(tmp_path / 'b')
    loaded = Benchmark.load(tmp_path / 'b', load_reference=False)
    assert loaded.reference is None
    _assert_same_benchmark(cells, loaded, reference=False)


def test_load_checks_hand_edited_ground_truth(pairs, tmp_path):
    d = tmp_path / 'b'
    pairs.save(d)
    (d / 'pairs.tsv').write_text('pair\tcondition\tsample\np\tA\tmixture_0\np\tB\tnot_a_sample\n')
    with pytest.raises(ValueError, match='not_a_sample'):
        Benchmark.load(d)


# --- overwrite rules (as for Reference.save) -----------------------------------------------------------------------

def _files(d):
    return {p.relative_to(d): p.read_bytes() for p in d.rglob('*') if p.is_file()}


def test_overwrite_rules(cells, order, tmp_path):
    d = tmp_path / 'b'
    cells.save(d)
    with pytest.raises(FileExistsError, match='overwrite'):
        cells.save(d)
    order.save(d, overwrite=True)            # another kind: the old truth.tsv and reference/ go
    assert {p.name for p in d.iterdir()} == {'benchmark.json', 'bulk.parquet', 'order.tsv'}
    _assert_same_benchmark(order, Benchmark.load(d))
    other = tmp_path / 'other'
    other.mkdir()
    (other / 'notes.txt').write_text('keep me')
    with pytest.raises(FileExistsError, match='does not look like'):
        order.save(other, overwrite=True)
    assert (other / 'notes.txt').read_text() == 'keep me'


def test_refused_overwrite_deletes_nothing(cells, real_bulk, tmp_path):
    d = tmp_path / 'b'
    cells.save(d)
    before = _files(d)
    bad = Benchmark('x', real_bulk, 'expected', expected={s: 'stele' for s in real_bulk})
    with pytest.raises(TypeError):
        bad.save(d, overwrite=True)
    bad_ref = Benchmark('x', cells.bulk, 'truth', truth=cells.truth,
                        reference=cells.reference.replace(groups={'A': 1}))
    with pytest.raises(TypeError, match='groups'):          # the reference is checked before anything is removed
        bad_ref.save(d, overwrite=True)
    (d / 'reference' / 'cells' / 'notes.txt').write_text('keep me')
    with pytest.raises(FileExistsError, match='notes.txt'):
        cells.save(d, overwrite=True)
    (d / 'reference' / 'cells' / 'notes.txt').unlink()
    (d / 'truth.tsv').unlink()
    (d / 'truth.tsv').mkdir()
    with pytest.raises(FileExistsError, match='truth.tsv'):
        cells.save(d, overwrite=True)
    (d / 'truth.tsv').rmdir()
    (d / 'truth.tsv').write_bytes(before[d.joinpath('truth.tsv').relative_to(d)])
    assert _files(d) == before
    _assert_same_benchmark(cells, Benchmark.load(d))


def test_overwrite_recovers_a_half_written_directory(cells, tmp_path):
    d = tmp_path / 'b'
    cells.save(d)
    (d / 'benchmark.json').unlink()
    with pytest.raises(FileExistsError, match='overwrite'):
        cells.save(d)
    cells.save(d, overwrite=True)
    _assert_same_benchmark(cells, Benchmark.load(d))


def test_overwrite_never_follows_symlinks(cells, profiles, tmp_path):
    saved_ref = tmp_path / 'saved_ref'
    cells.reference.save(saved_ref)
    before_ref = _files(saved_ref)
    d = tmp_path / 'b'
    profiles.save(d)
    (d / 'reference').symlink_to(saved_ref, target_is_directory=True)
    cells.save(d, overwrite=True)            # the link is removed as a link; the reference it pointed to is untouched
    assert _files(saved_ref) == before_ref
    assert (d / 'reference').is_dir() and not (d / 'reference').is_symlink()
    _assert_same_benchmark(cells, Benchmark.load(d))
    # a staged input: the whole directory is a symlink to another task's output
    staged = tmp_path / 'staged'
    staged.symlink_to(d, target_is_directory=True)
    before = _files(d)
    with pytest.raises(FileExistsError, match='symlink'):
        profiles.save(staged, overwrite=True)
    assert _files(d) == before
    assert isinstance(Reference.load(d / 'reference'), Reference)


# --- review fixes: labels checked against the reference, zero samples, hand-editing slips ---------------------------

@pytest.fixture
def small_ref():
    """cortex and stele kept, rare dropped (fewer than min_cells cells); rare has no group."""
    idx = pd.MultiIndex.from_tuples([('s1', 'cortex'), ('s1', 'stele'), ('s1', 'rare')], names=['sample', 'cell_type'])
    by_sample = pd.DataFrame(np.ones((3, 2)), index=idx, columns=['g1', 'g2'])
    return Reference(by_sample, [50, 50, 5], min_cells=10, groups={'cortex': 'ground', 'stele': 'vascular'})


def _truth_bench(real_bulk, types):
    truth = pd.DataFrame(0.0, index=types, columns=real_bulk.columns)
    truth.iloc[0] = 1.0
    return Benchmark('t', real_bulk, 'truth', truth=truth)


def test_check_against_refuses_labels_the_reference_lacks(real_bulk, small_ref):
    with pytest.raises(ValueError, match="'Cortex' \\(did you mean 'cortex'\\?\\)"):
        _truth_bench(real_bulk, ['Cortex', 'stele']).check_against(small_ref)
    with pytest.raises(ValueError, match="'stel' \\(did you mean 'stele'\\?\\)"):
        _truth_bench(real_bulk, ['stel', 'cortex']).check_against(small_ref)
    _truth_bench(real_bulk, ['cortex', 'typo']).check_against(small_ref)   # a type with fraction 0 is harmless
    exp = {s: ['vascular'] for s in real_bulk.columns}
    Benchmark('e', real_bulk, 'expected', expected=exp).check_against(small_ref)
    exp['wt_1'] = ['Ground']
    with pytest.raises(ValueError, match="group\\(s\\) that the reference does not have: 'Ground' \\(did you mean "
                                         "'ground'\\?\\)"):
        Benchmark('e', real_bulk, 'expected', expected=exp).check_against(small_ref)
    Benchmark('p', real_bulk, 'pairs', pairs={'p': (['wt_1'], ['wt_2'])}).check_against(small_ref)


def test_check_against_only_warns_for_labels_dropped_by_min_cells(real_bulk, small_ref):
    with pytest.warns(UserWarning, match="drops .*min_cells=10"):
        _truth_bench(real_bulk, ['rare', 'cortex']).check_against(small_ref)
    exp = {s: ['rare'] for s in real_bulk.columns}          # a type without a group is its own label
    with pytest.warns(UserWarning, match="\\['rare'\\]"):
        Benchmark('e', real_bulk, 'expected', expected=exp).check_against(small_ref)
    with pytest.raises(ValueError, match='no reference'):
        _truth_bench(real_bulk, ['cortex']).check_against()


def test_compare_refuses_a_ground_truth_the_reference_lacks(profiles, ref):
    truth = profiles.truth.rename(index={profiles.truth.index[0]: profiles.truth.index[0].lower() + '_x'})
    bad = Benchmark('typo', profiles.bulk, 'truth', truth=truth)
    with pytest.raises(ValueError, match='does not have'):
        evaluation.compare({'nnls': methods.NNLS()}, [bad], ref=ref, verbose=False)


def test_refuses_truth_samples_that_are_all_zero(real_bulk, tmp_path):
    (tmp_path / 'gt.tsv').write_text('sample\tcell_type\tfraction\nwt_1\tA\t1\nwt_2\tA\t0\n')
    with pytest.raises(ValueError, match="\\['wt_2'\\] have every fraction 0"):
        read_ground_truth(tmp_path / 'gt.tsv', 'truth')
    truth = pd.DataFrame({'wt_1': [1.0], 'wt_2': [0.0], '003': [1.0]}, index=['A'])
    with pytest.raises(ValueError, match='every fraction 0'):
        Benchmark('t', real_bulk, 'truth', truth=truth).save(tmp_path / 'b')
    assert not (tmp_path / 'b').exists()


def test_hand_editing_slips(real_bulk, tmp_path):
    f = tmp_path / 'gt.tsv'
    # spaces around headers are ignored, blank spreadsheet rows skipped
    f.write_text('sample \t cell_type\tfraction\n\t\t\nwt_1\tA\t1\n')
    assert read_ground_truth(f, 'truth').columns.tolist() == ['wt_1']
    # label spaces are kept, and the error quotes them
    f.write_text('sample\tcell_type\tfraction\nwt_1 \tA\t1\nwt_2\tA\t1\n003\tA\t1\n')
    with pytest.raises(ValueError, match="\\['wt_1'\\]; it names sample\\(s\\) that are not in the bulk: \\['wt_1 '\\]"):
        Benchmark.from_files('x', real_bulk, f, 'truth')
    # 1_0 is not read as 10
    f.write_text('sample\tcell_type\tfraction\nwt_1\tA\t1_0\n')
    with pytest.raises(ValueError, match="must be a number .*'1_0'"):
        read_ground_truth(f, 'truth')
    # a comma-separated .txt (read as tab) or a ';' .csv: the message says which separator was expected
    (tmp_path / 'gt.txt').write_text('sample,cell_type,fraction\nwt_1,A,1\n')
    with pytest.raises(ValueError, match="read as tab-separated.*looks ','-separated"):
        read_ground_truth(tmp_path / 'gt.txt', 'truth')
    (tmp_path / 'gt.csv').write_text('sample;cell_type;fraction\nwt_1;A;1\n')
    with pytest.raises(ValueError, match="read as comma-separated.*looks ';'-separated"):
        read_ground_truth(tmp_path / 'gt.csv', 'truth')


def test_non_utf8_file_gives_a_clear_error(tmp_path):
    f = tmp_path / 'gt.tsv'
    f.write_bytes('sample\tgroup\nwt_1\tmeristemático\n'.encode('latin-1'))
    with pytest.raises(ValueError, match="gt.tsv: not UTF-8 text"):
        read_ground_truth(f, 'expected')
