"""The counts check of the atlas (EDITH#40): `validate`, `build-reference` and `metacells` check a cheap sample of
the counts matrix and refuse negative values and log-normalised values (all <= 30, some not integers), unless
`--allow-non-integer` (`allow_non_integer` in the keys file) turns the second into a warning; other non-integer
values only warn. `Reference.from_anndata` checks the same sample, but only warns about non-integer values.

Every file is written under a temporary directory; the session fixtures of conftest.py are not used.
"""

import json
import warnings

import numpy as np
import pandas as pd
import pytest
from scipy.sparse import csc_matrix, csr_matrix

from deconv import Reference, _files, synthetic
from deconv.cli import main

SMALL = dict(n_genes=300, cells_per_type=100)
MIN_CELLS = '50'


def run(*argv):
    return main([str(a) for a in argv])


def _log1p_cp10k(X):
    X = csr_matrix(X, dtype=np.float32, copy=True)
    total = np.asarray(X.sum(axis=1)).ravel()
    X.data = np.log1p(X.data * np.repeat(1e4 / total, np.diff(X.indptr))).astype(np.float32)
    return X


def _with_negative(X):
    X = X.copy().tolil()
    X[0, 0] = -1.0
    return X.tocsr()


def _layers(counts):
    """Each kind of values in CSR, CSC and dense, as anndata writes them."""
    log = _log1p_cp10k(counts)
    ambient = counts.copy()
    ambient.data = ambient.data * 0.9 + 0.05               # ambient-corrected: non-integer, large maximum
    kinds = {'counts': counts, 'log': log, 'ambient': ambient, 'neg': _with_negative(counts)}
    out = {}
    for k, X in kinds.items():
        out[k] = csr_matrix(X)
        out[f'{k}_csc'] = csc_matrix(X)
        out[f'{k}_dense'] = X.toarray()
    return out


@pytest.fixture(scope='module')
def files(tmp_path_factory):
    """An atlas with log-normalised values in .X and the counts (and the other kinds) in layers, a keys file and a
    samplesheet with one bulk."""
    pytest.importorskip('anndata')
    d = tmp_path_factory.mktemp('atlas_counts')
    ad = synthetic.atlas(**SMALL)
    counts = ad.layers['counts']
    for k, X in _layers(counts).items():
        ad.layers[k] = X
    ad.X = _log1p_cp10k(counts)
    ad.write_h5ad(d / 'atlas.h5ad')
    bulk, _ = synthetic.mixtures(synthetic.reference(**SMALL), n=2, seed=3)
    (bulk * 10).round().rename_axis('gene').to_csv(d / 'bulk.tsv', sep='\t')
    pd.DataFrame({'bulk_id': ['b1'], 'counts': ['bulk.tsv']}).to_csv(d / 'samplesheet.csv', index=False)
    return d


# --- the check on the .h5ad ----------------------------------------------------------------------------------------

def test_layers_are_written_in_each_encoding(files):
    import h5py
    with h5py.File(files / 'atlas.h5ad', 'r') as f:
        enc = {k: f['layers'][k].attrs['encoding-type'] for k in ('counts', 'counts_csc', 'counts_dense')}
        assert f['X'].attrs['encoding-type'] == 'csr_matrix'
    assert enc == {'counts': 'csr_matrix', 'counts_csc': 'csc_matrix', 'counts_dense': 'array'}


@pytest.mark.parametrize('suffix', ['', '_csc', '_dense'])
def test_integer_counts_are_accepted(files, suffix):
    with _files.Atlas(files / 'atlas.h5ad') as atlas, warnings.catch_warnings():
        warnings.simplefilter('error')
        assert atlas.check_counts(f'counts{suffix}') is False


@pytest.mark.parametrize('layer', [None, 'log', 'log_csc', 'log_dense'])
def test_log_normalised_values_are_refused(files, layer):
    where = '.X' if layer is None else f"layer {layer!r}"
    with _files.Atlas(files / 'atlas.h5ad') as atlas:
        with pytest.raises(ValueError, match=f"{where} looks log-normalised") as e:
            atlas.check_counts(layer)
        assert '`counts_layer` in the keys file, `--layer` in the commands' in str(e.value)
        with pytest.warns(UserWarning, match=f"{where} looks log-normalised.*non-integer values are allowed"):
            assert atlas.check_counts(layer, allow_non_integer=True) is True


@pytest.mark.parametrize('suffix', ['', '_csc', '_dense'])
def test_non_integer_counts_with_a_large_maximum_warn(files, suffix):
    with _files.Atlas(files / 'atlas.h5ad') as atlas:
        with pytest.warns(UserWarning, match='are not integers .*ambient-corrected'):
            assert atlas.check_counts(f'ambient{suffix}') is True


@pytest.mark.parametrize('suffix', ['', '_csc', '_dense'])
@pytest.mark.parametrize('allow', [False, True])
def test_negative_values_are_always_refused(files, suffix, allow):
    with _files.Atlas(files / 'atlas.h5ad') as atlas:
        with pytest.raises(ValueError, match=f"layer 'neg{suffix}' has negative values"):
            atlas.check_counts(f'neg{suffix}', allow_non_integer=allow)


def test_only_a_sample_is_read(files, monkeypatch):
    """The first SPARSE_SAMPLE stored values, or the first DENSE_ROWS rows, never the whole matrix."""
    monkeypatch.setattr(_files, 'SPARSE_SAMPLE', 5)
    monkeypatch.setattr(_files, 'DENSE_ROWS', 1)
    with _files.Atlas(files / 'atlas.h5ad') as atlas:
        assert atlas.sample_counts('counts').shape == (5,)
        assert atlas.sample_counts('counts_dense').shape == (1, SMALL['n_genes'])
    monkeypatch.setattr(_files, 'SPARSE_SAMPLE', 100_000)
    with _files.Atlas(files / 'atlas.h5ad') as atlas:
        assert atlas.sample_counts('counts').shape == (100_000,)     # the atlas has more stored values


def test_values_that_are_not_finite_are_refused():
    with pytest.raises(ValueError, match='not finite'):
        _files.check_count_values(np.array([1.0, np.nan]), 'x', allow_non_integer=True)


# --- build-reference ---------------------------------------------------------------------------------------------

def _build(files, out, layer, *extra):
    return run('build-reference', '--atlas', files / 'atlas.h5ad', '--cell-type-key', 'cell_type', '--sample-key',
               'sample', '--layer', layer, '--min-cells', MIN_CELLS, *extra, '--out', out)


def _provenance(path):
    return json.loads((path / 'metadata.json').read_text())['provenance']


def test_build_reference_refuses_log_normalised_x(files, tmp_path, capsys):
    assert _build(files, tmp_path / 'ref', 'X') == 2
    err = capsys.readouterr().err
    assert ".X looks log-normalised" in err and '--layer' in err and '--allow-non-integer' in err
    assert not (tmp_path / 'ref').exists()


def test_build_reference_from_counts_records_no_escape(files, tmp_path):
    with warnings.catch_warnings():
        warnings.simplefilter('error', UserWarning)
        assert _build(files, tmp_path / 'ref', 'counts_csc') == 0
    assert _provenance(tmp_path / 'ref')['allow_non_integer'] is False


def test_build_reference_escape_warns_and_is_recorded(files, tmp_path):
    with pytest.warns(UserWarning, match='looks log-normalised.*allowed'):
        assert _build(files, tmp_path / 'ref', 'log_dense', '--allow-non-integer') == 0
    assert _provenance(tmp_path / 'ref')['allow_non_integer'] is True


def test_build_reference_non_integer_with_a_large_maximum_warns(files, tmp_path):
    with pytest.warns(UserWarning, match='ambient-corrected'):
        assert _build(files, tmp_path / 'ref', 'ambient') == 0


def test_build_reference_refuses_negatives_even_with_the_escape(files, tmp_path, capsys):
    assert _build(files, tmp_path / 'ref', 'neg', '--allow-non-integer') == 2
    assert "layer 'neg' has negative values" in capsys.readouterr().err


# --- metacells ---------------------------------------------------------------------------------------------------

def _metacells(files, ref, out, *extra):
    return run('metacells', '--atlas', files / 'atlas.h5ad', '--reference', ref, '--latent-key', 'X_latent',
               '--cells-per-metacell', 25, *extra, '--out', out)


def test_metacells_checks_the_layer(files, tmp_path, capsys):
    assert _build(files, tmp_path / 'ref', 'counts') == 0
    assert _metacells(files, tmp_path / 'ref', tmp_path / 'mc', '--layer', 'log') == 2
    assert "layer 'log' looks log-normalised" in capsys.readouterr().err
    assert _metacells(files, tmp_path / 'ref', tmp_path / 'mc2', '--layer', 'neg', '--allow-non-integer') == 2
    with pytest.warns(UserWarning, match='allowed'):
        assert _metacells(files, tmp_path / 'ref', tmp_path / 'mc3', '--layer', 'log', '--allow-non-integer') == 0
    assert _provenance(tmp_path / 'mc3')['metacells']['allow_non_integer'] is True
    assert _metacells(files, tmp_path / 'ref', tmp_path / 'mc4') == 0
    p = _provenance(tmp_path / 'mc4')
    assert p['allow_non_integer'] is False and p['metacells']['allow_non_integer'] is False


def test_metacells_inherits_the_escape_for_the_same_layer(files, tmp_path, capsys):
    with pytest.warns(UserWarning, match='allowed'):
        assert _build(files, tmp_path / 'ref', 'log', '--allow-non-integer') == 0
    with pytest.warns(UserWarning, match='allowed'):
        assert _metacells(files, tmp_path / 'ref', tmp_path / 'mc') == 0
    assert _provenance(tmp_path / 'mc')['metacells']['allow_non_integer'] is True
    # another layer does not inherit it
    assert _metacells(files, tmp_path / 'ref', tmp_path / 'mc2', '--layer', 'log_csc') == 2
    assert "layer 'log_csc' looks log-normalised" in capsys.readouterr().err


# --- validate ----------------------------------------------------------------------------------------------------

def _validate(files, tmp_path, **keys):
    k = {'cell_type_key': 'cell_type', 'sample_key': 'sample', 'counts_layer': 'counts'} | keys
    (tmp_path / 'keys.json').write_text(json.dumps(k))
    return run('validate', '--samplesheet', files / 'samplesheet.csv', '--reference', files / 'atlas.h5ad',
               '--keys', tmp_path / 'keys.json', '--min-cells', MIN_CELLS, '--out', tmp_path / 'out.csv',
               '--manifest', tmp_path / 'manifest.json')


def test_validate_checks_the_counts_layer(files, tmp_path, capsys):
    with warnings.catch_warnings():
        warnings.simplefilter('error', UserWarning)
        assert _validate(files, tmp_path, counts_layer='counts_dense') == 0
    assert _validate(files, tmp_path, counts_layer=None) == 2
    err = capsys.readouterr().err
    assert '.X looks log-normalised' in err and '`allow_non_integer: true` in the keys file' in err
    with pytest.warns(UserWarning, match='allowed'):
        assert _validate(files, tmp_path, counts_layer=None, allow_non_integer=True) == 0
    m = json.loads((tmp_path / 'manifest.json').read_text())
    assert m['provenance']['keys']['allow_non_integer'] is True
    assert _validate(files, tmp_path, counts_layer='neg_csc', allow_non_integer=True) == 2
    assert 'negative values' in capsys.readouterr().err
    assert _validate(files, tmp_path, allow_non_integer='yes') == 2
    assert '`allow_non_integer` must be true or false' in capsys.readouterr().err


# --- Reference.from_anndata ----------------------------------------------------------------------------------------

def test_from_anndata_checks_the_same_sample():
    pytest.importorskip('anndata')
    ad = synthetic.atlas(n_genes=100, cells_per_type=60)
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        Reference.from_anndata(ad, 'cell_type', 'sample', min_cells=50)
    ad.X = _log1p_cp10k(ad.layers['counts'])
    with pytest.warns(UserWarning, match=r"from_anndata: \.X looks log-normalised.*only warns"):
        Reference.from_anndata(ad, 'cell_type', 'sample', layer=None, min_cells=50)
    ad.layers['dense'] = ad.layers['counts'].toarray() * 0.9 + 0.05
    with pytest.warns(UserWarning, match='ambient-corrected'):
        Reference.from_anndata(ad, 'cell_type', 'sample', layer='dense', min_cells=50)
    ad.layers['neg'] = _with_negative(ad.layers['counts'])
    with pytest.raises(ValueError, match=r"layers\['neg'\] has negative values"):
        Reference.from_anndata(ad, 'cell_type', 'sample', layer='neg', min_cells=50)
