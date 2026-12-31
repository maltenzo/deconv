"""The method registry (`methods.by_name`, `methods.requirements`, `deconv methods --json`).

The declared requirements must be the ones the methods enforce: for every method, an input that meets them exactly
(no cells or metacells unless required, the minimum number of reference and bulk samples) runs, and an input that
violates any single one of them raises `NotApplicable`.
"""

import json
import shutil
import subprocess
import sys

import numpy as np
import pytest

from deconv import methods
from deconv.cli import main
from deconv.methods import NotApplicable

ALL = methods.names()
CONTRACT_KEYS = {'cells', 'metacells', 'min_reference_samples', 'min_bulk_samples', 'min_cell_types',
                 'python_extras', 'external'}


def _minimal(ref, bulk, r, *, cells=None, metacells=None, n_ref=None, n_bulk=None, n_types=None):
    """Reference and bulk with exactly what `r` asks for; keyword arguments override one aspect to violate it.
    The cell types are all those of `ref` (at least `min_cell_types`), unless `n_types` asks for fewer. Builds new
    objects: the session-scoped `ref` is not modified."""
    cells = r.cells if cells is None else cells
    metacells = r.metacells if metacells is None else metacells
    n_ref = r.min_reference_samples if n_ref is None else n_ref
    n_bulk = r.min_bulk_samples if n_bulk is None else n_bulk
    small = ref.with_samples(list(ref.samples[:n_ref]))           # filters cells, drops metacells
    small = small.replace(cells=small.cells if cells else None, metacells=ref.metacells if metacells else None)
    if n_types is not None:
        small = _first_cell_types(small, n_types)
    assert len(small.samples) == n_ref
    assert list(small.cell_types) == list(ref.cell_types if n_types is None else ref.cell_types[:n_types])
    return small, bulk.iloc[:, :n_bulk]


def _first_cell_types(ref, n):
    """A new Reference with only the first `n` cell types (and their cells and metacells)."""
    from deconv.reference import Cells, Metacells, Reference
    keep = list(ref.cell_types[:n])
    rows = ref.by_sample.index.get_level_values('cell_type').isin(keep)
    cells = mc = None
    if ref.cells is not None:
        c = ref.cells
        k = np.isin(c.cell_type, keep)
        cells = Cells(c.X[k], c.genes, c.cell_type[k], c.sample[k])
    if ref.metacells is not None:
        k = ref.metacells.meta['cell_type'].isin(keep).to_numpy()
        mc = Metacells(ref.metacells.meta[k], ref.metacells.cpm[k])
    return Reference(ref.by_sample[rows], ref.n_cells[rows], min_cells=ref.min_cells, cells=cells, metacells=mc,
                     exclude=ref.exclude, groups=ref.groups, cpm_over=ref.cpm_over)


def _violations(r):
    """One input per declared requirement, violating only that one."""
    v = {}
    if r.cells:
        v['cells'] = {'cells': False}
    if r.metacells:
        v['metacells'] = {'metacells': False}
    if r.min_reference_samples > 1:
        v['min_reference_samples'] = {'n_ref': r.min_reference_samples - 1}
    if r.min_bulk_samples > 1:
        v['min_bulk_samples'] = {'n_bulk': r.min_bulk_samples - 1}
    if r.min_cell_types > 1:
        v['min_cell_types'] = {'n_types': r.min_cell_types - 1}
    return v


# --- registry and catalog ------------------------------------------------------------------------------------------

def _catalog_0_1_0():
    """catalog() as deconv 0.1.0 built it by hand, before it came from the registry."""
    M = methods
    return {
        'nnls_markers': M.NNLS(),
        'nnls_expressed': M.NNLS(genes='expressed'),
        'dwls': M.DWLS(),
        'music': M.MuSiC(),
        'bisque': M.Bisque(),
        'demixsc_unadjusted': M.DeMixSC(),
        'gene_factor': M.GeneFactor(),
        'metacells_l0': M.MetacellGraph(lam=0),
        'metacells_l1': M.MetacellGraph(lam=1),
        'confusable_pairs': M.ConfusablePairs(),
        'bayesprism': M.BayesPrism(),
    }


def _config(m, loose=False):
    """A method's configuration: its type and every attribute (the gene selection is a class default unless set),
    without results. loose: compare tuples and sets as lists, as they come back from JSON."""
    def norm(v):
        if loose and isinstance(v, (tuple, list, set, frozenset)):
            v = sorted(v) if isinstance(v, (set, frozenset)) else list(v)
        return repr(v)
    keys = (set(vars(m)) | {'genes'}) - {'info_'}
    return type(m), {k: norm(getattr(m, k)) for k in sorted(keys)}


def test_registry_matches_catalog():
    cat = methods.catalog(with_bayesprism=True)
    assert set(cat) == set(ALL)
    assert list(methods.catalog()) == methods.names(default_only=True)
    assert set(ALL) - set(methods.catalog()) == {'bayesprism'}
    old = _catalog_0_1_0()
    assert list(cat) == list(old)
    for n in old:
        assert _config(cat[n]) == _config(old[n]), n
        assert _config(methods.by_name(n)) == _config(old[n]), n


def test_by_name_overrides_and_returns_new_instances():
    m = methods.by_name('metacells_l1', k=15)
    assert isinstance(m, methods.MetacellGraph) and m.lam == 1 and m.k == 15
    assert methods.by_name('metacells_l1') is not methods.by_name('metacells_l1')
    assert methods.by_name('nnls_expressed').genes == 'expressed'
    assert methods.by_name('nnls_expressed', genes='all').genes == 'all'


def test_by_name_unknown_name_lists_valid_names():
    with pytest.raises(ValueError, match="unknown method 'nnls'.*nnls_markers.*metacells_l1"):
        methods.by_name('nnls')


def test_by_name_bad_parameter_lists_valid_parameters():
    with pytest.raises(TypeError, match=r"'bisque' \(Bisque\) has no parameter\(s\) lam; valid parameters: genes, "
                                        r"transform"):
        methods.by_name('bisque', lam=1)
    with pytest.raises(TypeError, match='no parameter'):
        methods.requirements('bisque', lam=1)


def test_requirements_depend_on_parameters():
    assert methods.requirements('bisque').min_bulk_samples == 2
    r = methods.requirements('bisque', transform=False)
    assert r.cells and r.min_reference_samples == 1 and r.min_bulk_samples == 1


# --- declared requirements agree with what the methods check at run time ---------------------------------------------

@pytest.mark.parametrize('name', ALL)
def test_meeting_requirements_runs(name, ref, mixture):
    r = methods.requirements(name)
    if r.external and not shutil.which('Rscript'):
        pytest.skip(f"{name} needs {', '.join(r.external)}")
    small, bulk = _minimal(ref, mixture[0], r)
    assert methods.unmet(name, small, bulk) == []
    m = methods.by_name(name)
    est = m.estimate(small, bulk)
    assert list(est.columns) == list(bulk.columns) and np.allclose(est.sum(), 1)
    assert ('weights' in m.info_) == methods.spec(name).returns_metacell_weights


@pytest.mark.parametrize('name,what', [(n, w) for n in ALL for w in _violations(methods.requirements(n))])
def test_violating_a_requirement_raises_not_applicable(name, what, ref, mixture):
    r = methods.requirements(name)
    small, bulk = _minimal(ref, mixture[0], r, **_violations(r)[what])
    assert len(methods.unmet(name, small, bulk)) == 1
    with pytest.raises(NotApplicable):
        methods.by_name(name).estimate(small, bulk)


def test_every_runtime_check_is_declared():
    """The methods with run-time checks are those declaring something: a method declaring nothing must run on one
    reference sample without cells or metacells and one bulk sample (test_meeting_requirements_runs)."""
    declared = {n for n in ALL if _violations(methods.requirements(n))}
    assert declared == {'bisque', 'metacells_l0', 'metacells_l1', 'bayesprism', 'nnls_markers', 'dwls',
                        'gene_factor', 'confusable_pairs'}
    on_markers = {n for n in ALL if methods.by_name(n).genes == 'markers'}
    assert {n for n in ALL if methods.requirements(n).min_cell_types == 2} == on_markers | {'gene_factor'}


def test_min_cell_types_depends_on_the_gene_selection():
    assert methods.requirements('nnls_markers').min_cell_types == 2
    assert methods.requirements('nnls_markers', genes='expressed').min_cell_types == 1
    assert methods.requirements('metacells_l1', genes='variable').min_cell_types == 1
    # gene_factor learns on its own genes and runs its base on the corrected bulk: both count
    assert methods.requirements('gene_factor', genes='expressed').min_cell_types == 2          # base nnls_markers
    assert methods.requirements('gene_factor', genes='expressed', base='nnls_expressed').min_cell_types == 1


def test_bisque_without_transform_runs_on_one_sample(ref, mixture):
    r = methods.requirements('bisque', transform=False)
    small, bulk = _minimal(ref, mixture[0], r)
    assert methods.unmet('bisque', small, bulk, transform=False) == []
    assert methods.unmet('bisque', small, bulk)            # the default (transform=True) does not fit
    est = methods.by_name('bisque', transform=False).estimate(small, bulk)
    assert np.allclose(est.sum(), 1)


def test_gene_factor_base_by_name():
    m = methods.by_name('gene_factor', base='dwls')
    assert _config(m.base) == _config(methods.by_name('dwls'))
    assert _config(methods.by_name('gene_factor', base='nnls_markers')) == _config(methods.by_name('gene_factor'))
    with pytest.raises(TypeError, match="unknown method 'NNLS\\(\\)'"):
        methods.by_name('gene_factor', base='NNLS()')
    with pytest.raises(TypeError, match='not int'):
        methods.by_name('gene_factor', base=3)
    with pytest.raises(TypeError, match='unknown method'):
        methods.requirements('gene_factor', base='nnls')


@pytest.mark.parametrize('base,needs', [('bisque', 'cells'), (methods.Bisque(), 'cells'),
                                        ('metacells_l1', 'metacells'), (methods.MetacellGraph(), 'metacells')])
def test_gene_factor_takes_its_base_requirements(base, needs, ref, mixture):
    r = methods.requirements('gene_factor', base=base)
    assert getattr(r, needs)
    bare = ref.replace(cells=None, metacells=None)
    assert methods.unmet('gene_factor', bare, mixture[0], base=base)
    with pytest.raises(NotApplicable):
        methods.by_name('gene_factor', base=base).estimate(bare, mixture[0])
    small, bulk = _minimal(ref, mixture[0], r)
    assert methods.unmet('gene_factor', small, bulk, base=base) == []
    est = methods.by_name('gene_factor', base=base).estimate(small, bulk)
    assert np.allclose(est.sum(), 1)


def test_gene_factor_base_instance_parameters_count():
    assert methods.requirements('gene_factor', base=methods.Bisque(transform=False)).min_bulk_samples == 1
    assert methods.requirements('gene_factor', base=methods.Bisque()).min_bulk_samples == 2


@pytest.mark.parametrize('name', ALL)
def test_json_default_params_round_trip(name, ref, mixture):
    """The default_params of `deconv methods --json` can be passed back to by_name (as a params.json would be)
    and give the catalog's configuration."""
    params = json.loads(json.dumps(methods.describe()['methods'][name]['default_params']))
    m = methods.by_name(name, **params)
    assert _config(m, loose=True) == _config(methods.by_name(name), loose=True)
    if methods.requirements(name).external:
        return
    small, bulk = _minimal(ref, mixture[0], methods.requirements(name))
    a, b = m.estimate(small, bulk), methods.by_name(name).estimate(small, bulk)
    assert a.equals(b)


def test_not_applicable_is_a_value_error():
    assert issubclass(NotApplicable, ValueError)


# --- deconv methods --json -----------------------------------------------------------------------------------------

def test_describe_is_json_and_complete():
    d = json.loads(json.dumps(methods.describe()))
    assert d['format_version'] == 1 and d['deconv_version']
    assert list(d['methods']) == ALL
    for n, e in d['methods'].items():
        assert set(e['requires']) == CONTRACT_KEYS, n
        assert e['requires'] == {k: (list(v) if isinstance(v, tuple) else v)
                                 for k, v in vars(methods.requirements(n)).items()}
        assert set(e['default_params']) == set(methods.spec(n).parameters())
        assert isinstance(e['returns_metacell_weights'], bool) and isinstance(e['in_default_catalog'], bool)
    m = d['methods']
    assert m['metacells_l1']['requires']['metacells'] and m['metacells_l1']['default_params']['lam'] == 1
    assert m['bisque']['requires']['cells'] and m['bisque']['requires']['min_bulk_samples'] == 2
    assert m['bayesprism']['requires']['external'] and not m['bayesprism']['in_default_catalog']
    assert m['demixsc_unadjusted']['default_params']['discrepant'] == []
    assert m['gene_factor']['default_params']['base'] == 'nnls_markers'


def test_cli_methods_json(capsys):
    assert main(['methods', '--json']) == 0
    assert json.loads(capsys.readouterr().out) == json.loads(json.dumps(methods.describe()))


def test_cli_methods_table(capsys):
    assert main(['methods']) == 0
    out = capsys.readouterr().out.splitlines()
    rows = {line.split()[0]: line for line in out[1:] if line and not line.startswith('Default')}
    assert set(rows) == set(ALL)
    assert 'cells, >=2 ref samples, >=2 bulk samples' in rows['bisque']
    assert 'metacells' in rows['metacells_l0']


def test_cli_needs_a_subcommand(capsys):
    with pytest.raises(SystemExit) as e:
        main([])
    assert e.value.code == 2


def test_python_m_deconv():
    r = subprocess.run([sys.executable, '-m', 'deconv', 'methods', '--json'], capture_output=True, text=True,
                       check=True)
    assert set(json.loads(r.stdout)['methods']) == set(ALL)
