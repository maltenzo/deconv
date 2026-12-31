import numpy as np
import pandas as pd
import pytest
from scipy.optimize import nnls

from deconv import Cells, Metacells, Reference, evaluation, methods, solvers

TOL = 0.02


def _err(est, F):
    return float((est - F.reindex(est.index)).abs().max().max())


def test_fista_equals_nnls():
    rng = np.random.default_rng(1)
    X, b = rng.random((60, 8)), rng.random(60)
    x_ex, _ = nnls(X, b)
    x_fi = solvers.laplacian_nnls(X, b, np.zeros((8, 8)), 0.0)
    assert np.allclose(x_ex, x_fi, atol=1e-4)


def test_nnls_sum_to_one():
    rng = np.random.default_rng(2)
    S = rng.random((50, 4))
    p = np.array([.1, .2, .3, .4])
    assert np.allclose(solvers.nnls_sum_to_one(S, S @ p), p, atol=1e-6)


def test_reference(ref):
    assert list(ref.cell_types) == ['A', 'B', 'C', 'D', 'E']
    assert np.allclose(ref.cpm.sum(axis=1), 1e6)
    r = ref.restrict(ref.genes[:100])
    assert np.allclose(r.cpm.sum(axis=1), 1e6) and len(r.genes) == 100
    assert np.isclose(ref.composition.sum(), 1)
    assert len(ref.select_genes('markers')) > 0


@pytest.mark.parametrize('method', [methods.NNLS(), methods.NNLS(genes='expressed'), methods.DWLS(),
                                    methods.MuSiC(), methods.DeMixSC(), methods.ConfusablePairs(gamma=0),
                                    methods.NeighborSamples(mu=0)])
def test_recovers_exact_mixture(ref, mixture, method):
    B, F = mixture
    est = method.estimate(ref, B)
    assert np.allclose(est.sum(), 1)
    assert _err(est, F) < TOL, method


def test_bisque_untransformed_control(ref, mixture):
    B, F = mixture
    est = methods.Bisque(transform=False).estimate(ref, B)
    assert _err(est, F) < 0.05  # profile = mean of per-cell CPM, not exactly the mixture's profile


def test_bisque_runs(ref, mixture):
    est = methods.Bisque().estimate(ref, mixture[0])
    assert np.allclose(est.sum(), 1)


def test_gene_factor_corrects_distortion(ref, mixture):
    B, F = mixture
    rng = np.random.default_rng(3)
    a = pd.Series(rng.lognormal(0, 0.7, len(B)), index=B.index)  # per-gene platform distortion
    Bd = B.mul(a, axis=0)
    without = _err(methods.NNLS().estimate(ref, Bd), F)
    with_factor = _err(methods.GeneFactor().estimate(ref, Bd), F)
    assert with_factor < without


def test_metacell_graph(ref, mixture):
    B, F = mixture
    for lam in [0, 1]:
        m = methods.MetacellGraph(lam=lam, genes='all')
        est = m.estimate(ref, B)
        assert _err(est, F) < 0.05, lam
        assert m.info_['weights'].shape[1] == B.shape[1]


def test_metacell_variable_genes_read_maturity_better(ref):
    """Cell-type markers do not change with maturity and do not read it (in this atlas, negative Spearman). With
    genes='variable' (variance within each cell type) the maturity genes (100–180) are picked and the readout is
    almost perfect."""
    from scipy.stats import spearmanr
    from deconv import evaluation
    ref_a, sim = evaluation.maturity_sections(ref, n=10, sigma=0.1, noise=0.5, seed=0)
    order = sim.order['simulated']
    rho, error = {}, {}
    for genes in ['markers', 'variable']:
        m = methods.MetacellGraph(lam=0, genes=genes, n_variable=120)
        m.estimate(ref_a, sim.bulk)
        readout = methods.read_maturity(m.info_['weights'], ref_a.metacells.meta['maturity'])[order]
        rho[genes] = spearmanr(range(len(order)), readout).statistic
        error[genes] = float((readout - sim.true_maturity[order]).abs().mean())
    assert rho['variable'] > 0.9 and rho['markers'] < 0.5
    assert error['variable'] < error['markers']


def test_variable_within_types_picks_maturity_genes(ref):
    from deconv import genes as _genes
    mc = ref.metacells
    sel = _genes.variable_within_types(mc.cpm, mc.meta['cell_type'], n=80)
    assert sum(100 <= int(g[1:]) < 180 for g in sel) >= 50          # by chance it would be ~16 (80 of 400 genes)


def test_metacell_variable_genes_without_metacells_fails(ref, mixture):
    B, _ = mixture
    with pytest.raises(ValueError, match='metacells'):
        methods.MetacellGraph(genes='variable').estimate(ref.replace(metacells=None), B)


def test_neighbor_samples_mu0_equals_metacells(ref, mixture):
    B, _ = mixture
    a = methods.MetacellGraph(lam=1, genes='all').estimate(ref, B)
    b = methods.NeighborSamples(mu=0, lam=1, level='metacells', genes='all').estimate(ref, B)
    assert np.allclose(a, b, atol=1e-3)


def test_neighbor_samples_smooths(ref):
    # chain of 6 samples whose composition changes gradually + noise: μ > 0 lowers the error
    rng = np.random.default_rng(4)
    F = pd.DataFrame({f's{k}': np.array([.5 - .07 * k, .1, .1, .1, .2 + .07 * k]) for k in range(6)},
                     index=ref.cell_types)
    B = (ref.cpm.T @ F) * rng.lognormal(0, 1.0, (len(ref.genes), 6))
    e0 = _err(methods.NeighborSamples(mu=0).estimate(ref, B), F)
    e1 = _err(methods.NeighborSamples(mu=0.3).estimate(ref, B), F)
    assert e1 < e0


def test_discrepant_genes():
    rng = np.random.default_rng(5)
    a = pd.DataFrame(rng.poisson(50, (200, 2)), index=[f'g{i}' for i in range(200)])
    b = a.copy()
    b.iloc[:10] *= 8
    d = methods.discrepant_genes(a, b)
    assert {f'g{i}' for i in range(10)} <= d


def test_compare_and_simulation(ref):
    bench = evaluation.profile_mixtures(ref, n=5, noise=0.1)
    refA, sec = evaluation.maturity_sections(ref, n=6)
    refB, cel = evaluation.cell_mixtures(ref, ['m3'], n=4, cells_per_mixture=500)
    res = evaluation.compare({'nnls': methods.NNLS(genes='all'),
                              'graph': methods.MetacellGraph(lam=0.1, genes='all'),
                              'bisque': methods.Bisque()}, [bench, sec, cel], ref, verbose=False)
    r = res.summary()
    assert r.loc['nnls', 'simulated_profiles (rmse)'] < 0.05
    assert r.loc['graph', 'simulated_sections (spearman)'] > 0.8
    # the reference without the test samples has no metacells (they were built from all samples): the error is logged
    assert set(res.errors) == {('simulated_cells', 'graph')}
    assert r.loc['bisque', 'simulated_cells (rmse)'] < 0.1


def test_bisque_rna_fraction_with_cell_types_of_different_size():
    """Cell types with different size and a different share of RNA on markers: Bisque (with and without the
    transformation) must return the fraction of total RNA, not of marker RNA."""
    import numpy as np
    import pandas as pd
    from deconv import Reference, methods
    rng = np.random.default_rng(0)
    cell_types, n_genes, n_cells = ['A', 'B', 'C'], 300, 300
    base = rng.gamma(1.0, 1.0, n_genes)
    X, cell_type, sample = [], [], []
    for k, (t, umis, strength) in enumerate(zip(cell_types, [500, 2000, 6000], [30, 8, 3])):
        profile = base.copy()
        profile[20 * k: 20 * (k + 1)] *= strength
        X += [rng.poisson(profile / profile.sum() * umis) for _ in range(n_cells)]
        cell_type += [t] * n_cells
        sample += list(rng.choice(['m1', 'm2', 'm3'], n_cells, p=[.30 + .03 * k, .34, .36 - .03 * k]))
    genes = [f"G{i:03d}" for i in range(n_genes)]
    ref = Reference.from_counts(np.array(X), genes, cell_type, sample, keep_cells=True, min_cells=50)
    # mean composition = what the transformation takes as centre (mean of the reference samples, in RNA)
    centre = ref.cell_fractions_by_sample().mean(axis=1) * ref.umis_per_cell
    F = pd.DataFrame(rng.dirichlet(200 * (centre / centre.sum()).to_numpy(), size=40).T, index=ref.cell_types)
    bulk = ref.cpm.T @ F
    for transform, tol in [(False, 0.02), (True, 0.02)]:
        est = methods.Bisque(transform=transform).estimate(ref, bulk)
        assert np.abs(est.mean(axis=1) - F.mean(axis=1)).max() < tol, (transform, est.mean(axis=1), F.mean(axis=1))


def test_bisque_needs_two_reference_samples(ref, mixture):
    import pytest
    from deconv import Reference, methods
    c = ref.cells
    ref1 = Reference.from_counts(c.X, c.genes, c.cell_type, None, keep_cells=True, min_cells=100)
    with pytest.raises(ValueError, match='reference'):
        methods.Bisque().estimate(ref1, mixture[0])


def test_compare_keeps_estimate_when_order_metrics_fail(ref):
    r = ref.replace(metacells=None, groups=None)     # copy: `ref` is session-scoped and shared
    truth = evaluation.profile_mixtures(r, n=5, noise=0.1)
    order = evaluation.Benchmark('sections', truth.bulk, 'order',
                                 order={'series': list(truth.bulk.columns)})
    result = evaluation.compare({'nnls': methods.NNLS(genes='all')},
                                [order, truth], r, verbose=False)
    key = ('sections', 'nnls')
    assert key in result.estimates
    assert key in result.info
    assert 'Metrics failed' in result.errors[key]
    assert 'ValueError' in result.errors[key]
    assert 'Traceback' in result.errors[key]
    assert set(result.by_sample['benchmark']) == {truth.name}


# --- empty gene selections: not applicable, not bad input ---------------------------------------------------------

MARKER_METHODS = ['nnls_markers', 'dwls', 'bisque', 'gene_factor', 'confusable_pairs', 'metacells_l0',
                  'metacells_l1']


@pytest.mark.parametrize('name', MARKER_METHODS)
def test_single_cell_type_is_not_applicable_for_marker_methods(name, ref, mixture):
    small = _one_cell_type(ref)
    assert len(small.cell_types) == 1
    with pytest.raises(methods.NotApplicable, match="1 cell type"):
        methods.by_name(name).estimate(small, mixture[0])


def _one_cell_type(ref):
    """Reference with only the cells of type A (new objects; the session fixture is not modified)."""
    keep = ref.by_sample.index.get_level_values('cell_type') == 'A'
    c = ref.cells
    k = c.cell_type == 'A'
    return Reference(ref.by_sample[keep], ref.n_cells[keep], min_cells=ref.min_cells, metacells=ref.metacells,
                     cells=Cells(c.X[k], c.genes, c.cell_type[k], c.sample[k]))


@pytest.mark.parametrize('name', ['nnls_expressed', 'music', 'demixsc_unadjusted'])
def test_single_cell_type_runs_on_expressed_genes(name, ref, mixture):
    est = methods.by_name(name).estimate(_one_cell_type(ref), mixture[0])
    assert list(est.index) == ['A'] and np.allclose(est.to_numpy(), 1)


def test_empty_markers_are_not_applicable(ref, mixture):
    with pytest.raises(methods.NotApplicable, match="found no genes"):
        methods.NNLS().estimate(ref.replace(exclude=frozenset(ref.genes)), mixture[0])


def test_no_shared_genes_is_bad_input(ref, mixture):
    bulk = mixture[0].set_axis([f"X{g}" for g in mixture[0].index])
    with pytest.raises(ValueError, match="shares no genes") as e:
        methods.NNLS().estimate(ref, bulk)
    assert not isinstance(e.value, methods.NotApplicable)


def test_explicit_gene_list_without_shared_genes_is_bad_input(ref, mixture):
    with pytest.raises(ValueError, match="given in `genes`") as e:
        methods.NNLS(genes=['nope']).estimate(ref, mixture[0])
    assert not isinstance(e.value, methods.NotApplicable)


def test_dwls_with_one_gene_is_not_applicable(ref, mixture):
    g = ref.select_genes('markers')
    with pytest.raises(methods.NotApplicable, match="at least 2 genes"):
        methods.DWLS(genes=g[:1]).estimate(ref, mixture[0])
    est = methods.DWLS(genes=g[:2]).estimate(ref, mixture[0])
    assert np.allclose(est.sum(), 1)


def test_metacells_build_with_maturity(atlas):
    X, genes, cell_type, sample, mat, lat = atlas
    mc = Metacells.build(X, genes, cell_type, lat, cells_per_metacell=40, min_cells=100, maturity=mat)
    plain = Metacells.build(X, genes, cell_type, lat, cells_per_metacell=40, min_cells=100)
    pd.testing.assert_frame_equal(mc.meta.drop(columns='maturity'), plain.meta)
    pd.testing.assert_frame_equal(mc.cpm, plain.cpm)
    # each metacell's maturity is the mean over its cells: weighted by n_cells it gives the mean of each cell type
    m = (mc.meta['maturity'] * mc.meta['n_cells']).groupby(mc.meta['cell_type']).sum() / \
        mc.meta.groupby('cell_type')['n_cells'].sum()
    assert np.allclose(m, pd.Series(mat).groupby(cell_type).mean())


def test_synthetic_atlas_matches_reference():
    pytest.importorskip('anndata')
    from deconv import synthetic
    ad = synthetic.atlas(n_genes=100, cells_per_type=60)
    ref = synthetic.reference(n_genes=100, cells_per_type=60)
    r = Reference.from_anndata(ad, 'cell_type', 'sample', min_cells=50)
    pd.testing.assert_frame_equal(r.by_sample, ref.by_sample)
    assert ad.obsm['X_latent'].shape == (ad.n_obs, 3) and ad.obs['maturity'].between(0, 1).all()
