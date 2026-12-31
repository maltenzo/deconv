"""Toy data to test the package and for the example notebooks: a made-up single-cell atlas with the cell types of the
root. There is no biology here: each cell type has its own marker genes on top of a shared background.

    from deconv import synthetic
    ref = synthetic.reference()                     # ready-to-use Reference (with cells)
    adata = synthetic.atlas()                       # the same cells as an AnnData (needs anndata)
    bulk, truth = synthetic.mixtures(ref, n=6)      # bulk genes × samples and the true fractions
"""

import numpy as np
import pandas as pd

from deconv.reference import Reference

ROOT_CELL_TYPES = ['Lateral Root Cap', 'Trichoblast', 'Atrichoblast', 'Cortex', 'Endodermis', 'Xylem Pole Pericycle',
                   'Phloem pole pericycle', 'Procambium', 'Metaxylem', 'Protoxylem', 'Protophloem', 'Phloem']

ROOT_GROUPS = {'Lateral Root Cap': 'root_cap', 'Trichoblast': 'epidermis', 'Atrichoblast': 'epidermis',
               'Cortex': 'cortex', 'Endodermis': 'endodermis'} | {
    t: 'stele' for t in ['Xylem Pole Pericycle', 'Phloem pole pericycle', 'Procambium', 'Metaxylem', 'Protoxylem',
                         'Protophloem', 'Phloem']}


def _cells(cell_types, n_genes, cells_per_type, samples, n_markers, seed):
    """Poisson counts (cells × genes), genes, cell type and sample of each cell (see `reference`)."""
    rng = np.random.default_rng(seed)
    genes = [f"G{i:04d}" for i in range(n_genes)]
    base = rng.gamma(1.0, 1.0, n_genes)
    X, cell_type, sample = [], [], []
    for k, t in enumerate(cell_types):
        profile = base.copy()
        profile[n_markers * k: n_markers * (k + 1)] *= 8
        for _ in range(cells_per_type):
            X.append(rng.poisson(profile / profile.sum() * 2000))
        cell_type += [t] * cells_per_type
        sample += list(rng.choice(list(samples), cells_per_type))
    return np.array(X), genes, cell_type, sample


def reference(cell_types=ROOT_CELL_TYPES, n_genes=600, cells_per_type=300, samples=('m1', 'm2', 'm3'), n_markers=30,
              seed=0, keep_cells=True):
    """Synthetic atlas: `cells_per_type` cells per cell type spread over `samples`, with Poisson counts.

    Each cell type has `n_markers` genes of its own, eight times more expressed than the background. The cell types
    carry root names so that results can be drawn with `plotting.root_section`.
    """
    X, genes, cell_type, sample = _cells(cell_types, n_genes, cells_per_type, samples, n_markers, seed)
    groups = {t: ROOT_GROUPS.get(t, t) for t in cell_types}
    return Reference.from_counts(X, genes, cell_type, sample, keep_cells=keep_cells,
                                 min_cells=50, groups=groups)


def atlas(cell_types=ROOT_CELL_TYPES, n_genes=600, cells_per_type=300, samples=('m1', 'm2', 'm3'), n_markers=30,
          seed=0):
    """The same cells as `reference` (same arguments, same counts) as an AnnData, the input of `deconv
    build-reference`: raw counts in `layers['counts']` (and `.X`), `obs` columns `cell_type`, `sample` and
    `maturity` (uniform in [0, 1], unrelated to the counts), and a 3-dimensional latent space in
    `obsm['X_latent']` (cell types far apart, maturity along the second axis) to build metacells. Needs anndata
    (`pip install "deconv[atlas]"`)."""
    import anndata
    from scipy.sparse import csr_matrix
    X, genes, cell_type, sample = _cells(cell_types, n_genes, cells_per_type, samples, n_markers, seed)
    rng = np.random.default_rng([seed, 1])
    n = len(cell_type)
    maturity = rng.uniform(0, 1, n)
    k = pd.Series(cell_type).map({t: i for i, t in enumerate(cell_types)}).to_numpy()
    latent = np.column_stack([10.0 * k, 3 * maturity, rng.normal(0, 0.1, n)])
    obs = pd.DataFrame({'cell_type': cell_type, 'sample': sample, 'maturity': maturity},
                       index=[f"cell_{i}" for i in range(n)])
    X = csr_matrix(X.astype(np.float32))
    return anndata.AnnData(X=X.copy(), obs=obs, var=pd.DataFrame(index=genes), layers={'counts': X},
                           obsm={'X_latent': latent})


def mixtures(ref, n=6, concentration=2.0, noise=0.0, seed=0):
    """Made-up bulk: mixture of the profiles of `ref` with known RNA fractions.

    Returns (bulk genes × samples, truth cell types × samples). Low `concentration` → mixtures dominated by few cell
    types; `noise` is the sigma of a per-gene lognormal noise.
    """
    rng = np.random.default_rng(seed)
    P = ref.cpm.T
    F = rng.dirichlet(np.full(len(ref.cell_types), concentration), size=n).T
    B = P.to_numpy() @ F
    if noise:
        B = B * rng.lognormal(0, noise, B.shape)
    cols = [f"sample_{i + 1}" for i in range(n)]
    return (pd.DataFrame(B, index=P.index, columns=cols), pd.DataFrame(F, index=ref.cell_types, columns=cols))
