"""Toy data to test the package and for the example notebooks: a made-up single-cell atlas with the cell types of the
root. There is no biology here: each cell type has its own marker genes on top of a shared background.

    from deconv import synthetic
    ref = synthetic.reference()                     # ready-to-use Reference (with cells)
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


def reference(cell_types=ROOT_CELL_TYPES, n_genes=600, cells_per_type=300, samples=('m1', 'm2', 'm3'), n_markers=30,
              seed=0, keep_cells=True):
    """Synthetic atlas: `cells_per_type` cells per cell type spread over `samples`, with Poisson counts.

    Each cell type has `n_markers` genes of its own, eight times more expressed than the background. The cell types
    carry root names so that results can be drawn with `plotting.root_section`.
    """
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
    groups = {t: ROOT_GROUPS.get(t, t) for t in cell_types}
    return Reference.from_counts(np.array(X), genes, cell_type, sample, keep_cells=keep_cells,
                                 min_cells=50, groups=groups)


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
