"""Small synthetic atlas: 5 cell types with clear markers, a maturity axis within each cell type, 3 samples."""

import numpy as np
import pandas as pd
import pytest

from deconv import Metacells, Reference

CELL_TYPES = ['A', 'B', 'C', 'D', 'E']
N_GENES, CELLS_PER_TYPE = 400, 400


def _atlas(seed=0):
    rng = np.random.default_rng(seed)
    genes = [f"G{i:04d}" for i in range(N_GENES)]
    base = rng.gamma(1.0, 1.0, N_GENES)
    # per-type profiles: 40 own markers × 8; maturity genes that go up (100–140) or down (140–180) along the axis
    X, cell_type, sample, mat, lat = [], [], [], [], []
    for k, t in enumerate(CELL_TYPES):
        profile = base.copy()
        profile[200 + 40 * k: 240 + 40 * k] *= 8
        m = rng.uniform(0, 1, CELLS_PER_TYPE)
        for i in range(CELLS_PER_TYPE):
            p = profile.copy()
            p[100:140] *= 1 + 4 * m[i]
            p[140:180] *= 1 + 4 * (1 - m[i])
            X.append(rng.poisson(p / p.sum() * 2000))
        cell_type += [t] * CELLS_PER_TYPE
        sample += list(rng.choice(['m1', 'm2', 'm3'], CELLS_PER_TYPE))
        mat += list(m)
        lat.append(np.column_stack([np.full(CELLS_PER_TYPE, 10.0 * k), 3 * m, rng.normal(0, 0.1, CELLS_PER_TYPE)]))
    return np.array(X), genes, np.array(cell_type), np.array(sample), np.array(mat), np.vstack(lat)


@pytest.fixture(scope='session')
def atlas():
    return _atlas()


@pytest.fixture(scope='session')
def ref(atlas):
    X, genes, cell_type, sample, mat, lat = atlas
    r = Reference.from_counts(X, genes, cell_type, sample, keep_cells=True, min_cells=100,
                              groups={'A': 'g1', 'B': 'g1', 'C': 'g2', 'D': 'g2', 'E': 'meristem'})
    mc = Metacells.build(X, genes, cell_type, lat, cells_per_metacell=40, min_cells=100)
    # maturity of each metacell = mean true maturity of its cells (through the latent space: z1 = 3 · maturity)
    mc.meta['maturity'] = (mc.meta['z1'] / 3).groupby(mc.meta['cell_type']).rank(pct=True)
    return r.replace(metacells=mc)


@pytest.fixture(scope='session')
def mixture(ref):
    """Bulk = exact mixture of profiles with known RNA fractions (cell types × 4 samples)."""
    F = pd.DataFrame({'s1': [.4, .3, .1, .1, .1], 's2': [.1, .1, .5, .2, .1], 's3': [.2, .2, .2, .2, .2],
                      's4': [.05, .6, .05, .25, .05]}, index=CELL_TYPES)
    B = ref.cpm.T @ F
    return B, F
