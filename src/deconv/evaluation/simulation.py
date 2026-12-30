"""Benchmarks simulated from the reference, with known ground truth.

Beware of circularity: if the cells (or metacells) in the mixture are also in the reference, the method has an
unfair advantage. That is why `cell_mixtures` draws cells from samples left out of the reference and
`maturity_sections` splits the metacells into two halves.
"""

import numpy as np
import pandas as pd

from deconv.evaluation.benchmarks import Benchmark
from deconv.reference import Metacells


def profile_mixtures(ref, n=20, concentration=5.0, noise=0.0, seed=0, name='simulated_profiles'):
    """Mixtures of the per-cell-type profiles with RNA fractions ~ Dirichlet(concentration · reference composition),
    with optional per-gene multiplicative lognormal noise. It is the best case: the bulk is built from the same
    profiles the method uses."""
    rng = np.random.default_rng(seed)
    P = ref.cpm.T  # genes × cell types
    alpha = np.clip(concentration * ref.composition.to_numpy() * len(ref.cell_types), 0.05, None)
    F = rng.dirichlet(alpha, size=n).T  # cell types × n
    B = P.to_numpy() @ F
    if noise:
        B = B * rng.lognormal(0, noise, B.shape)
    cols = [f'mixture_{i}' for i in range(n)]
    return Benchmark(name, pd.DataFrame(B, index=P.index, columns=cols), 'truth',
                     truth=pd.DataFrame(F, index=ref.cell_types, columns=cols), notes=f'lognormal noise σ = {noise}')


def cell_mixtures(ref, test_samples, n=20, cells_per_mixture=3000, concentration=5.0, seed=0,
                  name='simulated_cells'):
    """Pseudobulk of real cells from `test_samples` (which are removed from the reference), with cell composition
    ~ Dirichlet. Returns (reference without those samples, benchmark with truth = fraction of UMIs per cell type)."""
    cells = ref.cells
    if cells is None:
        raise ValueError("cell_mixtures needs ref.cells")
    rng = np.random.default_rng(seed)
    others = [s for s in ref.samples if s not in set(test_samples)]
    ref_train = ref.with_samples(others)
    pool = np.isin(cells.sample, list(test_samples)) & np.isin(cells.cell_type, ref_train.cell_types)
    types = [t for t in ref_train.cell_types if (pool & (cells.cell_type == t)).any()]
    pos = {t: np.where(pool & (cells.cell_type == t))[0] for t in types}
    base = np.array([len(pos[t]) for t in types], float)
    alpha = np.clip(concentration * base / base.sum() * len(types), 0.05, None)
    bulk, truth = {}, {}
    for i in range(n):
        k = rng.multinomial(cells_per_mixture, rng.dirichlet(alpha))
        rows, umis = [], {}
        for t, kt in zip(types, k):
            if kt:
                e = rng.choice(pos[t], kt, replace=True)
                rows.append(e)
                umis[t] = cells.X[e].sum()
        e = np.concatenate(rows)
        bulk[f'mixture_{i}'] = np.asarray(cells.X[e].sum(axis=0)).ravel()
        tot = sum(umis.values())
        truth[f'mixture_{i}'] = {t: u / tot for t, u in umis.items()}
    B = pd.DataFrame(bulk, index=cells.genes)
    V = pd.DataFrame(truth).reindex(ref_train.cell_types).fillna(0)
    return ref_train, Benchmark(name, B, 'truth', truth=V, reference=ref_train,
                                notes=f'cells from {len(test_samples)} samples outside the reference')


def maturity_sections(ref, n=10, sigma=0.1, noise=0.0, seed=0, name='simulated_sections'):
    """Positive control for reading maturity (thesis control_grafo.py): the metacells of each cell type are split into
    two alternating halves; half A stays as the reference and half B builds n sections with a fixed cell-type
    composition (proportional to cells) and, within each cell type, Gaussian weights (σ) around maturity (k − 0.5)/n.
    Needs ref.metacells with 'maturity' and 'n_cells' in meta. Returns (reference with half A, 'order' benchmark)."""
    mc = ref.metacells
    if mc is None or 'maturity' not in mc.meta:
        raise ValueError("maturity_sections needs ref.metacells with a 'maturity' column")
    meta = mc.meta
    a = (meta.groupby('cell_type').cumcount() % 2 == 0).to_numpy()
    mA, mB = meta[a], meta[~a]
    matB = mB['maturity'].to_numpy()
    frac = meta.groupby('cell_type')['n_cells'].sum()
    frac = frac / frac.sum()
    CB = mc.cpm[~a].T.to_numpy()
    rng = np.random.default_rng(seed)
    secs, truth = {}, {}
    for k in range(1, n + 1):
        mk = (k - 0.5) / n
        w = np.zeros(len(mB))
        for t, f in frac.items():
            sel = (mB['cell_type'] == t).to_numpy()
            g = mB['n_cells'].to_numpy()[sel] * np.exp(-(matB[sel] - mk) ** 2 / (2 * sigma ** 2))
            if g.sum() > 0:
                w[sel] = f * g / g.sum()
        b = CB @ w
        b = b / b.sum() * 1e6
        if noise:
            b = b * rng.lognormal(0, noise, len(b))
        secs[f'section_{k}'] = b
        truth[f'section_{k}'] = (w * matB).sum() / w.sum()
    refA = ref.replace(metacells=Metacells(mA, mc.cpm[a]))
    cols = list(secs)
    return refA, Benchmark(name, pd.DataFrame(secs, index=mc.cpm.columns), 'order', order={'simulated': cols},
                           reference=refA, true_maturity=pd.Series(truth), notes=f'σ = {sigma}, noise = {noise}')
