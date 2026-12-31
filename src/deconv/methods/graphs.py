"""Graph-based deconvolution: between metacells of the reference (thesis scripts 32/34/36), between confusable cell
types (35) and between neighbouring bulk samples (33, test 4; the idea behind CARD)."""

from itertools import combinations

import numpy as np
import pandas as pd
from scipy.optimize import nnls

from deconv import genes as _genes
from deconv import solvers
from deconv.methods.base import Method, NotApplicable


def _weights_to_types(W, meta, cell_types):
    W = np.clip(W, 0, None)
    f = pd.DataFrame(W, index=meta.index).groupby(meta['cell_type'].to_numpy()).sum()
    return (f / f.sum()).reindex(cell_types).fillna(0)


def _metacell_system(ref, B, genes, k):
    """X (genes × metacells) and b with each gene divided by its mean across metacells, Laplacian and λ scale."""
    mc = ref.metacells
    if mc is None:
        raise NotApplicable("this method needs ref.metacells")
    genes = [g for g in genes if g in mc.cpm.columns]
    scale = mc.cpm[genes].mean(axis=0).replace(0, 1)
    X = (mc.cpm[genes] / scale).T.to_numpy()
    L, nnz = mc.laplacian(k)
    Bs = B.loc[genes].div(scale, axis=0).to_numpy()
    return X, Bs, L, np.linalg.norm(X) ** 2 / nnz, genes


class MetacellGraph(Method):
    """One weight w_c ≥ 0 per metacell, smoothed over the kNN graph of metacells:
        min ‖b − X w‖² + λ wᵀ L w,  w ≥ 0     (wᵀLw = Σ_(i~j) (w_i − w_j)²)
    Fraction of a cell type = sum of the weights of its metacells. lam is relative to ‖X‖²/‖B‖² (with λ = 0 it is NNLS
    on metacells). Needs ref.metacells. info_['weights'] (metacells × samples) can be used to read maturity with
    `read_maturity`.

    genes='variable' uses the `n_variable` genes that vary most within each cell type across its metacells
    (`genes.variable_within_types`) instead of the cell-type markers. It is the recommended choice to READ MATURITY:
    on Brady it raises Spearman from 0.815 to 0.941 and on the simulated control it lowers the error (thesis
    experiments 20 to 22). Not for estimating cell types: on GSE7636 the difference between whole root and protoplasts
    rises from 0.16 to 0.59. That is why it is not the default."""

    name = 'metacell_graph'

    def __init__(self, lam=1.0, genes=None, k=10, tol=1e-7, max_iter=20000, n_variable=3000):
        super().__init__(genes)
        self.lam, self.k, self.tol, self.max_iter, self.n_variable = lam, k, tol, max_iter, n_variable

    def _select_genes(self, ref):
        if isinstance(self.genes, str) and self.genes == 'variable':
            mc = ref.metacells
            if mc is None:
                raise NotApplicable("genes='variable' needs ref.metacells")
            common = [g for g in ref.genes if g in mc.cpm.columns]
            return _genes.variable_within_types(mc.cpm[common], mc.meta['cell_type'], n=self.n_variable,
                                                exclude=ref.exclude)
        return super()._select_genes(ref)

    def _estimate(self, ref, B, genes):
        X, Bs, L, scale, _ = _metacell_system(ref, B, genes, self.k)
        W = np.column_stack([solvers.laplacian_nnls(X, Bs[:, j], L, self.lam * scale, self.tol, self.max_iter)
                             for j in range(Bs.shape[1])])
        meta = ref.metacells.meta
        self.info_['weights'] = pd.DataFrame(W, index=meta.index, columns=B.columns)
        return _weights_to_types(W, meta, ref.cell_types).set_axis(B.columns, axis=1)


def read_maturity(weights, maturity):
    """Maturity of each sample = mean maturity of the metacells weighted by their weights."""
    W = weights.clip(lower=0)
    m = maturity.reindex(W.index)
    return (W.mul(m, axis=0).sum() / W.sum()).rename('maturity')


class ConfusablePairs(Method):
    """NNLS by cell type with a penalty that shrinks the split WITHIN pairs of confusable cell types (thesis
    script 35):
        min ‖S̃x − b̃‖² + γ Σ_(i~j) (p_j x_i − p_i x_j)²,  x ≥ 0
    p = RNA composition of the reference: the term is 0 if the pair splits as in the reference, so the pair's SUM is
    left free. Edges are pairs whose estimates correlate < tau across gene resamplings (bootstrap on the samples
    `edges_from`, all by default), or are given in `edges`.
    gamma is relative to ‖S̃‖²/‖D‖². Risk: if the true composition departs from the reference (a mutant without
    endodermis), the penalty pulls towards the reference."""

    name = 'confusable_pairs'

    def __init__(self, gamma=1.0, tau=-0.3, n_boot=200, edges=None, edges_from=None, genes=None, seed=0):
        super().__init__(genes)
        self.gamma, self.tau, self.n_boot = gamma, tau, n_boot
        self.edges, self.edges_from, self.seed = edges, edges_from, seed

    def bootstrap_correlation(self, A, Y):
        """Mean correlation (across samples) of the per-cell-type estimates over gene resamplings."""
        rng = np.random.default_rng(self.seed)
        n = A.shape[0]
        cs = []
        for j in range(Y.shape[1]):
            E = np.vstack([solvers.normalize(nnls(A[i], Y[i, j], maxiter=50 * A.shape[1])[0])
                           for i in (rng.integers(0, n, n) for _ in range(self.n_boot))])
            with np.errstate(invalid='ignore', divide='ignore'):
                cs.append(np.corrcoef(E, rowvar=False))
        return np.nanmean(cs, axis=0)

    def _estimate(self, ref, B, genes):
        types = list(ref.cell_types)
        A, Y, _ = solvers.scale(ref.cpm[genes].T.to_numpy(), B.loc[genes].to_numpy())
        if self.edges is None:
            cols = list(B.columns) if self.edges_from is None else list(self.edges_from)
            C = pd.DataFrame(self.bootstrap_correlation(A, Y[:, [B.columns.get_loc(c) for c in cols]]),
                             index=types, columns=types)
            edges = [(a, b) for a, b in combinations(types, 2) if C.loc[a, b] < self.tau]
            self.info_['correlation'] = C
        else:
            edges = [(a, b) for a, b in self.edges if a in types and b in types]
        self.info_['edges'] = edges
        p = ref.composition
        idx = {t: i for i, t in enumerate(types)}
        D = np.zeros((len(edges), len(types)))
        for r, (a, b) in enumerate(edges):
            D[r, idx[a]], D[r, idx[b]] = p[b], -p[a]
        scale = np.linalg.norm(A) ** 2 / max(np.linalg.norm(D) ** 2, 1e-12)
        Aa = np.vstack([A, np.sqrt(self.gamma * scale) * D]) if edges else A
        out = {}
        for j, c in enumerate(B.columns):
            ya = np.concatenate([Y[:, j], np.zeros(len(edges))]) if edges else Y[:, j]
            out[c] = solvers.normalize(nnls(Aa, ya, maxiter=50 * Aa.shape[1])[0])
        return pd.DataFrame(out, index=types)


def sample_laplacian(columns, neighbors='chain'):
    """Laplacian of the graph between samples. neighbors: 'chain' (in column order), a list of pairs
    (sample_a, sample_b), or a dict {series: [samples in order]} (one chain per series)."""
    columns = list(columns)
    pos = {c: i for i, c in enumerate(columns)}
    if isinstance(neighbors, str):
        if neighbors != 'chain':
            raise ValueError(f"unknown neighbors: {neighbors!r}")
        pairs = list(zip(columns[:-1], columns[1:]))
    elif isinstance(neighbors, dict):
        pairs = [p for order in neighbors.values() for p in zip(order[:-1], order[1:])]
    else:
        pairs = list(neighbors)
    L = np.zeros((len(columns), len(columns)))
    for a, b in pairs:
        i, j = pos[a], pos[b]
        L[i, i] += 1
        L[j, j] += 1
        L[i, j] -= 1
        L[j, i] -= 1
    return L


class NeighborSamples(Method):
    """All samples together, asking neighbouring samples (consecutive sections, time points, spots) to have similar
    weights; the idea behind CARD (Ma and Zhou 2022) with a Laplacian instead of a CAR model:
        min Σ_k ‖b_k − X w_k‖² + λ Σ_k w_kᵀ L w_k + μ Σ_(k~l) ‖w_k − w_l‖²,  W ≥ 0
    level='cell_types': X = per-cell-type profiles (L = 0). level='metacells': X = metacells with the kNN Laplacian.
    mu is relative to ‖X‖²/K (K = number of samples); lam, to ‖X‖²/‖B‖². With mu = 0 each sample is solved alone."""

    name = 'neighbor_samples'

    def __init__(self, mu=1.0, lam=0.0, level='cell_types', neighbors='chain', genes=None, k=10, tol=1e-7,
                 max_iter=20000):
        super().__init__(genes)
        if level not in ('cell_types', 'metacells'):
            raise ValueError("level must be 'cell_types' or 'metacells'")
        self.mu, self.lam, self.level, self.neighbors = mu, lam, level, neighbors
        self.k, self.tol, self.max_iter = k, tol, max_iter

    def _estimate(self, ref, B, genes):
        if self.level == 'cell_types':
            X, Bs, _ = solvers.scale(ref.cpm[genes].T.to_numpy(), B.loc[genes].to_numpy())
            L, lam = np.zeros((X.shape[1], X.shape[1])), 0.0
        else:
            X, Bs, L, scale, _ = _metacell_system(ref, B, genes, self.k)
            lam = self.lam * scale
        Lm = sample_laplacian(B.columns, self.neighbors)
        mu = self.mu * np.linalg.norm(X) ** 2 / B.shape[1]
        W, it = solvers.joint_nnls(X, Bs, L, lam, Lm, mu, self.tol, self.max_iter)
        self.info_['iterations'] = it
        self.info_['converged'] = it < self.max_iter
        if self.level == 'cell_types':
            W = np.clip(W, 0, None)
            return pd.DataFrame(W / W.sum(axis=0), index=ref.cell_types, columns=B.columns)
        meta = ref.metacells.meta
        self.info_['weights'] = pd.DataFrame(W, index=meta.index, columns=B.columns)
        return _weights_to_types(W, meta, ref.cell_types).set_axis(B.columns, axis=1)
