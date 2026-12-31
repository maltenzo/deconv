"""Deconvolution by cell type without platform correction: NNLS, DWLS and MuSiC (reimplemented as in thesis
script 29)."""

import numpy as np
from scipy.optimize import nnls

from deconv import solvers
from deconv.methods.base import NotApplicable, PerSample, rna_fraction_from_cells


class NNLS(PerSample):
    """NNLS on CPM with each gene divided by its mean in the reference (thesis script 27). genes: 'markers' (the ratio
    criterion, ~600 genes in the thesis) or 'expressed' (CPM ≥ 10 in at least one cell type)."""

    name = 'nnls'

    def _estimate_one(self, ref, b, genes):
        return solvers.normalize(solvers.scaled_nnls(ref.cpm[genes].T.to_numpy(), b.to_numpy()))


class DWLS(PerSample):
    """DWLS (Tsoucas et al. 2019): weighted least squares with weights 1/(S·x)² recomputed until convergence, capped
    at 2^j, with j chosen by stability on gene subsets (as in the original package)."""

    name = 'dwls'

    def __init__(self, genes=None, seed=0, n_sub=20, max_iter=200):
        super().__init__(genes)
        self.seed, self.n_sub, self.max_iter = seed, n_sub, max_iter

    def _estimate(self, ref, B, genes):
        # the cap on the weights is chosen on random halves of the genes, which needs at least 2 genes
        if len(genes) < 2:
            raise NotApplicable(f"{self.name}: needs at least 2 genes to choose its weight cap on gene subsets; "
                                f"its gene selection left {len(genes)}")
        return super()._estimate(ref, B, genes)

    def _iterate(self, S, b, x0, j):
        x = x0.copy()
        for _ in range(self.max_iter):
            w = 1 / np.clip(S @ x, 1e-12, None) ** 2
            w = np.minimum(w / w.min(), 2 ** j)
            new = solvers.wls(S, b, w)
            if np.abs(new - x).sum() < 1e-6 * max(x.sum(), 1e-12):
                return new
            x = new
        return x

    def _estimate_one(self, ref, b, genes):
        rng = np.random.default_rng(self.seed)
        S, bn = ref.cpm[genes].T.to_numpy(), b.to_numpy()
        x0, _ = nnls(S, bn, maxiter=50 * S.shape[1])
        w = 1 / np.clip(S @ x0, 1e-12, None) ** 2
        jmax = max(1, int(np.ceil(np.log2(w.max() / w.min()))))
        best, min_var = 1, np.inf
        for j in range(1, min(jmax, 30) + 1):
            sols = []
            for _ in range(self.n_sub):
                idx = rng.choice(len(bn), len(bn) // 2, replace=False)
                s = solvers.wls(S[idx], bn[idx], np.minimum(w[idx] / w[idx].min(), 2 ** j))
                sols.append(s / max(s.sum(), 1e-12))
            v = np.var(np.array(sols), axis=0).mean()
            if v < min_var:
                best, min_var = j, v
        return solvers.normalize(self._iterate(S, bn, x0, best))


class MuSiC(PerSample):
    """MuSiC (Wang et al. 2019): iteratively reweighted NNLS with weights 1/(σ²_residual + Σ_k p_k² · between-sample
    variance of S_gk). Works on the cell scale (profile × mean UMIs of the cell type) and returns RNA fractions."""

    name = 'music'
    genes = 'expressed'

    def __init__(self, genes=None, max_iter=100):
        super().__init__(genes)
        self.max_iter = max_iter

    def _estimate_one(self, ref, b, genes):
        size = ref.umis_per_cell.to_numpy()
        Sc = ref.cpm[genes].T.to_numpy() * size[None, :]
        V = ref.var[genes].T.to_numpy() * size[None, :] ** 2
        bn = b.to_numpy()
        p, _ = nnls(Sc, bn, maxiter=50 * Sc.shape[1])
        p = p / max(p.sum(), 1e-12)
        scale = bn.sum() / max((Sc @ p).sum(), 1e-12)
        for _ in range(self.max_iter):
            s2 = np.mean((bn - scale * (Sc @ p)) ** 2)
            w = 1 / (s2 + scale ** 2 * (V @ p ** 2) + 1e-12)
            new = solvers.wls(Sc, bn, w)
            scale = new.sum()
            new = new / max(new.sum(), 1e-12)
            done = np.abs(new - p).sum() < 1e-5
            p = new
            if done:
                break
        return rna_fraction_from_cells(p, size)
