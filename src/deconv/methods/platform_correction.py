"""Methods that correct for the difference between platforms (single-cell reference vs. bulk): Bisque, DeMixSC and a
multiplicative per-gene factor (thesis scripts 31 and 37)."""

import numpy as np
import pandas as pd
from scipy.optimize import nnls
from scipy.sparse import csr_matrix

from deconv import solvers
from deconv.methods.base import Method, NotApplicable
from deconv.methods.classic import NNLS


class Bisque(Method):
    """Bisque (Jew et al. 2020), semi-supervised mode, reimplemented faithfully to cozygene/bisque (reference_based.R).

    Reference = per-cell-type mean of per-cell CPM on the selected genes (needs `ref.cells`). Y.train = reference ×
    cell fractions of each reference sample. Each bulk gene is standardised across samples and mapped to the mean and
    standard deviation of Y.train; then, NNLS with sum 1. Returns RNA fractions.

    Conversion to RNA fraction: with the transformation, the bulk is on the scale of Y.train and p is a cell fraction,
    so it is multiplied by the cell type's UMIs per cell over all reference genes (not only the selected ones).
    Without the transformation, the bulk is normalised within the selected genes and p is already the fraction of the
    RNA on those genes: it is divided by the share of the cell type's RNA that falls on them.

    Design caveat: the transformation is the same for the whole cohort, so it does not remove differences WITHIN it;
    it moves the cohort's MEAN composition towards the reference's. More than one sample is needed.
    transform=False is the control: the same sum-to-one NNLS without the transformation.
    """

    name = 'bisque'

    def __init__(self, genes=None, transform=True):
        super().__init__(genes)
        self.transform = transform

    def _estimate(self, ref, B, genes):
        cells = ref.cells
        if cells is None:
            raise NotApplicable("Bisque needs ref.cells (per-cell counts)")
        genes = [g for g in genes if g in set(cells.genes)]
        types = list(ref.cell_types)
        k = np.isin(cells.cell_type, types)
        X = cells.X[k][:, cells.genes.get_indexer(genes)]
        cell_type = cells.cell_type[k]
        tot = np.asarray(X.sum(axis=1)).ravel()
        in_ref = cells.genes.get_indexer(ref.genes.intersection(cells.genes))
        tot_ref = np.asarray(cells.X[k][:, in_ref].sum(axis=1)).ravel()  # UMIs per cell over all reference genes
        ok = tot > 0  # Bisque stops if a cell has no counts on these genes; here they are dropped
        Xc = csr_matrix(X[ok].multiply(1e6 / tot[ok][:, None]))
        R = np.column_stack([np.asarray(Xc[cell_type[ok] == t].mean(axis=0)).ravel() for t in types])
        size = np.array([tot_ref[ok][cell_type[ok] == t].mean() for t in types])
        if not self.transform:
            size = size / np.array([tot[ok][cell_type[ok] == t].mean() for t in types])
        Bg = B.loc[genes]
        Bg = Bg / Bg.sum() * 1e6
        if self.transform:
            if Bg.shape[1] < 2:
                raise NotApplicable("Bisque needs at least 2 bulk samples")
            if len(ref.samples) < 2:
                raise NotApplicable("Bisque needs at least 2 samples in the reference (with only one, every bulk "
                                 "sample would get the same composition)")
            Ytr = R @ ref.cell_fractions_by_sample().loc[types].to_numpy()
            Y = np.full(Bg.shape, np.nan)
            for i in range(len(genes)):
                x = Bg.iloc[i].to_numpy()
                sd = x.std(ddof=1)
                if x.sum() <= 0 or not np.isfinite(sd) or sd == 0:
                    continue
                y = Ytr[i]
                ys = np.sqrt(((y - y.mean()) ** 2).sum() / (len(y) + 1))
                Y[i] = (x - x.mean()) / sd * ys + y.mean()
        else:
            Y = Bg.to_numpy()
        use = ~np.isnan(Y).any(axis=1)
        self.info_['n_genes'] = int(use.sum())
        out = {c: solvers.normalize(solvers.nnls_sum_to_one(R[use], Y[use, j]) * size)
               for j, c in enumerate(Bg.columns)}
        return pd.DataFrame(out, index=types)


def quantile_normalize(M):
    """Quantile normalisation of the columns of M."""
    order = np.argsort(M, axis=0)
    means = np.sort(M, axis=0).mean(axis=1)
    out = np.empty_like(M, dtype=float)
    for j in range(M.shape[1]):
        out[order[:, j], j] = means
    return out


def discrepant_genes(platform_a, platform_b, ref_genes=None, lfc=0.75, top=5000, min_expr=1):
    """DeMixSC "discrepant" genes learnt from a pair of the same sample measured on both platforms (or, as in the
    thesis, whole root vs. protoplasted root): quantile normalisation, 1e5 scaling and |log2FC| ≥ lfc; the `top` with
    the highest mean. platform_a, platform_b: genes × replicates."""
    a = platform_a[(platform_a >= min_expr).any(axis=1)]
    b = platform_b[(platform_b >= min_expr).any(axis=1)]
    common = a.index.intersection(b.index)
    if ref_genes is not None:
        common = common.intersection(pd.Index(ref_genes))
    M = quantile_normalize(np.hstack([a.loc[common].to_numpy(float), b.loc[common].to_numpy(float)]))
    M = M / M.sum(axis=0) * 1e5
    ma, mb = M[:, :a.shape[1]].mean(axis=1), M[:, a.shape[1]:].mean(axis=1)
    with np.errstate(divide='ignore', invalid='ignore'):
        l2 = np.log2(ma / mb)
    de = pd.DataFrame({'lfc': l2, 'base': (ma + mb) / 2}, index=common)
    de = de[np.abs(de['lfc']) >= lfc].sort_values('base', ascending=False)
    return set(de.index[:top])


class DeMixSC(Method):
    """DeMixSC (Guo et al. 2024), reimplemented from wwylab/DeMixSC: genes discrepant between platforms are divided by
    `adj` in the bulk and in the reference; then iteratively reweighted NNLS with weight 1/(residual² + fitted² + c).
    discrepant: set of genes (see `discrepant_genes`); empty = no adjustment."""

    name = 'demixsc'
    genes = 'expressed'

    def __init__(self, discrepant=frozenset(), genes=None, adj=1000.0, c=2.0, iter_max=2000, eps=1e-3):
        super().__init__(genes)
        self.discrepant = frozenset(discrepant)
        self.adj, self.c, self.iter_max, self.eps = adj, c, iter_max, eps

    def _wnnls(self, R, y):
        est, _ = nnls(R, y, maxiter=50 * R.shape[1])
        k = R.shape[1]
        prop = est / est.sum()
        for _ in range(self.iter_max + 1):
            fit = R @ est
            w = np.sqrt(1 / ((y - fit) ** 2 + fit ** 2 + self.c))
            est, _ = nnls(R * w[:, None], y * w, maxiter=50 * k)
            new = est / est.sum()
            if np.abs(new - prop).sum() < k * self.eps:
                return new
            prop = new
        return prop

    def _estimate(self, ref, B, genes):
        S = ref.cpm[genes].T.to_numpy() / 1e6 * 1e5
        fac = np.array([1 / self.adj if g in self.discrepant else 1.0 for g in genes])
        self.info_['n_discrepant'] = int((fac < 1).sum())
        out = {}
        for c in B.columns:
            y = B.loc[genes, c].to_numpy(float)
            y = y / y.sum() * 1e5
            out[c] = self._wnnls(S * fac[:, None], y * fac)
        return pd.DataFrame(out, index=ref.cell_types)


class GeneFactor(Method):
    """Multiplicative per-gene platform factor a_g, estimated jointly with the compositions (thesis script 37):
        x_s = NNLS(b_s / a)                     (composition with a fixed)
        a_g = Σ_s b_gs f_gs / Σ_s f_gs²,  f_s = S x_s     (factor with x fixed)
    a is normalised to median 1 and clipped to `clip`. It is learnt with NNLS by cell type on `genes` and applied to
    the bulk before running `base` (any other method; NNLS by default).

    learn_on: bulk (genes × samples) from the same platform on which to learn a; if None it is learnt on the same bulk
    being deconvolved (transductive). To evaluate without circularity, learn it on other samples.
    """

    name = 'gene_factor'

    def __init__(self, base=None, learn_on=None, genes=None, n_iter=10, clip=(0.05, 20)):
        super().__init__(genes)
        self.base = base if base is not None else NNLS()
        self.learn_on = learn_on
        self.n_iter, self.clip = n_iter, clip

    def learn(self, S, A):
        """Learn the factor a (Series over genes) from profiles S (genes × cell types) and bulk A (genes × samples)."""
        a = pd.Series(1.0, index=S.index)
        Sn = S.to_numpy()
        for _ in range(self.n_iter):
            F = pd.DataFrame({c: Sn @ solvers.scaled_nnls(Sn, (A[c] / a).to_numpy()) for c in A.columns},
                             index=S.index)
            a = ((A * F).sum(axis=1) / (F ** 2).sum(axis=1).replace(0, np.nan)).fillna(1.0)
            a = (a / a.median()).clip(*self.clip)
        return a

    def _estimate(self, ref, B, genes):
        if self.learn_on is None:
            A = B
        else:
            _, A = self.prepare(ref, self.learn_on)
            genes = [g for g in genes if g in A.index]
        a = self.learn(ref.cpm[genes].T, A.loc[genes])
        self.info_['factor'] = a
        Bc = B.copy()
        Bc.loc[genes] = Bc.loc[genes].div(a, axis=0)
        est = self.base.estimate(ref, Bc)
        self.info_['base'] = self.base.info_
        return est
