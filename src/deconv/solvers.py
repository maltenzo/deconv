"""Optimisation problems shared by the methods: scaled NNLS, weighted least squares, sum-to-one NNLS and NNLS with a
quadratic penalty (FISTA), in vector and matrix form."""

import numpy as np
from scipy.optimize import nnls


def scale(S, b):
    """Divide each gene by its mean in the reference; otherwise highly expressed genes dominate the fit.
    S: genes × columns, b: genes (or genes × samples). Arrays or DataFrames."""
    S = np.asarray(S, dtype=float)
    w = S.mean(axis=1)
    w[w == 0] = 1
    b = np.asarray(b, dtype=float)
    return S / w[:, None], (b / w if b.ndim == 1 else b / w[:, None]), w


def scaled_nnls(S, b):
    """NNLS on scaled genes (thesis script 27). Returns unnormalised coefficients."""
    A, y, _ = scale(S, b)
    x, _ = nnls(A, y, maxiter=50 * A.shape[1])
    return x


def normalize(x):
    """Clip at 0 and rescale to sum 1 (left as is if the sum is 0)."""
    x = np.clip(np.asarray(x, dtype=float), 0, None)
    s = x.sum()
    return x / s if s > 0 else x


def wls(S, b, w):
    """Weighted NNLS: min Σ w_g (b_g − S_g·x)², x ≥ 0."""
    sw = np.sqrt(w)
    x, _ = nnls(S * sw[:, None], b * sw, maxiter=50 * S.shape[1])
    return x


def nnls_sum_to_one(S, y):
    """min ‖S p − y‖ with p ≥ 0 and Σp = 1 (NNLS with one heavily weighted penalty row, equivalent to Bisque's lsei)."""
    lam = 1e3 * np.linalg.norm(S) / np.sqrt(S.shape[1])
    A = np.vstack([S, lam * np.ones((1, S.shape[1]))])
    p, _ = nnls(A, np.append(y, lam), maxiter=50 * S.shape[1])
    return p / p.sum()


def _max_eigenvalue(Q, n_iter=50):
    v = np.ones(Q.shape[0])
    for _ in range(n_iter):
        v = Q @ v
        v /= np.linalg.norm(v)
    return float(v @ Q @ v)


def laplacian_nnls(X, b, L, lam, tol=1e-7, max_iter=20000):
    """min ‖b − X w‖² + λ wᵀ L w with w ≥ 0, by accelerated projected gradient (FISTA) on Q = XᵀX + λL
    (the solver of thesis script 32). With λ = 0 it is NNLS."""
    Q = X.T @ X + (lam * L if lam else 0)
    c = X.T @ b
    step = 1 / _max_eigenvalue(Q)
    x = np.zeros(Q.shape[0])
    y, t = x.copy(), 1.0
    for _ in range(max_iter):
        xn = np.maximum(0, y - step * (Q @ y - c))
        tn = (1 + np.sqrt(1 + 4 * t * t)) / 2
        y = xn + (t - 1) / tn * (xn - x)
        if np.linalg.norm(xn - x) <= tol * max(np.linalg.norm(xn), 1e-12):
            return xn
        x, t = xn, tn
    return x


def joint_nnls(X, B, L, lam, Lm, mu, tol=1e-7, max_iter=20000):
    """All samples together (thesis script 33, test 4):
        min Σ_k ‖b_k − X w_k‖² + λ Σ_k w_kᵀ L w_k + μ tr(W Lm Wᵀ),  W ≥ 0,
    with Lm the Laplacian of the graph between samples (tr(W Lm Wᵀ) = Σ_(k~l) ‖w_k − w_l‖²). Gradient in matrix form:
    XᵀX W − XᵀB + λ L W + μ W Lm. Returns (W, iterations)."""
    Q = X.T @ X + (lam * L if lam else 0)
    C = X.T @ B
    step = 1 / (_max_eigenvalue(Q) + mu * (np.linalg.eigvalsh(Lm).max() if mu else 0))
    W = np.zeros_like(C)
    Y, t = W.copy(), 1.0
    for it in range(max_iter):
        G = Q @ Y - C
        if mu:
            G = G + mu * Y @ Lm
        Wn = np.maximum(0, Y - step * G)
        tn = (1 + np.sqrt(1 + 4 * t * t)) / 2
        Y = Wn + (t - 1) / tn * (Wn - W)
        if np.linalg.norm(Wn - W) <= tol * max(np.linalg.norm(Wn), 1e-12):
            return Wn, it + 1
        W, t = Wn, tn
    return W, max_iter
