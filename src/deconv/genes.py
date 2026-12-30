"""Gene selection on per-cell-type profiles (cell types × genes, CPM)."""

import numpy as np
import pandas as pd

N_MARKERS, CPM_MIN = 30, 50
CPM_EXPRESSED = 10


def markers_by_type(cpm, n=N_MARKERS, cpm_min=CPM_MIN, exclude=frozenset()):
    """Per cell type, the n genes with the highest ratio CPM(type) / max CPM(rest), with CPM ≥ cpm_min in the type
    (thesis script 27)."""
    out = {}
    for t in cpm.index:
        others = cpm.drop(index=t).max(axis=0)
        r = (cpm.loc[t] / others.clip(lower=1)).where(cpm.loc[t] >= cpm_min)
        r = r.drop(index=[g for g in r.index if g in exclude], errors='ignore').dropna()
        out[t] = list(r.sort_values(ascending=False).index[:n])
    return out


def markers(cpm, n=N_MARKERS, cpm_min=CPM_MIN, exclude=frozenset()):
    """Union of `markers_by_type`, sorted."""
    return sorted({g for gs in markers_by_type(cpm, n, cpm_min, exclude).values() for g in gs})


def expressed(cpm, cpm_min=CPM_EXPRESSED):
    """Genes with CPM ≥ cpm_min in at least one cell type."""
    return list(cpm.columns[(cpm >= cpm_min).any(axis=0)])


def highly_variable(cpm, n=3000, min_mean_cpm=10, exclude=frozenset()):
    """The n genes with the largest variance of log1p(CPM) across rows (e.g. metacells), with mean CPM ≥
    min_mean_cpm."""
    ok = (cpm.mean(axis=0) >= min_mean_cpm) & ~cpm.columns.isin(list(exclude))
    lv = np.log1p(cpm.loc[:, ok]).var(axis=0)
    return list(lv.sort_values(ascending=False).index[:n])


def variable_within_types(cpm, cell_types, n=3000, min_mean_cpm=10, exclude=frozenset()):
    """The n genes with the largest variance of log1p(CPM) WITHIN cell types: each gene's variance around the mean of
    its cell type, averaged over rows (each cell type weighs by its number of rows). Rows: metacells; `cell_types`, the
    cell type of each one. Unlike `highly_variable`, it is not dominated by differences between cell types: it picks
    genes that change with maturity."""
    ok = (cpm.mean(axis=0) >= min_mean_cpm) & ~cpm.columns.isin(list(exclude))
    L = np.log1p(cpm.loc[:, ok].to_numpy())
    cell_types = np.asarray(cell_types)
    resid = np.empty_like(L)
    for t in np.unique(cell_types):
        f = cell_types == t
        resid[f] = L[f] - L[f].mean(axis=0)
    v = pd.Series((resid ** 2).mean(axis=0), index=cpm.columns[ok])
    return list(v.sort_values(ascending=False).index[:n])


def resolve(selection, cpm, exclude=frozenset(), **kw):
    """'markers' | 'expressed' | 'all' | list of genes → list of genes present in cpm."""
    if isinstance(selection, str):
        if selection == 'markers':
            return markers(cpm, exclude=exclude, **kw)
        if selection == 'expressed':
            return expressed(cpm, **kw)
        if selection == 'all':
            return list(cpm.columns)
        raise ValueError(f"unknown gene selection: {selection!r}")
    present = pd.Index(cpm.columns)
    return [g for g in selection if g in present]
