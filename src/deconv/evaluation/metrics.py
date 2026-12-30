"""Per-sample metrics for each benchmark kind. All take the estimate (cell types × samples) and return rows."""

import numpy as np
import pandas as pd
from scipy.stats import spearmanr


def to_groups(est, groups):
    """Sum the rows of an estimate by tissue group (unchanged if groups is None)."""
    if groups is None:
        return est
    return est.groupby(est.index.map(lambda t: groups.get(t, t))).sum()


def truth_metrics(est, benchmark, groups=None, error_types=()):
    rows = []
    for c in est.columns:
        v = benchmark.truth[c].reindex(est.index).fillna(0)
        v = v / v.sum() if v.sum() > 0 else v
        e = est[c]
        f = {'sample': c, 'rmse': float(np.sqrt(((e - v) ** 2).mean())), 'pearson': float(np.corrcoef(e, v)[0, 1])}
        if groups is not None:
            eg, vg = to_groups(e.to_frame(), groups).iloc[:, 0], to_groups(v.to_frame(), groups).iloc[:, 0]
            f['rmse_groups'] = float(np.sqrt(((eg - vg.reindex(eg.index).fillna(0)) ** 2).mean()))
        for t in error_types:
            if t in e.index:
                f[f'error_{t}'] = float(e[t] - v[t])
        rows.append(f)
    return rows


def expected_metrics(est, benchmark, groups):
    g = to_groups(est, groups)
    rows = []
    for c in est.columns:
        exp = benchmark.expected[c]
        f = {'sample': c, 'expected_fraction': float(g.loc[g.index.intersection(exp), c].sum()),
             'top_correct': bool(g[c].idxmax() in exp)}
        f.update({f'frac_{k}': float(x) for k, x in g[c].items()})
        rows.append(f)
    return rows


def pairs_metrics(est, benchmark, groups):
    g = to_groups(est, groups)
    rows = []
    for pair, (a, b) in benchmark.pairs.items():
        d = g[list(b)].mean(axis=1) - g[list(a)].mean(axis=1)
        rows.append({'sample': pair, 'sum_abs_diff': float(d.abs().sum()),
                     **{f'diff_{k}': float(x) for k, x in d.items()}})
    return rows


def maturity_readout(est, info, ref, young_group='meristem'):
    """Maturity per sample: if the method exposes metacell weights and the reference has maturity, the weighted mean;
    otherwise −(fraction of the young group), a coarse maturity."""
    mc = getattr(ref, 'metacells', None)
    if 'weights' in info and mc is not None and 'maturity' in mc.meta:
        from deconv.methods.graphs import read_maturity
        return read_maturity(info['weights'], mc.meta['maturity']), 'metacell_maturity'
    if ref.groups is None:
        raise ValueError("to read maturity without metacells, the reference needs `groups`")
    g = to_groups(est, ref.groups)
    if young_group not in g.index:
        raise ValueError(f"to read maturity without metacells, `groups` needs a group {young_group!r}")
    return -g.loc[young_group], f'-frac_{young_group}'


def order_metrics(est, benchmark, info, ref):
    readout, kind = maturity_readout(est, info, ref)
    rows = []
    for series, order in benchmark.order.items():
        v = readout.reindex(order).to_numpy()
        rows.append({'sample': series, 'spearman': float(spearmanr(np.arange(len(order)), v).statistic),
                     'readout': kind, 'readout_by_sample': np.round(v, 3).tolist()})
    if benchmark.true_maturity is not None:
        v = benchmark.true_maturity
        rows.append({'sample': 'vs_truth', 'spearman': float(spearmanr(v, readout.reindex(v.index)).statistic),
                     'readout': kind})
    return rows
