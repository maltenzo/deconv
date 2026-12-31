"""Run several methods on several benchmarks and gather the metrics in one table."""

import time
import traceback
from dataclasses import dataclass, field

import pandas as pd

from deconv.evaluation import metrics

MAIN_METRIC = {'truth': 'rmse', 'expected': 'expected_fraction', 'pairs': 'sum_abs_diff', 'order': 'spearman'}


@dataclass
class Results:
    by_sample: pd.DataFrame
    estimates: dict = field(default_factory=dict)   # (benchmark, method) → cell types × samples
    info: dict = field(default_factory=dict)        # (benchmark, method) → the method's info_
    errors: dict = field(default_factory=dict)      # (benchmark, method) → traceback

    def summary(self):
        """Main metric of each benchmark (mean over samples/series), methods in rows."""
        df = self.by_sample
        if df.empty:
            return df
        cols = {}
        for (b, kind), d in df.groupby(['benchmark', 'kind']):
            m = MAIN_METRIC[kind]
            d = d[d['sample'] != 'vs_truth'] if kind == 'order' else d
            cols[f'{b} ({m})'] = d.groupby('method')[m].mean()
        return pd.DataFrame(cols)

    def __repr__(self):
        return (f"Results({self.by_sample['method'].nunique() if len(self.by_sample) else 0} methods, "
                f"{len(self.errors)} errors)")


def evaluate(est, info, benchmark, ref, error_types=()):
    """Metric rows for one estimate on one benchmark, according to the benchmark's kind."""
    if benchmark.kind == 'truth':
        return metrics.truth_metrics(est, benchmark, ref.groups, error_types)
    if benchmark.kind == 'expected':
        return metrics.expected_metrics(est, benchmark, ref.groups)
    if benchmark.kind == 'pairs':
        return metrics.pairs_metrics(est, benchmark, ref.groups)
    return metrics.order_metrics(est, benchmark, info, ref)


def compare(methods, benchmarks, ref=None, error_types=(), verbose=True):
    """methods: {name: Method}; benchmarks: list of Benchmark; ref: default Reference (a benchmark may bring its own).
    An estimate or metrics step that fails on a benchmark (e.g. Bisque without cells) goes to `errors` and does not stop the comparison.
    A ground truth naming cell types or groups the reference does not have raises first (`Benchmark.check_against`).
    error_types: cell types whose signed error (estimate − truth) is reported in 'truth' benchmarks."""
    rows, ests, infos, errors = [], {}, {}, {}
    for bench in benchmarks:
        r = bench.reference if bench.reference is not None else ref
        if r is None:
            raise ValueError(f"benchmark {bench.name} has no reference and no `ref` was given")
        bench.check_against(r)      # a ground-truth label the reference lacks is bad input, not a method failure
        for name, method in methods.items():
            t0 = time.time()
            try:
                est = method.estimate(r, bench.bulk)
            except Exception:
                errors[(bench.name, name)] = traceback.format_exc()
                if verbose:
                    print(f"  {bench.name} / {name}: ERROR ({traceback.format_exc().strip().splitlines()[-1]})")
                continue
            ests[(bench.name, name)] = est
            infos[(bench.name, name)] = dict(method.info_)
            try:
                scores = evaluate(est, method.info_, bench, r, error_types)
            except Exception:
                errors[(bench.name, name)] = "Metrics failed:\n" + traceback.format_exc()
                if verbose:
                    print(f"  {bench.name} / {name}: ERROR computing metrics")
                continue
            for f in scores:
                rows.append({'benchmark': bench.name, 'kind': bench.kind, 'method': name, **f})
            if verbose:
                print(f"  {bench.name} / {name}: {time.time() - t0:.1f} s", flush=True)
    return Results(pd.DataFrame(rows), ests, infos, errors)
