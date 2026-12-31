"""On-disk format of a `Benchmark` (see "Saving and loading a benchmark" in the README).

A benchmark is a directory: the bulk as parquet (exact values and labels), the ground truth as a long TSV that people
can also write by hand for a real bulk, an optional `reference/` written by `Reference.save`, and `benchmark.json`,
written last, so a directory whose write was interrupted fails to load instead of loading half a benchmark.
"""

import difflib
import json
import math
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from deconv import _reference_io
from deconv.evaluation.benchmarks import KINDS

FORMAT_VERSION = 1

METADATA = 'benchmark.json'
BULK = 'bulk.parquet'
GROUND_TRUTH = {kind: f'{kind}.tsv' for kind in KINDS}
TRUE_MATURITY = 'true_maturity.tsv'
REFERENCE = 'reference'

# columns of each ground-truth table: labels first (read as strings), then the numeric column if there is one
COLUMNS = {'truth': ['sample', 'cell_type', 'fraction'],
           'expected': ['sample', 'group'],
           'pairs': ['pair', 'condition', 'sample'],
           'order': ['series', 'position', 'sample']}
_NUMERIC = {'truth': 'fraction', 'order': 'position'}
CONDITIONS = ('A', 'B')

_REQUIRED = ['name', 'kind', 'notes', 'has_reference', 'has_true_maturity', 'extra']

# everything save() may write at the top of the directory: the only entries overwrite=True removes
_ENTRIES = [METADATA, BULK, *GROUND_TRUTH.values(), TRUE_MATURITY, REFERENCE]


# --- checks --------------------------------------------------------------------------------------------------------

def _strings(values, what):
    bad = [v for v in values if not isinstance(v, str)]
    if bad:
        raise TypeError(f"{what} must be strings; got {bad[:3]!r}")
    empty = [v for v in values if v == '']
    if empty:
        raise ValueError(f"{what} cannot be empty strings")


def _unique(values, what):
    s = pd.Series(list(values), dtype=object)
    dup = s[s.duplicated()]
    if len(dup):
        raise ValueError(f"duplicated {what}: {list(dup.unique()[:3])}")


def _labels(values, what):
    """A list of non-empty string labels with no repeats (a set is sorted, so it has a fixed order)."""
    if isinstance(values, str) or not hasattr(values, '__iter__'):
        raise TypeError(f"{what} must be a list of strings, got {values!r}")
    values = sorted(values) if isinstance(values, (set, frozenset)) else list(values)
    if not values:
        raise ValueError(f"{what} is empty")
    _strings(values, what)
    _unique(values, what)
    return values


def _check_bulk(bulk):
    if not isinstance(bulk, pd.DataFrame):
        raise TypeError(f"the bulk must be a DataFrame (genes × samples), got {type(bulk).__name__}")
    _strings(bulk.index, 'gene names of the bulk')
    _strings(bulk.columns, 'sample names of the bulk')
    _unique(bulk.index, 'genes in the bulk')
    _unique(bulk.columns, 'samples in the bulk')
    if 'gene' in bulk.columns:
        raise ValueError("a bulk sample cannot be called 'gene' (the column that holds the gene names)")
    bad = [c for c, t in bulk.dtypes.items() if not (pd.api.types.is_numeric_dtype(t)
                                                     and not pd.api.types.is_bool_dtype(t))]
    if bad:
        raise TypeError(f"bulk values must be numeric; columns {bad[:3]} are not")


def _check_truth(truth):
    if not isinstance(truth, pd.DataFrame):
        raise TypeError(f"`truth` must be a DataFrame (cell types × samples), got {type(truth).__name__}")
    _strings(truth.index, 'cell types of `truth`')
    _strings(truth.columns, 'samples of `truth`')
    _unique(truth.index, 'cell types in `truth`')
    _unique(truth.columns, 'samples in `truth`')
    v = truth.to_numpy(dtype=float)
    if not np.isfinite(v).all() or (v < 0).any():
        raise ValueError("`truth` fractions must be finite and non-negative (write 0 for an absent cell type)")
    zero = [s for s, total in zip(truth.columns, v.sum(axis=0)) if total == 0]
    if zero:
        raise ValueError(f"`truth` sample(s) {zero[:5]!r} have every fraction 0: a sample needs a composition")


def normalize(kind, gt):
    """The ground truth of a benchmark checked and in the form `load` returns: truth → the DataFrame as is,
    expected → {sample: [groups]}, pairs → {pair: ([A samples], [B samples])}, order → {series: [samples]}."""
    if kind == 'truth':
        _check_truth(gt)
        return gt
    if not hasattr(gt, 'items'):
        raise TypeError(f"`{kind}` must be a dict, got {type(gt).__name__}")
    keys = list(gt.keys())
    _strings(keys, f"keys of `{kind}`")
    if not keys:
        raise ValueError(f"`{kind}` is empty")
    if kind == 'expected':
        return {s: _labels(g, f"expected groups of sample {s!r}") for s, g in gt.items()}
    if kind == 'order':
        return {s: _labels(o, f"samples of series {s!r}") for s, o in gt.items()}
    out = {}
    for p, ab in gt.items():
        if isinstance(ab, str) or not hasattr(ab, '__len__') or len(ab) != 2:
            raise TypeError(f"pair {p!r} must be (samples of condition A, samples of condition B), got {ab!r}")
        a, b = (_labels(x, f"condition {c} of pair {p!r}") for x, c in zip(ab, CONDITIONS))
        both = sorted(set(a) & set(b))
        if both:
            raise ValueError(f"pair {p!r}: sample(s) {both[:3]} are in both conditions")
        out[p] = (a, b)
    return out


def _samples_named(kind, gt):
    if kind == 'truth':
        return list(gt.columns)
    if kind == 'expected':
        return list(gt)
    if kind == 'pairs':
        return [s for a, b in gt.values() for s in (*a, *b)]
    return [s for o in gt.values() for s in o]


def check_matches_bulk(bulk, kind, gt, true_maturity=None):
    """The checks EVALUATE needs: every bulk sample has a truth (truth, expected), and every sample a pair or series
    names is in the bulk (pairs, order). Otherwise every metric would fail, or an `order` metric be NaN."""
    samples = set(bulk.columns)
    named = _samples_named(kind, gt)
    if kind in ('truth', 'expected'):
        named = set(named)
        missing = [s for s in bulk.columns if s not in named]
        if missing:
            extra = [s for s in named if s not in samples]
            raise ValueError(f"the {kind} table has no rows for bulk sample(s) {missing[:5]!r}"
                             + (f" (and {len(missing) - 5} more)" if len(missing) > 5 else '')
                             + (f"; it names sample(s) that are not in the bulk: {extra[:5]!r}" if extra else ''))
    else:
        missing = list(dict.fromkeys(s for s in named if s not in samples))
        if missing:
            raise ValueError(f"the {kind} table names sample(s) that are not in the bulk: {missing[:5]!r}")
    if true_maturity is not None:
        missing = [s for s in true_maturity.index if s not in samples]
        if missing:
            raise ValueError(f"`true_maturity` has sample(s) that are not in the bulk: {missing[:5]!r}")


def _closest(label, candidates):
    """Hint for a label that is not in the reference: same label ignoring case, else the closest spellings."""
    same = [c for c in candidates if c.lower() == label.lower()]
    near = same or difflib.get_close_matches(label.lower(), [c.lower() for c in candidates], n=2, cutoff=0.6)
    if not same:
        lower = {c.lower(): c for c in candidates}
        near = [lower[n] for n in near]
    return f"{label!r} (did you mean {' or '.join(map(repr, near))}?)" if near else repr(label)


def check_against_reference(kind, gt, ref):
    """Labels of a ground truth that the reference does not know: a cell type with a non-zero fraction in `truth`
    that is not a cell type of the reference, or a group of `expected` that is neither a group of `ref.groups` nor (for a cell type without a
    group) a cell type. The metrics would silently drop them (truth is renormalised over the reference's types), so
    they raise ValueError, with the closest spellings. A label the reference has but drops because it has fewer
    than `min_cells` cells only warns: dropping it is the documented behaviour. `pairs` and `order` name only
    samples, so there is nothing to check."""
    if kind not in ('truth', 'expected'):
        return
    gt = normalize(kind, gt)
    groups = None if ref.groups is None else dict(ref.groups)
    def label(t):
        return t if groups is None else groups.get(t, t)
    every = list(dict.fromkeys(ref.by_sample.index.get_level_values('cell_type')))
    if kind == 'truth':
        named = [t for t in gt.index if (gt.loc[t] > 0).any()]
        known, kept, what = every, set(ref.cell_types), 'cell type(s)'
    else:
        named = list(dict.fromkeys(g for gs in gt.values() for g in gs))
        known = list(dict.fromkeys(label(t) for t in every))
        kept, what = {label(t) for t in ref.cell_types}, 'group(s)'
    unknown = [t for t in named if t not in set(known)]
    if unknown:
        hints = ', '.join(_closest(t, known) for t in unknown[:5])
        raise ValueError(f"the {kind} table names {what} that the reference does not have: {hints}")
    dropped = [t for t in named if t not in kept]
    if dropped:
        warnings.warn(f"the {kind} table names {what} {dropped[:5]!r} that the reference drops (fewer than "
                      f"min_cells={ref.min_cells} cells); their share is left out of the metrics", stacklevel=3)


# --- ground-truth tables ---------------------------------------------------------------------------------------

def ground_truth_table(kind, gt):
    """Long table of a ground truth, with the columns of COLUMNS[kind] (see the README)."""
    gt = normalize(kind, gt)
    c = COLUMNS[kind]
    if kind == 'truth':
        rows = [(s, t, float(gt.at[t, s])) for s in gt.columns for t in gt.index]
    elif kind == 'expected':
        rows = [(s, g) for s, groups in gt.items() for g in groups]
    elif kind == 'pairs':
        rows = [(p, cond, s) for p, ab in gt.items() for cond, samples in zip(CONDITIONS, ab) for s in samples]
    else:
        rows = [(series, i, s) for series, o in gt.items() for i, s in enumerate(o, 1)]
    df = pd.DataFrame(rows, columns=c)
    for col in c:
        if col != _NUMERIC.get(kind):
            df[col] = df[col].astype(object)
    return df


def _sep(path):
    name = Path(path).name.lower()
    if name.endswith('.gz'):
        name = name[:-3]
    return ',' if name.endswith('.csv') else '\t'


def _read_table(path, columns, what):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"{what} file not found: {path}")
    # every column as a string: labels such as 0001, 1.0 or NA are kept as written
    sep = _sep(path)
    try:
        df = pd.read_csv(path, sep=sep, dtype=str, keep_default_na=False, na_filter=False, encoding='utf-8-sig')
    except UnicodeDecodeError:
        raise ValueError(f"{path}: not UTF-8 text; save it as UTF-8 (\"CSV UTF-8\" in Excel)") from None
    # spaces around a header are a typing slip; labels are kept as written (they must match the reference's)
    df.columns = [str(c).strip() for c in df.columns]
    missing = [c for c in columns if c not in df.columns]
    if missing:
        hint = ''
        if len(df.columns) == 1:
            other = [d for d in (',', ';', '\t') if d != sep and d in df.columns[0]]
            if other:
                hint = (f"; this file is read as {'comma' if sep == ',' else 'tab'}-separated (.csv is comma-, "
                        f".tsv and .txt tab-separated), but its header looks {other[0]!r}-separated")
        raise ValueError(f"{path}: a {what} table needs the columns {columns}; missing {missing} "
                         f"(found {list(df.columns)}){hint}")
    df = df[~(df == '').all(axis=1)]          # blank rows, e.g. ',,,' left by a spreadsheet
    if df.empty:
        raise ValueError(f"{path}: the {what} table has no rows")
    df = df[columns]
    for col in columns:
        empty = df.index[df[col] == ''].tolist()
        if empty:
            raise ValueError(f"{path}: empty `{col}` in data row(s) {[i + 1 for i in empty[:5]]}")
    return df


def _number(x):
    if '_' in x:
        return math.nan         # float() would read 1_0 as 10
    try:
        return float(x)         # Python's parser: exact round trip of repr(), unlike pandas.to_numeric
    except ValueError:
        return math.nan


def _numbers(df, col, path):
    v = np.array([_number(x) for x in df[col]], dtype=float)
    bad = df.index[~np.isfinite(v)].tolist()
    if bad:
        raise ValueError(f"{path}: `{col}` must be a number in data row(s) {[i + 1 for i in bad[:5]]} "
                         f"(found {df.loc[bad[:3], col].tolist()!r})")
    return pd.Series(v, index=df.index)


def _no_duplicates(df, cols, path):
    d = df[df.duplicated(cols)]
    if len(d):
        raise ValueError(f"{path}: duplicated ({', '.join(cols)}): {d[cols].head(3).values.tolist()}")


def _object_index(values):
    return pd.Index(list(values), dtype=object)


def read_ground_truth(path, kind):
    """Ground truth of one benchmark from a TSV (or `.csv`, comma-separated; either may be `.gz`) in the long format
    of its kind, as written by hand for a real bulk or by `Benchmark.save`. Returns what `Benchmark` stores in the
    attribute of that name: truth → DataFrame cell types × samples (a pair missing from the table is 0); expected →
    {sample: [groups]}; pairs → {pair: ([A samples], [B samples])}; order → {series: [samples sorted by
    position]}. Labels are strings, kept as written; rows and keys keep the order of their first appearance."""
    if kind not in KINDS:
        raise ValueError(f"kind must be one of {KINDS}, got {kind!r}")
    df = _read_table(path, COLUMNS[kind], f"'{kind}' ground-truth")
    if kind == 'truth':
        df['fraction'] = _numbers(df, 'fraction', path)
        if (df['fraction'] < 0).any():
            raise ValueError(f"{path}: `fraction` cannot be negative")
        _no_duplicates(df, ['sample', 'cell_type'], path)
        samples, types = pd.unique(df['sample']), pd.unique(df['cell_type'])
        wide = df.pivot(index='cell_type', columns='sample', values='fraction')
        wide = wide.reindex(index=types, columns=samples).fillna(0.0)
        zero = [s for s in samples if wide[s].sum() == 0]
        if zero:
            raise ValueError(f"{path}: sample(s) {zero[:5]!r} have every fraction 0: a sample needs a composition")
        return pd.DataFrame(wide.to_numpy(dtype=float), index=_object_index(types), columns=_object_index(samples))
    if kind == 'expected':
        _no_duplicates(df, ['sample', 'group'], path)
        return {s: d['group'].tolist() for s, d in df.groupby('sample', sort=False)}
    if kind == 'pairs':
        bad = sorted(set(df['condition']) - set(CONDITIONS))
        if bad:
            raise ValueError(f"{path}: `condition` must be A or B, found {bad[:3]}")
        _no_duplicates(df, ['pair', 'sample'], path)
        out = {}
        for p, d in df.groupby('pair', sort=False):
            a, b = (d.loc[d['condition'] == c, 'sample'].tolist() for c in CONDITIONS)
            if not a or not b:
                raise ValueError(f"{path}: pair {p!r} needs at least one sample in each condition (A and B)")
            out[p] = (a, b)
        return out
    df['position'] = _numbers(df, 'position', path)
    _no_duplicates(df, ['series', 'sample'], path)
    _no_duplicates(df, ['series', 'position'], path)
    return {s: d.sort_values('position', kind='stable')['sample'].tolist()
            for s, d in df.groupby('series', sort=False)}


def _read_true_maturity(path):
    df = _read_table(path, ['sample', 'maturity'], 'true maturity')
    _no_duplicates(df, ['sample'], path)
    return pd.Series(_numbers(df, 'maturity', path).to_numpy(), index=_object_index(df['sample']))


def _tsv(df):
    # floats as their shortest exact repr: to_csv would round the last digit of some values
    df = df.assign(**{c: [repr(float(x)) for x in df[c]] for c in df.columns if pd.api.types.is_float_dtype(df[c])})
    return df.to_csv(sep='\t', index=False, lineterminator='\n')


# --- bulk ----------------------------------------------------------------------------------------------------------

def _bulk_table(bulk):
    import pyarrow as pa
    _check_bulk(bulk)
    cols = [pa.array(np.asarray(bulk.index, dtype=object), type=pa.string())]
    cols += [pa.array(bulk.iloc[:, j].to_numpy()) for j in range(bulk.shape[1])]
    return pa.Table.from_arrays(cols, names=['gene'] + list(bulk.columns))


def read_bulk(path):
    """Bulk genes × samples from a parquet file: a `gene` column then one column per sample (what `Benchmark.save`
    writes), or a table saved by pandas with the genes as its index (e.g. `bulk.to_parquet(path)`)."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"bulk file not found: {path}")
    df = pd.read_parquet(path)
    if 'gene' in df.columns:
        df = df.set_index('gene')
    elif isinstance(df.index, pd.RangeIndex):
        raise ValueError(f"{path}: the bulk needs a `gene` column (or the genes as the pandas index)")
    df.index = _object_index(df.index)
    df.columns = _object_index(df.columns)
    _check_bulk(df)
    return df


# --- overwrite -----------------------------------------------------------------------------------------------------

def _prepare_dir(path, overwrite):
    """Create `path`, or empty it of a previous benchmark when overwrite=True, with the same rules as a reference
    (see _reference_io._prepare_dir): only what save() writes is removed, nothing is removed unless all of it can be,
    symlinked entries are removed as links and a `path` that is itself a symlink is refused with overwrite=True."""
    if path.is_symlink() and overwrite:
        raise FileExistsError(f"{path} is a symlink; overwrite=True would change the directory it points to. "
                              "Save to a new directory instead")
    if path.exists() and not path.is_dir():
        raise NotADirectoryError(f"{path} exists and is not a directory")
    if not (path.is_dir() and any(path.iterdir())):
        path.mkdir(parents=True, exist_ok=True)
        return
    if not overwrite:
        raise FileExistsError(f"{path} is not empty; pass overwrite=True to replace a saved benchmark")
    names = {e.name for e in path.iterdir()}
    if METADATA not in names and not names <= set(_ENTRIES):
        raise FileExistsError(f"{path} is not empty and has no {METADATA}: it does not look like a saved "
                              "benchmark, so it is not overwritten")
    remove = []
    for name in _ENTRIES:
        p = path / name
        if p.is_symlink() or (p.is_file() and name != REFERENCE):
            remove.append(p)
        elif p.is_dir() and name == REFERENCE:
            remove += _reference_io._removal_plan(p) + [p]
        elif p.exists():
            raise FileExistsError(f"{p} was not written by save(); {path} is not overwritten")
    # benchmark.json first: an interrupted overwrite leaves a directory that fails to load
    remove.sort(key=lambda p: p.name != METADATA or p.parent != path)
    _reference_io._remove(remove)


# --- save / load ---------------------------------------------------------------------------------------------------

def _json_safe(value, what):
    try:
        json.dumps(value, allow_nan=False)
    except (TypeError, ValueError) as e:
        raise TypeError(f"{what} must be JSON-serialisable (no NaN): {e}") from None
    return value


def save(bench, path, overwrite=False, provenance=None, reference_provenance=None):
    from deconv import __version__
    path = Path(path)
    if not isinstance(bench.name, str) or not bench.name:
        raise TypeError(f"the benchmark name must be a non-empty string, got {bench.name!r}")
    if not isinstance(bench.notes, str):
        raise TypeError(f"`notes` must be a string, got {bench.notes!r}")
    kind = bench.kind
    _check_bulk(bench.bulk)
    gt = normalize(kind, getattr(bench, kind))
    tm = bench.true_maturity
    if tm is not None:
        _strings(tm.index, 'samples of `true_maturity`')
        _unique(tm.index, 'samples in `true_maturity`')
        if not np.isfinite(tm.to_numpy(dtype=float)).all():
            raise ValueError("`true_maturity` must be finite")
    check_matches_bulk(bench.bulk, kind, gt, tm)
    meta = {
        'format_version': FORMAT_VERSION,
        'deconv_version': __version__,
        'name': bench.name,
        'kind': kind,
        'notes': bench.notes,
        'ground_truth': GROUND_TRUTH[kind],
        'samples': list(bench.bulk.columns),
        'n_genes': int(bench.bulk.shape[0]),
        'has_reference': bench.reference is not None,
        'has_true_maturity': tm is not None,
        'extra': _json_safe(dict(bench.extra), '`extra`'),
        'provenance': _json_safe({} if provenance is None else dict(provenance), '`provenance`'),
    }
    text = json.dumps(meta, indent=2, ensure_ascii=False) + '\n'

    # everything that can fail on the data is built in memory before the directory is touched
    bulk = _bulk_table(bench.bulk)
    files = {GROUND_TRUTH[kind]: _tsv(ground_truth_table(kind, gt))}
    if tm is not None:
        files[TRUE_MATURITY] = _tsv(pd.DataFrame({'sample': list(tm.index), 'maturity': tm.to_numpy(dtype=float)}))
    ref = None
    if bench.reference is not None:
        ref = _reference_io._build(bench.reference, reference_provenance)

    _prepare_dir(path, overwrite)
    if ref is not None:
        (path / REFERENCE).mkdir()
        _reference_io._write(ref, path / REFERENCE)
    _reference_io._write_table(bulk, path / BULK)
    for name, content in files.items():
        (path / name).write_text(content, encoding='utf-8')
    (path / METADATA).write_text(text, encoding='utf-8')


def read_metadata(path):
    """benchmark.json of a saved benchmark, after checking its format version."""
    path = Path(path)
    f = path / METADATA
    if not f.is_file():
        raise FileNotFoundError(f"{path} is not a saved benchmark: {METADATA} is missing")
    meta = json.loads(f.read_text(encoding='utf-8'))
    v = meta.get('format_version')
    if not isinstance(v, int) or isinstance(v, bool):
        raise ValueError(f"{f}: 'format_version' is missing or not an integer ({v!r})")
    if v > FORMAT_VERSION:
        raise ValueError(f"{path} was saved in benchmark format {v}, newer than the one this deconv reads "
                         f"({FORMAT_VERSION}); upgrade deconv")
    if v < 1:
        raise ValueError(f"{f}: unknown benchmark format {v}")
    missing = [k for k in _REQUIRED if k not in meta]
    if missing:
        raise ValueError(f"{f}: missing field(s) {', '.join(missing)}")
    if meta['kind'] not in KINDS:
        raise ValueError(f"{f}: 'kind' must be one of {KINDS}, got {meta['kind']!r}")
    for k in ('has_reference', 'has_true_maturity'):
        if not isinstance(meta[k], bool):
            raise ValueError(f"{f}: '{k}' must be true or false, got {meta[k]!r}")
    return meta


def load(path, load_reference=True):
    from deconv.evaluation.benchmarks import Benchmark
    from deconv.reference import Reference
    path = Path(path)
    meta = read_metadata(path)
    kind = meta['kind']
    needed = [BULK, GROUND_TRUTH[kind]] + ([TRUE_MATURITY] if meta['has_true_maturity'] else [])
    missing = [n for n in needed if not (path / n).is_file()]
    if meta['has_reference'] and not (path / REFERENCE).is_dir():
        missing.append(REFERENCE + '/')
    if missing:
        raise FileNotFoundError(f"{path}: incomplete saved benchmark, missing {', '.join(missing)}")
    bulk = read_bulk(path / BULK)
    gt = read_ground_truth(path / GROUND_TRUTH[kind], kind)
    tm = _read_true_maturity(path / TRUE_MATURITY) if meta['has_true_maturity'] else None
    check_matches_bulk(bulk, kind, gt, tm)
    ref = Reference.load(path / REFERENCE) if meta['has_reference'] and load_reference else None
    return Benchmark(meta['name'], bulk, kind, reference=ref, true_maturity=tm, notes=meta['notes'],
                     extra=dict(meta['extra']), **{kind: gt})


def from_files(name, bulk, ground_truth, kind, reference=None, notes=''):
    from deconv.evaluation.benchmarks import Benchmark
    if kind not in KINDS:
        raise ValueError(f"kind must be one of {KINDS}, got {kind!r}")
    if not isinstance(bulk, pd.DataFrame):
        bulk = read_bulk(bulk)
    _check_bulk(bulk)
    gt = read_ground_truth(ground_truth, kind)
    check_matches_bulk(bulk, kind, gt)
    return Benchmark(name, bulk, kind, reference=reference, notes=notes, **{kind: gt})

