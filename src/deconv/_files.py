"""Reading and writing the files of the command line (see "Command line" in the README): tables written by people
(CSV or TSV, optionally gzipped), result tables (TSV), JSON, and the metadata or counts of an `.h5ad` atlas.

Tables written by people are read with every cell as a string, so labels such as 0001, 1.0 or NA are kept as
written; numbers are converted afterwards, with an error naming the rows that are not numbers.
"""

import hashlib
import json
import math
import warnings
from pathlib import Path

import numpy as np
import pandas as pd


def output(path):
    """An output path, with its parent directory created if needed."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def separator(path):
    """',' for .csv (or .csv.gz), else a tab (.tsv, .txt)."""
    name = Path(path).name.lower()
    if name.endswith('.gz'):
        name = name[:-3]
    return ',' if name.endswith('.csv') else '\t'


def _read_raw(path, what, header=0):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"{what} not found: {path}")
    try:
        return pd.read_csv(path, sep=separator(path), dtype=str, keep_default_na=False, na_filter=False,
                           encoding='utf-8-sig', header=header)
    except UnicodeDecodeError:
        raise ValueError(f"{path}: not UTF-8 text; save it as UTF-8 (\"CSV UTF-8\" in Excel)") from None
    except pd.errors.EmptyDataError:
        raise ValueError(f"{path}: the {what} is empty") from None


def read_table(path, what, columns=()):
    """A table written by people, every cell a string, header names stripped, blank rows dropped. `columns` must
    be present (others are kept)."""
    df = _read_raw(path, what)
    df.columns = [str(c).strip() for c in df.columns]
    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise ValueError(f"{path}: the {what} needs the columns {list(columns)}; missing {missing} "
                         f"(found {list(df.columns)}; .csv is read comma-separated, .tsv and .txt tab-separated)")
    df = df[~(df == '').all(axis=1)].reset_index(drop=True)
    for c in columns:
        empty = df.index[df[c] == ''].tolist()
        if empty:
            raise ValueError(f"{path}: empty `{c}` in data row(s) {[i + 1 for i in empty[:5]]}")
    return df


def read_counts(path):
    """A bulk table written by people: the first column holds the gene (or probe) IDs, whatever its name, and every
    other column is a sample of numbers. Returns a float DataFrame IDs × samples (IDs may repeat)."""
    raw = _read_raw(path, 'counts table', header=None)
    names = [str(c) for c in raw.iloc[0]]
    samples = names[1:]
    if not samples:
        raise ValueError(f"{path}: a counts table needs an ID column and at least one sample column (found "
                         f"{names}; .csv is read comma-separated, .tsv and .txt tab-separated)")
    dup = sorted({s for s in samples if samples.count(s) > 1})
    if dup:
        raise ValueError(f"{path}: duplicated sample name(s) {dup[:5]}")
    empty = [i + 2 for i, s in enumerate(samples) if s.strip() == '']
    if empty:
        raise ValueError(f"{path}: sample column(s) {empty[:5]} have no name")
    reserved = [s for s in samples if s in ('gene', 'cell_type')]
    if reserved:
        raise ValueError(f"{path}: a sample cannot be called {reserved[0]!r} (a reserved column name)")
    df = raw.iloc[1:].reset_index(drop=True)
    df.columns = names
    df = df[~(df == '').all(axis=1)].reset_index(drop=True)
    if df.empty:
        raise ValueError(f"{path}: the counts table has no rows")
    ids = df.iloc[:, 0]
    if (ids == '').any():
        rows = df.index[ids == ''].tolist()
        raise ValueError(f"{path}: empty ID in data row(s) {[i + 1 for i in rows[:5]]}")
    values = np.empty((len(df), len(samples)))
    for j, s in enumerate(samples):
        v = pd.to_numeric(df[s].str.strip(), errors='coerce').to_numpy(dtype=float)
        bad = np.where(~np.isfinite(v))[0]
        if len(bad):
            raise ValueError(f"{path}: sample {s!r} has values that are not finite numbers in data row(s) "
                             f"{[int(i) + 1 for i in bad[:5]]} (found {df[s].iloc[bad[:3]].tolist()!r}); "
                             "missing values are not allowed")
        neg = np.where(v < 0)[0]
        if len(neg):
            raise ValueError(f"{path}: sample {s!r} has negative values in data row(s) "
                             f"{[int(i) + 1 for i in neg[:5]]} (found {df[s].iloc[neg[:3]].tolist()!r}); give "
                             "linear counts or expression values, not log ratios or centred data")
        values[:, j] = v
    return pd.DataFrame(values, index=pd.Index(ids.to_numpy(), dtype=object, name=names[0]),
                        columns=pd.Index(samples, dtype=object))


def check_bulk_values(bulk, where, over='all its genes'):
    """The policy for bulk values (negative values are refused by `read_counts`): a sample whose values sum to 0
    over `over` is bad input (no method can estimate anything from it); values that look log-transformed (all
    ≤ 30, some not integers) only warn, since every method converts linear values to CPM."""
    v = bulk.to_numpy(dtype=float)
    zero = [str(c) for c, t in zip(bulk.columns, v.sum(axis=0)) if not t > 0]
    if zero:
        raise ValueError(f"{where}: sample(s) {zero[:5]} are all zero over {over}; remove them or check the table")
    if v.size and v.max() <= 30 and not np.allclose(v, np.round(v)):
        warnings.warn(f"{where}: every value is <= 30 and some are not integers, so the bulk looks "
                      "log-transformed; give linear values (counts, TPM or non-log intensities)", stacklevel=2)


# Atlas counts are checked on a sample (see `Atlas.check_counts`): the first SPARSE_SAMPLE stored values of a
# sparse matrix, or the first DENSE_ROWS rows of a dense one. A sample that is all <= LOG_MAX with some non-integer
# values looks log-normalised (the threshold of `check_bulk_values`).
SPARSE_SAMPLE, DENSE_ROWS, LOG_MAX = 100_000, 1_000, 30

COUNTS_HINT = "give the raw-counts layer (`counts_layer` in the keys file, `--layer` in the commands)"
ALLOW_HINT = ("if these are ambient-corrected counts of a shallow atlas, allow them with --allow-non-integer "
              "(`allow_non_integer: true` in the keys file)")
ALLOWED = "used as counts because non-integer values are allowed (--allow-non-integer)"


def check_count_values(v, where, allow_non_integer=False, hint=COUNTS_HINT, allow_hint=ALLOW_HINT,
                       allowed=ALLOWED):
    """The policy for single-cell counts, on a sample `v` of the values of a counts matrix: values that are not
    finite or negative are refused (ValueError); values that look log-normalised (all <= LOG_MAX, some not
    integers) are refused unless `allow_non_integer`, then they warn; other non-integer values (ambient-corrected
    counts, e.g. SoupX with roundToInt=FALSE or DecontX) warn. Returns True if the sample has non-integer values."""
    v = np.asarray(v).ravel()
    if v.dtype.kind not in 'biuf':
        raise ValueError(f"{where} is not numeric (dtype {v.dtype}); {hint}")
    if not v.size:
        return False
    if v.dtype.kind == 'f' and not np.isfinite(v).all():
        raise ValueError(f"{where} has values that are not finite (NaN or infinite); {hint}")
    if v.dtype.kind in 'if' and v.min() < 0:
        raise ValueError(f"{where} has negative values (minimum {v.min():g}), so it is not counts; {hint}")
    if v.dtype.kind != 'f' or np.allclose(v, np.round(v)):
        return False
    vmax = float(v.max())
    n_frac = int(np.count_nonzero(~np.isclose(v, np.round(v))))
    what = f"{n_frac:,} of the {v.size:,} values sampled are not integers"
    if vmax <= LOG_MAX:
        msg = (f"{where} looks log-normalised: {what} and the largest is {vmax:g} (<= {LOG_MAX})")
        if not allow_non_integer:
            raise ValueError(f"{msg}; {hint}, or {allow_hint}")
        warnings.warn(f"{msg}; {allowed}", stacklevel=2)
    else:
        warnings.warn(f"{where}: {what} (largest {vmax:g}); fine for ambient-corrected counts (SoupX, DecontX), "
                      f"but if this is normalised data, {hint}", stacklevel=2)
    return True


def sample_counts(X):
    """The sample of `check_count_values` from an in-memory (or backed) cells × genes matrix."""
    from scipy.sparse import issparse
    if issparse(X):
        return np.asarray(X.data[:SPARSE_SAMPLE])
    S = X[:DENSE_ROWS]
    return np.asarray(S.data[:SPARSE_SAMPLE]) if issparse(S) else np.asarray(S)


def _cell(x):
    if isinstance(x, (bool, np.bool_)):
        return 'true' if x else 'false'
    if isinstance(x, (float, np.floating)):
        return 'NaN' if math.isnan(x) else repr(float(x))     # shortest exact representation
    return ' '.join(str(x).replace('\t', ' ').splitlines())     # one cell, one line


def write_tsv(df, path):
    """Result table: tab-separated, header row, no index; floats as their shortest exact repr, NaN as `NaN`, booleans
    as `true`/`false`."""
    out = pd.DataFrame({c: [_cell(x) for x in df[c]] for c in df.columns}, columns=df.columns)
    output(path).write_text(out.to_csv(sep='\t', index=False, lineterminator='\n'), encoding='utf-8')


def read_tsv(path, what, columns, numeric=()):
    """A result table written by `write_tsv`: strings, with the `numeric` columns as floats."""
    df = read_table(path, what, columns)
    for c in numeric:
        v = pd.to_numeric(df[c], errors='coerce')
        bad = df.index[v.isna() & (df[c] != 'NaN')].tolist()
        if bad:
            raise ValueError(f"{path}: `{c}` must be a number in data row(s) {[i + 1 for i in bad[:5]]}")
        df[c] = v.astype(float)
    return df


def write_json(obj, path):
    output(path).write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + '\n', encoding='utf-8')


def read_json(path, what):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"{what} not found: {path}")
    try:
        return json.loads(path.read_text(encoding='utf-8'))
    except json.JSONDecodeError as e:
        raise ValueError(f"{path}: not valid JSON ({e})") from None


def sha256(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        while b := f.read(chunk):
            h.update(b)
    return h.hexdigest()


def file_record(path, role):
    path = Path(path).resolve()
    return {'role': role, 'path': str(path), 'size': path.stat().st_size, 'sha256': sha256(path)}


# --- .h5ad atlas ---------------------------------------------------------------------------------------------------
# Read with h5py and anndata's element reader, so only what is needed comes into memory: the metadata for
# `validate`, and one counts matrix (not .X and every layer) for `build-reference` and `metacells`.

def _open_h5ad(path):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"atlas not found: {path}")
    try:
        import h5py
        from anndata.io import read_elem
    except ImportError as e:
        raise ImportError(f'reading an .h5ad atlas needs anndata: pip install "deconv[atlas]" ({e})') from None
    try:
        f = h5py.File(path, 'r')
    except OSError as e:
        raise ValueError(f"{path}: not an .h5ad (HDF5) file ({e})") from None
    return f, read_elem


class Atlas:
    """What the commands need from an .h5ad: obs, gene names, the layer and obsm names, and on request one counts
    matrix and one obsm entry."""

    def __init__(self, path):
        self.path = Path(path)
        self._f, self._read = _open_h5ad(path)
        f = self._f
        for k in ('obs', 'var'):
            if k not in f:
                raise ValueError(f"{path}: not an AnnData file (no `{k}`)")
        self.obs = self._read(f['obs'])
        self.genes = pd.Index(self._read(f['var']).index.astype(str), dtype=object)
        self.layers = list(f['layers'].keys()) if 'layers' in f else []
        self.obsm = list(f['obsm'].keys()) if 'obsm' in f else []
        self.has_x = 'X' in f

    def check(self, cell_type_key, sample_key, layer, latent_key=None):
        """The checks of `validate` on the atlas: the counts layer (or .X when layer is None), the obs columns and
        obsm[latent_key]."""
        missing = [k for k in (cell_type_key, sample_key) if k is not None and k not in self.obs.columns]
        if missing:
            raise ValueError(f"{self.path}: obs has no column(s) {missing}; it has {list(self.obs.columns)}")
        if layer is None:
            if not self.has_x:
                raise ValueError(f"{self.path}: the atlas has no .X")
        elif layer not in self.layers:
            raise ValueError(f"{self.path}: the atlas has no layer {layer!r}; layers: {self.layers}")
        if latent_key is not None and latent_key not in self.obsm:
            raise ValueError(f"{self.path}: the atlas has no obsm[{latent_key!r}]; obsm: {self.obsm}")
        if self.obs.index.has_duplicates:
            raise ValueError(f"{self.path}: duplicated cell names in obs")

    def warn_keys(self, *keys):
        """Warn about an obs column that does not look like labels: numeric, with missing values, or with more than
        1,000 distinct values (each value becomes a cell type or a sample)."""
        for k in keys:
            if k is None or k not in self.obs.columns:
                continue
            col = self.obs[k]
            why = []
            if pd.api.types.is_numeric_dtype(col) and not pd.api.types.is_bool_dtype(col):
                why.append('it is numeric')
            if col.isna().any():
                why.append(f"{int(col.isna().sum())} cells have no value (they become the label 'nan')")
            if col.nunique(dropna=True) > 1000:
                why.append(f"it has {col.nunique(dropna=True)} distinct values")
            if why:
                warnings.warn(f"{self.path}: obs[{k!r}] does not look like labels: {'; '.join(why)}; each value "
                              "becomes a cell type or a sample", stacklevel=2)

    def _counts_node(self, layer):
        return self._f['X'] if layer is None else self._f['layers'][layer]

    def sample_counts(self, layer):
        """A cheap sample of the counts matrix (`layer`, or .X when None), one contiguous h5py read and never the
        whole matrix: the first SPARSE_SAMPLE stored values of a sparse matrix (CSR or CSC, anndata's group with
        data, indices and indptr), or the first DENSE_ROWS rows of a dense one."""
        import h5py
        node = self._counts_node(layer)
        where = self.describe_layer(layer)
        if isinstance(node, h5py.Dataset):
            if node.ndim != 2:
                raise ValueError(f"{self.path}: {where} is not a cells × genes matrix (shape {node.shape})")
            return node[:DENSE_ROWS]
        if isinstance(node, h5py.Group) and isinstance(node.get('data'), h5py.Dataset):
            return node['data'][:SPARSE_SAMPLE]
        enc = node.attrs.get('encoding-type', 'unknown')
        raise ValueError(f"{self.path}: {where} is not a dense or sparse (CSR or CSC) matrix (encoding {enc!r})")

    @staticmethod
    def describe_layer(layer):
        return '.X' if layer is None else f"layer {layer!r}"

    def check_counts(self, layer, allow_non_integer=False):
        """The counts policy of `check_count_values` on `sample_counts(layer)`. Returns True if the sample has
        non-integer values."""
        v = self.sample_counts(layer)
        return check_count_values(v, f"{self.path}: {self.describe_layer(layer)}", allow_non_integer)

    def labels(self, key):
        return self.obs[key].astype(str).to_numpy()

    def counts(self, layer):
        from scipy.sparse import csr_matrix, issparse
        X = self._read(self._f['X'] if layer is None else self._f['layers'][layer])
        return csr_matrix(X) if not issparse(X) or X.format != 'csr' else X

    def latent(self, key):
        return np.asarray(self._read(self._f['obsm'][key]))

    def close(self):
        self._f.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
