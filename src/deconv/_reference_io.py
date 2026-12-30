"""On-disk format of a `Reference` (see "Saving and loading a reference" in the README).

A reference is a directory: parquet for the tables (exact dtypes and labels; gene IDs such as "0001" stay strings),
a sparse `.npz` for the cells and `metadata.json` for everything else. `metadata.json` is written last, so a
directory whose write was interrupted fails to load instead of loading half a reference.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

FORMAT_VERSION = 1

METADATA = 'metadata.json'
BY_SAMPLE = 'by_sample.parquet'
UMIS = 'umis.parquet'
CELLS = 'cells'
CELLS_X, CELLS_OBS, CELLS_GENES = 'X.npz', 'cells.parquet', 'genes.parquet'
METACELLS = 'metacells'
MC_META, MC_CPM = 'meta.parquet', 'cpm.parquet'

# fields load() needs; the others (samples, n_samples, cell_types, deconv_version, provenance) are for people and
# for the pipeline, which reads metadata.json without loading the reference
_REQUIRED = ['min_cells', 'cpm_over', 'exclude', 'groups', 'has_cells', 'has_metacells']

# everything save() may write: the only entries overwrite=True removes
_ENTRIES = [METADATA, BY_SAMPLE, UMIS, CELLS, METACELLS]


def _strings(values, what):
    bad = [v for v in values if not isinstance(v, str)]
    if bad:
        raise TypeError(f"{what} must be strings to be saved; got {bad[:3]!r}")


def _no_clash(columns, reserved, what):
    clash = sorted(set(reserved) & set(columns))
    if clash:
        raise ValueError(f"cannot save: {what} {clash} would clash with the reserved column(s) of the same name")


def _check_unique(index, what):
    if index.has_duplicates:
        raise ValueError(f"cannot save: duplicated {what} {list(index[index.duplicated()][:3])}")


def _write_parquet(df, path):
    df.to_parquet(path, index=False)


def _read_parquet(path):
    return pd.read_parquet(path)


# Wide tables (rows × ~27,000 genes) go through pyarrow column by column: pandas is slow with that many columns
# (popping one column from such a frame took 4 s, the whole parquet read 0.5 s).

def _write_wide(path, keys, table):
    """keys: {column: values} written first; then one float64 column per gene of `table`."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    values = table.to_numpy(dtype=float)
    cols = [pa.array(np.asarray(v)) for v in keys.values()] + [pa.array(values[:, j]) for j in range(values.shape[1])]
    pq.write_table(pa.Table.from_arrays(cols, names=list(keys) + list(table.columns)), path)


def _read_wide(path, keys):
    """(key columns as a DataFrame, genes, float64 values rows × genes) of a table written by _write_wide."""
    import pyarrow.parquet as pq
    t = pq.read_table(path)
    names = t.column_names
    if names[:len(keys)] != list(keys):
        raise ValueError(f"{path}: the first columns should be {list(keys)}, found {names[:len(keys)]}")
    values = np.empty((t.num_rows, len(names) - len(keys)), order='F')
    for j, c in enumerate(t.columns[len(keys):]):
        values[:, j] = c.to_numpy()
    return t.select(list(keys)).to_pandas(), pd.Index(names[len(keys):], dtype=object), values


def _prepare_dir(path, overwrite):
    """Create `path`, or empty it of a previous reference when overwrite=True. A non-empty directory that is not a
    reference is never touched: overwrite only removes the entries save() itself writes."""
    if path.exists() and not path.is_dir():
        raise NotADirectoryError(f"{path} exists and is not a directory")
    if path.is_dir() and any(path.iterdir()):
        if not overwrite:
            raise FileExistsError(f"{path} is not empty; pass overwrite=True to replace a saved reference")
        if not (path / METADATA).is_file():
            raise FileExistsError(f"{path} is not empty and has no {METADATA}: it does not look like a saved "
                                  "reference, so it is not overwritten")
        (path / METADATA).unlink()   # first: an interrupted overwrite leaves a directory that fails to load
        for name in _ENTRIES[1:]:
            p = path / name
            if p.is_dir():
                for f in p.iterdir():
                    f.unlink()
                p.rmdir()
            elif p.exists():
                p.unlink()
    path.mkdir(parents=True, exist_ok=True)


def save(ref, path, overwrite=False, provenance=None):
    from deconv import __version__
    path = Path(path)
    genes = ref.by_sample.columns
    _strings(genes, 'gene names')
    _check_unique(genes, 'genes')
    _no_clash(genes, ['sample', 'cell_type', 'n_cells'], 'genes')
    _strings(ref.exclude, '`exclude` genes')
    if ref.groups is not None:
        _strings(list(ref.groups) + list(ref.groups.values()), '`groups` keys and values')
    if ref.cells is not None:
        _strings(ref.cells.genes, 'gene names of the cells')
    mc = ref.metacells
    if mc is not None:
        _strings(mc.cpm.columns, 'gene names of the metacells')
        _check_unique(mc.meta.index, 'metacells')
        _no_clash(mc.meta.columns, ['metacell'], 'metacells.meta columns')
        _no_clash(mc.cpm.columns, ['metacell'], 'genes of the metacells')
        if not mc.cpm.index.equals(mc.meta.index):
            raise ValueError("cannot save: metacells.cpm and metacells.meta have different rows")
    meta = {
        'format_version': FORMAT_VERSION,
        'deconv_version': __version__,
        'min_cells': ref.min_cells.item() if isinstance(ref.min_cells, np.generic) else ref.min_cells,
        'cpm_over': ref.cpm_over,
        'exclude': sorted(ref.exclude),
        'groups': None if ref.groups is None else dict(ref.groups),
        'samples': [str(s) for s in ref.samples],
        'n_samples': len(ref.samples),
        'cell_types': [str(t) for t in ref.cell_types],
        'has_cells': ref.cells is not None,
        'has_metacells': mc is not None,
        'provenance': {} if provenance is None else dict(provenance),
    }
    text = json.dumps(meta, indent=2, ensure_ascii=False) + '\n'   # fails here, before anything is written

    _prepare_dir(path, overwrite)
    idx = ref.by_sample.index
    _write_wide(path / BY_SAMPLE, {'sample': idx.get_level_values('sample'),
                                   'cell_type': idx.get_level_values('cell_type'),
                                   'n_cells': ref.n_cells.to_numpy(dtype=float)}, ref.by_sample)
    _write_parquet(ref._umis.rename('umis').rename_axis('cell_type').reset_index(), path / UMIS)
    if ref.cells is not None:
        c = ref.cells
        (path / CELLS).mkdir()
        sparse.save_npz(path / CELLS / CELLS_X, c.X)
        _write_parquet(pd.DataFrame({'cell_type': c.cell_type, 'sample': c.sample}), path / CELLS / CELLS_OBS)
        _write_parquet(pd.DataFrame({'gene': np.asarray(c.genes, dtype=object)}), path / CELLS / CELLS_GENES)
    if mc is not None:
        (path / METACELLS).mkdir()
        _write_parquet(mc.meta.rename_axis('metacell').reset_index(), path / METACELLS / MC_META)
        _write_wide(path / METACELLS / MC_CPM, {'metacell': mc.cpm.index}, mc.cpm)
    (path / METADATA).write_text(text, encoding='utf-8')


def read_metadata(path):
    """metadata.json of a saved reference, after checking its format version."""
    path = Path(path)
    f = path / METADATA
    if not f.is_file():
        raise FileNotFoundError(f"{path} is not a saved reference: {METADATA} is missing")
    meta = json.loads(f.read_text(encoding='utf-8'))
    v = meta.get('format_version')
    if not isinstance(v, int) or isinstance(v, bool):
        raise ValueError(f"{f}: 'format_version' is missing or not an integer ({v!r})")
    if v > FORMAT_VERSION:
        raise ValueError(f"{path} was saved in reference format {v}, newer than the one this deconv reads "
                         f"({FORMAT_VERSION}); upgrade deconv")
    if v < 1:
        raise ValueError(f"{f}: unknown reference format {v}")
    missing = [k for k in _REQUIRED if k not in meta]
    if missing:
        raise ValueError(f"{f}: missing field(s) {', '.join(missing)}")
    return meta


def load(path):
    from deconv.reference import Cells, Metacells, Reference
    path = Path(path)
    meta = read_metadata(path)
    needed = [BY_SAMPLE, UMIS]
    if meta['has_cells']:
        needed += [f"{CELLS}/{n}" for n in (CELLS_X, CELLS_OBS, CELLS_GENES)]
    if meta['has_metacells']:
        needed += [f"{METACELLS}/{n}" for n in (MC_META, MC_CPM)]
    missing = [n for n in needed if not (path / n).is_file()]
    if missing:
        raise FileNotFoundError(f"{path}: incomplete saved reference, missing {', '.join(missing)}")

    keys, genes, values = _read_wide(path / BY_SAMPLE, ['sample', 'cell_type', 'n_cells'])
    table = pd.DataFrame(values, index=pd.MultiIndex.from_frame(keys[['sample', 'cell_type']]), columns=genes,
                         copy=False)
    n_cells = keys['n_cells'].to_numpy()       # in by_sample's row order; Reference re-attaches the index
    u = _read_parquet(path / UMIS)
    umis = pd.Series(u['umis'].to_numpy(), index=pd.Index(u['cell_type'], name='cell_type'))
    cells = metacells = None
    if meta['has_cells']:
        obs = _read_parquet(path / CELLS / CELLS_OBS)
        g = _read_parquet(path / CELLS / CELLS_GENES)['gene']
        cells = Cells(sparse.load_npz(path / CELLS / CELLS_X), pd.Index(g.to_numpy(), dtype=object),
                      obs['cell_type'].to_numpy(), obs['sample'].to_numpy())
    if meta['has_metacells']:
        m = _read_parquet(path / METACELLS / MC_META).set_index('metacell').rename_axis(None)
        keys, genes, values = _read_wide(path / METACELLS / MC_CPM, ['metacell'])
        cpm = pd.DataFrame(values, index=pd.Index(keys['metacell']).rename(None), columns=genes, copy=False)
        metacells = Metacells(m, cpm)
    groups = meta['groups']
    return Reference(table, n_cells, exclude=frozenset(meta['exclude']), min_cells=meta['min_cells'], cells=cells,
                     metacells=metacells, groups=None if groups is None else dict(groups),
                     cpm_over=meta['cpm_over'], _umis=umis)
