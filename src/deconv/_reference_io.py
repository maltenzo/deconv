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


def _table(df):
    """pyarrow table of a small DataFrame, built in memory so that a type error comes before anything is written."""
    import pyarrow as pa
    return pa.Table.from_pandas(df, preserve_index=False)


def _write_table(table, path):
    import pyarrow.parquet as pq
    pq.write_table(table, path)


def _read_parquet(path):
    return pd.read_parquet(path)


# Wide tables (rows × ~27,000 genes) go through pyarrow column by column: pandas is slow with that many columns
# (popping one column from such a frame took 4 s, the whole parquet read 0.5 s).

def _wide_table(keys, table):
    """pyarrow table: keys ({column: values}) first, then one float64 column per gene of `table`."""
    import pyarrow as pa
    values = table.to_numpy(dtype=float)
    cols = [pa.array(np.asarray(v)) for v in keys.values()] + [pa.array(values[:, j]) for j in range(values.shape[1])]
    return pa.Table.from_arrays(cols, names=list(keys) + list(table.columns))


def _read_wide(path, keys, order='F', chunk=2000):
    """(key columns as a DataFrame, genes, float64 values rows × genes in memory `order`) of a table written from
    _wide_table. `order` is the layout the table will be kept in (see reference._float_table), so it is not copied
    again. Gene columns are read `chunk` at a time, so the peak memory stays near one copy of the values instead of
    the whole pyarrow table plus the array."""
    import pyarrow.parquet as pq
    f = pq.ParquetFile(path)
    names = f.schema_arrow.names
    if names[:len(keys)] != list(keys):
        raise ValueError(f"{path}: the first columns should be {list(keys)}, found {names[:len(keys)]}")
    genes = names[len(keys):]
    values = np.empty((f.metadata.num_rows, len(genes)), order=order)
    for start in range(0, len(genes), chunk):
        t = f.read(columns=genes[start:start + chunk])
        for j, c in enumerate(t.columns, start):
            values[:, j] = c.to_numpy()
        del t
    return f.read(columns=list(keys)).to_pandas(), pd.Index(genes, dtype=object), values


# files save() writes inside each subdirectory: the only ones overwrite=True removes there
_SUBFILES = {CELLS: {CELLS_X, CELLS_OBS, CELLS_GENES}, METACELLS: {MC_META, MC_CPM}}


def _prepare_dir(path, overwrite):
    """Create `path`, or empty it of a previous reference when overwrite=True.

    Only what save() itself writes is removed, and nothing is removed unless all of it can be: a directory holding
    anything else (a stray file inside cells/, a subdirectory) is refused untouched. Symlinks are never followed:
    an entry that is a symlink is removed as a link, and with overwrite=True a `path` that is itself a symlink (a
    Nextflow-staged input, whose target is another task's output) is refused. A directory holding only reference entries but no
    metadata.json (a save that failed halfway) can be overwritten, so that state is recoverable."""
    if path.is_symlink() and overwrite:
        raise FileExistsError(f"{path} is a symlink; overwrite=True would change the directory it points to. "
                              "Save to a new directory instead")
    if path.exists() and not path.is_dir():
        raise NotADirectoryError(f"{path} exists and is not a directory")
    if not (path.is_dir() and any(path.iterdir())):
        path.mkdir(parents=True, exist_ok=True)
        return
    if not overwrite:
        raise FileExistsError(f"{path} is not empty; pass overwrite=True to replace a saved reference")
    _remove(_removal_plan(path))


def _removal_plan(path):
    """What overwriting the saved reference in the existing directory `path` removes, in deletion order. Raises,
    before anything is deleted, if `path` holds something save() did not write (see _prepare_dir). Also used by
    Benchmark.save for the `reference/` inside a saved benchmark."""
    names = {e.name for e in path.iterdir()}
    if METADATA not in names and not names <= set(_ENTRIES):
        raise FileExistsError(f"{path} is not empty and has no {METADATA}: it does not look like a saved "
                              "reference, so it is not overwritten")
    remove = []
    for name in _ENTRIES:
        p = path / name
        if p.is_symlink() or p.is_file():
            remove.append(p)
        elif p.is_dir():
            if name not in _SUBFILES:
                raise FileExistsError(f"{p} is a directory, which save() never writes; {path} is not overwritten")
            for f in p.iterdir():
                if f.name not in _SUBFILES[name] or not (f.is_symlink() or f.is_file()):
                    raise FileExistsError(f"{f} was not written by save(); {path} is not overwritten")
                remove.append(f)
            remove.append(p)
        elif p.exists():
            raise FileExistsError(f"{p} is not a regular file; {path} is not overwritten")
    # metadata.json first: an interrupted overwrite leaves a directory that fails to load
    remove.sort(key=lambda p: p.name != METADATA)
    return remove


def _remove(paths):
    """Delete files, symlinks (as links) and the directories emptied by the entries before them."""
    for p in paths:
        if p.is_dir() and not p.is_symlink():
            p.rmdir()        # its files come before it
        else:
            p.unlink()


def _build(ref, provenance):
    """Check `ref` and build everything save() writes, in memory, without touching the disk."""
    from deconv import __version__
    genes = ref.by_sample.columns
    idx = ref.by_sample.index
    _strings(genes, 'gene names')
    _check_unique(genes, 'genes')
    _no_clash(genes, ['sample', 'cell_type', 'n_cells'], 'genes')
    _strings(idx.get_level_values('sample').unique(), 'sample labels')
    _strings(idx.get_level_values('cell_type').unique(), 'cell-type labels')
    _strings(ref.exclude, '`exclude` genes')
    groups = None if ref.groups is None else dict(ref.groups)
    if groups is not None:
        _strings(list(groups) + list(groups.values()), '`groups` keys and values')
    if ref.cells is not None:
        _strings(ref.cells.genes, 'gene names of the cells')
        _strings(pd.unique(np.asarray(ref.cells.sample, dtype=object)), 'sample labels of the cells')
        _strings(pd.unique(np.asarray(ref.cells.cell_type, dtype=object)), 'cell-type labels of the cells')
    mc = ref.metacells
    if mc is not None:
        _strings(mc.cpm.columns, 'gene names of the metacells')
        _strings(mc.meta.columns, 'metacells.meta column names')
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
        'groups': groups,
        'samples': [str(s) for s in ref.samples],
        'n_samples': len(ref.samples),
        'cell_types': [str(t) for t in ref.cell_types],
        'has_cells': ref.cells is not None,
        'has_metacells': mc is not None,
        'provenance': {} if provenance is None else dict(provenance),
    }
    text = json.dumps(meta, indent=2, ensure_ascii=False) + '\n'

    # Everything that can fail on the data is built in memory before the directory is touched, so a refused save
    # leaves a previous reference in place. Only the cells matrix is written straight to disk (save_npz).
    tables = {BY_SAMPLE: _wide_table({'sample': idx.get_level_values('sample'),
                                      'cell_type': idx.get_level_values('cell_type'),
                                      'n_cells': ref.n_cells.to_numpy(dtype=float)}, ref.by_sample),
              UMIS: _table(ref._umis.rename('umis').rename_axis('cell_type').reset_index())}
    if ref.cells is not None:
        c = ref.cells
        tables[f'{CELLS}/{CELLS_OBS}'] = _table(pd.DataFrame({'cell_type': c.cell_type, 'sample': c.sample}))
        tables[f'{CELLS}/{CELLS_GENES}'] = _table(pd.DataFrame({'gene': np.asarray(c.genes, dtype=object)}))
    if mc is not None:
        tables[f'{METACELLS}/{MC_META}'] = _table(mc.meta.rename_axis('metacell').reset_index())
        tables[f'{METACELLS}/{MC_CPM}'] = _wide_table({'metacell': mc.cpm.index}, mc.cpm)
    return {'text': text, 'tables': tables, 'cells_X': None if ref.cells is None else ref.cells.X,
            'has_metacells': mc is not None}


def _write(built, path):
    """Write what _build prepared into the (empty) directory `path`; metadata.json last."""
    if built['cells_X'] is not None:
        (path / CELLS).mkdir()
        sparse.save_npz(path / CELLS / CELLS_X, built['cells_X'])
    if built['has_metacells']:
        (path / METACELLS).mkdir()
    for name, table in built['tables'].items():
        _write_table(table, path / name)
    (path / METADATA).write_text(built['text'], encoding='utf-8')


def save(ref, path, overwrite=False, provenance=None):
    path = Path(path)
    built = _build(ref, provenance)
    _prepare_dir(path, overwrite)
    _write(built, path)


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
    for k in ('has_cells', 'has_metacells'):
        if not isinstance(meta[k], bool):
            raise ValueError(f"{f}: '{k}' must be true or false, got {meta[k]!r}")
    return meta


def read_genes(path):
    """Gene IDs of a saved reference (the columns of by_sample.parquet), read from the parquet schema without
    loading the reference."""
    import pyarrow.parquet as pq
    path = Path(path)
    read_metadata(path)
    f = path / BY_SAMPLE
    if not f.is_file():
        raise FileNotFoundError(f"{path}: incomplete saved reference, missing {BY_SAMPLE}")
    names = pq.read_schema(f).names
    keys = ['sample', 'cell_type', 'n_cells']
    if names[:3] != keys:
        raise ValueError(f"{f}: the first columns should be {keys}, found {names[:3]}")
    return pd.Index(names[3:], dtype=object)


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
        keys, genes, values = _read_wide(path / METACELLS / MC_CPM, ['metacell'], order='C')
        cpm = pd.DataFrame(values, index=pd.Index(keys['metacell']).rename(None), columns=genes, copy=False)
        metacells = Metacells(m, cpm)
    groups = meta['groups']
    return Reference(table, n_cells, exclude=frozenset(meta['exclude']), min_cells=meta['min_cells'], cells=cells,
                     metacells=metacells, groups=None if groups is None else dict(groups),
                     cpm_over=meta['cpm_over'], _umis=umis)
