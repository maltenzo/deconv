"""The `deconv` command line (also `python -m deconv`). One subcommand per task of a pipeline (EDITH runs one per
process); each is a function `_cmd_<name>(args) -> exit code` registered in `build_parser`. Files and columns are
described in the README, "Command line".

Exit codes (shared by every subcommand): 0 done; 1 a missing optional dependency (anndata, matplotlib) or an
unexpected error (a bug: the traceback is printed, please report it); 2 bad input, including a file that cannot be
read (the message names it); 3 method not applicable to this input; 4 the method failed while running. `run` records
3 and 4 in its status file and exits 0; `evaluate` records the methods whose metrics failed in its status file and
exits 0.

Heavy or optional modules (anndata, matplotlib, the methods) are imported inside each subcommand, so `deconv
methods` and `deconv --help` start fast.
"""

import argparse
import json
import sys
import time
import traceback
import warnings
from pathlib import Path

EXIT_OK, EXIT_ERROR, EXIT_BAD_INPUT, EXIT_NOT_APPLICABLE, EXIT_METHOD_FAILED = 0, 1, 2, 3, 4
STATUS = {EXIT_OK: 'ok', EXIT_NOT_APPLICABLE: 'skipped', EXIT_METHOD_FAILED: 'failed'}

RESERVED_BULK_IDS = ('simulated_profiles', 'simulated_cells')
SIMULATED_NAMES = {'profiles': 'simulated_profiles', 'cells': 'simulated_cells'}
KILLED = "task killed before writing a status; see pipeline_info/trace.txt"
NOT_EVALUATED = ("not evaluated: no method produced fractions for this benchmark, or its evaluate task was killed "
                 "before writing a status")
FORMAT_VERSION = 1


class BadInput(ValueError):
    """An input the user must fix (exit code 2)."""


def _err(*parts):
    print(*parts, file=sys.stderr)


# --- small helpers ---------------------------------------------------------------------------------------------------

def _version():
    from deconv import __version__
    return __version__


def _jsonable(v):
    from deconv.methods.registry import _jsonable as j
    return j(v)


def _strip(name, suffix):
    return name[:-len(suffix)] if name.endswith(suffix) else None


def _split_per_task(path, suffix):
    """(bulk_id, method) of a per-task file `<bulk_id>.<method><suffix>`. Method names have no dots, bulk IDs may."""
    stem = _strip(Path(path).name, suffix)
    if stem is None or '.' not in stem:
        raise BadInput(f"{path}: expected a file named <bulk_id>.<method>{suffix}")
    bulk_id, method = stem.rsplit('.', 1)
    return bulk_id, method


def _new_dir(path):
    """--out of a command that writes a directory: it must be new or empty."""
    p = Path(path)
    if p.exists() and (not p.is_dir() or any(p.iterdir())):
        raise BadInput(f"--out {p} must be a new or empty directory")
    return p


def _check_bulk_part(path, suffix, name):
    """A per-task file `<bulk_id>.<method><suffix>` given for the benchmark `name` must be of that bulk."""
    bulk_id, method = _split_per_task(path, suffix)
    if bulk_id != name:
        raise BadInput(f"{path}: this file is of bulk {bulk_id!r}, not of the benchmark {name!r} being evaluated")
    return method


def _groups_file(path):
    from deconv import _files
    if path is None:
        return None
    df = _files.read_table(path, 'groups table', ['cell_type', 'group'])
    dup = df['cell_type'][df['cell_type'].duplicated()]
    if len(dup):
        raise BadInput(f"{path}: cell type(s) {list(dup.unique()[:3])} have more than one group")
    return dict(zip(df['cell_type'], df['group']))


def _genes_file(path):
    from deconv import _files
    if path is None:
        return frozenset()
    return frozenset(_files.read_table(path, 'gene list', ['gene'])['gene'])


def _keys_file(path):
    from deconv import _files
    keys = _files.read_json(path, 'keys file')
    if not isinstance(keys, dict):
        raise BadInput(f"{path}: the keys file must be a JSON object")
    missing = [k for k in ('cell_type_key', 'sample_key') if not keys.get(k)]
    if missing:
        raise BadInput(f"{path}: the keys file needs {missing}")
    if 'counts_layer' not in keys:
        raise BadInput(f"{path}: the keys file needs `counts_layer` (the layer with the raw counts, or null for .X)")
    if keys['counts_layer'] is not None and not isinstance(keys['counts_layer'], str):
        raise BadInput(f"{path}: `counts_layer` must be a layer name or null (for .X)")
    if not isinstance(keys.get('allow_non_integer', False), bool):
        raise BadInput(f"{path}: `allow_non_integer` must be true or false")
    unknown = sorted(set(keys) - {'cell_type_key', 'sample_key', 'counts_layer', 'latent_key', 'maturity_key',
                                  'allow_non_integer'})
    if unknown:
        raise BadInput(f"{path}: unknown key(s) {unknown}")
    return keys


def _read_fractions(path):
    """Wide fractions table (`cell_type`, then one column per sample) → DataFrame cell types × samples."""
    import pandas as pd

    from deconv import _files
    df = _files.read_table(path, 'fractions table', ['cell_type'])
    if df.columns[0] != 'cell_type':
        raise BadInput(f"{path}: the first column of a fractions table must be `cell_type`")
    samples = list(df.columns[1:])
    if not samples:
        raise BadInput(f"{path}: the fractions table has no sample columns")
    out = df.set_index('cell_type')
    for s in samples:
        v = pd.to_numeric(out[s], errors='coerce')
        if v.isna().any():
            raise BadInput(f"{path}: sample {s!r} has values that are not numbers")
        out[s] = v.astype(float)
    out.index = pd.Index(out.index, dtype=object)
    out.columns = pd.Index(samples, dtype=object)
    return out


def _load_reference(path):
    from deconv import Reference
    try:
        return Reference.load(path)
    except FileNotFoundError as e:
        raise BadInput(str(e)) from None


# --- methods ---------------------------------------------------------------------------------------------------------

def _needs(r):
    parts = [w for w, on in [('cells', r.cells), ('metacells', r.metacells)] if on]
    if r.min_reference_samples > 1:
        parts.append(f'>={r.min_reference_samples} ref samples')
    if r.min_bulk_samples > 1:
        parts.append(f'>={r.min_bulk_samples} bulk samples')
    if r.min_cell_types > 1:
        parts.append(f'>={r.min_cell_types} cell types')
    parts += list(r.python_extras) + list(r.external)
    return ', '.join(parts) or '-'


def _cmd_methods(args, out=None):
    from deconv import methods
    out = out or sys.stdout
    if args.json:
        json.dump(methods.describe(), out, indent=2)
        out.write('\n')
        return EXIT_OK
    rows = [('method', 'class', 'needs', 'metacell weights', 'in catalog()')]
    for n in methods.names():
        s = methods.spec(n)
        rows.append((n, s.cls.__name__, _needs(s.requirements()), 'yes' if s.returns_metacell_weights else 'no',
                     'yes' if s.in_default_catalog else 'no'))
    w = [max(len(r[i]) for r in rows) for i in range(len(rows[0]))]
    for r in rows:
        out.write('  '.join(c.ljust(k) for c, k in zip(r, w)).rstrip() + '\n')
    out.write("\nDefault parameters, requirements and notes: deconv methods --json\n")
    return EXIT_OK


# --- validate --------------------------------------------------------------------------------------------------------

def _resolve(value, base):
    p = Path(value).expanduser()
    return (p if p.is_absolute() else base / p).resolve()


def _label_reference(atlas, cell_type_key, sample_key, min_cells, groups):
    """A Reference with no genes, only the cell counts of the atlas, for the ground-truth label checks."""
    import pandas as pd

    from deconv import Reference
    n = pd.DataFrame({'sample': atlas.labels(sample_key), 'cell_type': atlas.labels(cell_type_key)}) \
        .value_counts().sort_index()
    by_sample = pd.DataFrame(index=n.index)
    return Reference(by_sample, n.to_numpy(), min_cells=min_cells, groups=groups)


def _cmd_validate(args):
    import re

    import pandas as pd

    from deconv import _files
    from deconv.evaluation import _benchmark_io, read_ground_truth
    keys = _keys_file(args.keys)
    sheet_path = Path(args.samplesheet)
    base = Path(args.base_dir) if args.base_dir else sheet_path.parent
    sheet = _files.read_table(sheet_path, 'samplesheet', ['bulk_id', 'counts'])
    for c in ('platform', 'gene_id_type', 'benchmark_kind', 'truth'):
        if c not in sheet.columns:
            sheet[c] = ''
    groups = _groups_file(args.groups)
    files = [_files.file_record(sheet_path, 'samplesheet'), _files.file_record(args.reference, 'atlas')]
    if args.groups:
        files.append(_files.file_record(args.groups, 'groups'))

    with _files.Atlas(args.reference) as atlas:
        atlas.check(keys['cell_type_key'], keys['sample_key'], keys['counts_layer'] or None, keys.get('latent_key'))
        atlas.check_counts(keys['counts_layer'] or None, keys.get('allow_non_integer', False))
        atlas.warn_keys(keys['cell_type_key'], keys['sample_key'])
        label_ref = _label_reference(atlas, keys['cell_type_key'], keys['sample_key'], args.min_cells, groups)

    annotations = {}
    if args.platform_annotations:
        files.append(_files.file_record(args.platform_annotations, 'platform_annotations'))
        pa = _files.read_table(args.platform_annotations, 'platform annotations table', ['platform', 'annotation'])
        dup = pa['platform'][pa['platform'].duplicated()]
        if len(dup):
            raise BadInput(f"{args.platform_annotations}: platform(s) {list(dup.unique()[:3])} listed twice")
        pa_base = Path(args.platform_annotations).parent if not args.base_dir else base
        annotations = {p: _resolve(a, pa_base) for p, a in zip(pa['platform'], pa['annotation'])}
        for p, a in annotations.items():
            _files.read_table(a, f"annotation of platform {p!r}", ['probe', 'gene'])

    dup = sheet['bulk_id'][sheet['bulk_id'].duplicated()]
    if len(dup):
        raise BadInput(f"{sheet_path}: duplicated bulk_id {list(dup.unique()[:3])}")
    bulks = {}
    used_annotations = set()
    for i, row in sheet.iterrows():
        bid = row['bulk_id']
        where = f"{sheet_path}, bulk {bid!r}"
        if not re.fullmatch(r'[A-Za-z0-9._-]+', bid):
            raise BadInput(f"{where}: bulk_id may only contain letters, digits, '.', '_' and '-'")
        if bid in RESERVED_BULK_IDS:
            raise BadInput(f"{where}: {bid!r} is reserved for a simulated benchmark; rename the bulk")
        counts_path = _resolve(row['counts'], base)
        sheet.at[i, 'counts'] = str(counts_path)
        try:
            bulk = _files.read_counts(counts_path)
            _files.check_bulk_values(bulk, counts_path)
        except (ValueError, OSError) as e:
            raise BadInput(f"{where}: {e}") from None
        files.append(_files.file_record(counts_path, f'counts:{bid}'))
        kind, truth = row['benchmark_kind'], row['truth']
        if bool(kind) != bool(truth):
            raise BadInput(f"{where}: benchmark_kind and truth go together; give both or neither")
        if kind:
            if kind not in _benchmark_io.KINDS:
                raise BadInput(f"{where}: benchmark_kind must be one of {_benchmark_io.KINDS}, got {kind!r}")
            truth_path = _resolve(truth, base)
            sheet.at[i, 'truth'] = str(truth_path)
            try:
                gt = read_ground_truth(truth_path, kind)
                _benchmark_io.check_matches_bulk(pd.DataFrame(columns=bulk.columns), kind, gt)
                if kind == 'expected' and groups is None:
                    warnings.warn(f"{where}: an 'expected' benchmark needs `groups`; none were given, so its "
                                  "labels are not checked (the pipeline does not score it)", stacklevel=1)
                else:
                    _benchmark_io.check_against_reference(kind, gt, label_ref)
            except (ValueError, OSError) as e:
                raise BadInput(f"{where}: {e}") from None
            files.append(_files.file_record(truth_path, f'truth:{bid}'))
        platform = row['platform']
        if platform and platform in annotations:
            used_annotations.add(platform)
        bulks[bid] = {'n_genes': int(bulk.index.nunique()), 'n_rows': int(bulk.shape[0]),
                      'n_samples': int(bulk.shape[1]), 'samples': list(bulk.columns),
                      'platform': platform or None, 'gene_map': str(annotations[platform]) if platform in annotations
                      else None}
    for p in sorted(used_annotations):
        files.append(_files.file_record(annotations[p], f'annotation:{p}'))

    out = _files.output(args.out)
    sheet.to_csv(out, index=False, sep=_files.separator(out), lineterminator='\n')
    _files.write_json({'format_version': FORMAT_VERSION, 'deconv_version': _version(), 'files': files,
                       'bulks': bulks,
                       'provenance': {'command': 'validate', 'keys': keys, 'min_cells': args.min_cells,
                                      'base_dir': str(base.resolve())}}, args.manifest)
    return EXIT_OK


# --- build-reference -------------------------------------------------------------------------------------------------

def _cmd_build_reference(args):
    import numpy as np
    import pandas as pd

    from deconv import _files
    from deconv.reference import Cells, Reference
    if args.cells_per_type < 0:
        raise BadInput("--cells-per-type must be >= 0")
    _new_dir(args.out)
    groups = _groups_file(args.groups)
    exclude = _genes_file(args.exclude_genes)
    layer = None if args.layer in (None, '', 'X') else args.layer
    with _files.Atlas(args.atlas) as atlas:
        atlas.check(args.cell_type_key, args.sample_key, layer)
        atlas.check_counts(layer, args.allow_non_integer)
        atlas.warn_keys(args.cell_type_key, args.sample_key)
        cell_type = atlas.labels(args.cell_type_key)
        sample = atlas.labels(args.sample_key)
        X = atlas.counts(layer)
        genes = atlas.genes
    if genes.has_duplicates:
        raise BadInput(f"{args.atlas}: duplicated gene names in var")
    ref = Reference.from_counts(X, genes, cell_type, sample, min_cells=args.min_cells, groups=groups,
                                exclude=exclude, cpm_over=args.cpm_over)
    if args.cells_per_type:
        ref = ref.replace(cells=Cells(X, genes, cell_type, sample).subsample(args.cells_per_type, args.seed))
    provenance = {'command': 'build-reference', 'deconv_version': _version(), 'atlas': str(args.atlas),
                  'cell_type_key': args.cell_type_key, 'sample_key': args.sample_key, 'layer': layer,
                  'allow_non_integer': args.allow_non_integer, 'min_cells': args.min_cells, 'cells_per_type': args.cells_per_type,
                  'exclude_genes': args.exclude_genes, 'groups': args.groups, 'cpm_over': args.cpm_over,
                  'seed': args.seed}
    ref.save(args.out, provenance=provenance)

    n = ref.n_cells.groupby(level='cell_type').sum()
    n_samples = (ref.n_cells > 0).groupby(level='cell_type').sum()
    umis = ref._umis.reindex(n.index).fillna(0)
    total = umis.sum()
    summary = pd.DataFrame({'cell_type': list(n.index), 'n_cells': n.to_numpy().astype(int),
                            'n_samples': n_samples.reindex(n.index).to_numpy().astype(int),
                            'rna_fraction': (umis / total if total > 0 else umis).to_numpy(dtype=float),
                            'kept': np.isin(n.index, ref.cell_types)})
    summary_path = Path(args.summary) if args.summary else Path(args.out).parent / 'reference_summary.tsv'
    _files.write_tsv(summary, summary_path)
    return EXIT_OK


# --- metacells -------------------------------------------------------------------------------------------------------

def _cmd_metacells(args):
    import numpy as np
    import pandas as pd

    from deconv import _files, _reference_io
    from deconv.reference import Metacells
    src, out = Path(args.reference), Path(args.out)
    # resolve() follows links, so a staged input (a link to another task's directory) is compared by its target
    if out.resolve() == src.resolve() or src.resolve() in out.resolve().parents:
        raise BadInput(f"--out {out} is the input reference or inside it; metacells are written to a new directory "
                       "outside the input")
    _new_dir(out)
    meta = _reference_io.read_metadata(src)
    built = meta.get('provenance', {}) or {}
    cell_type_key = args.cell_type_key or built.get('cell_type_key')
    sample_key = args.sample_key or built.get('sample_key')
    layer = args.layer if args.layer is not None else built.get('layer', 'counts')
    layer = None if layer in ('', 'X') else layer
    # like the layer, the escape defaults to the one the reference was built with (only if the layer is the same)
    allow = args.allow_non_integer
    if allow is None:
        allow = bool(built.get('allow_non_integer', False)) and layer == built.get('layer', 'counts')
    if not cell_type_key or not sample_key:
        raise BadInput(f"{src}: the reference does not record the atlas keys it was built with; pass "
                       "--cell-type-key and --sample-key")
    ref = _load_reference(src)
    with _files.Atlas(args.atlas) as atlas:
        atlas.check(cell_type_key, sample_key, layer, args.latent_key)
        atlas.check_counts(layer, allow)
        atlas.warn_keys(cell_type_key, sample_key)
        if args.maturity_key and args.maturity_key not in atlas.obs.columns:
            raise BadInput(f"{args.atlas}: obs has no column {args.maturity_key!r} (--maturity-key)")
        cell_type, sample = atlas.labels(cell_type_key), atlas.labels(sample_key)
        keep = np.isin(sample, list(ref.samples)) & np.isin(cell_type, list(ref.cell_types))
        n = pd.Series(1, index=pd.MultiIndex.from_arrays([sample, cell_type])).groupby(level=[0, 1]).sum()
        want = ref.n_cells[ref.n_cells > 0]
        got = n.reindex(want.index).fillna(0)
        if not np.array_equal(got.to_numpy(dtype=float), want.to_numpy(dtype=float)):
            raise BadInput(f"{args.atlas}: its cells per (sample, cell type) differ from the reference's; is it the "
                           "atlas the reference was built from (same keys)?")
        X = atlas.counts(layer)[np.where(keep)[0]]
        latent = atlas.latent(args.latent_key)[keep]
        maturity = None
        if args.maturity_key:
            maturity = pd.to_numeric(atlas.obs[args.maturity_key], errors='coerce').to_numpy(dtype=float)[keep]
            if not np.isfinite(maturity).all():
                raise BadInput(f"{args.atlas}: obs[{args.maturity_key!r}] must be numeric and finite in every cell")
        genes = atlas.genes
    if latent.ndim != 2 or latent.shape[0] != keep.sum():
        raise BadInput(f"{args.atlas}: obsm[{args.latent_key!r}] must be a cells × dimensions matrix")
    mc = Metacells.build(X, genes, cell_type[keep], latent, cells_per_metacell=args.cells_per_metacell,
                         min_cells=ref.min_cells, seed=args.seed, maturity=maturity)
    provenance = dict(built)
    provenance['metacells'] = {'command': 'metacells', 'deconv_version': _version(), 'atlas': str(args.atlas),
                               'latent_key': args.latent_key, 'cells_per_metacell': args.cells_per_metacell,
                               'maturity_key': args.maturity_key, 'cell_type_key': cell_type_key,
                               'sample_key': sample_key, 'layer': layer, 'allow_non_integer': allow,
                               'seed': args.seed,
                               'samples': [str(s) for s in ref.samples]}
    ref.replace(metacells=mc).save(out, provenance=provenance)
    return EXIT_OK


# --- prepare-bulk ----------------------------------------------------------------------------------------------------

def _cmd_prepare_bulk(args):
    import pandas as pd

    from deconv import _files, _reference_io
    from deconv.evaluation import _benchmark_io
    if not 0 <= args.min_overlap <= 1:
        raise BadInput("--min-overlap must be between 0 and 1")
    bulk_id = _strip(Path(args.out).name, '.bulk.parquet')
    if not bulk_id:
        raise BadInput(f"--out {args.out} must be named <bulk_id>.bulk.parquet (the bulk_id is taken from it)")
    ref_genes = _reference_io.read_genes(args.reference)
    bulk = _files.read_counts(args.counts)
    n_input = int(bulk.index.nunique())
    if args.gene_map:
        gm = _files.read_table(args.gene_map, 'gene map', ['probe', 'gene'])[['probe', 'gene']].drop_duplicates()
        m = gm.merge(pd.DataFrame({'probe': bulk.index, '_row': range(len(bulk))}), on='probe')
        mapped = pd.DataFrame(bulk.to_numpy()[m['_row'].to_numpy()], index=m['gene'].to_numpy(), columns=bulk.columns)
    else:
        mapped = bulk
    mapped = mapped.groupby(level=0, sort=False).sum()
    mapped.index = pd.Index(mapped.index.astype(str), dtype=object, name=None)
    shared = mapped.index.intersection(ref_genes)
    frac = len(shared) / len(ref_genes) if len(ref_genes) else 0.0
    report = pd.DataFrame([{'bulk_id': bulk_id, 'n_genes_input': n_input, 'n_genes_mapped': int(len(mapped)),
                            'n_genes_shared': int(len(shared)), 'fraction_of_reference': float(frac),
                            'n_samples': int(mapped.shape[1])}])
    _files.write_tsv(report, args.report)
    hint = "" if args.gene_map else "; does it need a gene map (probes to genes)?"
    if not len(shared):
        raise BadInput(f"{args.counts}: no gene of the bulk is in the reference ({len(ref_genes)} genes){hint}")
    if frac < args.min_overlap:
        raise BadInput(f"{args.counts}: {len(shared)} of the reference's {len(ref_genes)} genes are in the bulk "
                       f"({frac:.1%}), below --min-overlap {args.min_overlap:.0%}{hint}")
    _files.check_bulk_values(mapped.loc[shared], args.counts, over="the genes it shares with the reference")
    _reference_io._write_table(_benchmark_io._bulk_table(mapped), _files.output(args.out))
    return EXIT_OK


# --- simulate --------------------------------------------------------------------------------------------------------

def _cmd_simulate(args):
    from deconv import _reference_io
    from deconv.evaluation import cell_mixtures, profile_mixtures
    if args.n < 1:
        raise BadInput("--n must be at least 1")
    _new_dir(args.out)
    name = args.name or SIMULATED_NAMES[args.kind]
    meta = _reference_io.read_metadata(args.reference)
    ref = _load_reference(args.reference)
    params = {'command': 'simulate', 'deconv_version': _version(), 'kind': args.kind, 'n': args.n,
              'seed': args.seed, 'concentration': args.concentration}
    if args.kind == 'profiles':
        params['noise'] = args.noise
        bench = profile_mixtures(ref, n=args.n, concentration=args.concentration, noise=args.noise, seed=args.seed,
                                 name=name)
        bench.save(args.out, provenance=params)
        return EXIT_OK
    if ref.cells is None:
        raise BadInput(f"{args.reference}: simulating from cells needs a reference with cells "
                       "(build-reference --cells-per-type > 0)")
    samples = [str(s) for s in ref.samples]
    held = args.held_out_samples.split(',') if args.held_out_samples else samples[-1:]
    unknown = [s for s in held if s not in samples]
    if unknown:
        raise BadInput(f"--held-out-samples {unknown} are not samples of the reference ({samples})")
    if len(set(held)) >= len(samples):
        raise BadInput(f"--held-out-samples would leave no sample in the reference ({samples})")
    params.update(held_out_samples=held, cells_per_mixture=args.cells_per_mixture)
    ref_train, bench = cell_mixtures(ref, held, n=args.n, cells_per_mixture=args.cells_per_mixture,
                                     concentration=args.concentration, seed=args.seed, name=name)
    ref_prov = dict(meta.get('provenance', {}) or {})
    ref_prov['simulate'] = {'held_out_samples': held}
    bench.save(args.out, provenance=params, reference_provenance=ref_prov)
    return EXIT_OK


# --- run -------------------------------------------------------------------------------------------------------------

def _params(value):
    """--params: a JSON object, inline (starting with '{') or the path of a JSON file."""
    from deconv import _files
    if value is None:
        return {}
    if value.lstrip()[:1] in ('{', '['):
        try:
            p = json.loads(value)
        except json.JSONDecodeError as e:
            raise BadInput(f"--params is not valid JSON ({e})") from None
    else:
        p = _files.read_json(value, 'params file')
    if not isinstance(p, dict):
        raise BadInput("--params must be a JSON object")
    return p


def _info_json(info, limit=10000):
    """The JSON-serialisable part of a method's info_: numbers, strings, lists and dicts as they are, small tables
    (≤ `limit` values) as nested dicts. Returns (json, names of the entries left out)."""
    import numpy as np
    import pandas as pd
    dropped = []

    def conv(v, key):
        if isinstance(v, pd.DataFrame):
            if v.size > limit:
                dropped.append(key)
                return None
            return {str(c): {str(i): conv(x, key) for i, x in v[c].items()} for c in v.columns}
        if isinstance(v, pd.Series):
            if v.size > limit:
                dropped.append(key)
                return None
            return {str(i): conv(x, key) for i, x in v.items()}
        if isinstance(v, np.ndarray):
            return conv(v.tolist(), key) if v.size <= limit else dropped.append(key)
        if isinstance(v, (np.bool_, bool)):
            return bool(v)
        if isinstance(v, (np.integer, int)):
            return int(v)
        if isinstance(v, (np.floating, float)):
            return None if not np.isfinite(v) else float(v)
        if isinstance(v, dict):
            return {str(k): conv(x, f"{key}.{k}") for k, x in v.items()}
        if isinstance(v, (list, tuple, set, frozenset)):
            return [conv(x, key) for x in (sorted(v, key=str) if isinstance(v, (set, frozenset)) else v)]
        if v is None or isinstance(v, str):
            return v
        return _jsonable(v)
    out = {str(k): conv(v, str(k)) for k, v in info.items()}
    return out, sorted(set(dropped))


def _read_run_bulk(path):
    from deconv.evaluation import _benchmark_io
    path = Path(path)
    if path.is_dir():
        path = path / _benchmark_io.BULK
    bulk = _benchmark_io.read_bulk(path)
    if 'cell_type' in bulk.columns:
        raise BadInput(f"{path}: a bulk sample cannot be called 'cell_type'")
    return bulk


def _invalid_estimate(np, est, bulk):
    """Why an estimate is not a valid set of RNA fractions (one column per bulk sample, finite, >= 0, each column
    summing to 1), or None."""
    if [str(c) for c in est.columns] != [str(c) for c in bulk.columns]:
        return "its columns are not the bulk's samples"
    v = est.to_numpy(dtype=float)
    if not np.isfinite(v).all():
        cols = [str(c) for c, ok in zip(est.columns, np.isfinite(v).all(axis=0)) if not ok]
        return f"sample(s) {cols[:5]} have values that are not finite numbers"
    if (v < -1e-9).any():
        return "it has negative fractions"
    sums = v.sum(axis=0)
    off = [f"{c} ({t:.6g})" for c, t in zip(est.columns, sums) if abs(t - 1) > 1e-6]
    if off:
        return f"sample(s) {off[:5]} do not sum to 1"
    return None


def _cmd_run(args):
    from deconv import _files, methods
    import numpy as np
    prefix = args.out
    try:
        spec = methods.spec(args.method)
    except ValueError as e:
        raise BadInput(str(e)) from None
    name = Path(prefix).name
    if '.' not in name or name.rsplit('.', 1)[1] != args.method:
        raise BadInput(f"--out {prefix} must be <bulk_id>.{args.method}: merge and evaluate take the bulk_id and the "
                       "method from the file names")
    bulk_id = name.rsplit('.', 1)[0]
    Path(prefix).parent.mkdir(parents=True, exist_ok=True)
    params = _params(args.params)
    if args.seed is not None and 'seed' in spec.parameters():
        if 'seed' in params and params['seed'] != args.seed:
            raise BadInput(f"--seed {args.seed} and the seed in --params ({params['seed']}) differ")
        params['seed'] = args.seed
    try:
        method = spec.build(**params)
    except TypeError as e:
        raise BadInput(str(e)) from None
    ref = _load_reference(args.reference)
    bulk = _read_run_bulk(args.bulk)
    n_shared = len(ref.genes.intersection(bulk.index))
    if n_shared == 0:
        raise BadInput(f"{args.bulk} shares no genes with the reference {args.reference}")
    status = {'bulk_id': bulk_id, 'method': args.method}

    def finish(code, message, tb=None):
        message = ' '.join(message.split())          # one line: it becomes a cell of methods_status.tsv
        _files.write_json({**status, 'status': STATUS[code], 'message': message, 'exit_code': code}
                          | ({'traceback': tb} if tb else {}), f"{prefix}.status.json")
        if code != EXIT_OK:
            _err(f"deconv run: {bulk_id} / {args.method}: {STATUS[code]}: {message}")
        return EXIT_OK

    reasons = methods.unmet(args.method, ref, bulk, **params)
    if reasons:
        return finish(EXIT_NOT_APPLICABLE, f"{args.method}: " + '; '.join(reasons))
    t0 = time.time()
    try:
        est = method.estimate(ref, bulk)
    except methods.NotApplicable as e:
        return finish(EXIT_NOT_APPLICABLE, str(e))
    except Exception as e:          # noqa: BLE001 - every failure of the method is recorded, the run goes on
        return finish(EXIT_METHOD_FAILED, f"{type(e).__name__}: {e}", traceback.format_exc())
    elapsed = time.time() - t0
    bad = _invalid_estimate(np, est, bulk)
    if bad:
        return finish(EXIT_METHOD_FAILED, f"{args.method}: invalid estimate: {bad}")
    info = dict(method.info_)
    weights = info.pop('weights', None)
    if weights is not None:
        w = weights.copy()
        w.columns = [str(c) for c in w.columns]
        w.insert(0, 'metacell', [str(i) for i in w.index])
        w.reset_index(drop=True).to_parquet(_files.output(f"{prefix}.weights.parquet"), index=False)
    info_out, dropped = _info_json(info)
    fr = est.copy()
    fr.columns = [str(c) for c in fr.columns]
    fr.insert(0, 'cell_type', [str(t) for t in fr.index])
    _files.write_tsv(fr.reset_index(drop=True), f"{prefix}.fractions.tsv")
    _files.write_json({'bulk_id': bulk_id, 'method': args.method, 'class': spec.cls.__name__,
                       'params': _jsonable({**spec.default_params(), **params}),
                       'n_genes': info.get('n_genes'), 'n_genes_shared': n_shared,
                       'samples': [str(c) for c in est.columns], 'deconv_version': _version(),
                       'run_time_s': round(elapsed, 3), 'weights_file': None if weights is None
                       else Path(f"{prefix}.weights.parquet").name,
                       'info': info_out, 'info_left_out': dropped}, f"{prefix}.info.json")
    return finish(EXIT_OK, '')


# --- evaluate --------------------------------------------------------------------------------------------------------

def _metric_rows(bench, method, scores):
    rows = []
    for f in scores:
        for k, v in f.items():
            if k == 'sample' or isinstance(v, (str, list, tuple, dict)) or v is None:
                continue
            rows.append({'benchmark': bench.name, 'kind': bench.kind, 'method': method, 'sample': str(f['sample']),
                         'metric': k, 'value': float(v)})
    return rows


def _cmd_evaluate(args):
    import pandas as pd

    from deconv import _files
    from deconv.evaluation import Benchmark
    from deconv.evaluation.compare import evaluate
    bpath = Path(args.benchmark)
    if bpath.is_dir():
        if args.truth or args.kind:
            raise BadInput("--truth and --kind are for a user benchmark (a bulk file); a benchmark directory has them")
        bench = Benchmark.load(bpath, load_reference=False)
        if args.name:
            bench.name = args.name
    else:
        if not (args.truth and args.kind):
            raise BadInput("a user benchmark (a bulk file) needs --truth and --kind")
        name = args.name or _strip(bpath.name, '.bulk.parquet') or bpath.stem
        bench = Benchmark.from_files(name, bpath, args.truth, args.kind)
    ref = _load_reference(args.reference)
    bench.check_against(ref)           # a ground-truth label the reference lacks stops the run (exit 2)

    infos = {}
    for p in args.info or []:
        name = Path(p).name
        if name.endswith('.info.json'):
            infos.setdefault(_check_bulk_part(p, '.info.json', bench.name), {})
        elif name.endswith('.weights.parquet'):
            method = _check_bulk_part(p, '.weights.parquet', bench.name)
            w = pd.read_parquet(p)
            if 'metacell' not in w.columns:
                raise BadInput(f"{p}: a weights table needs a `metacell` column")
            w = w.set_index('metacell')
            w.index = pd.Index(w.index, dtype=object)
            w.columns = pd.Index(w.columns, dtype=object)
            infos.setdefault(method, {})['weights'] = w
        else:
            raise BadInput(f"{p}: --info takes <bulk_id>.<method>.info.json and .weights.parquet files")
    rows, failed, scored = [], [], []
    seen = set()
    for p in sorted(args.fractions, key=lambda p: _split_per_task(p, '.fractions.tsv')[1]):
        method = _check_bulk_part(p, '.fractions.tsv', bench.name)
        if method in seen:
            raise BadInput(f"two fractions files for method {method!r}")
        seen.add(method)
        try:
            est = _read_fractions(p)          # an unreadable table is a failure of this method, not of the run
            missing = [s for s in bench.bulk.columns if s not in est.columns]
            if missing:
                raise ValueError(f"the fractions have no column(s) for benchmark sample(s) {missing[:5]}")
            est = est[list(bench.bulk.columns)]
            with warnings.catch_warnings():
                warnings.simplefilter('ignore', RuntimeWarning)
                scores = evaluate(est, infos.get(method, {}), bench, ref)
            rows += _metric_rows(bench, method, scores)
            scored.append(method)
        except Exception as e:      # noqa: BLE001 - as evaluation.compare: one method's metrics do not stop the rest
            failed.append({'method': method, 'message': ' '.join(f"{type(e).__name__}: {e}".split())})
            _err(f"deconv evaluate: {bench.name} / {method}: metrics failed: {type(e).__name__}: {e}")
    out = _files.output(args.out)
    cols = ['benchmark', 'kind', 'method', 'sample', 'metric', 'value']
    _files.write_tsv(pd.DataFrame(rows, columns=cols), out)
    status_out = args.status_out or str(out.parent / f"{_strip(out.name, '.metrics.tsv') or out.stem}"
                                                     ".evaluate_status.json")
    _files.write_json({'benchmark': bench.name, 'kind': bench.kind, 'scored': scored, 'failed': failed},
                      status_out)
    return EXIT_OK


# --- merge -----------------------------------------------------------------------------------------------------------

def _pairs_json(path, what, with_reason):
    from deconv import _files
    if path is None:
        return []
    data = _files.read_json(path, what)
    if not isinstance(data, list):
        raise BadInput(f"{path}: {what} must be a JSON list of objects")
    need = ['bulk_id', 'method'] + (['reason'] if with_reason else [])
    for i, d in enumerate(data):
        if not isinstance(d, dict) or any(k not in d for k in need):
            raise BadInput(f"{path}: entry {i} of the {what} needs the keys {need}")
    return data


def _merge_fractions(args):
    import pandas as pd

    from deconv import _files
    status = {}
    for p in args.status or []:
        key = _split_per_task(p, '.status.json')           # every file is keyed by its name, as run writes them
        s = _files.read_json(p, 'status file')
        if not isinstance(s, dict) or any(k not in s for k in ('bulk_id', 'method', 'status')):
            raise BadInput(f"{p}: a status file needs bulk_id, method and status")
        if (s['bulk_id'], s['method']) != key:
            raise BadInput(f"{p}: the file is named for {key} but holds the status of "
                           f"{(s['bulk_id'], s['method'])}")
        if s['status'] not in ('ok', 'skipped', 'failed'):
            raise BadInput(f"{p}: unknown status {s['status']!r}")
        if key in status:
            raise BadInput(f"two status files for {key}")
        status[key] = (s['status'], s.get('message', '') or '')
    for d in _pairs_json(args.skipped, 'skipped pairs', True):
        key = (d['bulk_id'], d['method'])
        if key in status:
            raise BadInput(f"{args.skipped}: {key} was skipped before DECONVOLVE but also has a status file")
        status[key] = ('skipped', d['reason'])
    planned = {(d['bulk_id'], d['method']) for d in _pairs_json(args.planned, 'planned pairs', False)}
    for key in sorted(planned):
        status.setdefault(key, ('failed', KILLED))

    frames, have = [], set()
    for p in args.fractions or []:
        key = _split_per_task(p, '.fractions.tsv')
        if key in have:
            raise BadInput(f"two fractions files for {key}")
        have.add(key)
        if status.get(key, ('ok',))[0] != 'ok':
            raise BadInput(f"{p}: there is a fractions file but the status of {key} is {status[key][0]}")
        status.setdefault(key, ('ok', ''))
        est = _read_fractions(p)
        long = est.rename_axis('cell_type').reset_index().melt(id_vars='cell_type', var_name='sample',
                                                               value_name='fraction')
        frames.append((key, long.assign(bulk_id=key[0], method=key[1])))
    missing = [k for k, (s, _) in status.items() if s == 'ok' and k not in have]
    if missing:
        raise BadInput(f"status ok but no fractions file for {missing[:3]}")
    if args.planned:
        unplanned = sorted(k for k in status if k not in planned)
        if unplanned:
            _err(f"deconv merge: warning: {len(unplanned)} pair(s) not in --planned are included, e.g. "
                 f"{unplanned[:3]}")
    cols = ['bulk_id', 'sample', 'method', 'cell_type', 'fraction']
    fr = pd.concat([f for _, f in sorted(frames, key=lambda x: x[0])], ignore_index=True)[cols] if frames \
        else pd.DataFrame(columns=cols)
    _files.write_tsv(fr, args.out)
    st = pd.DataFrame([{'bulk_id': b, 'method': m, 'status': s, 'reason': r}
                       for (b, m), (s, r) in sorted(status.items())],
                      columns=['bulk_id', 'method', 'status', 'reason'])
    _files.write_tsv(st, args.status_out)
    n = st['status'].value_counts()
    if n.get('skipped', 0) or n.get('failed', 0):
        _err(f"deconv merge: {n.get('skipped', 0)} pair(s) skipped and {n.get('failed', 0)} failed; see "
             f"{args.status_out}")
    return EXIT_OK


def _merge_metrics(args):
    import pandas as pd

    from deconv import _files
    from deconv.evaluation import Results
    cols = ['benchmark', 'kind', 'method', 'sample', 'metric', 'value']
    frames = [_files.read_tsv(p, 'metrics table', cols, numeric=['value'])[cols] for p in sorted(args.metrics)]
    m = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=cols)
    keys = ['benchmark', 'kind', 'method', 'sample', 'metric']
    if m.duplicated(keys).any():
        raise BadInput(f"duplicated metric rows, e.g. {m[m.duplicated(keys)][keys].head(1).values.tolist()}")
    _files.write_tsv(m, args.out)
    if len(m):
        wide = m.pivot(index=keys[:-1], columns='metric', values='value').reset_index()
        wide.columns.name = None
        summary = Results(wide).summary()
        summary = summary.rename_axis('method').reset_index()
    else:
        summary = pd.DataFrame(columns=['method'])
    _files.write_tsv(summary, args.summary)
    rows, evaluated = [], set()
    for p in sorted(args.evaluate_status or []):
        s = _files.read_json(p, 'evaluate status file')
        if not isinstance(s, dict) or 'benchmark' not in s or not isinstance(s.get('failed'), list):
            raise BadInput(f"{p}: an evaluate status file needs `benchmark` and a `failed` list")
        if s['benchmark'] in evaluated:
            raise BadInput(f"two evaluate status files for benchmark {s['benchmark']!r}")
        evaluated.add(s['benchmark'])
        rows += [{'benchmark': s['benchmark'], 'method': f['method'], 'message': f['message']} for f in s['failed']]
    planned = _planned_benchmarks(args.planned)
    if planned is not None:
        # a planned benchmark without a status was never evaluated: every method was skipped or failed on it (so
        # no evaluate task was created), or the task was killed. Recorded, so that it does not just disappear.
        for b in sorted(planned - evaluated):
            rows.append({'benchmark': b, 'method': '', 'message': NOT_EVALUATED})
        unplanned = sorted(evaluated - planned)
        if unplanned:
            _err(f"deconv merge: warning: benchmark(s) {unplanned[:3]} are not in --planned; included")
    rows.sort(key=lambda r: (r['benchmark'], r['method']))
    _files.write_tsv(pd.DataFrame(rows, columns=['benchmark', 'method', 'message']), args.status_out)
    n_missing = sum(r['message'] == NOT_EVALUATED for r in rows)
    if n_missing:
        _err(f"deconv merge: {n_missing} planned benchmark(s) were not evaluated; see {args.status_out}")
    return EXIT_OK


def _planned_benchmarks(path):
    """--planned of the metrics mode: a JSON list of benchmark names, or of objects with a `benchmark` key."""
    from deconv import _files
    if path is None:
        return None
    data = _files.read_json(path, 'planned benchmarks')
    if not isinstance(data, list):
        raise BadInput(f"{path}: the planned benchmarks must be a JSON list")
    out = set()
    for i, d in enumerate(data):
        b = d.get('benchmark') if isinstance(d, dict) else d
        if not isinstance(b, str) or not b:
            raise BadInput(f"{path}: entry {i} of the planned benchmarks must be a name or {{\"benchmark\": name}}")
        out.add(b)
    return out


def _cmd_merge(args):
    fr = args.fractions is not None or args.status is not None or args.skipped is not None
    me = args.metrics is not None or args.evaluate_status is not None or args.summary is not None
    if fr == me:
        raise BadInput("merge takes either --fractions/--status/--skipped (fractions) or "
                       "--metrics/--evaluate-status/--summary (metrics), each with an optional --planned")
    if fr:
        return _merge_fractions(args)
    if not args.summary:
        raise BadInput("merging metrics needs --summary")
    return _merge_metrics(args)


# --- plot ------------------------------------------------------------------------------------------------------------

def _cmd_plot(args):
    try:
        import matplotlib
    except ImportError as e:
        raise ImportError(f'deconv plot needs matplotlib: pip install "deconv[plotting]" ({e})') from None
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    from deconv import _files, plotting
    df = _files.read_tsv(args.fractions, 'fractions table', ['bulk_id', 'sample', 'method', 'cell_type', 'fraction'],
                         numeric=['fraction'])
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for (bulk_id, method), d in df.groupby(['bulk_id', 'method'], sort=True):
        est = d.pivot(index='cell_type', columns='sample', values='fraction')
        est = est.reindex(columns=list(dict.fromkeys(d['sample'])))
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', UserWarning)      # labels with no region in the section
            fig = plotting.from_estimate(est, samples=list(est.columns))
        fig.suptitle(f"{bulk_id} · {method}")
        (out / bulk_id).mkdir(exist_ok=True)
        for fmt in args.formats:
            fig.savefig(out / bulk_id / f"{method}.{fmt}", bbox_inches='tight', dpi=150)
        plt.close(fig)
    return EXIT_OK


# --- parser ----------------------------------------------------------------------------------------------------------

EPILOG = """exit codes: 0 done, 1 missing optional dependency or unexpected error (please report it), 2 bad input,
3 method not applicable, 4 method failed (run writes 3 and 4 to its status file and exits 0). Files and columns:
README, "Command line"."""


def build_parser():
    p = argparse.ArgumentParser(prog='deconv', description='Bulk deconvolution with a single-cell reference.',
                                epilog=EPILOG)
    p.add_argument('--version', action='version', version=f'deconv {_version()}')
    sub = p.add_subparsers(dest='command', metavar='<command>', required=True)

    def cmd(name, func, help, description):
        s = sub.add_parser(name, help=help, description=description, epilog=EPILOG)
        s.set_defaults(func=func)
        return s

    m = cmd('methods', _cmd_methods, 'list the methods and their requirements',
            'List the registered methods: what each needs (cells, metacells, minimum reference and bulk samples, '
            'minimum cell types), '
            'whether it returns metacell weights, and its default parameters (with --json).')
    m.add_argument('--json', action='store_true', help='machine-readable output (format_version 1)')

    v = cmd('validate', _cmd_validate, 'check the samplesheet, bulks, ground truths and atlas',
            'Check every input before any heavy work: counts tables, ground-truth files (columns, samples, labels '
            'against the atlas and the groups), platform annotations and the atlas metadata (read without '
            'loading its counts; a sample of the counts layer is checked, as in build-reference). Writes the '
            'samplesheet with absolute paths and a manifest of every input file.')
    v.add_argument('--samplesheet', required=True, help='CSV/TSV with bulk_id, counts and optionally platform, '
                   'gene_id_type, benchmark_kind, truth')
    v.add_argument('--reference', required=True, help='the .h5ad atlas')
    v.add_argument('--keys', required=True, help='JSON with cell_type_key, sample_key, counts_layer (required; '
                   'null for .X) and optionally latent_key, maturity_key and allow_non_integer (true or false, '
                   'as --allow-non-integer of build-reference)')
    v.add_argument('--groups', help='table cell_type, group (to check the groups of expected ground truths)')
    v.add_argument('--platform-annotations', help='table platform, annotation (path to a probe, gene table)')
    v.add_argument('--min-cells', type=int, default=200, help='only to warn about ground-truth cell types the '
                   'reference will drop (default 200)')
    v.add_argument('--base-dir', help='directory relative paths are resolved against (default: the samplesheet\'s '
                   'directory; for --platform-annotations, its own directory)')
    v.add_argument('--out', required=True, help='validated samplesheet (e.g. samplesheet.validated.csv)')
    v.add_argument('--manifest', required=True, help='input manifest (e.g. input_manifest.json)')

    b = cmd('build-reference', _cmd_build_reference, 'build a reference from an .h5ad atlas',
            'Sum the counts of an .h5ad atlas per (sample, cell type), optionally keep a subsample of cells, and save '
            'the reference to a new directory, with reference_summary.tsv.')
    b.add_argument('--atlas', required=True, help='the .h5ad atlas')
    b.add_argument('--cell-type-key', required=True, help='obs column with the cell type')
    b.add_argument('--sample-key', required=True, help='obs column with the sample')
    b.add_argument('--layer', default='counts', help="layer with the raw counts ('X' for .X; default counts). A "
                   "sample of it is checked: negative values, or non-integer values all <= 30 (log-normalised), "
                   "are bad input; other non-integer values warn")
    b.add_argument('--allow-non-integer', action='store_true', help='accept non-integer values all <= 30 (they '
                   'warn): ambient-corrected counts of a shallow atlas. Negative values are always refused')
    b.add_argument('--min-cells', type=int, default=200, help='cells a cell type needs to be kept (default 200)')
    b.add_argument('--cells-per-type', type=int, default=0, help='cells kept per type for the methods that need '
                   'cells (0 = none; default 0)')
    b.add_argument('--exclude-genes', help='table with a gene column: genes never used as markers')
    b.add_argument('--groups', help='table cell_type, group: tissue groups')
    b.add_argument('--cpm-over', choices=['common', 'all'], default='common', help='default common')
    b.add_argument('--seed', type=int, default=0, help='seed of the cell subsample (default 0)')
    b.add_argument('--out', required=True, help='new directory for the reference (e.g. reference/)')
    b.add_argument('--summary', help='per-cell-type summary (default: reference_summary.tsv next to --out)')

    mc = cmd('metacells', _cmd_metacells, 'add metacells to a reference, in a new directory',
             'Build metacells (k-means on a latent space within each cell type) from the atlas cells of the samples '
             'and cell types of the reference, and save a copy of the reference with them to a new directory. The '
             'input reference is never modified.')
    mc.add_argument('--atlas', required=True, help='the .h5ad atlas the reference was built from')
    mc.add_argument('--reference', required=True, help='saved reference')
    mc.add_argument('--latent-key', required=True, help='obsm entry with the latent space')
    mc.add_argument('--cells-per-metacell', type=int, default=100, help='default 100')
    mc.add_argument('--maturity-key', help="obs column with a maturity per cell; metacells get its mean as "
                    "'maturity'")
    mc.add_argument('--cell-type-key', help='default: the one the reference was built with')
    mc.add_argument('--sample-key', help='default: the one the reference was built with')
    mc.add_argument('--layer', help='default: the one the reference was built with (checked as in '
                    'build-reference)')
    mc.add_argument('--allow-non-integer', action='store_true', default=None, help='as in build-reference '
                    '(default: as the reference was built, when the layer is the same)')
    mc.add_argument('--seed', type=int, default=0, help='seed of the k-means (default 0)')
    mc.add_argument('--out', required=True, help='new directory (e.g. reference_mc/)')

    pb = cmd('prepare-bulk', _cmd_prepare_bulk, "map a bulk table to the reference's genes",
             'Read a bulk table (an ID column, then samples), map probes to genes with --gene-map, sum duplicated '
             'genes and write it as parquet, with a one-row overlap report. Values are kept as they are; negative '
             'values and samples that are all zero over the shared genes are bad input, and values that look '
             'log-transformed warn.')
    pb.add_argument('--counts', required=True, help='bulk table (CSV/TSV, optionally .gz)')
    pb.add_argument('--reference', required=True, help='saved reference (only its genes are read)')
    pb.add_argument('--gene-map', help='table probe, gene')
    pb.add_argument('--min-overlap', type=float, default=0.5, help='minimum fraction of reference genes found in '
                    'the bulk (default 0.5)')
    pb.add_argument('--out', required=True, help='<bulk_id>.bulk.parquet (the bulk_id of the report comes from it)')
    pb.add_argument('--report', required=True, help='<bulk_id>.overlap.tsv')

    sm = cmd('simulate', _cmd_simulate, 'simulate a benchmark with known fractions',
             "profiles: mixtures of the reference's profiles. cells: pseudobulks of cells from held-out samples, "
             "with the reference without them saved inside the benchmark (use that one to deconvolve it).")
    sm.add_argument('--reference', required=True, help='saved reference')
    sm.add_argument('--kind', required=True, choices=['profiles', 'cells'])
    sm.add_argument('--n', type=int, default=20, help='number of mixtures (default 20)')
    sm.add_argument('--seed', type=int, default=0, help='default 0')
    sm.add_argument('--concentration', type=float, default=5.0, help='Dirichlet concentration (default 5)')
    sm.add_argument('--noise', type=float, default=0.0, help='profiles: sigma of a per-gene lognormal noise')
    sm.add_argument('--held-out-samples', help='cells: comma-separated samples left out of the reference '
                    '(default: the last sample)')
    sm.add_argument('--cells-per-mixture', type=int, default=3000, help='cells: default 3000')
    sm.add_argument('--name', help='benchmark name (default simulated_profiles or simulated_cells)')
    sm.add_argument('--out', required=True, help='new directory (e.g. simulated_profiles/)')

    r = cmd('run', _cmd_run, 'run one method on one bulk',
            'Run a method on a bulk and write <out>.fractions.tsv, <out>.info.json, <out>.weights.parquet (metacell '
            'methods) and always <out>.status.json. A method that is not applicable (status skipped) or fails '
            '(status failed, also for an estimate that is not finite, non-negative and summing to 1 per sample) is '
            'recorded there and the command exits 0.')
    r.add_argument('--method', required=True, help='a name from deconv methods')
    r.add_argument('--params', help='JSON object of parameters, inline or a file (default {})')
    r.add_argument('--reference', required=True, help='saved reference')
    r.add_argument('--bulk', required=True, help='<bulk_id>.bulk.parquet, or a benchmark directory')
    r.add_argument('--seed', type=int, help="the method's seed, for the methods that have one (default: the "
                   "method's default, 0)")
    r.add_argument('--out', required=True, help='prefix of the outputs, exactly <bulk_id>.<method>')

    e = cmd('evaluate', _cmd_evaluate, "score every method's fractions on one benchmark",
            'Score the fractions of every method on one benchmark: a directory written by simulate (or '
            'Benchmark.save), or a user bulk with --truth and --kind. Ground-truth labels the reference lacks are '
            'bad input; a method whose metrics fail is recorded in the status file and the command exits 0.')
    e.add_argument('--benchmark', required=True, help='benchmark directory, or <bulk_id>.bulk.parquet')
    e.add_argument('--truth', help='user benchmark: ground-truth table')
    e.add_argument('--kind', choices=['truth', 'expected', 'pairs', 'order'], help='user benchmark: its kind')
    e.add_argument('--name', help='benchmark name (default: from benchmark.json, or the bulk file name)')
    e.add_argument('--reference', required=True, help='the reference these fractions were estimated with')
    e.add_argument('--fractions', required=True, nargs='+', help='<bulk_id>.<method>.fractions.tsv files, with '
                   'bulk_id the benchmark name')
    e.add_argument('--info', nargs='*', help='<bulk_id>.<method>.info.json and .weights.parquet files')
    e.add_argument('--out', required=True, help='<bulk_id>.metrics.tsv')
    e.add_argument('--status-out', help='default: <bulk_id>.evaluate_status.json next to --out')

    g = cmd('merge', _cmd_merge, 'merge per-task fractions, or per-benchmark metrics',
            'Fractions: --fractions, --status, --planned, --skipped → --out fractions.tsv and --status-out '
            'methods_status.tsv. Metrics: --metrics, --evaluate-status, --planned → --out metrics.tsv, --summary '
            'summary.tsv and --status-out evaluate_status.tsv.')
    g.add_argument('--fractions', nargs='*', help='<bulk_id>.<method>.fractions.tsv files')
    g.add_argument('--status', nargs='*', help='<bulk_id>.<method>.status.json files')
    g.add_argument('--planned', help='fractions: JSON list of {bulk_id, method} sent to run; metrics: JSON list '
                   'of the benchmarks to evaluate (names or {benchmark})')
    g.add_argument('--skipped', help='JSON list of {bulk_id, method, reason} dropped before run')
    g.add_argument('--metrics', nargs='*', help='<id>.metrics.tsv files')
    g.add_argument('--evaluate-status', nargs='*', help='<id>.evaluate_status.json files')
    g.add_argument('--summary', help='metrics: summary.tsv')
    g.add_argument('--out', required=True, help='fractions.tsv or metrics.tsv')
    g.add_argument('--status-out', required=True, help='methods_status.tsv or evaluate_status.tsv')

    pl = cmd('plot', _cmd_plot, 'draw root cross-sections of the fractions (Arabidopsis)',
             'One root cross-section panel per sample, per bulk and method: <out>/<bulk_id>/<method>.pdf and .png.')
    pl.add_argument('--fractions', required=True, help='fractions.tsv from merge')
    pl.add_argument('--out', required=True, help='directory (e.g. plots/)')
    pl.add_argument('--formats', nargs='+', default=['pdf', 'png'], help='default pdf png')
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except ImportError as e:
        _err(f"deconv {args.command}: error: {e}")
        return EXIT_ERROR
    except (ValueError, TypeError, OSError) as e:
        # bad input: BadInput and the library's ValueErrors, and any file that cannot be read or written (missing,
        # permissions, a directory instead of a file); the message names the file
        _err(f"deconv {args.command}: error: {e}")
        return EXIT_BAD_INPUT
    except Exception as e:          # noqa: BLE001 - a bug: say so, with the traceback
        _err(f"deconv {args.command}: unexpected error, please report it: {type(e).__name__}: "
             f"{' '.join(str(e).split())}")
        traceback.print_exc()
        return EXIT_ERROR


if __name__ == '__main__':
    sys.exit(main())
