# deconv

[![CI](https://github.com/maltenzo/deconv/actions/workflows/ci.yml/badge.svg)](https://github.com/maltenzo/deconv/actions/workflows/ci.yml)

Bulk deconvolution with a single-cell reference: estimates what fraction of the RNA of a bulk sample comes from each
cell type. It brings together, under a single interface, the methods we tested in the thesis (*Arabidopsis* root),
plus benchmarks to compare them.

## Install

```bash
git clone https://github.com/maltenzo/deconv && cd deconv
uv sync --all-extras          # or: pip install -e ".[atlas,plotting]"
uv run pytest                 # tests on a synthetic atlas (seconds)
```

From another project: `uv add "deconv @ git+https://github.com/maltenzo/deconv"` (or `--editable` with a local copy).

There is also a container image with everything, R and BayesPrism included (see [container/](container/README.md)):

```bash
apptainer exec docker://ghcr.io/maltenzo/deconv:0.2.0 deconv --version
```

## Usage in 5 lines

```python
from deconv import Reference, methods, evaluation

ref = Reference.from_anndata(adata, cell_type_key='celltype_fine', sample_key='sample', keep_cells=True)
est = methods.NNLS().estimate(ref, bulk)     # bulk: genes × samples → cell types × samples (RNA fraction)
res = evaluation.compare(methods.catalog(), benchmarks, ref)
res.summary()                                 # main metric of each benchmark, methods in rows
```

## The pieces

### `Reference`

Stores the counts summed per (sample, cell type). Everything else is computed from there: the CPM profile per cell
type, the mean UMIs per cell, the between-sample variance and the markers. Each method restricts it to the genes it
shares with the bulk on its own.

| Constructor | From |
|---|---|
| `Reference.from_anndata(adata, cell_type_key, sample_key, layer='counts')` | an AnnData with raw counts (a sample is checked as in the command line: negative values raise, non-integer values warn) |
| `Reference.from_counts(X, genes, cell_types, samples)` | a cells × genes matrix |
| `Reference.from_table(table)` | a (sample, cell_type) × genes table with an `n_cells` column |

Optional, depending on the method:

- `cells=Cells(...)`: per-cell counts. Used by Bisque and BayesPrism. With `keep_cells=True` they are stored at
  construction.
- `metacells=Metacells(meta, cpm)`: groups of ~100 cells. Used by the graph methods. Built with
  `Metacells.build(X, genes, cell_types, latent)`. If `meta` has a `maturity` column, the maturity of the bulk can be
  read.
- `exclude`: genes never used as markers (for example, those induced by protoplasting).
- `groups`: cell type → tissue group, to summarise results.

`ref.with_samples([...])` builds a reference without the test samples; `ref.replace(metacells=...)` returns a copy
with some attribute changed.

### Saving and loading a reference

A reference is built once and reused by every method, so it can be written to a directory and read back:

```python
ref.save('reference/')                        # refuses a non-empty directory; overwrite=True replaces a saved one
ref = Reference.load('reference/')            # gives exactly the same estimates as the saved reference
```

`save(path, overwrite=False, provenance=None)` writes:

| File | Contents |
|---|---|
| `by_sample.parquet` | One row per (sample, cell type): columns `sample`, `cell_type`, `n_cells`, then one float64 column per gene, in the reference's gene order. |
| `umis.parquet` | `cell_type`, `umis`: total UMIs of each cell type over all the atlas genes. It drives `cpm_over='all'` and `composition`; it is saved because a restricted reference keeps the value over all genes. |
| `cells/` | Only with cells. `X.npz`: cells × genes counts (`scipy.sparse.save_npz`, compressed); `cells.parquet`: `cell_type`, `sample`, one row per cell; `genes.parquet`: `gene`, the column order of `X`. |
| `metacells/` | Only with metacells. `meta.parquet`: `metacell` (the row label), then the columns of `metacells.meta` (`cell_type`, `n_cells`, `z0`…`zk`, optionally `maturity`); `cpm.parquet`: `metacell`, then one float64 column per gene. |
| `metadata.json` | See below. Written last, so an interrupted write leaves a directory that does not load. |

`metadata.json` fields: `format_version` (integer), `deconv_version`, `min_cells`, `cpm_over`, `exclude` (sorted list),
`groups` (map, or `null`), `samples` (list), `n_samples`, `cell_types` (those with at least `min_cells` cells),
`has_cells`, `has_metacells` and `provenance` (the dict passed to `save`, e.g. the parameters used to build the
reference; `{}` by default). The pipeline can read it without loading the reference.

Gene names, sample and cell-type labels, `exclude`, `groups` and the column names of `metacells.meta` must be
strings; genes cannot be called `sample`, `cell_type` or `n_cells`, nor metacells' genes and columns `metacell`.
`save` checks this, and builds every table in memory, before it touches the directory: a refused save leaves a
previously saved reference as it was. Names that look like numbers (`0001`, `1e5`, `NA`) are kept as they are.

**Overwriting.** `overwrite=True` removes only what `save` writes (the files above, and inside `cells/` and
`metacells/` only their own files); anything else at the top of the directory is left alone. It refuses, before
deleting anything, a directory that has no `metadata.json` and holds other entries, or whose `cells/` or
`metacells/` holds something `save` did not write. Symlinks are never followed: a symlinked entry is removed as a
link, and with `overwrite=True` a `path` that is itself a symlink (as Nextflow stages inputs) is refused, so a task
never rewrites another task's output; save to a new directory instead. (With `overwrite=False` an empty directory
behind a symlink is written to, like any empty directory.) A directory left by a save that failed halfway (reference files but
no `metadata.json`) can be overwritten; so can a directory of other files that happen to have only those names. Not saved: the index names of `metacells.meta`/`cpm`, the name of the
`n_cells` series and the caches (`_incidence`, memoised profiles).

**Format version.** `format_version` is 1. It goes up whenever a change would make older versions of `deconv`
misread a saved reference. `load` reads its own version and older ones and refuses newer ones (upgrade `deconv`), as
well as directories with missing files or fields.

### Methods (`deconv.methods`)

All have `estimate(ref, bulk)` and return RNA fractions (cell types × samples). After running, `method.info_` holds
whatever each method exposes: weights, factors, edges, iterations.

| Method | What it does | Needs | Thesis origin |
|---|---|---|---|
| `NNLS(genes='markers'\|'expressed')` | NNLS with each gene divided by its mean | — | 27, 29 |
| `DWLS()` | least squares with weights 1/(S·x)², capped for stability | — | 29 |
| `MuSiC()` | NNLS weighted by the between-sample variance of the reference | (advice) ≥ 2 reference samples | 29 |
| `Bisque(transform=True)` | maps each bulk gene to the scale of the reference; sum-to-one NNLS | `cells`; ≥ 2 reference and ≥ 2 bulk samples (with `transform=True`) | 31 |
| `DeMixSC(discrepant=...)` | down-weights genes that are discrepant between platforms | discrepant genes (`discrepant_genes(a, b)`) | 31 |
| `GeneFactor(base=..., learn_on=...)` | learns one factor per gene and applies it before another method | (advice) ≥ 2 samples from the same platform; plus whatever `base` needs | 37 |
| `MetacellGraph(lam=1, genes='markers'\|'variable')` | one weight per metacell, smoothed with the kNN Laplacian. To read maturity, `genes='variable'` (see below) | `metacells` | 32, 34, 36 |
| `ConfusablePairs(gamma=1)` | shrinks the split within pairs of cell types that NNLS confuses | — | 35 |
| `NeighborSamples(mu=1, level='cell_types'\|'metacells')` | all samples together, neighbours alike (the idea behind CARD) | an order or graph between samples | 33 (test 4) |
| `BayesPrism(command=[...], rlib=...)` | the original R package, through a subprocess | `cells`; R with BayesPrism | 29, 30 |

`methods.catalog()` returns the methods with the thesis configuration. `methods.read_maturity(weights, maturity)`
reads the maturity of each sample from the metacell weights.

**To read maturity, use `MetacellGraph(genes='variable')`**: the 3000 genes that vary most within each cell type
across its metacells (`genes.variable_within_types`). Cell-type markers barely change with maturity: on Brady the
Spearman rises from 0.815 to 0.941 and the plateau of the young sections disappears; on the simulated control the
error drops. It is not the default because it worsens the cell-type estimate on one benchmark (GSE7636: 0.16 → 0.59).
Thesis experiments 20 to 22, branch `programas-genes`.

#### Methods by name and their requirements

Every method of `catalog()` (and `bayesprism`) is registered by name with what it needs to run:

```python
m = methods.by_name('metacells_l1', k=15)          # MetacellGraph(lam=1, k=15); unknown names or parameters raise
methods.requirements('bisque')                      # Requirements(cells=True, metacells=False,
                                                    #   min_reference_samples=2, min_bulk_samples=2,
                                                    #   min_cell_types=2, ...)
methods.unmet('bisque', ref, bulk)                  # [] if it can run, otherwise the reasons
```

| Name | Class | Needs to run | Metacell weights in `info_` |
|---|---|---|---|
| `nnls_expressed`, `music`, `demixsc_unadjusted` | `NNLS`, `MuSiC`, `DeMixSC` | — | no |
| `nnls_markers`, `dwls`, `gene_factor`, `confusable_pairs` | `NNLS`, `DWLS`, `GeneFactor`, `ConfusablePairs` | ≥ 2 cell types (marker genes) | no |
| `bisque` | `Bisque` | `cells`; ≥ 2 cell types; ≥ 2 reference samples and ≥ 2 bulk samples (only with `transform=True`, the default) | no |
| `metacells_l0`, `metacells_l1` | `MetacellGraph` | `metacells`; ≥ 2 cell types | yes |
| `bayesprism` (not in `catalog()` by default) | `BayesPrism` | `cells`; `Rscript` with the BayesPrism R package | no |

A method on marker genes (`genes='markers'`, the default of most) needs at least 2 cell types in the reference,
because markers are chosen by comparing each cell type with the others; with another selection (`'expressed'`,
`'all'`, or `'variable'` for the metacell methods) it needs only one (`min_cell_types` follows `genes`, and for
`gene_factor` also its `base`). These are the hard requirements, the ones the methods check: a method whose requirements are met runs, and one
whose requirements are not met raises `methods.NotApplicable` (a `ValueError`). The "Needs" column of the table
above also lists advice: MuSiC and GeneFactor run on one sample, but work as intended with several.

`gene_factor` takes its `base` method by registry name (`methods.by_name('gene_factor', base='bisque')`, or
`"base": "bisque"` in a JSON params file) or as a `Method`, and adds the requirements of that method. Its `learn_on`
(a bulk to learn the factor on) is a DataFrame, so it can only be set from Python.

### Command line

Installing the package adds a `deconv` command (also `python -m deconv`). Each subcommand does one task, reading
and writing files, so that a pipeline can run one per step (it is what
[EDITH](https://github.com/maltenzo/EDITH) does). `deconv --help` and `deconv <command> --help` list every option.

```bash
deconv validate --samplesheet samplesheet.csv --reference atlas.h5ad --keys keys.json \
    --out samplesheet.validated.csv --manifest input_manifest.json
deconv build-reference --atlas atlas.h5ad --cell-type-key celltype --sample-key sample --layer counts \
    --cells-per-type 300 --seed 0 --out reference/             # also writes reference_summary.tsv
deconv metacells --atlas atlas.h5ad --reference reference/ --latent-key X_scVI --seed 0 --out reference_mc/
deconv prepare-bulk --counts wt.tsv --reference reference/ --min-overlap 0.5 \
    --out wt.bulk.parquet --report wt.overlap.tsv
deconv simulate --reference reference/ --kind profiles --n 20 --seed 0 --out simulated_profiles/
deconv run --method nnls_markers --params '{}' --reference reference/ --bulk wt.bulk.parquet --out wt.nnls_markers
deconv evaluate --benchmark simulated_profiles/ --reference reference/ \
    --fractions simulated_profiles.*.fractions.tsv --out simulated_profiles.metrics.tsv
deconv merge --fractions *.fractions.tsv --status *.status.json --planned planned.json --skipped skipped.json \
    --out fractions.tsv --status-out methods_status.tsv
deconv merge --metrics *.metrics.tsv --evaluate-status *.evaluate_status.json \
    --out metrics.tsv --summary summary.tsv --status-out evaluate_status.tsv
deconv plot --fractions fractions.tsv --out plots/
deconv methods [--json]       # the methods and what they need (below)
deconv --version
```

**Exit codes**, the same for every subcommand:

| Code | Meaning |
|---|---|
| 0 | done |
| 1 | an optional dependency is missing (anndata for `.h5ad` files, matplotlib for `plot`), or an unexpected error: a bug, reported as "unexpected error, please report it" with its traceback |
| 2 | bad input: a missing or unreadable file (permissions, a directory instead of a file), a missing column, a wrong format, negative or all-zero bulk values, an atlas counts layer that is not counts (negative or log-normalised values), a ground-truth label the reference lacks, no shared genes, an unknown method or parameter, an output that would overwrite something. The message says what to fix and names the file. (Errors the library raises as `ValueError` count as bad input.) |
| 3 | the method is not applicable to this input (it needs cells, metacells, more samples, more cell types…) |
| 4 | the method failed while running |

`run` never exits 3 or 4: it records them in its status file (`skipped` or `failed`) and exits 0, so that one
method failing on one bulk does not stop the others. `evaluate` also exits 0 when the metrics of some methods fail,
and lists them in its status file. Everything that involves randomness takes `--seed` (default 0); the same seed
gives the same files. Every output that records parameters keeps them in `provenance`. Output files go to the
folders given, which are created if needed; commands that write a directory (`build-reference`, `metacells`,
`simulate`) need a new or empty one. Per-task files are named `<bulk_id>.<method>.<what>`, and `evaluate` and
`merge` take the bulk and the method from those names.

**Files.** Tables written by people (samplesheet, ground truth, gene maps, groups) are CSV (`.csv`) or TSV (`.tsv`,
`.txt`), optionally `.gz`, UTF-8 with a header row; every cell is read as a string, so IDs such as `0001` are kept.
Result tables are TSV with a header and no index column; floats are written exactly (shortest round-trip form),
`NaN` for missing and `true`/`false` for booleans. Bulks between steps are parquet with a `gene` column then one
column per sample. A counts table has the gene (or probe) IDs in its first column, whatever its name, and one column
of numbers per sample, linear (counts, TPM or non-log intensities): missing and negative values are refused, a
sample that sums to 0 is refused, and values that look log-transformed (all ≤ 30, some not integers) warn.

**The atlas** is an `.h5ad` with the raw counts of each cell in a layer (`--layer`, `counts_layer` in the keys
file), or in `.X`. Many atlases keep log-normalised values in `.X` and the counts in a layer, and a reference built
from log values gives wrong estimates, so `validate`, `build-reference` and `metacells` check a sample of the
chosen matrix without loading it (one read: the first 100,000 stored values of a sparse layer, CSR or CSC, or the
first 1,000 rows of a dense one):

- negative or non-finite values are bad input (exit 2), always;
- non-integer values whose sampled maximum is ≤ 30 look log-normalised and are bad input (exit 2): the message
  names the layer and says to give the raw-counts one. `--allow-non-integer` (`allow_non_integer: true` in the keys
  file of `validate`) turns this into a warning, for the ambient-corrected counts of a shallow atlas;
- other non-integer values only warn: ambient-corrected counts (SoupX `adjustCounts` with `roundToInt=FALSE`,
  DecontX) are legitimately non-integer.

The sample is a check, not a proof: a layer whose first values are counts and the rest are not is not caught.

#### `validate`

Checks the inputs before any heavy work: every counts table can be read (unique sample names, numbers only, the
values policy of "Files" above); each
ground truth has the columns of its `benchmark_kind` and matches its bulk's samples; its labels exist (a `truth`
cell type must be an atlas cell type, an `expected` group one of `--groups`; a typo stops with the closest
spellings, and cell types with fewer than `--min-cells` cells only warn); each platform listed in
`--platform-annotations` has an annotation with columns `probe` and `gene`; no `bulk_id` is `simulated_profiles`
or `simulated_cells`; and the atlas has the counts layer, the obs columns and `obsm[latent_key]`. An obs key column
that does not look like labels (numeric, with missing values, or with more than 1,000 values) warns; so do
`build-reference` and `metacells`. Only the atlas metadata is read, and a sample of its counts layer, checked as
in "The atlas" above. The samplesheet written to `--out`
has the six columns, the optional ones added empty when missing.

| Option | |
|---|---|
| `--samplesheet` | columns `bulk_id`, `counts`, and optionally `platform`, `gene_id_type`, `benchmark_kind`, `truth` |
| `--reference` | the `.h5ad` atlas |
| `--keys` | JSON: `cell_type_key`, `sample_key`, `counts_layer` (required: a layer name, or `null` for `.X`), optionally `latent_key`, `maturity_key` and `allow_non_integer` (`true` or `false`, default `false`: as `--allow-non-integer` of `build-reference`) |
| `--groups` | optional table `cell_type`, `group` |
| `--platform-annotations` | optional table `platform`, `annotation` (path of a `probe`, `gene` table) |
| `--min-cells` | default 200; only for the warning above |
| `--base-dir` | what relative paths are relative to (default: the samplesheet's directory; annotations: the directory of `--platform-annotations`) |
| `--out` | the samplesheet with absolute paths |
| `--manifest` | JSON: `files` (each input with `role`, `path`, `size`, `sha256`), `bulks` (per `bulk_id`: `n_genes`, `n_rows`, `n_samples`, `samples`, `platform`, `gene_map`) and `provenance` |

#### `build-reference`

Sums the counts of the atlas per (sample, cell type) and saves the reference with `Reference.save` to `--out`
(which must not exist or be empty), plus `reference_summary.tsv` (next to `--out`, or `--summary`): one row per
cell type with `cell_type`, `n_cells`, `n_samples`, `rna_fraction` (share of the atlas's UMIs) and `kept`
(`true` if it has at least `--min-cells` cells). Options: `--atlas`, `--cell-type-key`, `--sample-key`, `--layer`
(default `counts`; `X` for `.X`; checked as in "The atlas" above), `--allow-non-integer` (accept log-like
non-integer values with a warning; recorded as `allow_non_integer` in `provenance`), `--min-cells` (200), `--cells-per-type` (cells kept per type for the methods that
need cells, drawn with `--seed`; 0, the default, keeps none), `--exclude-genes` (table with a `gene` column: never
markers), `--groups` (table `cell_type`, `group`), `--cpm-over` (`common` or `all`), `--seed`. The parameters go to
`provenance` in `metadata.json`.

#### `metacells`

Builds metacells from the atlas cells of the reference's samples and kept cell types (k-means on
`obsm[--latent-key]` within each cell type, `--cells-per-metacell` 100, `--seed`), and saves a copy of the reference
with them to a **new** directory `--out`, which must be outside the input reference (also through a link: a staged
input is compared by its target); the input reference is never written to. With `--maturity-key` (an obs
column) each metacell gets the mean maturity of its cells. The atlas keys and layer default to those the reference
was built with, and so does `--allow-non-integer` when the layer is the same; the layer is checked as in "The
atlas" above. The atlas must give the same cells per (sample, cell type) as the reference. The reference's
`provenance` is kept, with these parameters added under `metacells` (`allow_non_integer` among them).

#### `prepare-bulk`

Maps the IDs of `--counts` to genes through `--gene-map` (table `probe`, `gene`; probes not in it are dropped, a probe
listed with several genes counts for each), sums duplicated genes, keeps the values as they are and writes `--out`
(`<bulk_id>.bulk.parquet`, every mapped gene). `--report` is a one-row TSV: `bulk_id` (taken from `--out`),
`n_genes_input`, `n_genes_mapped`, `n_genes_shared`, `fraction_of_reference` and `n_samples`. With no shared gene, or
below `--min-overlap` (default 0.5) of the reference's genes, it writes the report but not the bulk, and exits 2. So
it does for a sample that is all zero over the shared genes (no method can estimate it) and for negative values.

#### `simulate`

`--kind profiles` mixes the reference's profiles (`profile_mixtures`, with `--noise`); `--kind cells` makes
pseudobulks of cells from `--held-out-samples` (comma-separated, default the last sample; `cell_mixtures`, with
`--cells-per-mixture` 3000), which needs a reference with cells. Both take `--n` (20), `--concentration` (5) and
`--seed`, and write a benchmark directory with `Benchmark.save` (`bulk.parquet`, `truth.tsv`, `benchmark.json` with
the parameters in `provenance`). The `cells` benchmark includes `reference/`, the reference without the held-out
samples: deconvolve it with that one. The name is `simulated_profiles` or `simulated_cells` (`--name` to change it).

#### `run`

Runs `--method` (a name from `deconv methods`) with `--params` (a JSON object, inline or the path of a file; default
`{}`) on `--bulk` (a `.bulk.parquet`, or a benchmark directory) and `--reference`. `--seed` sets the seed of the
methods that have one. It writes, with `--out` as prefix, which must be exactly `<bulk_id>.<method>` (the bulk_id
is taken from it):

| File | |
|---|---|
| `<out>.fractions.tsv` | `cell_type`, then one column per sample; each sample sums to 1 (RNA fractions) |
| `<out>.info.json` | `bulk_id`, `method`, `class`, `params` (every parameter, as used), `n_genes`, `n_genes_shared`, `samples`, `deconv_version`, `run_time_s`, `weights_file`, `info` (the JSON-serialisable part of `info_`; small tables as nested objects) and `info_left_out` |
| `<out>.weights.parquet` | metacell methods only: `metacell`, then one column per sample |
| `<out>.status.json` | always: `bulk_id`, `method`, `status` (`ok`, `skipped` or `failed`), `message` (one line), `exit_code` (0, 3 or 4) and, when failed, `traceback` |

A method whose requirements (`methods.unmet`) are not met, or that raises `NotApplicable`, is `skipped`; one that
raises anything else is `failed` (a missing `Rscript` too), and so is one whose estimate is not a set of RNA
fractions (not finite, negative, or a sample not summing to 1). Then only the status file is written, and `run`
exits 0.
An unknown method or parameter, or a bulk sharing no gene with the reference, is bad input (exit 2).

#### `evaluate`

Scores the fractions of every method on one benchmark: `--benchmark` is a directory from `simulate` (loaded with
`load_reference=False`), or a user bulk (`.bulk.parquet`) with `--truth` and `--kind`. `--reference` is the
reference the fractions were estimated with, which gives `groups` and the metacells' maturity. `--fractions` takes
the `<bulk_id>.<method>.fractions.tsv` files and `--info` the `.info.json` and `.weights.parquet` files (the
weights are needed for `order` with metacell maturity); their bulk_id must be the benchmark's name. Ground-truth
labels the reference lacks stop it (exit 2); a fractions file that cannot be read is a metric failure of that
method.
It writes `--out`, long: `benchmark`, `kind`, `method`, `sample` (a sample, pair or series), `metric`, `value`
(booleans as 1 and 0; the text readout name of `order` is left out), and `--status-out` (default
`<bulk_id>.evaluate_status.json`): `benchmark`, `kind`, `scored` (methods) and `failed` (a list of `method`,
`message`).

#### `merge`

Fractions: `--fractions`, `--status`, `--planned` (JSON list of `{"bulk_id", "method"}` sent to `run`) and
`--skipped` (JSON list of `{"bulk_id", "method", "reason"}` dropped before) → `--out` (`bulk_id`, `sample`, `method`,
`cell_type`, `fraction`) and `--status-out` (`bulk_id`, `method`, `status`, `reason`; a planned pair without a status
file is `failed`, "task killed before writing a status"; a pair not in `--planned` is included with a warning; the
reason is empty for `ok` rows). Status files are keyed by their name, `<bulk_id>.<method>.status.json`, which must
match their content. Metrics: `--metrics`, `--evaluate-status` and `--planned` (JSON list of the benchmarks to
evaluate, as names or `{"benchmark": name}`) → `--out` (the metrics, concatenated), `--summary` (the main metric of
each benchmark, methods in rows, as `Results.summary()`; a method whose metrics all failed is not in it) and
`--status-out` (`benchmark`, `method`, `message`; a planned benchmark without a status file gets one row with an
empty `method`: not evaluated, because no method produced fractions for it or its task was killed). Rows are sorted
by bulk (or benchmark) and method.

#### `plot`

One root cross-section per sample for each bulk and method of a merged `fractions.tsv`:
`<out>/<bulk_id>/<method>.pdf` and `.png` (`--formats`). Needs matplotlib; the labels must be those of the
*Arabidopsis* atlas (see "Plotting").

#### `methods`

```bash
deconv methods            # table of the methods and what they need
deconv methods --json     # the same, machine-readable, with default parameters
```

```json
{
  "format_version": 1,
  "deconv_version": "0.2.0",
  "methods": {
    "metacells_l1": {
      "class": "MetacellGraph",
      "description": "One weight per metacell, smoothed over the kNN graph of metacells",
      "in_default_catalog": true,
      "requires": {"cells": false, "metacells": true, "min_reference_samples": 1, "min_bulk_samples": 1,
                   "min_cell_types": 2, "python_extras": [], "external": []},
      "returns_metacell_weights": true,
      "default_params": {"lam": 1, "genes": "markers", "k": 10, "tol": 1e-07, "max_iter": 20000,
                         "n_variable": 3000},
      "notes": ""
    }
  }
}
```

`methods` is keyed by name, in catalog order. A method can run on a reference and a bulk when: `requires.cells`
implies the reference has cells, `requires.metacells` implies it has metacells, the reference has at least
`min_reference_samples` samples, at least `min_cell_types` cell types, and the bulk at least `min_bulk_samples`
columns (for a saved reference, `has_cells`, `has_metacells`, `n_samples` and `cell_types` in its `metadata.json`). `python_extras` are extras of this package
(`pip install "deconv[extra]"`) and `external` are programs outside Python. The requirements are those of the
default parameters. A method can also find, once running, that the input does not suit it (no marker gene among the
shared genes, DWLS with fewer than 2 genes): it raises `NotApplicable` and `run` records it as skipped.

### Evaluation (`deconv.evaluation`)

A `Benchmark` is a bulk plus what is known about it. There are four kinds:

| Kind | What is known | Main metric |
|---|---|---|
| `truth` | the composition of each sample | RMSE (plus Pearson, error per cell type) |
| `expected` | which tissue should dominate (FACS) | fraction in the expected group |
| `pairs` | two conditions that should not change the composition | sum of \|differences\| (ideally ≈ 0) |
| `order` | the order of the samples (sections) | Spearman of the maturity readout |

Simulated benchmarks with known truth:

- `profile_mixtures(ref)`: mixtures of the profiles. The best case.
- `cell_mixtures(ref, test_samples)`: pseudobulk of cells from samples left out of the reference.
- `maturity_sections(ref)`: the positive control for reading maturity, with halves of the metacells.

`compare(methods, benchmarks, ref)` runs everything and returns `Results`. There, `.by_sample` is the long table and
`.summary()` the short one. A method that fails on a benchmark goes to `.errors` and does not stop the comparison.

### Saving and loading a benchmark

A benchmark can be written to a directory and read back, and the ground truth of a real bulk can be read from a
table written by hand:

```python
bench.save('simulated_cells/')                      # same overwrite rules as Reference.save
bench = Benchmark.load('simulated_cells/')          # gives exactly the same metrics
bench = Benchmark.from_files('facs', 'facs.bulk.parquet', 'facs_expected.tsv', kind='expected')
truth = evaluation.read_ground_truth('truth_b.tsv', 'truth')   # just the table, as `Benchmark` stores it
```

`save(path, overwrite=False, provenance=None, reference_provenance=None)` writes:

| File | Contents |
|---|---|
| `bulk.parquet` | A `gene` column, then one column per sample, with the bulk's exact values. Plain numpy dtypes (float, int) are kept; a nullable pandas dtype comes back as numpy (an `Int64` column with NA as float64 with NaN). |
| `<kind>.tsv` | The ground truth in the long format of its kind (`truth.tsv`, `expected.tsv`, `pairs.tsv` or `order.tsv`; see below). |
| `true_maturity.tsv` | Only if `true_maturity` is set (`maturity_sections`): `sample`, `maturity`. |
| `reference/` | Only if the benchmark has its own reference (`cell_mixtures`, `maturity_sections`): written by `Reference.save`, with `reference_provenance` as its provenance. |
| `benchmark.json` | `format_version` (integer, now 1), `deconv_version`, `name`, `kind`, `notes`, `ground_truth` (the file name), `samples`, `n_genes`, `has_reference`, `has_true_maturity`, `extra` and `provenance` (the dict passed to `save`, e.g. the simulation's seed and parameters; `{}` by default). Written last. |

**Ground-truth tables.** Tab-separated, with a header row, one row per fact (long format). `read_ground_truth` and
`from_files` also read comma-separated `.csv` files, and either compressed as `.gz`. Columns other than these are
ignored, so a table can carry comments. Every value is read as a string and kept as written (`0001`, `1.0` and `NA`
are labels, not numbers), except `fraction` and `position`. Rows and keys keep the order of their first appearance.

| Kind | Columns | Meaning |
|---|---|---|
| `truth` | `sample`, `cell_type`, `fraction` | RNA fraction of each cell type in each sample. A (sample, cell type) that is not listed is 0. |
| `expected` | `sample`, `group` | tissue group that should dominate the sample; one row per group if there are several. |
| `pairs` | `pair`, `condition`, `sample` | samples of the same material under conditions `A` and `B`, which should not change the composition. |
| `order` | `series`, `position`, `sample` | samples of a series in order: sorted by `position` (a number; 1 = youngest), only the order counts. |

For example, with tabs between the columns (`truth.tsv`, then `expected.tsv`, `pairs.tsv` and `order.tsv`):

```
sample	cell_type	fraction
wt_1	Cortex	0.7
wt_1	Stele	0.3
wt_2	Stele	1
```

```
sample	group
facs_scr	endodermis
facs_wox5	meristem
facs_wox5	columella
```

```
pair	condition	sample
root_1	A	whole_1
root_1	B	protoplasts_1
```

```
series	position	sample
root_1	1	tip_0-1mm
root_1	2	tip_1-2mm
root_1	3	tip_2-3mm
```

Every sample of the bulk must have rows in a `truth` or `expected` table, and every sample in a `pairs` or `order`
table must be in the bulk; `from_files`, `save` and `load` check this. Repeated rows (the same sample and cell type,
the same sample in a pair or series, two samples at the same position) are refused, and so are empty labels and
fractions that are negative or not numbers (`1_0` included), and a `truth` sample whose fractions are all 0. Spaces
around a header are ignored, but labels are kept exactly as written, spaces included, since they must match the
bulk and the reference; error messages quote them. Blank rows (such as `,,,` left by a spreadsheet) are skipped.
Files must be UTF-8 (in Excel, "CSV UTF-8"). `expected`, `pairs` and `order` need `groups` in the reference to be
scored.

`bench.check_against(ref)` checks the ground truth against a reference (the benchmark's own, if it has one): a
`truth` cell type with a non-zero fraction, or an `expected` group, that the reference does not have raises an error
naming the closest spellings (`'Cortex' (did you mean 'cortex'?)`); the metrics would otherwise drop it silently. A
label the reference drops for having fewer than `min_cells` cells only warns. `compare` runs this check first.

`from_files(name, bulk, ground_truth, kind, reference=None, notes='')` takes the bulk as a DataFrame or a parquet
file (with a `gene` column, or with the genes as the pandas index, as `bulk.to_parquet` writes it).
`bench.ground_truth_table()` gives the long table `save` writes, a starting point to write one by hand.

Labels (genes, samples, cell types, groups, pairs, series) must be strings, and `extra` and `provenance` must be
JSON-serialisable; `save` checks this, and that the ground truth matches the bulk, before it touches the directory.
After a round trip, `expected` holds lists (a set is saved sorted), `pairs` tuples of two lists, `order` lists,
`truth` float64 values, and `extra` what JSON gives back (tuples become lists). Index names are not saved.

**Overwriting** follows the rules of `Reference.save`: `overwrite=True` removes only what `save` writes (and inside
`reference/` only a saved reference), refuses before deleting anything a directory that does not look like a saved
benchmark, removes symlinked entries as links, and with `overwrite=True` refuses a `path` that is itself a symlink.
`load(path, load_reference=True)` refuses newer format versions and directories with missing files or fields;
`load_reference=False` leaves `reference` as `None`, so saving that benchmark again writes it without `reference/`.

### Plotting (`deconv.plotting`)

A schematic cross-section of the *Arabidopsis* root, with each tissue coloured by a value (deconvolution fractions,
log2FC, expression). Needs matplotlib: `pip install "deconv[plotting]"`.

```python
from deconv import plotting

est = methods.NNLS().estimate(ref, bulk)
plotting.from_estimate(est)                                      # one section per sample, shared scale
plotting.root_section({"Cortex": 0.8, "Endodermis": 0.3}, absent=["Xylem Pole Pericycle"])
plotting.panels({"WT": dict_wt, "mutant": dict_mut}, colorbar_label="signal")
```

Keys are the atlas labels (`celltype_fine`). `absent` marks tissues that do not exist in the sample (drawn dashed).
It is a schematic, not to scale.

### Toy data (`deconv.synthetic`)

`synthetic.reference()` builds a made-up atlas with the 12 root cell types and `synthetic.mixtures(ref)` a bulk with
known fractions. They are useful to try the package without data and are the basis of the notebooks.
`synthetic.atlas()` gives the same cells as an AnnData (counts in `layers['counts']`, obs `cell_type`, `sample` and
`maturity`, a latent space in `obsm['X_latent']`), to try the command line: `synthetic.atlas().write_h5ad(path)`.

## Examples

`examples/notebooks/` has three notebooks with made-up data, runnable without downloading anything
(`uv sync --group examples && uv run jupyter lab`):

1. `01_quickstart`: from a bulk to the per-cell-type fractions, step by step.
2. `02_compare_methods`: benchmarks, `compare`, and how to add your own method.
3. `03_root_section`: drawing results on the root cross-section.

## Validation against the thesis

The methods were validated against the thesis numbers (*Arabidopsis* root, atlas of Shahan et al. 2022): they match
exactly or within 0.0005, except Bisque, where the package fixes the conversion to RNA fraction. The validation
scripts use data that are not in this repository.

## Adding a method

```python
from deconv.methods import PerSample

class MyMethod(PerSample):
    name = 'my_method'
    genes = 'markers'                     # or 'expressed', 'all', or a list

    def _estimate_one(self, ref, b, genes):   # ref already restricted to the bulk; b = CPM of one sample on `genes`
        S = ref.cpm[genes].T.to_numpy()       # genes × cell types
        ...
        return fractions                      # array in the order of ref.cell_types
```

If the method needs all samples together, subclass `Method` and define `_estimate(ref, B, genes)`, which returns
cell types × samples.

## Licence

MIT. See `LICENSE`.
