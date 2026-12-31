# Changelog

## 0.2.0 — 2026-12-31

A command line with one subcommand per pipeline step, saved references and benchmarks, a registry of methods, and a
published container image.

### Added

- `Reference.save(path)` and `Reference.load(path)`: a reference as a directory of parquet tables, sparse cells and
  `metadata.json`, with a format version checked on load. A loaded reference gives exactly the same estimates. The
  format is described in the README.
- Method registry: `methods.by_name(name, **params)` builds a method of the catalog by name (an unknown name or
  parameter raises an error listing the valid ones); `methods.requirements(name)` says what it needs to run (cells,
  metacells, minimum reference and bulk samples, minimum cell types — 2 for a method on marker genes —, extras,
  external programs) and `methods.unmet(name, ref, bulk)`
  whether a reference and a bulk meet it. `methods.names()`, `methods.spec(name)` and `methods.describe()` list them.
- `GeneFactor`'s `base` can be given by registry name (`base='bisque'`, also in JSON params); its requirements
  include those of the `base` method.
- `methods.NotApplicable`, a `ValueError` raised when a method cannot run on its input (Bisque or BayesPrism
  without cells, a metacell method without metacells, Bisque with fewer than 2 reference or bulk samples).
- A `deconv` command (also `python -m deconv`) with one subcommand, `deconv methods [--json]`, which lists the
  methods and their requirements.
- `Benchmark.save(path)` and `Benchmark.load(path)` for the four kinds: the bulk as parquet, the ground truth as a
  long TSV (`truth.tsv`, `expected.tsv`, `pairs.tsv` or `order.tsv`), the benchmark's own reference if it has one,
  and `benchmark.json` with a format version checked on load. A loaded benchmark gives exactly the same metrics.
- `Benchmark.from_files(name, bulk, ground_truth, kind)` and `evaluation.read_ground_truth(path, kind)`: read the
  ground truth of a real bulk from a table written by hand, in the same long format, and check it against the bulk.
  `Benchmark.ground_truth_table()` gives that table. Formats in the README, "Saving and loading a benchmark".
- `Benchmark.check_against(ref)`: a `truth` cell type or `expected` group that the reference does not have raises
  an error with the closest spellings, instead of being dropped silently by the metrics.
- The `deconv` command has the subcommands of a pipeline, one per step, each reading and writing files:
  `validate`, `build-reference`, `metacells`, `prepare-bulk`, `simulate`, `run`, `evaluate`, `merge` and `plot`
  (plus `--version`). Exit codes: 0 done, 1 missing optional dependency or unexpected error (a bug, with its
  traceback), 2 bad input (including a file that cannot be read), 3 method not applicable, 4 method failed; `run`
  records 3 and 4 in its status file and exits 0 (an estimate that is not finite, non-negative and summing to 1 per
  sample is recorded as failed), and `evaluate` records the methods whose metrics failed and exits 0. `merge`
  records the planned pairs, and the planned benchmarks, that left no status. Bulks with negative values, or with a
  sample that is all zero over the genes shared with the reference, are bad input; values that look log-transformed
  warn. File names carry the bulk and the method (`<bulk_id>.<method>.*`). Every random step takes `--seed`, and
  every output that records parameters keeps them in `provenance`. Files and options in the README, "Command
  line".
- `synthetic.atlas()`: the cells of `synthetic.reference()` as an AnnData, with a latent space and a maturity per
  cell, to try the command line.
- `Metacells.build(..., maturity=values)` adds a `maturity` column to the metacells, the mean over their cells.
- The atlas counts are checked (EDITH#40): `validate`, `build-reference` and `metacells` read a sample of the
  chosen matrix (the first 100,000 stored values of a sparse layer, or the first 1,000 rows of a dense one) and
  refuse negative values, and non-integer values whose sampled maximum is ≤ 30 (log-normalised), with a message
  that says to give the raw-counts layer. `--allow-non-integer` (`allow_non_integer` in the keys file of
  `validate`) turns the second into a warning and is recorded in `provenance`; `metacells` inherits it from the
  reference when the layer is the same. Other non-integer values (ambient-corrected counts) warn.
  `Reference.from_anndata` checks the same sample: negative values raise, non-integer values warn.
- Container image `ghcr.io/maltenzo/deconv` (linux/amd64), with R and BayesPrism. Each version tag is built, tested
  and published by GitHub Actions; the release notes give its digest. See `container/README.md`.

### Changed

- `catalog()` is built from the registry; it returns the same methods with the same parameters.
- The errors for a missing `ref.cells`, a missing `ref.metacells` and too few samples in Bisque are now
  `NotApplicable` (still a `ValueError`).
- `pyarrow` is now a core dependency (it was in the `atlas` extra), because saving and loading a reference needs it.
- `Reference.by_sample` and `Metacells.cpm` are always stored as a single float64 block with a fixed memory layout,
  so that results do not depend on how the table was built or read. For tables pandas holds as a single block (any
  reference from `from_counts`/`from_anndata`, `with_samples`, `restrict`) results are bit-for-bit those of 0.1.0;
  tables built column by column, or with mixed int and float columns, may differ by about 1e-16 to 1e-13.
- `Metacells(meta, cpm)` converts `cpm` to that layout, copying it unless it already is a single float64 C-ordered
  block. In 0.1.0 it always kept the caller's frame, so changes made to that frame afterwards no longer reach the
  metacells when a copy was made.
- `compare` checks each benchmark's ground truth against its reference first (`Benchmark.check_against`), so a
  label the reference lacks now raises instead of giving a wrong metric.
- A gene selection by name that comes out empty (markers with a single cell type, or every marker excluded) now
  raises `NotApplicable` saying why, instead of a `ValueError` "no genes left in common with the bulk" (`nnls_markers`,
  `dwls`, `bisque`, `gene_factor`, `confusable_pairs`, the metacell methods). A bulk that shares no gene with the
  reference, or an explicit `genes` list none of whose genes is shared, is still a `ValueError`.
- `DWLS` with fewer than 2 genes raises `NotApplicable` instead of failing with "zero-size array to reduction
  operation minimum".
- `container/Dockerfile` replaces the Apptainer definition `container/deconv.def`. The Python packages come from
  `uv.lock`, the base image is pinned by digest, and `ps` is included (Nextflow needs it). JupyterLab, pytest, the
  tests and the example notebooks are no longer in the image, and there is no runscript: run
  `apptainer exec <image> python my_script.py`.

### Fixed

- `BayesPrism` records in `info_['n_genes']` the genes it used, like the other methods; `deconv run` wrote
  `"n_genes": null` for it.

## 0.1.0 — 2026-12-30

First release. The package as used in the thesis, with its whole API translated to English.

### Added

- `Reference` from AnnData, count matrix or (sample, cell type) table; optional cells and metacells.
- Ten methods with the same `estimate(ref, bulk)` interface: NNLS, DWLS, MuSiC, Bisque, DeMixSC, GeneFactor,
  MetacellGraph, ConfusablePairs, NeighborSamples and BayesPrism (through R).
- Evaluation: benchmarks of four kinds (`truth`, `expected`, `pairs`, `order`), simulated mixtures and `compare`.
- Plotting: schematic cross-section of the *Arabidopsis* root.
- Synthetic atlas (`deconv.synthetic`) and three example notebooks.
- Apptainer image with R and BayesPrism (`container/`).
- MIT licence.

### Changed since the thesis version

- The whole package is now in English: modules, classes, functions, parameters, string options, `info_` keys,
  result columns, docstrings, error messages, README, tests, notebooks and the container. There are no Spanish
  aliases. Numerical results are unchanged (checked exactly against the previous version on synthetic data).
  Main renames:
  - modules: `referencia` → `reference`, `metodos` → `methods` (`clasicos` → `classic`, `grafos` → `graphs`,
    `plataforma` → `platform_correction`), `evaluacion` → `evaluation` (`bancos` → `benchmarks`, `comparar` → `compare`,
    `metricas` → `metrics`, `simulacion` → `simulation`), `graficos` → `plotting`, `sintetico` → `synthetic`.
  - classes: `Referencia` → `Reference`, `Celulas` → `Cells`, `Metaceldas` → `Metacells`, `Metodo` → `Method`,
    `PorMuestra` → `PerSample`, `FactorGen` → `GeneFactor`, `MetaceldasGrafo` → `MetacellGraph`,
    `ParesConfundibles` → `ConfusablePairs`, `MuestrasVecinas` → `NeighborSamples`, `Banco` → `Benchmark`,
    `Resultados` → `Results`.
  - API: `estimar` → `estimate`, `desde_anndata/desde_conteos/desde_tabla` → `from_anndata/from_counts/from_table`,
    `con_muestras` → `with_samples`, `con` → `replace`, `catalogo` → `catalog`, `comparar` → `compare`,
    `resumen` → `summary`, `madurez_leida` → `read_maturity`, `genes_discrepantes` → `discrepant_genes`.
  - string options: genes `'marcadores'/'expresados'/'todos'/'variables'` → `'markers'/'expressed'/'all'/'variable'`;
    benchmark kinds `'verdad'/'esperado'/'pares'/'orden'` → `'truth'/'expected'/'pairs'/'order'`;
    `cpm_sobre='comunes'/'todos'` → `cpm_over='common'/'all'`.
  - extras and groups: `deconv[graficos]` → `deconv[plotting]`; dependency group `ejemplos` → `examples`;
    folder `contenedor/` → `container/`.
