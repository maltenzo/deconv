# Changelog

## Unreleased

### Changed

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

## 0.1.0 (first public version)

First public version of the package (code from version 0.1.0 of the thesis).

- `Reference` from AnnData, count matrix or (sample, cell type) table; optional cells and metacells.
- Ten methods with the same `estimate(ref, bulk)` interface: NNLS, DWLS, MuSiC, Bisque, DeMixSC, GeneFactor,
  MetacellGraph, ConfusablePairs, NeighborSamples and BayesPrism (through R).
- Evaluation: benchmarks of four kinds (`truth`, `expected`, `pairs`, `order`), simulated mixtures and `compare`.
- Plotting: schematic cross-section of the *Arabidopsis* root.
- Synthetic atlas (`deconv.synthetic`) and three example notebooks.
- Apptainer image with R and BayesPrism (`container/`).
- MIT licence.
