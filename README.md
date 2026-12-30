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
| `Reference.from_anndata(adata, cell_type_key, sample_key, layer='counts')` | an AnnData with raw counts |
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

### Methods (`deconv.methods`)

All have `estimate(ref, bulk)` and return RNA fractions (cell types × samples). After running, `method.info_` holds
whatever each method exposes: weights, factors, edges, iterations.

| Method | What it does | Needs | Thesis origin |
|---|---|---|---|
| `NNLS(genes='markers'\|'expressed')` | NNLS with each gene divided by its mean | — | 27, 29 |
| `DWLS()` | least squares with weights 1/(S·x)², capped for stability | — | 29 |
| `MuSiC()` | NNLS weighted by the between-sample variance of the reference | ≥ 2 samples in the ref | 29 |
| `Bisque(transform=True)` | maps each bulk gene to the scale of the reference; sum-to-one NNLS | `cells`; ≥ 2 bulk samples | 31 |
| `DeMixSC(discrepant=...)` | down-weights genes that are discrepant between platforms | discrepant genes (`discrepant_genes(a, b)`) | 31 |
| `GeneFactor(base=..., learn_on=...)` | learns one factor per gene and applies it before another method | ≥ 2 samples from the same platform | 37 |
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
