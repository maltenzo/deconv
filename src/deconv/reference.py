"""The single-cell reference: counts summed per (sample, cell type), and optionally cells and metacells.

Everything the methods use (CPM profile per cell type, mean UMIs per cell, between-sample variance, markers) is
computed on the genes shared with the bulk: `ref.restrict(genes)` returns a reference whose CPM is renormalised over
those genes, as the Reference class of thesis script 29 did.
"""

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

from deconv import genes as _genes

MIN_CELLS = 200


def _float_table(df, order, copy=True):
    """Copy of `df` as a single float64 block with a fixed memory layout. Sums and products can differ in the last
    bit with the layout, so fixing it makes results independent of how the table was built (e.g. read from parquet,
    which gives one block per column). `order` is the layout the methods already worked on, so results for tables
    pandas holds as a single block are bit for bit those of 0.1.0; tables built column by column, or mixing int and
    float columns, may differ from 0.1.0 by about 1e-16 to 1e-13. With copy=False a table that already is a single
    float64 block in `order` is kept as is (shares memory with `df`) instead of copied."""
    values = df.to_numpy(dtype=float)
    values = np.array(values, order=order, copy=True) if copy else np.asarray(values, order=order)
    return pd.DataFrame(values, index=df.index, columns=df.columns, copy=False)


@dataclass
class Cells:
    """Per-cell counts (cells × genes, sparse), with cell type and sample. Used by Bisque and BayesPrism."""
    X: csr_matrix
    genes: pd.Index
    cell_type: np.ndarray
    sample: np.ndarray

    def __post_init__(self):
        self.X = csr_matrix(self.X)
        self.genes = pd.Index(self.genes)
        self.cell_type = np.asarray(self.cell_type).astype(str)
        self.sample = np.asarray(self.sample).astype(str)

    def subsample(self, per_type, seed=0):
        """At most `per_type` cells of each cell type, drawn without replacement."""
        rng = np.random.default_rng(seed)
        chosen = []
        for t in np.unique(self.cell_type):
            pos = np.where(self.cell_type == t)[0]
            chosen += list(rng.choice(pos, min(per_type, len(pos)), replace=False))
        e = np.sort(chosen)
        return Cells(self.X[e], self.genes, self.cell_type[e], self.sample[e])


@dataclass
class Metacells:
    """Groups of ~100 similar cells within each cell type. meta: one row per metacell with 'cell_type', the latent
    coordinates in columns z0, z1, … and optionally 'maturity'; cpm: metacells × genes."""
    meta: pd.DataFrame
    cpm: pd.DataFrame
    _incidence: dict = field(default_factory=dict, repr=False)

    def __post_init__(self):
        self.cpm = _float_table(self.cpm, 'C', copy=False)

    @classmethod
    def build(cls, X, genes, cell_types, latent, cells_per_metacell=100, min_cells=MIN_CELLS, seed=0,
              maturity=None):
        """Within each cell type (≥ min_cells), k-means on the latent space with ~cells_per_metacell cells per
        metacell; profile = summed counts → CPM (thesis script 32). maturity: one value per cell (e.g. pseudotime);
        if given, meta gets a 'maturity' column, the mean over the cells of each metacell."""
        from sklearn.cluster import KMeans
        X = csr_matrix(X)
        cell_types = np.asarray(cell_types).astype(str)
        latent = np.asarray(latent)
        maturity = None if maturity is None else np.asarray(maturity, dtype=float)
        n = pd.Series(cell_types).value_counts()
        rows, prof, cents = [], [], []
        for t in n.index[n >= min_cells]:
            pos = np.where(cell_types == t)[0]
            k = max(2, len(pos) // cells_per_metacell)
            lab = KMeans(n_clusters=k, n_init=3, random_state=seed).fit_predict(latent[pos])
            for j in range(k):
                p = pos[lab == j]
                rows.append({'cell_type': t, 'n_cells': len(p)}
                            | ({} if maturity is None else {'maturity': float(maturity[p].mean())}))
                cents.append(latent[p].mean(axis=0))
                prof.append(np.asarray(X[p].sum(axis=0)).ravel())
        meta = pd.DataFrame(rows)
        meta.index = [f"{t}|{i}" for i, t in enumerate(meta['cell_type'])]
        meta = meta.join(pd.DataFrame(np.vstack(cents), index=meta.index,
                                      columns=[f"z{i}" for i in range(latent.shape[1])]))
        P = pd.DataFrame(np.vstack(prof), columns=pd.Index(genes), index=meta.index)
        return cls(meta, P.div(P.sum(axis=1), axis=0) * 1e6)

    def latent(self):
        """Latent coordinates (metacells × dimensions), from the z0, z1, … columns of `meta`."""
        return self.meta[[c for c in self.meta.columns if c[:1] == 'z' and c[1:].isdigit()]].to_numpy()

    def incidence(self, k=10):
        """Incidence matrix (edges × metacells) of the symmetric kNN graph on the latent space, unit weights
        (thesis script 32)."""
        if k not in self._incidence:
            from scipy.sparse import coo_matrix
            from sklearn.neighbors import NearestNeighbors
            Z = self.latent()
            _, ind = NearestNeighbors(n_neighbors=k + 1).fit(Z).kneighbors(Z)
            a = np.array(sorted({(min(i, j), max(i, j)) for i in range(len(Z)) for j in ind[i, 1:]}))
            m = len(a)
            self._incidence[k] = coo_matrix((np.tile([1.0, -1.0], m), (np.repeat(np.arange(m), 2), a.ravel())),
                                            shape=(m, len(Z))).tocsr()
        return self._incidence[k]

    def laplacian(self, k=10):
        """Graph Laplacian of the kNN graph (dense) and its number of non-zero incidence entries."""
        B = self.incidence(k)
        return (B.T @ B).toarray(), float(B.multiply(B).sum())


class Reference:
    """by_sample: summed counts, index (sample, cell_type) × genes; n_cells: cells per (sample, cell_type).

    exclude: genes never used as markers (e.g. those induced by protoplasting).
    groups: cell type → tissue group, to summarise results.
    cpm_over: 'common' (default, as in thesis script 29) renormalises each cell type's CPM over the genes shared with
        the bulk; 'all' (as in scripts 36/37) keeps it over all the reference genes.
    """

    def __init__(self, by_sample, n_cells, *, exclude=frozenset(), min_cells=MIN_CELLS, cells=None,
                 metacells=None, groups=None, cpm_over='common', _umis=None):
        if cpm_over not in ('common', 'all'):
            raise ValueError("cpm_over must be 'common' or 'all'")
        self.cpm_over = cpm_over
        by_sample = _float_table(by_sample, 'F')
        by_sample.index = by_sample.index.set_names(['sample', 'cell_type'])
        self.by_sample = by_sample
        self.n_cells = pd.Series(n_cells, index=by_sample.index).astype(float)
        n = self.n_cells.groupby(level='cell_type').sum()
        self.cell_types = pd.Index(sorted(n.index[n >= min_cells]))
        self.exclude = frozenset(exclude)
        self.min_cells = min_cells
        self.cells = cells
        self.metacells = metacells
        self.groups = groups
        # total UMIs per cell type over all genes (RNA composition of the reference); unchanged by restrict()
        self._umis = _umis if _umis is not None else by_sample.sum(axis=1).groupby(level='cell_type').sum()
        self._cache = {}

    # --- constructors ----------------------------------------------------------------------------------------

    @classmethod
    def from_table(cls, table, n_cells_column='n_cells', samples=None, **kw):
        """Table (sample, cell_type) × genes with one column holding the number of cells."""
        if samples is not None:
            table = table[table.index.get_level_values(0).isin(list(samples))]
        return cls(table.drop(columns=n_cells_column), table[n_cells_column], **kw)

    @classmethod
    def from_counts(cls, X, genes, cell_types, samples=None, keep_cells=False, **kw):
        """X: cells × genes (raw counts). keep_cells=True stores them in `ref.cells` (Bisque, BayesPrism)."""
        X = csr_matrix(X)
        cell_types = np.asarray(cell_types).astype(str)
        samples = np.repeat('all', len(cell_types)) if samples is None else np.asarray(samples).astype(str)
        df = pd.DataFrame({'s': samples, 't': cell_types})
        idx = df.groupby(['s', 't']).indices
        summed = pd.DataFrame({k: np.asarray(X[pos].sum(axis=0)).ravel() for k, pos in idx.items()}, index=genes).T
        n = pd.Series({k: len(pos) for k, pos in idx.items()})
        summed.index = n.index = pd.MultiIndex.from_tuples(list(idx), names=['sample', 'cell_type'])
        cells = Cells(X, genes, cell_types, samples) if keep_cells else None
        return cls(summed, n, cells=cells, **kw)

    @classmethod
    def from_anndata(cls, adata, cell_type_key, sample_key=None, layer='counts', **kw):
        """AnnData with raw counts in `layer` (in .X if layer is None); cell type and sample are .obs columns.

        A sample of the matrix is checked as the command line does (see "Command line" in the README): negative or
        non-finite values raise a ValueError; values that look log-normalised (all <= 30, some not integers) or
        other non-integer values only warn."""
        from deconv import _files
        X = adata.layers[layer] if layer else adata.X
        where = f"layers[{layer!r}]" if layer else '.X'
        hint = "pass the raw counts (layer=<the raw-counts layer>, or layer=None for .X)"
        _files.check_count_values(_files.sample_counts(X), f"from_anndata: {where}", allow_non_integer=True,
                                  hint=hint, allowed=f"the Python API only warns; {hint}")
        s = adata.obs[sample_key].astype(str).to_numpy() if sample_key else None
        return cls.from_counts(X, adata.var_names, adata.obs[cell_type_key].astype(str).to_numpy(), s, **kw)

    # --- on disk --------------------------------------------------------------------------------------------

    def save(self, path, overwrite=False, provenance=None):
        """Write the reference to the directory `path` (format in the README, "Saving and loading a reference"):
        parquet tables, sparse cells and metadata.json, so that `Reference.load(path)` gives identical estimates.

        A non-empty `path` is refused unless overwrite=True. Even then only a saved reference is replaced: a
        directory with metadata.json, or one holding nothing but reference entries (what a save that failed halfway
        leaves, so it can be recovered; a directory of user files that happen to have those names would be
        replaced too). Only save's own files are removed, anything else is left alone, and with overwrite=True a
        `path` that is itself a symlink is refused, so a Nextflow-staged input is never rewritten. `provenance`: a JSON-serialisable
        dict stored as is in metadata.json (e.g. the parameters the reference was built with)."""
        from deconv import _reference_io
        _reference_io.save(self, path, overwrite=overwrite, provenance=provenance)

    @classmethod
    def load(cls, path):
        """Reference saved with `save`. Refuses a directory with missing files or written in a newer format."""
        from deconv import _reference_io
        return _reference_io.load(path)

    def _copy(self, by_sample, n_cells, **changes):
        kw = dict(exclude=self.exclude, min_cells=self.min_cells, cells=self.cells,
                  metacells=self.metacells, groups=self.groups, cpm_over=self.cpm_over, _umis=self._umis)
        kw.update(changes)
        return Reference(by_sample, n_cells, **kw)

    def with_samples(self, samples):
        """Reference with only these samples (e.g. without the held-out test samples). Cells are filtered; metacells
        are not (they are built from all samples), so they are dropped unless passed again."""
        m = self.by_sample.index.get_level_values('sample').isin(list(samples))
        cells = None
        if self.cells is not None:
            k = np.isin(self.cells.sample, list(samples))
            cells = Cells(self.cells.X[k], self.cells.genes, self.cells.cell_type[k], self.cells.sample[k])
        bs = self.by_sample[m]
        return self._copy(bs, self.n_cells[m], cells=cells, metacells=None,
                          _umis=bs.sum(axis=1).groupby(level='cell_type').sum())

    def replace(self, **changes):
        """Copy with some attributes changed (cells, metacells, groups, exclude, cpm_over)."""
        return self._copy(self.by_sample, self.n_cells, **changes)

    # --- views -----------------------------------------------------------------------------------------------

    @property
    def genes(self):
        return self.by_sample.columns

    @property
    def samples(self):
        return self.by_sample.index.get_level_values('sample').unique()

    def restrict(self, genes):
        """Reference with the CPM renormalised over `genes` (those shared with the bulk)."""
        genes = self.genes.intersection(pd.Index(genes))
        key = ('restrict', hash(tuple(genes)))
        if key not in self._cache:
            self._cache[key] = self._copy(self.by_sample[genes], self.n_cells)
        return self._cache[key]

    def _memo(self, name, f):
        if name not in self._cache:
            self._cache[name] = f()
        return self._cache[name]

    @property
    def summed_counts(self):
        """Counts summed per cell type (cell types × genes), only cell types with ≥ min_cells."""
        return self._memo('summed_counts',
                          lambda: self.by_sample.groupby(level='cell_type').sum().loc[self.cell_types])

    @property
    def cpm(self):
        """Profile per cell type (cell types × genes; CPM over this reference's genes or over all, see cpm_over)."""
        def f():
            tot = self.summed_counts.sum(axis=1) if self.cpm_over == 'common' else self._umis.loc[self.cell_types]
            return self.summed_counts.div(tot, axis=0) * 1e6
        return self._memo('cpm', f)

    @property
    def umis_per_cell(self):
        """Mean UMIs per cell of each cell type on these genes (to convert between RNA and cell fractions)."""
        n = self.n_cells.groupby(level='cell_type').sum()
        return self._memo('umis_per_cell', lambda: self.summed_counts.sum(axis=1) / n.loc[self.cell_types])

    @property
    def var(self):
        """Between-sample variance of each cell type's CPM profile (cell types × genes), for MuSiC."""
        def f():
            r = self.by_sample.loc[self.by_sample.index.get_level_values('cell_type').isin(self.cell_types)]
            r = r.div(r.sum(axis=1), axis=0) * 1e6
            return r.groupby(level='cell_type').var().reindex(self.cell_types).fillna(0)
        return self._memo('var', f)

    @property
    def composition(self):
        """RNA fraction of each cell type in the reference (UMIs over all genes)."""
        u = self._umis.reindex(self.cell_types).fillna(0)
        return u / u.sum()

    def cell_fractions_by_sample(self):
        """Fraction of cells of each cell type in each sample (cell types × samples)."""
        n = self.n_cells.unstack('sample').reindex(self.cell_types).fillna(0)
        return n / n.sum()

    def select_genes(self, selection='markers', **kw):
        """Genes by criterion name ('markers', 'expressed', 'all') or an explicit list. Markers skip `self.exclude`."""
        if isinstance(selection, str) and not kw:
            return self._memo(('select', selection),
                              lambda: _genes.resolve(selection, self.cpm, exclude=self.exclude))
        return _genes.resolve(selection, self.cpm, exclude=self.exclude, **kw)

    def to_groups(self, est):
        """Sum the rows of an estimate (cell types × samples) by tissue group."""
        if self.groups is None:
            raise ValueError("the reference has no `groups`")
        return est.groupby(est.index.map(lambda t: self.groups.get(t, t))).sum()

    def __repr__(self):
        extra = [n for n, v in [('cells', self.cells), ('metacells', self.metacells)] if v is not None]
        return (f"Reference({len(self.cell_types)} cell types, {len(self.genes):,} genes, {len(self.samples)} samples"
                f"{', with ' + ' and '.join(extra) if extra else ''})")
