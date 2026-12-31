"""Common interface: a method takes a Reference and a bulk (genes × samples) and returns the RNA fraction of each cell
type (cell types × samples, columns summing to 1)."""

import numpy as np
import pandas as pd


class NotApplicable(ValueError):
    """The method cannot run on this input: the reference lacks cells or metacells, or there are too few reference
    or bulk samples or cell types. The input is not wrong, it just does not suit this method (EDITH records the pair as skipped,
    exit code 3). A subclass of ValueError, so code that caught ValueError still works."""


def as_frame(bulk):
    """Bulk as a float DataFrame (genes × samples) without duplicated genes; a Series becomes one column."""
    if isinstance(bulk, pd.Series):
        bulk = bulk.to_frame(bulk.name or 'sample')
    bulk = bulk[~bulk.index.duplicated()]
    return bulk.astype(float)


class Method:
    """Base class. Subclasses define `_estimate(ref, B, genes)`, where ref is already restricted to the genes shared
    with the bulk, B is the bulk in CPM over those genes and `genes` is the method's selection. After `estimate`,
    `info_` holds whatever the method wants to expose (weights, factors, edges…)."""

    name = 'method'
    genes = 'markers'

    def __init__(self, genes=None):
        if genes is not None:
            self.genes = genes
        self.info_ = {}

    def estimate(self, ref, bulk):
        ref_r, B = self.prepare(ref, bulk)
        self.info_ = {}
        if len(ref_r.genes) == 0:
            raise ValueError(f"{self.name}: the bulk shares no genes with the reference")
        genes = self._select_genes(ref_r)
        if not genes:
            raise self._no_genes(ref_r)
        self.info_['n_genes'] = len(genes)
        est = self._estimate(ref_r, B, genes)
        return est.reindex(ref_r.cell_types).fillna(0.0)

    __call__ = estimate

    def _select_genes(self, ref):
        """The method's genes on the reference already restricted to the bulk. Subclasses may add criteria."""
        return ref.select_genes(self.genes)

    def _no_genes(self, ref):
        """The error for a gene selection that came out empty although the bulk shares genes with the reference.
        A selection by name ('markers', 'expressed', 'variable') that finds nothing means the input does not suit
        the method (NotApplicable); an explicit gene list none of whose genes is shared is a wrong parameter."""
        n_shared, n_types = len(ref.genes), len(ref.cell_types)
        if not isinstance(self.genes, str):
            return ValueError(f"{self.name}: none of the {len(self.genes)} genes given in `genes` is among the "
                              f"{n_shared} genes shared by the reference and the bulk")
        if self.genes == 'markers' and n_types < 2:
            return NotApplicable(f"{self.name}: marker genes are chosen by comparing each cell type with the "
                                 f"others, and the reference has {n_types} cell type(s) with enough cells; use a "
                                 "method on expressed genes (e.g. nnls_expressed) or a reference with more cell types")
        return NotApplicable(f"{self.name}: the gene selection {self.genes!r} found no genes among the {n_shared} "
                             f"genes shared by the reference and the bulk ({n_types} cell types)")

    @staticmethod
    def prepare(ref, bulk):
        """Restrict the reference to the genes shared with the bulk and convert the bulk to CPM over them."""
        bulk = as_frame(bulk)
        ref_r = ref.restrict(ref.genes.intersection(bulk.index))
        B = bulk.loc[ref_r.genes]
        return ref_r, B / B.sum() * 1e6

    def _estimate(self, ref, B, genes):
        raise NotImplementedError

    def __repr__(self):
        p = {k: v for k, v in vars(self).items() if not k.startswith('_') and k != 'info_'}
        return f"{type(self).__name__}({', '.join(f'{k}={v!r}' for k, v in p.items())})"


class PerSample(Method):
    """Methods that solve each sample separately: they define `_estimate_one(ref, b, genes) -> array per cell type`."""

    def _estimate(self, ref, B, genes):
        return pd.DataFrame({c: self._estimate_one(ref, B.loc[genes, c], genes) for c in B.columns},
                            index=ref.cell_types)

    def _estimate_one(self, ref, b, genes):
        raise NotImplementedError


def rna_fraction_from_cells(p, umis_per_cell):
    """Cell fractions → RNA fractions, weighting each cell type by its mean UMIs per cell."""
    a = np.asarray(p) * np.asarray(umis_per_cell)
    return a / a.sum()
