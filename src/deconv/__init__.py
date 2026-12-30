"""deconv: bulk deconvolution with a single-cell reference.

    from deconv import Reference, methods, evaluation
    ref = Reference.from_anndata(adata, cell_type_key='celltype_fine', sample_key='sample', keep_cells=True)
    est = methods.NNLS().estimate(ref, bulk)          # cell types × samples, RNA fraction
    res = evaluation.compare(methods.catalog(), benchmarks, ref)
    res.summary()
"""

from deconv import evaluation, methods, synthetic
from deconv.reference import Cells, Metacells, Reference

__version__ = '0.1.0'
# `deconv.plotting` is not imported here because it needs matplotlib (optional): `from deconv import plotting`
__all__ = ['Reference', 'Cells', 'Metacells', 'methods', 'evaluation', 'synthetic']
