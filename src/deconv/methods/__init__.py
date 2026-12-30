"""Deconvolution methods. All have `estimate(ref, bulk) -> cell types × samples` (RNA fraction)."""

from deconv.methods.base import Method, PerSample
from deconv.methods.bayesprism import BayesPrism
from deconv.methods.classic import DWLS, NNLS, MuSiC
from deconv.methods.graphs import ConfusablePairs, MetacellGraph, NeighborSamples, read_maturity, sample_laplacian
from deconv.methods.platform_correction import Bisque, DeMixSC, GeneFactor, discrepant_genes

__all__ = ['Method', 'PerSample', 'NNLS', 'DWLS', 'MuSiC', 'Bisque', 'DeMixSC', 'GeneFactor', 'discrepant_genes',
           'MetacellGraph', 'ConfusablePairs', 'NeighborSamples', 'sample_laplacian', 'read_maturity',
           'BayesPrism', 'catalog']


def catalog(with_bayesprism=False, **bayesprism_kw):
    """The methods with the thesis configuration, ready for `evaluation.compare`. Bisque and BayesPrism need
    ref.cells; the metacell-graph methods need ref.metacells; DeMixSC without discrepant genes is its unadjusted
    version."""
    m = {
        'nnls_markers': NNLS(),
        'nnls_expressed': NNLS(genes='expressed'),
        'dwls': DWLS(),
        'music': MuSiC(),
        'bisque': Bisque(),
        'demixsc_unadjusted': DeMixSC(),
        'gene_factor': GeneFactor(),
        'metacells_l0': MetacellGraph(lam=0),
        'metacells_l1': MetacellGraph(lam=1),
        'confusable_pairs': ConfusablePairs(),
    }
    if with_bayesprism:
        m['bayesprism'] = BayesPrism(**bayesprism_kw)
    return m
