"""Deconvolution methods. All have `estimate(ref, bulk) -> cell types × samples` (RNA fraction)."""

from deconv.methods.base import Method, NotApplicable, PerSample
from deconv.methods.bayesprism import BayesPrism
from deconv.methods.classic import DWLS, NNLS, MuSiC
from deconv.methods.graphs import ConfusablePairs, MetacellGraph, NeighborSamples, read_maturity, sample_laplacian
from deconv.methods.platform_correction import Bisque, DeMixSC, GeneFactor, discrepant_genes
from deconv.methods.registry import MethodSpec, Requirements, by_name, describe, names, requirements, spec, unmet

__all__ = ['Method', 'PerSample', 'NotApplicable', 'NNLS', 'DWLS', 'MuSiC', 'Bisque', 'DeMixSC', 'GeneFactor',
           'discrepant_genes', 'MetacellGraph', 'ConfusablePairs', 'NeighborSamples', 'sample_laplacian',
           'read_maturity', 'BayesPrism', 'catalog', 'by_name', 'names', 'spec', 'requirements', 'unmet', 'describe',
           'MethodSpec', 'Requirements']


def catalog(with_bayesprism=False, **bayesprism_kw):
    """The methods with the thesis configuration, ready for `evaluation.compare`, built from the registry
    (`names()`, `by_name`, `requirements`). Bisque and BayesPrism need ref.cells; the metacell-graph methods need
    ref.metacells; DeMixSC without discrepant genes is its unadjusted version."""
    m = {n: by_name(n) for n in names(default_only=True)}
    if with_bayesprism:
        m['bayesprism'] = by_name('bayesprism', **bayesprism_kw)
    return m
