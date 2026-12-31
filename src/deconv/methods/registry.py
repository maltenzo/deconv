"""The methods of `catalog()` by name, with what each one needs to run.

    m = methods.by_name('metacells_l1', k=15)        # MetacellGraph(lam=1, k=15)
    methods.requirements('bisque')                    # Requirements(cells=True, ..., min_bulk_samples=2)
    methods.unmet('bisque', ref, bulk)                # [] if it can run, otherwise the reasons
    methods.describe()                                # what `deconv methods --json` prints

The requirements are those the methods check at run time: a method whose requirements are met runs, and one whose
requirements are not met raises `NotApplicable` (tests/test_registry.py checks both for every method). They are
the hard requirements, not advice: MuSiC runs with a single reference sample, it just has no between-sample variance
to weight by (see `notes`).
"""

import inspect
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

from deconv.methods.base import Method, as_frame
from deconv.methods.bayesprism import BayesPrism
from deconv.methods.classic import DWLS, NNLS, MuSiC
from deconv.methods.graphs import ConfusablePairs, MetacellGraph
from deconv.methods.platform_correction import Bisque, DeMixSC, GeneFactor

FORMAT_VERSION = 1


@dataclass(frozen=True)
class Requirements:
    """What a method needs to run. `cells`: per-cell counts in the reference (`ref.cells`); `metacells`:
    `ref.metacells`; `min_reference_samples`: samples in the reference (`len(ref.samples)`); `min_bulk_samples`:
    columns of the bulk; `python_extras`: optional extras of the deconv package (`pip install deconv[extra]`);
    `external`: programs outside Python."""
    cells: bool = False
    metacells: bool = False
    min_reference_samples: int = 1
    min_bulk_samples: int = 1
    python_extras: tuple = ()
    external: tuple = ()

    def unmet(self, ref, bulk=None):
        """Reasons why a method with these requirements cannot run on `ref` (and `bulk`, genes × samples, if given);
        empty if it can. Missing external programs are not checked."""
        reasons = []
        if self.cells and ref.cells is None:
            reasons.append("needs per-cell counts in the reference (ref.cells)")
        if self.metacells and ref.metacells is None:
            reasons.append("needs metacells in the reference (ref.metacells)")
        if len(ref.samples) < self.min_reference_samples:
            reasons.append(f"needs at least {self.min_reference_samples} reference samples "
                           f"(the reference has {len(ref.samples)})")
        if bulk is not None:
            n = as_frame(bulk).shape[1]
            if n < self.min_bulk_samples:
                reasons.append(f"needs at least {self.min_bulk_samples} bulk samples (the bulk has {n})")
        return reasons


@dataclass(frozen=True)
class MethodSpec:
    """A registered method: its class and the parameters that make it the catalog's configuration.
    `requires_for(params) -> dict` overrides fields of `requires` when parameters change them."""
    name: str
    cls: type
    description: str
    params: dict = field(default_factory=dict)
    requires: Requirements = Requirements()
    returns_metacell_weights: bool = False
    in_default_catalog: bool = True
    notes: str = ''
    requires_for: object = None

    def parameters(self):
        """Names of the parameters the class accepts."""
        return [p for p in inspect.signature(self.cls.__init__).parameters if p != 'self']

    def build(self, **params):
        bad = sorted(set(params) - set(self.parameters()))
        if bad:
            raise TypeError(f"method {self.name!r} ({self.cls.__name__}) has no parameter(s) {', '.join(bad)}; "
                            f"valid parameters: {', '.join(self.parameters())}")
        return self.cls(**{**self.params, **params})

    def requirements(self, **params):
        if self.requires_for is None:
            return self.requires
        return replace(self.requires, **self.requires_for({**self.params, **params}))

    def default_params(self):
        """Every constructor parameter with the value the catalog's configuration uses (the class default unless
        the registry sets it). `genes` shows the effective gene selection."""
        m = self.build()
        sig = inspect.signature(self.cls.__init__).parameters
        return {p: getattr(m, p) if hasattr(m, p) else sig[p].default for p in self.parameters()}


def _bisque_requires(params):
    # only the transformation needs several samples: it standardises each gene across the bulk samples and maps it
    # onto the spread of the reference samples
    return {} if params.get('transform', True) else {'min_reference_samples': 1, 'min_bulk_samples': 1}


_SPECS = [
    MethodSpec('nnls_markers', NNLS, "NNLS on marker genes, each gene divided by its mean in the reference"),
    MethodSpec('nnls_expressed', NNLS, "NNLS on expressed genes (CPM >= 10 in some cell type)",
               params={'genes': 'expressed'}),
    MethodSpec('dwls', DWLS, "Dampened weighted least squares (Tsoucas et al. 2019)"),
    MethodSpec('music', MuSiC, "NNLS weighted by the between-sample variance of the reference (Wang et al. 2019)",
               notes="Runs with one reference sample, but then there is no between-sample variance to weight by "
                     "and it is a residual-weighted NNLS; use a reference with at least 2 samples."),
    MethodSpec('bisque', Bisque, "Bisque (Jew et al. 2020): maps each bulk gene to the scale of the reference, then "
                                 "sum-to-one NNLS",
               requires=Requirements(cells=True, min_reference_samples=2, min_bulk_samples=2),
               requires_for=_bisque_requires,
               notes="With transform=False it needs neither 2 reference samples nor 2 bulk samples."),
    MethodSpec('demixsc_unadjusted', DeMixSC, "DeMixSC (Guo et al. 2024) weighted NNLS, without discrepant genes"),
    MethodSpec('gene_factor', GeneFactor, "Learns a multiplicative factor per gene on the bulk, then NNLS",
               notes="Runs on a single bulk sample, but the per-gene factor is learnt from the samples being "
                     "deconvolved, so it is better determined with several samples from the same platform. With "
                     "another `base` method, that method's requirements apply too."),
    MethodSpec('metacells_l0', MetacellGraph, "One weight per metacell, NNLS on metacells (lambda = 0)",
               params={'lam': 0}, requires=Requirements(metacells=True), returns_metacell_weights=True),
    MethodSpec('metacells_l1', MetacellGraph, "One weight per metacell, smoothed over the kNN graph of metacells",
               params={'lam': 1}, requires=Requirements(metacells=True), returns_metacell_weights=True),
    MethodSpec('confusable_pairs', ConfusablePairs, "NNLS that shrinks the split within confusable pairs of cell "
                                                    "types towards the reference"),
    MethodSpec('bayesprism', BayesPrism, "The BayesPrism R package (Chu et al. 2022), through a subprocess",
               requires=Requirements(cells=True, external=('Rscript', 'BayesPrism (R package)')),
               in_default_catalog=False,
               notes="Not in catalog() unless with_bayesprism=True. Needs Rscript with BayesPrism installed, e.g. "
                     "the Apptainer image in container/ (parameters command and rlib)."),
]
REGISTRY = {s.name: s for s in _SPECS}


def names(default_only=False):
    """Registered method names, in catalog order. default_only: only those `catalog()` includes by default."""
    return [n for n, s in REGISTRY.items() if s.in_default_catalog or not default_only]


def spec(name):
    """The `MethodSpec` of a method name; ValueError listing the valid names if it is unknown."""
    if name not in REGISTRY:
        raise ValueError(f"unknown method {name!r}; valid names: {', '.join(REGISTRY)}")
    return REGISTRY[name]


def by_name(name, **params):
    """A new instance of the method `name` with the catalog's configuration, `params` overriding it. Unknown name:
    ValueError listing the valid names; unknown parameter: TypeError listing the valid parameters."""
    return spec(name).build(**params)


def requirements(name, **params):
    """`Requirements` of the method `name` with these parameters."""
    s = spec(name)
    s.build(**params)  # validates the parameters
    return s.requirements(**params)


def unmet(name, ref, bulk=None, **params):
    """Reasons why the method `name` cannot run on `ref` and `bulk`; empty if it can. Running it anyway raises
    `NotApplicable`."""
    return requirements(name, **params).unmet(ref, bulk)


def _jsonable(v):
    if isinstance(v, (str, int, float, bool)) or v is None:
        return v
    if isinstance(v, dict):
        return {str(k): _jsonable(x) for k, x in v.items()}
    if isinstance(v, (frozenset, set)):
        return sorted(_jsonable(x) for x in v)
    if isinstance(v, (list, tuple)):
        return [_jsonable(x) for x in v]
    if isinstance(v, Path):
        return str(v)
    if isinstance(v, Method):
        return repr(v)
    return repr(v)


def describe():
    """Every registered method with its requirements, as a JSON-serialisable dict (`deconv methods --json`)."""
    from deconv import __version__
    out = {}
    for n, s in REGISTRY.items():
        r = asdict(s.requirements())
        r['python_extras'], r['external'] = list(r['python_extras']), list(r['external'])
        out[n] = {
            'class': s.cls.__name__,
            'description': s.description,
            'in_default_catalog': s.in_default_catalog,
            'requires': r,
            'returns_metacell_weights': s.returns_metacell_weights,
            'default_params': _jsonable(s.default_params()),
            'notes': s.notes,
        }
    return {'format_version': FORMAT_VERSION, 'deconv_version': __version__, 'methods': out}
