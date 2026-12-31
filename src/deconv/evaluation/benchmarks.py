"""Benchmarks: a bulk plus what is known about it. Four kinds, depending on what ground truth there is:

  truth     known composition per sample (pseudobulk, simulated mixtures): RMSE, Pearson, error per cell type.
  expected  tissue group that should dominate each sample (FACS-sorted populations): fraction in the expected group
            and whether the top group is the expected one.
  pairs     the same sample under two conditions that should not change the composition (whole root vs.
            protoplasted): how much the estimate changes (ideally ~0).
  order     series of samples with a known order (sections from the tip upwards): Spearman between a maturity
            readout and the position.
"""

from dataclasses import dataclass, field

import pandas as pd

KINDS = ('truth', 'expected', 'pairs', 'order')


@dataclass
class Benchmark:
    name: str
    bulk: pd.DataFrame                    # genes × samples
    kind: str                             # 'truth' | 'expected' | 'pairs' | 'order'
    truth: pd.DataFrame | None = None     # cell types × samples (RNA fraction)
    expected: dict | None = None          # sample → list of groups
    pairs: dict | None = None             # name → (samples of condition A, samples of condition B)
    order: dict | None = None             # series → [samples in order]
    reference: object = None              # own Reference (e.g. without the test samples); else the one given to compare
    true_maturity: pd.Series | None = None  # for 'order' with known maturity (simulated sections)
    notes: str = ''
    extra: dict = field(default_factory=dict)

    def __post_init__(self):
        if self.kind not in KINDS:
            raise ValueError(f"kind must be one of {KINDS}")
        needed = {'truth': self.truth, 'expected': self.expected, 'pairs': self.pairs, 'order': self.order}
        if needed[self.kind] is None:
            raise ValueError(f"a benchmark of kind '{self.kind}' needs `{self.kind}`")

    def save(self, path, overwrite=False, provenance=None, reference_provenance=None):
        """Write the benchmark to the directory `path` (format in the README, "Saving and loading a benchmark"):
        `bulk.parquet`, the ground truth as a long `<kind>.tsv`, `true_maturity.tsv` and `reference/` when there are
        any, and `benchmark.json` last. `Benchmark.load(path)` then gives the same metrics.

        `provenance` (e.g. the simulation's seed and parameters) goes into benchmark.json, `reference_provenance`
        into the reference's metadata.json. Overwriting follows the rules of `Reference.save`: a non-empty `path` is
        refused unless overwrite=True, only what save writes is removed, symlinks are never followed and a `path`
        that is itself a symlink is refused with overwrite=True. Labels must be strings; everything is checked before
        the directory is touched."""
        from deconv.evaluation import _benchmark_io
        _benchmark_io.save(self, path, overwrite=overwrite, provenance=provenance,
                           reference_provenance=reference_provenance)

    @classmethod
    def load(cls, path, load_reference=True):
        """Benchmark saved with `save`. Refuses a directory with missing files or written in a newer format.
        load_reference=False leaves `reference` as None (the saved one can be large and is not always needed);
        saving that benchmark again then writes it without `reference/`."""
        from deconv.evaluation import _benchmark_io
        return _benchmark_io.load(path, load_reference=load_reference)

    @classmethod
    def from_files(cls, name, bulk, ground_truth, kind, reference=None, notes=''):
        """Benchmark of a real bulk: `bulk` is a DataFrame (genes × samples) or a parquet file (a `gene` column, or
        the genes as the pandas index), `ground_truth` a TSV/CSV in the long format of `kind` (see
        `read_ground_truth`). Checks that the ground truth matches the bulk's samples."""
        from deconv.evaluation import _benchmark_io
        return _benchmark_io.from_files(name, bulk, ground_truth, kind, reference=reference, notes=notes)

    def check_against(self, ref=None):
        """Check that the ground truth names only cell types (truth) or groups (expected) the reference has, using
        the benchmark's own reference when it has one, else `ref`. A typo would otherwise be dropped silently by the
        metrics; it raises ValueError with the closest spellings. A label the reference drops for having fewer
        than `min_cells` cells only warns. `compare` runs this before any method."""
        from deconv.evaluation import _benchmark_io
        r = self.reference if self.reference is not None else ref
        if r is None:
            raise ValueError(f"benchmark {self.name} has no reference and no `ref` was given")
        _benchmark_io.check_against_reference(self.kind, getattr(self, self.kind), r)

    def ground_truth_table(self):
        """The ground truth as the long table `save` writes (columns depend on the kind; see the README)."""
        from deconv.evaluation import _benchmark_io
        return _benchmark_io.ground_truth_table(self.kind, getattr(self, self.kind))

    def __repr__(self):
        return (f"Benchmark({self.name!r}, {self.kind}, {self.bulk.shape[1]} samples, "
                f"{self.bulk.shape[0]:,} genes)")
