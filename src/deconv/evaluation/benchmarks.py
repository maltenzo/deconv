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

    def __repr__(self):
        return (f"Benchmark({self.name!r}, {self.kind}, {self.bulk.shape[1]} samples, "
                f"{self.bulk.shape[0]:,} genes)")
