"""BayesPrism (the original R package) called through a subprocess."""

import shutil
import subprocess
import tempfile
from importlib import resources
from pathlib import Path

import pandas as pd
from scipy.io import mmwrite

from deconv.methods.base import Method, NotApplicable, as_frame


class BayesPrism(Method):
    """Runs BayesPrism (Danko-Lab/BayesPrism) on cells subsampled from `ref.cells` (`cells_per_type` per cell type)
    and on the raw bulk (counts or microarray values, not converted to CPM). Returns the final theta per cell type,
    which is an RNA fraction.

    command: how to call Rscript, e.g. ['apptainer', 'exec', '--bind', '/scratch', 'r-ver.sif', 'Rscript'].
    rlib: R library folder with BayesPrism installed (prepended to .libPaths()).
    work_dir: where to write the inputs; it must be visible from the container if one is used.
    keep_files: keep the working folder (its path goes to info_['dir']).
    """

    name = 'bayesprism'
    genes = 'all'

    def __init__(self, command=('Rscript',), rlib='', cells_per_type=300, seed=0, n_cores=8, work_dir=None,
                 keep_files=False):
        super().__init__()
        self.command, self.rlib = list(command), rlib
        self.cells_per_type, self.seed, self.n_cores = cells_per_type, seed, n_cores
        self.work_dir, self.keep_files = work_dir, keep_files

    def estimate(self, ref, bulk):
        if ref.cells is None:
            raise NotApplicable("BayesPrism needs ref.cells (per-cell counts)")
        self.info_ = {}
        bulk = as_frame(bulk)
        cells = ref.cells
        k = pd.Series(cells.cell_type).isin(ref.cell_types).to_numpy()
        from deconv.reference import Cells
        cells = Cells(cells.X[k], cells.genes, cells.cell_type[k], cells.sample[k]).subsample(self.cells_per_type,
                                                                                               self.seed)
        genes = cells.genes.intersection(bulk.index)
        d = Path(tempfile.mkdtemp(prefix='bayesprism_', dir=self.work_dir))
        try:
            mmwrite(str(d / "sc.mtx"), cells.X[:, cells.genes.get_indexer(genes)])
            pd.Series(genes, name='gene').to_csv(d / "genes.csv", index=False)
            pd.Series(cells.cell_type, name='cell_type').to_csv(d / "cell_types.csv", index=False)
            bulk.loc[genes].T.to_csv(d / "bulk.csv")
            script = resources.files('deconv') / 'r' / 'bayesprism.R'
            shutil.copy(script, d / "bayesprism.R")
            r = subprocess.run(self.command + [str(d / "bayesprism.R"), str(d), self.rlib, str(self.n_cores)],
                               capture_output=True, text=True)
            self.info_['stdout'] = r.stdout[-2000:]
            if r.returncode != 0:
                raise RuntimeError(f"BayesPrism failed:\n{r.stderr[-3000:]}")
            theta = pd.read_csv(d / "theta.csv", index_col=0)
            self.info_['n_genes'] = int((d / "n_genes.txt").read_text())
        finally:
            if not self.keep_files:
                shutil.rmtree(d, ignore_errors=True)
            else:
                self.info_['dir'] = d
        est = theta.T
        est.columns = bulk.columns
        return est.reindex(ref.cell_types).fillna(0.0)
