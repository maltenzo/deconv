#!/usr/bin/env bash
# Smoke test of the image, run inside it from an empty, writable directory:
#   bash smoke_test.sh [expected version]
set -euo pipefail

echo "== $(id -u):$(id -g), HOME=${HOME:-unset}"
version=$(deconv --version)
echo "$version"
if [ $# -gt 0 ] && [ "$version" != "deconv $1" ]; then
    echo "expected deconv $1" >&2
    exit 1
fi
deconv methods --json | python -c "import json, sys; print(len(json.load(sys.stdin)['methods']), 'methods')"
ps -o pid,comm
Rscript -e 'library(BayesPrism); cat("BayesPrism", as.character(packageVersion("BayesPrism")), "\n")'
if python -c "import pytest" 2> /dev/null; then
    echo "pytest is in the image" >&2
    exit 1
fi

echo "== synthetic atlas through the command line"
python -c "from deconv import synthetic; synthetic.atlas(cells_per_type=60).write_h5ad('atlas.h5ad')"
deconv build-reference --atlas atlas.h5ad --cell-type-key cell_type --sample-key sample --min-cells 50 \
    --cells-per-type 60 --out reference
deconv simulate --reference reference --kind profiles --n 2 --out simulated
for method in nnls_markers bayesprism; do
    params='{}'
    if [ "$method" = bayesprism ]; then params='{"n_cores": 2}'; fi
    deconv run --method "$method" --params "$params" --reference reference --bulk simulated --out "simulated.$method"
done
deconv merge --fractions simulated.*.fractions.tsv --status simulated.*.status.json \
    --out fractions.tsv --status-out methods_status.tsv
deconv plot --fractions fractions.tsv --out plots --formats png
# run exits 0 when a method fails and records it in the status file
python - <<'PY'
import json
import pathlib

import pandas as pd

for method in ['nnls_markers', 'bayesprism']:
    status = json.loads(pathlib.Path(f'simulated.{method}.status.json').read_text())
    assert status['status'] == 'ok', status
    est = pd.read_csv(f'simulated.{method}.fractions.tsv', sep='\t', index_col='cell_type')
    truth = pd.read_csv('simulated/truth.tsv', sep='\t').pivot(index='cell_type', columns='sample', values='fraction')
    error = (est - truth.loc[est.index, est.columns]).abs().to_numpy().max()
    print(f'{method}: largest error {error:.3f}')
    assert error < 0.1, error
assert list(pathlib.Path('plots').rglob('*.png')), 'no plots'
PY
echo "== smoke test passed"
