# deconv Apptainer image

Self-contained image (Python 3.13 + deconv with the `atlas` and `plotting` extras + pytest + JupyterLab +
R 4.5 with BayesPrism 2.2.3 pinned to commit 1905205, ~350 MB). All 10 methods are available; `BayesPrism()` uses the
image's `Rscript` with no configuration (`command` and `rlib` keep their defaults).

## Build

From the repository root (needs network access to pull `python:3.13-slim` from Docker Hub):

```bash
# if apptainer's default cache is not yours (shared cluster), use your own:
export APPTAINER_CACHEDIR=$HOME/.apptainer_cache APPTAINER_TMPDIR=$HOME/.apptainer_tmp
mkdir -p $APPTAINER_CACHEDIR $APPTAINER_TMPDIR
apptainer build --fakeroot deconv.sif container/deconv.def
```

The build takes ~4 min, runs the test suite and checks that `library(BayesPrism)` loads (`%test`). Without
`--fakeroot`, use `sudo apptainer build ...`.

## Use

```bash
apptainer run deconv.sif my_script.py                       # python my_script.py inside the image
apptainer exec deconv.sif python -c "import deconv; print(deconv.__version__)"
apptainer exec deconv.sif jupyter lab --no-browser --ip=127.0.0.1 /opt/deconv/examples/notebooks
apptainer run --bind /path/to/data:/data deconv.sif my_script.py          # data outside $HOME
```

Apptainer mounts `$HOME` and the current directory by itself, so your own scripts and tables are visible without
`--bind`. The image is read-only: write outputs to the current directory or to a mounted one.
A copy of the package, README and examples lives in `/opt/deconv`.

## Size

The definition removes compilers and headers (boost, libstdc++-dev, etc.) pulled in by the Bioconductor R packages
that are not needed at run time. That, plus deleting docs and caches, brought the image from 494 to ~350 MB.
`--mksquashfs-args "-comp zstd -Xcompression-level 19"` at build time compresses better, but users then need an
Apptainer/kernel with squashfs+zstd support; without that option it is gzip, which runs anywhere.
