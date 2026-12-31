# deconv container image

`ghcr.io/maltenzo/deconv` has Python 3.13, deconv with the `atlas` and `plotting` extras, and R 4.5 with BayesPrism
2.2.3, so all 10 methods run in it (`bayesprism` finds the image's `Rscript` with its default parameters). It is
built for linux/amd64 from `container/Dockerfile`. `deconv`, `python`, `Rscript`, `bash` and `ps` are on the PATH and
there is no entrypoint, so it can be the container of a Nextflow process.

## Use

By version tag, or by digest, which always gives the same image. The digest of each version is in the notes of its
[release](https://github.com/maltenzo/deconv/releases). There is no `latest` tag.

```bash
apptainer exec docker://ghcr.io/maltenzo/deconv:0.2.0 deconv --version
apptainer exec docker://ghcr.io/maltenzo/deconv@sha256:<digest> deconv --version    # tag and digest together fail
apptainer pull deconv.sif docker://ghcr.io/maltenzo/deconv@sha256:<digest>          # keep it as a file

docker run --rm ghcr.io/maltenzo/deconv@sha256:<digest> deconv --version
docker run --rm -u "$(id -u):$(id -g)" -v "$PWD:/work" -w /work ghcr.io/maltenzo/deconv:0.2.0 python my_script.py
```

- It runs as any user, with a read-only root and without a home directory. The working directory must be writable, and
  so must `/tmp` (or the directory in `TMPDIR`) for `bayesprism`. With docker's `--read-only`, add `--tmpfs /tmp`.
  With Apptainer's `--containall`, `/tmp` has only 64 MB: add `--workdir <directory>`.
- `deconv plot` without a writable home directory prints a matplotlib warning about its cache directory; it is
  harmless.
- Apptainer mounts your home directory and passes your environment variables to the image. Python and R packages
  installed in your home are not used, but variables such as `PYTHONPATH` or `R_LIBS_USER` are: add
  `--cleanenv --no-home` to leave them out.

## Build it locally

From the repository root:

```bash
docker build -f container/Dockerfile -t deconv .

# tests: the smoke test, and the test suite on the package installed in the image
mkdir -m 777 work
docker run --rm --read-only --tmpfs /tmp -u 12345:12345 -v "$PWD/container/smoke_test.sh:/smoke_test.sh:ro" \
    -v "$PWD/work:/work" -w /work deconv bash /smoke_test.sh
docker build -f container/Dockerfile --target test -t deconv-test .
docker run --rm --read-only --tmpfs /tmp -u 12345:12345 deconv-test
```

Apptainer cannot build a Dockerfile. Without docker, use the published image.

## What is pinned

| Pinned | How |
|---|---|
| Base image (`python:3.13-slim`) and uv | digest |
| Python packages | `uv.lock`, with hashes |
| BayesPrism | commit, and sha256 of its source |

Not pinned: the Debian packages (R, the R packages BayesPrism depends on, `procps`), which are those of Debian 13 on
the day of the build, and hatchling, which only builds the deconv wheel. Two builds of the same commit can therefore
differ; the digest is what identifies an image.

The compilers and headers that the R packages pull in are removed, so R packages cannot be compiled inside the image,
and `apt-get install` does not work in it.

## Releasing

The version is written only in `src/deconv/__init__.py`.

1. Pull request with the new version in `src/deconv/__init__.py`, its section in `CHANGELOG.md` and the version in the
   examples of the two READMEs. Merge it once CI and the `Image` workflow pass.
2. Tag the merge commit and push the tag: `git tag -a v0.2.0 -m "deconv 0.2.0" && git push origin v0.2.0`.
3. The `Image` workflow checks that the tag is the package version, builds the image, tests it, pushes that same image
   to ghcr.io, runs it from there and only then gives it the version tag. The full reference, with the digest, is in
   the summary of the run.
4. First release only: GitHub creates the package as private. Make it public in
   [its settings](https://github.com/users/maltenzo/packages/container/deconv/settings) (Danger Zone → Change
   visibility). This cannot be undone. The run warns while the image cannot be pulled without logging in.
5. Check it from another machine: `apptainer exec docker://ghcr.io/maltenzo/deconv@sha256:<digest> deconv --version`.
6. Create the GitHub release from the tag, with the changelog section and the full reference
   `ghcr.io/maltenzo/deconv@sha256:<digest>` in its notes.

If the publish job fails, use "Re-run failed jobs": it publishes the image already tested (kept for 7 days). Running
everything again builds another image, and the workflow refuses to replace a version that is already published.
