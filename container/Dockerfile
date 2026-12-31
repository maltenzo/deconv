# deconv with the atlas and plotting extras, plus R with BayesPrism. Build from the repository root (container/README.md):
#   docker build -f container/Dockerfile -t deconv .
# FROM lines are pinned by the digest of the multi-arch index; the tag before the digest is only informative.

FROM ghcr.io/astral-sh/uv:0.14.0@sha256:63f073253f2826c7776cfd6072c08003422c4ada0ed87c7edc734ad2358f2c7f AS uv

FROM python:3.13-slim@sha256:8ecf205d1da0963036b80808e1d91b2a92c6eb305ecf9e663b5b4934e33d0f1f AS base


# Python environment, from uv.lock
FROM base AS python-env
COPY --from=uv /uv /usr/local/bin/uv
ENV UV_PROJECT_ENVIRONMENT=/opt/venv UV_PYTHON=/usr/local/bin/python3.13 UV_PYTHON_DOWNLOADS=never \
    UV_LINK_MODE=copy UV_NO_CACHE=1
WORKDIR /build
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-dev --extra atlas --extra plotting --no-install-project
COPY README.md LICENSE ./
COPY src src
# Bytecode is compiled here because the image runs read-only: otherwise every process would compile it again
RUN uv sync --locked --no-dev --extra atlas --extra plotting --no-editable \
    && find /opt/venv/lib -name tests -type d -prune -exec rm -rf {} + \
    && /opt/venv/bin/python -m compileall -q -j 0 /opt/venv/lib


FROM scratch AS bayesprism-src
# BayesPrism 2.2.3 (Danko-Lab), pinned to a commit
ADD --checksum=sha256:888a96364613755e3a894430c900e79f93c967baaca409915e9728a8ad8182c7 \
    https://github.com/Danko-Lab/BayesPrism/archive/19052052a6f30833b27e2148294459b0ba2f923e.tar.gz /bayesprism.tar.gz


FROM base AS runtime
# - procps: Nextflow needs ps for the task metrics.
# - r-*: R and the dependencies of BayesPrism, precompiled by Debian.
# - The compilers and headers that the Bioconductor packages pull in are not needed at run time. They are purged in
#   the same layer, or they would still take space; dpkg is forced because the R packages declare them.
# - The font cache is written again with whole-second times, those that survive in every image format: a cache that
#   looks outdated gives errors on a read-only root.
RUN --mount=from=bayesprism-src,target=/src \
    export DEBIAN_FRONTEND=noninteractive \
    && apt-get update \
    && apt-get install -y --no-install-recommends procps \
        r-base-core r-cran-matrix r-cran-nmf r-cran-snowfall r-cran-gplots \
        r-bioc-biocparallel r-bioc-scran r-bioc-summarizedexperiment \
    && mkdir /tmp/bp \
    && tar -xzf /src/bayesprism.tar.gz -C /tmp/bp --strip-components=1 \
    && R CMD INSTALL /tmp/bp/BayesPrism \
    && dpkg-query -Wf '${Package}\n' \
        | grep -E '^(libboost.*-dev|libboost.*[0-9]-dev|gcc|g\+\+|cpp|libgcc-.*-dev|libstdc\+\+-.*-dev|libc6-dev|linux-libc-dev|libasan|libtsan|libubsan|liblsan|libitm|libgomp.*-dev|libhwasan|libatomic.*-dev|libcc1|binutils|make|dpkg-dev|r-base-dev)' \
        | xargs -r dpkg --purge --force-depends \
    && find /usr/share/fonts /usr/local/share/fonts -type d -exec touch -d "@$(date +%s)" {} + \
    && fc-cache -f \
    && apt-get clean \
    && rm -rf /tmp/bp /var/lib/apt/lists/* /usr/share/doc /usr/share/man /usr/share/info /usr/share/locale \
    && Rscript -e 'library(BayesPrism)'

COPY --from=python-env /opt/venv /opt/venv

# R_LIBS_USER: do not load R packages from a mounted home directory instead of those of the image
ENV PATH=/opt/venv/bin:/usr/local/bin:/usr/local/sbin:/usr/sbin:/usr/bin:/sbin:/bin \
    LC_ALL=C.UTF-8 \
    PYTHONUNBUFFERED=1 \
    MPLBACKEND=Agg \
    R_LIBS_USER=NULL

# No ENTRYPOINT: Nextflow runs `bash -ue .command.sh` in the image
CMD ["deconv", "--help"]

ARG VERSION=dev
ARG REVISION=unknown
LABEL org.opencontainers.image.source="https://github.com/maltenzo/deconv" \
      org.opencontainers.image.title="deconv" \
      org.opencontainers.image.description="Bulk deconvolution with a single-cell reference (deconv, with R and BayesPrism)" \
      org.opencontainers.image.licenses="MIT" \
      org.opencontainers.image.version="$VERSION" \
      org.opencontainers.image.revision="$REVISION"


# The test suite against the package installed in the runtime image; never published:
#   docker build -f container/Dockerfile --target test -t deconv-test . && docker run --rm deconv-test
FROM runtime AS test
WORKDIR /opt/tests
COPY pyproject.toml uv.lock ./
RUN --mount=from=uv,source=/uv,target=/usr/local/bin/uv \
    UV_PROJECT_ENVIRONMENT=/opt/venv UV_PYTHON_DOWNLOADS=never UV_NO_CACHE=1 UV_LINK_MODE=copy \
    uv sync --locked --only-group dev --inexact
COPY tests tests
CMD ["python", "-m", "pytest", "-q", "-p", "no:cacheprovider"]


# The default target is the image without the tests
FROM runtime
