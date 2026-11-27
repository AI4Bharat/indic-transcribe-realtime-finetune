# EXPERIMENTAL / UNSUPPORTED for v1: template only, not built or verified. Use the pip install in the README.
# syntax=docker/dockerfile:1
# CPU image for the data builder. Pin the base image by digest for a release build (an unpinned build fails on purpose):
#   docker build --build-arg BASE_DIGEST=sha256:<verified digest> -f docker/data/Dockerfile -t indic-transcribe-data .   # run from the repository root
# NeMo is NOT in this image: the NeMo-tar read-back needs a NeMo 3.x environment (set ITDB_NEMO_PYTHON), see README.
ARG BASE_IMAGE=python
ARG BASE_DIGEST=sha256:REPLACE_WITH_VERIFIED_PYTHON_3_12_DIGEST
FROM ${BASE_IMAGE}@${BASE_DIGEST}

ENV PYTHONDONTWRITEBYTECODE=1 PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg libsndfile1 && rm -rf /var/lib/apt/lists/*
RUN useradd --create-home --uid 10001 itdb && mkdir -p /data /work /assets && chown -R itdb /data /work /assets
WORKDIR /opt/itdb
COPY constraints.txt LICENSE NOTICE ./
COPY packages/contracts ./packages/contracts
COPY packages/data ./packages/data
COPY recipes ./recipes
RUN pip install -c constraints.txt ./packages/contracts "./packages/data[tokenizer]" && itdb --version

USER itdb
VOLUME ["/data", "/work", "/assets"]
ENTRYPOINT ["itdb"]
