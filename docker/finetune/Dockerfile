# EXPERIMENTAL / UNSUPPORTED for v1: template only, not built or verified. Use the pip install in the README.
# syntax=docker/dockerfile:1
# Release image: stock NeMo 3.1.0 (canonical runtime) + this toolkit.
#
# UNVERIFIED / release-blocking: the base image MUST be pinned by digest taken from the NGC image that
# passed the NeMo 3.1.0 lab smoke. The default below is a deliberate placeholder so an unpinned build fails
# loudly instead of silently using a floating tag:
#   docker build --build-arg BASE_DIGEST=sha256:<verified digest> --build-arg CONTAINER_DIGEST=<this image digest> \
#     -f docker/finetune/Dockerfile .      (run from the repository root)
ARG BASE_IMAGE=nvcr.io/nvidia/nemo
ARG BASE_DIGEST=sha256:REPLACE_WITH_VERIFIED_NEMO_3_1_0_DIGEST
FROM ${BASE_IMAGE}@${BASE_DIGEST}

ARG CONTAINER_DIGEST=unknown
ARG SHIM_COMMIT=unknown
ENV PYTHONDONTWRITEBYTECODE=1 PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1 \
    ITF_CONTAINER_DIGEST=${CONTAINER_DIGEST} ITF_SHIM_COMMIT=${SHIM_COMMIT} \
    HF_HOME=/cache/hf TORCH_HOME=/cache/torch

# Non-root user; no credentials are baked in (pass HF_TOKEN / WANDB_API_KEY at run time, never at build time).
RUN useradd --create-home --uid 10001 itf && mkdir -p /cache /models /data /runs && chown -R itf /cache /models /data /runs
WORKDIR /opt/itf
COPY LICENSE NOTICE ./
# Contracts come from this repository (packages/contracts, exact version checked by the finetune package).
COPY packages/contracts ./packages/contracts
COPY packages/finetune ./packages/finetune
RUN pip install ./packages/contracts && pip install "./packages/finetune[export]" && itf --version

USER itf
VOLUME ["/models", "/data", "/runs", "/cache"]
# Model files are mounted, never copied into the image: -v /path/to/models:/models:ro
ENTRYPOINT ["itf"]
CMD ["doctor"]
