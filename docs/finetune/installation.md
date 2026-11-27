# Installation

## Supported runtime

| | version | status |
|---|---|---|
| NVIDIA NeMo | 3.0.0 | **default install**: `nemo_toolkit[asr]==3.0.0` from PyPI; Core and Flex load with identical outputs to 3.1.0 |
| NVIDIA NeMo | 3.1.0 | supported when built from source (not on PyPI); the runtime the GPU smokes and memory table were measured on (`runtime.canonical.nemo`) |
| NeMo 2.8.0rc0 and the historical fork | | unsupported |

Anything else raises one actionable error unless you pass `--allow-untested` (the run is then stamped
`allow_untested` and is not contract-valid).

**The full install needs Python 3.12.** `constraints.txt` pins `numpy` 2.5.5 and `scipy` 1.18.1 (both need Python 3.12 or newer) and
`pyarrow` 26.0.1 / `regex` 2026.11.19 (3.11 or newer), so the pinned set cannot be installed on 3.10 or 3.11; `contracts`, `data` and `finetune` say
`requires-python = ">=3.12"`. The Realtime overlay package alone (`packages/rt_shim`) says `>=3.10`, but the supported install is
the full one on 3.12. The Realtime install overrides the `numpy` pin: `constraints-realtime.txt` pins `numpy` 2.4.6 (numba 0.65
needs numpy below 2.5) and `scripts/setup.sh` and `scripts/install.sh` drop `numpy==2.5.5` from `constraints.txt` first.

**What is pinned.** `constraints.txt` (in the repository root) pins the data-builder dependencies exactly and, for the NeMo
runtime, `tensorboard`, `tensorboard-data-server`, `protobuf` and `grpcio` to the versions of a NeMo 3.0.0 build that
worked on Python 3.12 (they stop the resolver from backtracking `tensorboard` to a release that fails against protobuf 7).
It does not pin PyTorch, CUDA, Lightning or FFmpeg, and the container digest in the Dockerfile is a placeholder (see
"Docker" below); a hashed lock file is a release-time step that has not been done. Which PyTorch / Lightning versions get
installed is therefore decided by the `nemo_toolkit[asr]==3.0.0` requirements at install time.

## Install

```bash
scripts/setup.sh                        # easiest: venv (Python 3.12) + NeMo 3.0.0 + all packages + doctors; --no-nemo for CPU only
```

`setup.sh` runs `python -m pip check` and an import smoke test (`torch.utils.tensorboard`, `nemo.collections.asr`; skipped
with `--no-nemo`) and fails with the cause when either fails. The script was re-run end to end in a fresh directory with an empty pip
cache on one Linux x86_64 node (247 s, every check passed); its failure branches were not exercised, and macOS, Windows and Docker are
not tested. Then accept the model licence on its Hugging Face page, log in (`huggingface-cli login` or `HF_TOKEN`) and run
`itf fetch-model` (downloads the gated `.nemo`, verifies its pinned sha256, prints the path). `--model` accepts
a path, `core` / `flex`, or `hf:bodhan-ai/indic-transcribe-core|flex`; data recipes take `models: {tokenizer: core|flex}`.

```bash
# from the repository root; installs contracts + data + finetune in one go (see ../../README.md)
scripts/install.sh                      # CPU only: config, gate, eval maths, guards, export packaging, tests
scripts/install.sh --nemo               # + NeMo 3.0.0 from PyPI (training, transcription, reload parity); safetensors is in the default set

# or by hand (contracts first: finetune depends on it by exact version, ==1.0.4)
pip install -e packages/contracts
pip install -e "packages/finetune[dev]"                 # CPU only
pip install -e "packages/finetune[dev,nemo,export,hub]"     # + NeMo 3.0.0 (PyPI) and safetensors
```

`indic-transcribe-contracts==1.0.4` is a plain dependency of `indic-transcribe-finetune`, resolved from the sibling
`packages/contracts` directory of this repository (there is no wheel to download). The exact version is also checked in code
(`itf doctor` prints `contracts source: contracts`).

All NeMo / torch / Lightning imports are lazy, so the CPU install is enough for `resolve`, `validate`,
`data-gate`, `scan`, `certify`, the scoring half of `eval`, and the packaging half of `export`.
If the contracts package is somehow absent, a small local fallback mirrors the v1 decisions; it cannot verify the tokenizer
lock and never yields contract-valid hashes (`itf doctor` prints `contracts source: fallback`). A normal install never uses it.

**GPU torch.** `pip install torch --index-url https://download.pytorch.org/whl/cu128` does nothing when a (CPU) torch is already installed: pin
the version. Two combinations were tested; no others are recommended: (a) the `scripts/setup.sh` venv on our H100 nodes resolved torch 2.15.0
(a CUDA build) with NeMo 3.0.0; (b) on a laptop RTX 3080, `pip install "torch==2.11.0+cu128" --index-url https://download.pytorch.org/whl/cu128 --extra-index-url https://pypi.org/simple`
over a CPU install worked with NeMo 3.0.0 (about 6.5 GB of wheels).

**Disk space.** Restoring the model unpacks the whole `.nemo` (about 4.9 GB) into `$TMPDIR` for every rank; each checkpoint is 3.7 to 4.5 GB for
`adapter_linear` (more when most parameters train). With `train.save_top_k` 5 (default) plan for about 7 checkpoints plus the unpacked model,
roughly 35 to 40 GB (`--set train.save_top_k=1`: about 15 to 20 GB). `itf train` checks free space at start.

**Without a GPU** the install, `itf doctor`, the test suites, `itdb`, `itf data-gate`, `itf validate` and `itf train --dry-run` work; training is
refused by design and `itf eval` runs on the CPU, slowly.

## Docker (experimental, NOT a supported v1 path)

> **Status: template only.** The image cannot be built from this tree: the verified NeMo 3.1.0 image digest and
> a release-time image digest are not committed, and there is no CI image build. Use the pip
> install above (cluster-verified on NeMo 3.1.0 and 3.0.0) until those exist.

The [Dockerfile](../../docker/finetune/Dockerfile) builds on the stock NeMo 3.1.0 image **pinned by digest**. The default digest
is a deliberate placeholder so an unpinned build fails. Models are mounted, never baked in; no token is used
at build time.

```bash
docker build --build-arg BASE_DIGEST=sha256:<verified> --build-arg CONTAINER_DIGEST=<digest> -f docker/finetune/Dockerfile -t itf .      # from the repository root
docker run --gpus all -v /models:/models:ro -v /data:/data -v /runs:/runs -e HF_TOKEN itf doctor --model /models/indic_transcribe_rt.nemo
```

## Verify

`itf doctor --model <.nemo>` loads the archive read-only (no unsafe members), checks the vocabulary size,
prompt format, tokenizer files against the contract lock and, with NeMo present, applies the shim and
reports the five capability probes (`aggregate_tokenizer`, `romanized_prompt_slot`, `lang_fallback`,
`max_token_len_filter`, `casefold_validation_wer`). When NeMo is installed but the training imports fail (a venv
left inconsistent by an interrupted or backtracked `pip install`), `itf doctor` prints `error: broken environment: ...`
and exits 1; delete the venv and re-run `scripts/setup.sh`.
