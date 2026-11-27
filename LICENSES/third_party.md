# Third-party dependencies

Merged record for the whole repository (`packages/contracts`, `packages/data`, `packages/finetune`); the `finetune` section is at the end. One section per component. Licence closure is allowlist-only.

## Data front half: `indic_transcribe_data.{config,runner,ingest,audio,text,qa}`

Licences read from the installed package metadata (versions used for the v0.1.0 test run). Licence closure: only
dependencies with a recorded licence are used; the weak-copyleft items are dynamic-linked libraries used unmodified.

| Package | Version | Licence | Used for | Notes |
|---|---|---|---|---|
| `indic-transcribe-contracts` | 1.0.4 | repo licence (Apache-2.0) | schemas, registries, tokenizer gate | same repository (`packages/contracts`) |
| `numpy` | 2.5.5 | BSD-3-Clause (bundled: 0BSD, MIT, Zlib, CC0-1.0) | all signal maths | |
| `scipy` | 1.18.1 | BSD-3-Clause | Welch PSD (`scipy.signal.welch`) | |
| `pyarrow` | 26.0.1 | Apache-2.0 | deterministic Parquet IO | |
| `soundfile` | 0.14.0 | BSD-3-Clause | WAV/FLAC/OGG/AIFF decode and FLAC encode | wheel bundles `libsndfile` (LGPL-2.1-or-later), dynamically linked |
| `soxr` | 1.1.0 | LGPL-2.1-or-later | libsoxr VHQ resampler | binding to `libsoxr` (LGPL-2.1+), unmodified, dynamically linked; build fingerprint recorded in every stage key |
| `pyloudnorm` | 0.2.0 | MIT | ITU-R BS.1770 integrated loudness (LUFS) | |
| `webrtcvad-wheels` | 2.0.14.post1 | MIT (wrapper); WebRTC VAD C code is BSD-3-Clause | T1 voice activity detection | **chosen VAD**, see below |
| `regex` | 2026.11.19 | Apache-2.0 AND CNRI-Python | grapheme clusters (`\X`) for chars/second | |
| `pydantic` | 2.14.3 | MIT | strict recipe models | |
| `PyYAML` | 6.0.3 | MIT | recipe parsing (`SafeLoader` only) | |
| `jsonschema` | 4.26.0 | MIT | via contracts | |
| `sentencepiece` | 0.2.3 | Apache-2.0 | tokenizer gate (extra `tokenizer`) | |
| `pytest` | 9.2.0 | MIT | tests only | |
| `ffmpeg` / `ffprobe` (optional binary) | system | LGPL-2.1+ only if the build is `--disable-gpl --disable-nonfree` | fallback decoder for containers libsndfile cannot open (m4a/opus/...) | not bundled; decoded at native rate, never resampled; absent -> such files are `audio_decode_failure` |

### VAD choice

The planned target backend is Silero VAD (MIT), but Silero requires PyTorch/ONNX runtime, which the data front half
deliberately avoids (heavy, nondeterministic across builds). The T1 default is therefore **WebRTC VAD** (`webrtcvad-wheels`,
BSD-3-Clause C core + MIT wrapper, deterministic integer arithmetic, no model asset), smoothed to the QA rules
(min speech 200 ms, bridge gaps < 100 ms). An energy-threshold fallback (`models.vad.backend: energy`, no dependency) is
available. Silero stays the planned T2 backend; nothing here prevents adding it as a registered processor.

### Not used (excluded by the licence policy)

WADA reference code (the SNR here is a clean-room estimator calibrated by simulation, see `audio/signal.py::wada_snr`),
Brouhaha, DNSMOS, NISQA, pyannote, PANNs/YAMNet/CLAP, Presidio, Chromaprint.

## Long-form and Flex validation: `indic_transcribe_data.longform`, `indic_transcribe_data.flex`

| Dependency | Licence | Use | Notes |
|---|---|---|---|
| numpy | BSD-3-Clause | CTC Viterbi, boundary optimiser | runtime; the only third-party runtime dependency of these modules |
| pytest | MIT | tests | test-only |
| indic-transcribe-contracts | Apache-2.0 | reason codes, mode tuples, script checks | first-party |

No aligner, CTC model, tokenizer or audio is bundled or downloaded. The NeMo Forced Aligner adapter does not
import NeMo; a user who wires NFA, CTC-segmentation or any CTC model in brings it under their own licence and must
register it with `model_digest`, `license_id` and `score_calibration_id`.

## Data back half: `indic_transcribe_data.{dedup,split,mix,pack,report,attest,doctor}`

| Dependency | Licence | Use | Notes |
|---|---|---|---|
| lhotse | Apache-2.0 | `readback_lhotse` cross-check of the SHAR output; SHAR layout reference | runtime dependency; the writer itself is in-repo and does not call Lhotse |
| torch (CPU build is sufficient) | BSD-3-Clause | imported by Lhotse | transitive; not used directly |
| jinja2 | BSD-3-Clause | static HTML report template (autoescape on) | runtime; pulls in markupsafe (BSD-3-Clause) |
| pyarrow | Apache-2.0 | canonical / QA Parquet IO | runtime |
| soundfile (libsndfile) | BSD-3-Clause (libsndfile LGPL-2.1, dynamically linked wheel) | FLAC encode/decode, segment cutting | runtime |
| numpy | BSD-3-Clause | log-mel fingerprints, mixing simulation | runtime |
| urllib3 | MIT | imported by Lhotse (not declared by it) | runtime |
| huggingface_hub (optional extra `hub`) | Apache-2.0 | `itf fetch-model`, tokenizer from the model | optional; not part of the `itdb doctor` closure |
| PyYAML | MIT | `input_cfg` emission | runtime |
| jsonschema | MIT | contract validation (via contracts) | transitive |
| ffmpeg (external binary) | LGPL-2.1+ or GPL-2+ depending on the build | `itdb doctor` only inspects it; never bundled or invoked on data | system tool |

The log-mel fingerprint is implemented in-repo; no Chromaprint or other fingerprinting library is used.
The HTML report loads no external resources (no CDN, fonts, scripts or images).

Transitive runtime dependencies of the above (all permissive): attrs (MIT), cffi (MIT), pycparser (BSD-3-Clause),
jsonschema-specifications (MIT), referencing (MIT), rpds-py (MIT), typing-extensions (PSF-2.0).


## Transitive dependencies (release closure, from installed package metadata)

Installed with `lhotse`, `soundfile`, `pydantic`; not redistributed. `itdb doctor` fails on any closure member missing from this file.

| Package | Version | Licence |
|---|---|---|
| `annotated-types` | 0.8.0 | MIT |
| `audioop-lts` | 0.2.2 | PSF-2.0 |
| `audioread` | 3.1.0 | MIT |
| `click` | 8.5.1 | BSD-3-Clause |
| `cytoolz` | 1.2.0 | BSD-3-Clause |
| `filelock` | 4.2.4 | MIT |
| `fsspec` | 2026.9.0 | BSD-3-Clause |
| `intervaltree` | 3.2.1 | Apache-2.0 |
| `mpmath` | 1.3.0 | BSD |
| `networkx` | 3.7 | BSD-3-Clause |
| `packaging` | 26.3 | Apache-2.0 OR BSD-2-Clause |
| `pydantic-core` | 2.50.4 | MIT |
| `setuptools` | 78.1.0 | MIT |
| `sortedcontainers` | 2.4.0 | Apache-2.0 |
| `standard-aifc / standard-chunk / standard-sunau` | 3.13.0 | PSF-2.0 |
| `sympy` | 1.14.0 | BSD-3-Clause |
| `tabulate` | 0.10.0 | MIT |
| `toolz` | 1.2.0 | BSD-3-Clause |
| `tqdm` | 4.70.1 | MPL-2.0 AND MIT (weak file-level copyleft, used unmodified, not redistributed) |
| `typing-inspection` | 0.4.5 | MIT |


## Fine-tuning toolkit: `indic_transcribe_finetune` (`packages/finetune`)

Installed separately under their own licences and **not redistributed** here. All NeMo / PyTorch / Lightning imports are lazy;
the CPU install needs only OmegaConf, PyYAML and the contracts package.

| Dependency | Licence | Use | Notes |
|---|---|---|---|
| `omegaconf` | BSD-3-Clause | config composition (`itf resolve`) | runtime |
| `PyYAML` | MIT | config files | runtime |
| `indic-transcribe-contracts` | Apache-2.0 | schemas, registries, tokenizer lock | first-party, `packages/contracts` |
| `nemo_toolkit[asr]` 3.1.0 | Apache-2.0 | training, transcription, `.nemo` export | optional extra `nemo`; not bundled |
| PyTorch / PyTorch Lightning / Lhotse / SentencePiece | BSD-3-Clause / Apache-2.0 / Apache-2.0 / Apache-2.0 | via NeMo | transitive of the `nemo` extra |
| `safetensors` | Apache-2.0 | safetensors export package | optional extra `export` |
| `pytest` | MIT | tests | extra `dev` |

Model weights are not software dependencies and are **not** covered by this file: see `NOTICE`.

## GPU-torch runtime closure (installed by `pip install torch`/NeMo on the user's machine, not redistributed)

| Package | Licence | Notes |
|---|---|---|
| `triton` | MIT | transitive of torch |
| `colorama` | BSD-3-Clause | transitive (tqdm/click on Windows) |
| `cuda-bindings`, `cuda-pathfinder` | NVIDIA CUDA EULA / Apache-2.0 | transitive of the CUDA torch wheels |
| `nvidia-*` CUDA runtime wheels | NVIDIA proprietary (CUDA EULA) | accepted by prefix in `itdb doctor` |

### Transitive of `huggingface_hub` (extra `hub`, used by `itf fetch-model`)

| Package | Licence | Notes |
|---|---|---|
| `httpx2`, `httpcore2` | BSD-3-Clause | HTTP client of `huggingface_hub` |
| `h11` | MIT | transitive of `httpcore2` |
| `anyio` | MIT | transitive of `httpx2` |
| `idna` | BSD-3-Clause | transitive of `anyio` / `httpx2` / `requests` |
| `truststore` | MIT | transitive of `httpx2` |
| `hf-xet` | Apache-2.0 | transfer backend of `huggingface_hub` |
