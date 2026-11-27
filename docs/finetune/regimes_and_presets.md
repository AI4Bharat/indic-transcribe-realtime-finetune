# Regimes and presets

A **regime** decides which parameters train. A **preset** sets memory-driven batch geometry. Pair them
deliberately; `itf validate` warns when a preset is used with a regime it was not sized for.

| regime | trains | expected trainable fraction | notes |
|---|---|---|---|
| `adapter_linear` | LinearAdapter modules only (dim 128, pre-norm, dropout 0.05, encoder + decoder) | 0.05 % to 5 % | the low-memory regime; save, strict reload and decode parity verified on NeMo 3.1.0 (Core and Flex smokes); long-run stability not yet measured |
| `decoder_only` | `transf_decoder`, `log_softmax` | 10 % to 70 % | |
| `encoder_frozen` | decoder, head, `encoder_decoder_proj` (+ `transf_encoder` where present) | 10 % to 75 % | |
| `full_ft` | everything | 95 % to 100 % | highest forgetting risk; on one language without replay it made held-out WER worse, also for that language ([hyperparameters](hyperparameters.md)) |

Startup prints and saves `parameter_report.json`; zero matched parameters, or a trainable fraction outside
the regime's range, fails before training.

| preset | max clip | microbatch audio | accum | designed for | status |
|---|---|---|---|---|---|
| `quickstart_24gb` | 20 s | 40 s, <= 4 cuts | 4 | `adapter_linear` | **unverified**: no "24 GB supported" claim until Core and Flex adapter smokes pass on a real 24 GB GPU with >= 10 % peak-memory headroom |
| `quickstart_48gb` | 30 s | 120 s, <= 8 cuts | 2 | `encoder_frozen` | unverified |
| `quickstart_80gb` | 40 s | 240 s, <= 16 cuts | 2 | `full_ft` | unverified |

**Measured peak memory** (NeMo 3.1.0, one H100 80 GB, bf16-mixed, 2 steps, preset micro-batch, short clips): Core `adapter_linear` 9.1 GiB with
`quickstart_24gb`, `decoder_only` 12.2 GiB and `encoder_frozen` 11.5 GiB with `quickstart_48gb`, `full_ft` 35.0 GiB with `quickstart_80gb`;
Flex `adapter_linear` 9.6 GiB, `decoder_only` 11.8 GiB, `encoder_frozen` 11.1 GiB, `full_ft` 35.6 GiB with the same presets. These are lower
bounds: longer clips raise them. `adapter_linear` + `quickstart_24gb` also passed 20 steps (about 19 s clips, Core and Flex, peak 9.15 GiB)
under a 24 GB memory cap **emulated on an H100**, and ran 10 steps on a 16 GB RTX 3080 Laptop GPU (peak 10.9 GB Core, 11.1 GB Flex by
`nvidia-smi`, about 4 s clips). None was measured on a real 24 GB card. See the README table.

All presets are conservative starting points with bf16-mixed precision; activation checkpointing, label smoothing and target-length limits are those of the released model config (not exposed in v1); they
are not measured. No memory profiler is shipped in this release.
