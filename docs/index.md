# Documentation

Start with the [root README](../README.md) (install, quickstart, real-data workflow, QA table, evidence, limitations).

## Data builder (`itdb`): [docs/data](data/)

| Page | Contents |
|---|---|
| [front_half.md](data/front_half.md) | ingest, audio canonicalisation, text normalisation, QA, Flex validation, finalize |
| [back_half.md](data/back_half.md) | dedup, splits, mix, packing, read-back, HTML report, attestation |
| [interfaces.md](data/interfaces.md) | `final/` and run-dir layouts, columns, schemas |
| [realtime_text.md](data/realtime_text.md) | realtime family: text contract, transliteration, survival gate |
| [known_limitations.md](data/known_limitations.md) | what the data builder does not do |
| [contracts_requests.md](data/contracts_requests.md) | change requests against the contracts package (status log) |

## Fine-tuning toolkit (`itf`): [docs/finetune](finetune/)

| Page | Contents |
|---|---|
| [installation.md](finetune/installation.md) | runtime, install, Docker template, verification |
| [data.md](finetune/data.md) | manifests and the data gate |
| [configuration.md](finetune/configuration.md) | config groups and overrides (tree: [configs/](../configs/README.md)) |
| [regimes_and_presets.md](finetune/regimes_and_presets.md) | the four regimes and the 24/48/80 GB presets |
| [hyperparameters.md](finetune/hyperparameters.md) | learning rates, steps, recipes by data size |
| [forgetting.md](finetune/forgetting.md) | forgetting certification and publish state |
| [evaluation.md](finetune/evaluation.md) | `itf eval`, normalisation, safety metrics |
| [export.md](finetune/export.md) | `.nemo`, safetensors, adapter-only, parity |
| [troubleshooting.md](finetune/troubleshooting.md) · [faq.md](finetune/faq.md) | |

## Shared contracts: [packages/contracts](../packages/contracts/README.md)

Examples and templates: [examples/](../examples/README.md) · [recipes/](../recipes/) · [docker/](../docker/).
