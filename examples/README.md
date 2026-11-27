# Examples

| Path | What | Status |
|---|---|---|
| [`slurm/train_adapter.sbatch`](slurm/train_adapter.sbatch) | adapter fine-tune of the released model on one 8-GPU node; generate the real launcher with `itf train --cluster slurm --launch` | unverified (multi-GPU training is not yet verified end to end) |
| [`../docker/`](../docker/) | Dockerfile templates (data builder, fine-tuning toolkit) | unverified templates; base digests are release-time inputs |
