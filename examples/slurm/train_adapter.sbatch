#!/bin/bash
# Example: adapter fine-tune on one 8-GPU node. UNVERIFIED: --cluster slurm and 8 ranks have not been run (Core ran on 2 and 3 GPUs with torchrun; Flex ran once on 2 GPUs with torchrun).
# Generate and inspect the launcher instead of editing this file by hand:
#   itf train --regime adapter_linear --preset quickstart_24gb --cluster slurm \
#       --model /models/indic_transcribe_rt.nemo --launch \
#       --set run.name=my-adapter --set run.output_dir=/runs \
#       --set data.manifest_filepath=/data/train.jsonl \
#       --set data.validation_manifest=/data/dev.jsonl \
#       --set data.gate.attestation_path=/data/gate_attestation.json
# (the pinned release sha256 and revision are the defaults of base_model; --cluster slurm sets trainer.num_nodes / devices from
#  cluster.nodes / cluster.gpus_per_node; export credentials in the shell that runs sbatch, not in cluster.extra_env)
# then:  sbatch /runs/my-adapter/train.sbatch
#SBATCH --job-name=itf-adapter
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=8
#SBATCH --gpus-per-node=8
#SBATCH --time=12:00:00
#SBATCH --signal=USR1@600
set -euo pipefail
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
# Credentials come from your environment or secret manager, never from this file:
#   export WANDB_API_KEY=...   export HF_TOKEN=...
srun python -m indic_transcribe_finetune.train.run \
  --config /runs/my-adapter/resolved_config.yaml --model /models/indic_transcribe_rt.nemo
# Resume: submit the same script again. A changed config hash is refused, and so is a changed world size once a checkpoint exists.
