"""Render launcher scripts from the ``cluster`` config block (pure string templating)."""
from __future__ import annotations

import re
import shlex
from importlib import resources
from string import Template

from ..errors import ConfigError


def _tmpl(name: str) -> Template:
    return Template((resources.files("indic_transcribe_finetune") / "launch" / name).read_text())


def _extra_env(cluster) -> dict:
    """``cluster.extra_env`` for the launcher. A credential is refused: the launcher is a plain file in the run dir
    (the resolved config redacts such values, the script would not). sbatch passes the submitting shell's environment
    to the job, so export credentials there."""
    from ..config.resolve import is_secret_key
    env = dict(cluster.get("extra_env") or {})
    bad = sorted(k for k in env if is_secret_key(k) or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", str(k)))
    if bad:
        raise ConfigError(f"cluster.extra_env {bad}: credentials (and names that are not shell identifiers) are not written "
                          "into the launcher script; export them in the shell that runs sbatch, or use your secret manager")
    return env


def render(cluster, run_name: str, config_path: str, model_path: str) -> str:
    kind = cluster.kind
    common = {"config_path": config_path, "model_path": model_path}
    if kind == "slurm":
        env = "\n".join(f"export {k}={shlex.quote(str(v))}" for k, v in _extra_env(cluster).items())
        img = cluster.get("container_image")
        return _tmpl("slurm.sbatch.tmpl").substitute(
            job_name=cluster.job_name or run_name, nodes=cluster.nodes, gpus_per_node=cluster.gpus_per_node,
            time_limit=cluster.time_limit,
            partition_line=f"#SBATCH --partition={cluster.partition}\n" if cluster.get("partition") else "",
            account_line=f"#SBATCH --account={cluster.account}\n" if cluster.get("account") else "",
            extra_env=env, container_args=f"--container-image={img} " if img else "", **common)
    if kind in ("torchrun", "local"):
        n = cluster.get("nnodes", 1)
        return _tmpl("torchrun.sh.tmpl").substitute(
            job_name=run_name, nnodes=n, nproc_per_node=cluster.nproc_per_node,
            rdzv_backend=cluster.get("rdzv_backend", "c10d"),
            rdzv_endpoint=cluster.get("rdzv_endpoint", "localhost:29500"), **common)
    raise ConfigError(f"unknown cluster.kind {kind!r}")
