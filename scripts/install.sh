#!/usr/bin/env bash
# One-command editable install of all three packages from the repository checkout.
#   scripts/install.sh            CPU install: contracts + data (+tokenizer,test) + finetune (+dev,export)
#   scripts/install.sh --nemo     additionally install NeMo 3.0.0 from PyPI (nemo_toolkit[asr]==3.0.0) (training / transcription)
# Run inside the virtualenv you want to use. Contracts is installed first: finetune and data depend on it by exact version.
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${PYTHON:-python}"
EXTRAS_FT="dev,export,hub"
[ "${1:-}" = "--nemo" ] && EXTRAS_FT="dev,export,hub,nemo"
"$PY" -m pip install -c constraints.txt -e packages/contracts -e "packages/data[tokenizer,hub,test]"
"$PY" -m pip install -c constraints.txt -e "packages/finetune[${EXTRAS_FT}]"
# Realtime model only: the overlay that lets stock NeMo load it (no dependencies; it needs NeMo at import time)
[ -d packages/rt_shim ] && "$PY" -m pip install --no-deps -e packages/rt_shim
# ... and, with --nemo, the numba stack its RNNT training loss was verified with (newer numba fails in that loss)
if [ -d packages/rt_shim ] && [ "${1:-}" = "--nemo" ]; then
  RTC="$(mktemp)"; grep -v '^numpy==' constraints.txt > "$RTC"   # constraints-realtime.txt overrides the numpy pin
  "$PY" -m pip install -c "$RTC" -c constraints-realtime.txt numpy numba numba-cuda nvidia-cuda-nvcc-cu12
  rm -f "$RTC"
fi
"$PY" -m pip check || true
itdb --version && itf --version
