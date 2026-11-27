#!/usr/bin/env bash
# One-command first-time setup: venv (Python 3.12) + NeMo 3.0.0 + the three packages + both doctors.
#   scripts/setup.sh [--venv DIR] [--no-nemo]      default venv: .venv ; --no-nemo = CPU-only (no training / decoding)
# Afterwards:  source .venv/bin/activate ; itf doctor --model /path/to/indic_transcribe_rt.nemo
set -euo pipefail
cd "$(dirname "$0")/.."
VENV=".venv"; NEMO=1
while [ $# -gt 0 ]; do
  case "$1" in
    --venv) VENV="$2"; shift 2 ;;
    --no-nemo) NEMO=0; shift ;;
    -h|--help) sed -n 2,5p "$0"; exit 0 ;;
    *) echo "unknown option: $1 (see --help)" >&2; exit 2 ;;
  esac
done

# pick Python 3.12: constraints.txt pins numpy 2.5.5 / scipy 1.18.1 (need >= 3.12) and NeMo 3.0.0 is documented for 3.12 only
PY="${PYTHON:-}"
if [ -z "$PY" ]; then
  for c in python3.12 python3; do
    if command -v "$c" >/dev/null 2>&1 && "$c" -c 'import sys; sys.exit(0 if sys.version_info[:2] == (3,12) else 1)' 2>/dev/null; then PY="$c"; break; fi
  done
fi
if [ -z "$PY" ]; then
  echo "error: no Python 3.12 found (the pinned constraints.txt need 3.12; NeMo 3.0.0 is documented for 3.12)." >&2
  echo "       install one (e.g. 'uv python install 3.12' or your package manager) or set PYTHON=/path/to/python3.12" >&2
  exit 1
fi
"$PY" -c 'import sys; sys.exit(0 if sys.version_info[:2] == (3,12) else 1)' || { echo "error: $PY is not Python 3.12" >&2; exit 1; }
for tool in ffmpeg; do command -v "$tool" >/dev/null 2>&1 || echo "warning: $tool not found on PATH (needed by the data builder); install it with your package manager" >&2; done
{ ldconfig -p 2>/dev/null | grep libsndfile >/dev/null; } || echo "warning: libsndfile not found (apt install libsndfile1)" >&2

echo ">> creating $VENV with $($PY --version)"
if ! "$PY" -m venv "$VENV" 2>/dev/null; then
  rm -rf "$VENV"
  if ! "$PY" -m virtualenv --version >/dev/null 2>&1; then
    VT="$(mktemp -d)"
    echo ">> 'python -m venv' unavailable (Debian/Ubuntu: apt install python3-venv); bootstrapping virtualenv from PyPI into $VT"
    "$PY" -m pip install --quiet --target "$VT" virtualenv >/dev/null 2>&1 && export PYTHONPATH="$VT${PYTHONPATH:+:$PYTHONPATH}" || true
  fi
  if "$PY" -m virtualenv --version >/dev/null 2>&1; then
    "$PY" -m virtualenv "$VENV"
  else
    echo "error: cannot create a venv with $PY (the venv/ensurepip module is missing)." >&2
    echo "       fix: apt install python3.12-venv   or   pip install --target ~/vtool virtualenv && PYTHONPATH=~/vtool   or install uv, then re-run" >&2
    exit 1
  fi
fi
unset PYTHONPATH   # the bootstrap dir must not leak into the venv (pip would treat its packages as installed)
# shellcheck disable=SC1091
source "$VENV/bin/activate"
python -m pip install --upgrade pip wheel >/dev/null
if [ "$NEMO" = 0 ]; then
  echo ">> CPU-only: installing the CPU wheel of torch first (lhotse needs torch; avoids a multi-GB CUDA download)"
  python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
fi
echo ">> installing contracts, data builder and fine-tuning toolkit"
python -m pip install -c constraints.txt -e packages/contracts -e "packages/data[tokenizer,hub,test]"
python -m pip install -c constraints.txt -e "packages/finetune[dev,export,hub]"
if [ "$NEMO" = 1 ]; then
  echo ">> installing NeMo 3.0.0 (large download)"
  python -m pip install "nemo_toolkit[asr]==3.0.0" -c constraints.txt
fi
if [ -d packages/rt_shim ]; then   # Realtime model only: the overlay, and the numba stack its RNNT training loss needs
  echo ">> installing the Realtime overlay (indic_transcribe_rt_shim)"
  python -m pip install --no-deps -e packages/rt_shim
  if [ "$NEMO" = 1 ]; then   # constraints-realtime.txt overrides the numpy pin (see the comment in that file)
    RTC="$(mktemp)"; grep -v '^numpy==' constraints.txt > "$RTC"
    python -m pip install -c "$RTC" -c constraints-realtime.txt numpy numba numba-cuda nvidia-cuda-nvcc-cu12
    rm -f "$RTC"
  fi
fi
echo ">> checking the environment (pip check; NeMo import smoke unless --no-nemo)"
REMEDY="delete $VENV and re-run scripts/setup.sh; if pip printed 'Skipping page ... Content-Type: Unknown' for a PyPI index page, that is the cause: re-run"
if ! PIPCHECK="$(python -m pip check 2>&1)"; then
  echo "error: pip check found a broken dependency set:" >&2
  echo "$PIPCHECK" >&2
  echo "       fix: $REMEDY" >&2
  exit 1
fi
if [ "$NEMO" = 1 ]; then
  if ! SMOKE="$(python -c 'import torch.utils.tensorboard, nemo.collections.asr' 2>&1)"; then
    echo "error: NeMo import smoke failed (torch.utils.tensorboard, nemo.collections.asr):" >&2
    echo "$SMOKE" | tail -n 5 >&2
    echo "       likely a tensorboard/protobuf mismatch from a partial install; fix: $REMEDY" >&2
    exit 1
  fi
fi
echo ">> doctors"
itdb doctor --repo . || { echo "itdb doctor reported problems (see above)" >&2; exit 1; }
itf doctor
cat <<MSG

Setup done. Next:
  source $VENV/bin/activate
  itf doctor --model /path/to/indic_transcribe_rt.nemo   # the released .nemo, as a local file
MSG
