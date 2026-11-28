#!/usr/bin/env bash
# Build the DexJoCo venv: MuJoCo 3.4.0 + numpy 1.26.4 (DexJoCo's pins) + torch/diffusers and the
# rest of the openworld runtime, without robosuite/robocasa/lerobot (see requirements/dexjoco.txt).
# DexJoCo cannot share the main venv: robocasa asserts mujoco==3.3.1 and numpy==2.2.5 at import.
#
#   bash scripts/setup_dexjoco_venv.sh [--venv DIR] [--dexjoco-src DIR] [--repo DIR] [--python VER] [--req FILE]
#
# Defaults (each can also be given as an environment variable):
#   VENV          /data/$USER/venvs/dexjoco   (a large local disk; on another machine pass --venv)
#   DEXJOCO_SRC   ~/proj/dexjoco/dexjoco      (the directory holding DexJoCo's pyproject.toml)
#   REPO          the checkout this script lives in (installed editable, --no-deps)
#   REQ           requirements/dexjoco.txt next to this script
#   PYTHON        3.11, the only accepted version: requirements/dexjoco.txt is a CPython 3.11
#                 freeze (accelerate, scipy, matplotlib, jax, ... pins need >= 3.11; DexJoCo < 3.12)
#   UV_CACHE_DIR  /data/$USER/cache/uv        (keep it on the same filesystem as VENV so uv can
#                                              hardlink instead of copying ~6.5 GB)
# The defaults fit the lab server (docs/DEXJOCO.md section 11); where /data/$USER does not exist the
# script stops and asks for --venv / UV_CACHE_DIR instead of failing half-way.
#
# The requirements are a full freeze; the venv is synced to exactly that set (re-running the
# script on an existing venv removes stray packages), then dexjoco and openworld are installed
# editable on top. Re-running is safe.
set -euo pipefail

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
REPO=${REPO:-$HERE}
REQ=${REQ:-$HERE/requirements/dexjoco.txt}
DATA_ROOT=/data/${USER:-$(id -un)}
VENV=${VENV:-$DATA_ROOT/venvs/dexjoco}
DEXJOCO_SRC=${DEXJOCO_SRC:-$HOME/proj/dexjoco/dexjoco}
PYTHON=${PYTHON:-3.11}
UV_CACHE_DIR=${UV_CACHE_DIR:-$DATA_ROOT/cache/uv}

while [ $# -gt 0 ]; do
  case "$1" in
    --venv) VENV=$2; shift 2 ;;
    --dexjoco-src) DEXJOCO_SRC=$2; shift 2 ;;
    --repo) REPO=$2; shift 2 ;;
    --python) PYTHON=$2; shift 2 ;;
    --req) REQ=$2; shift 2 ;;
    -h|--help) sed -n '2,23p' "$0"; exit 0 ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
done

export PATH="$HOME/.local/bin:$PATH"   # non-interactive shells often lack it (uv lives there)
die() { echo "setup_dexjoco_venv: $*" >&2; exit 1; }
command -v uv >/dev/null || die "uv not found (install it: curl -LsSf https://astral.sh/uv/install.sh | sh)"
[ -f "$REQ" ] || die "$REQ not found"
case "$PYTHON" in
  3.11|3.11.*|cpython-3.11*) ;;
  *) die "--python $PYTHON: $REQ is a CPython 3.11 freeze (several pins need >= 3.11, DexJoCo needs < 3.12); use 3.11" ;;
esac
for d in "$(dirname "$VENV")" "$UV_CACHE_DIR"; do
  p=$d; while [ ! -e "$p" ]; do p=$(dirname "$p"); done
  [ -w "$p" ] || die "cannot create $d ($p is not writable): pass --venv DIR and set UV_CACHE_DIR to a writable disk with ~7 GB free (same filesystem for both)"
done
export UV_CACHE_DIR
[ -f "$REPO/pyproject.toml" ] || die "no pyproject.toml in $REPO"
[ -f "$DEXJOCO_SRC/pyproject.toml" ] && grep -q '^name = "dexjoco"' "$DEXJOCO_SRC/pyproject.toml" \
  || die "$DEXJOCO_SRC is not DexJoCo's package dir (git clone https://github.com/brave-eai/dexjoco; use <clone>/dexjoco)"

echo "venv:        $VENV"
echo "dexjoco src: $DEXJOCO_SRC ($(git -C "$DEXJOCO_SRC" rev-parse --short HEAD 2>/dev/null || echo 'no git'))"
echo "repo:        $REPO"
echo "requirements: $REQ"
echo "uv cache:    $UV_CACHE_DIR"
mkdir -p "$UV_CACHE_DIR" "$(dirname "$VENV")"

t0=$(date +%s)
[ -x "$VENV/bin/python" ] || uv venv --python "$PYTHON" "$VENV"
PY=$VENV/bin/python
"$PY" -c 'import sys; assert sys.version_info[:2] == (3, 11), sys.version' \
  || die "$VENV runs $("$PY" -V 2>&1), not Python 3.11 (remove it or pass another --venv)"
uv pip sync --python "$PY" "$REQ"
uv pip install --python "$PY" --no-deps -e "$DEXJOCO_SRC" -e "$REPO"
echo "installed in $(( $(date +%s) - t0 ))s"

echo "--- uv pip check (decord's 'built for a different platform' warning also shows in the main venv):"
uv pip check --python "$PY" || true

echo "--- import check:"
"$PY" -I - <<'PY'
import importlib.metadata as md
import importlib.util

import dexjoco
import mujoco
import numpy
import torch

import openworld.sim  # noqa: F401  (must not pull in robosuite)

assert mujoco.__version__ == "3.4.0", mujoco.__version__
assert numpy.__version__ == "1.26.4", numpy.__version__
for bad in ("robosuite", "robocasa", "lerobot"):
    assert importlib.util.find_spec(bad) is None, f"{bad} must not be installed in the DexJoCo venv"
for p in ("python", "mujoco", "numpy", "gymnasium", "scipy", "torch", "diffusers", "transformers", "pandas"):
    v = __import__("sys").version.split()[0] if p == "python" else md.version(p)
    print(f"  {p}=={v}")
print("  dexjoco from", dexjoco.__file__)
print("  openworld from", importlib.util.find_spec("openworld").origin)
print("  torch.cuda.is_available():", torch.cuda.is_available(), "(needs a GPU node)")
PY
du -sh "$VENV" 2>/dev/null | sed 's/^/--- venv size (hardlinks into the uv cache count once per filesystem): /'
echo "done. Use it with: $PY scripts/collect_sim_data.py ...   (MUJOCO_GL=egl, see docs/DEXJOCO.md)"
