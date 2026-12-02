#!/usr/bin/env bash
# Create the Python environment used for model evaluation and simulation (Linux x86_64, NVIDIA GPU).
#   bash environment/install_gpu.sh [VENV_DIR]      (default: .venv-gpu in the repository root)
set -eu
HERE="$(cd "$(dirname "$0")" && pwd)"
VENV="${1:-$HERE/../.venv-gpu}"
command -v uv >/dev/null || { echo "install uv first: https://docs.astral.sh/uv/"; exit 1; }
uv python install 3.12
[ -d "$VENV" ] || uv venv "$VENV" --python 3.12 --seed
uv pip install --python "$VENV/bin/python" --index-strategy unsafe-best-match \
  --override "$HERE/overrides.txt" -r "$HERE/requirements-gpu.txt"
# warp-lang 1.18.0 from PyPI is built for CUDA 13 (driver >= 580). With an older driver use the CUDA 12 build:
#   uv pip install --python "$VENV/bin/python" --no-deps --reinstall \
#     "warp-lang @ https://github.com/NVIDIA/warp/releases/download/v1.18.0/warp_lang-1.18.0%2Bcu12-py3-none-manylinux_2_28_x86_64.whl"
"$VENV/bin/python" -c "import torch; print('torch', torch.__version__, 'CUDA available:', torch.cuda.is_available())"
