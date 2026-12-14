#!/bin/sh
# User-space PyTorch environment for the torch.compile and PT2E baselines under WSL or Linux (no sudo): micromamba,
# conda-forge Python 3.12 with g++ 13 for Inductor, and the pinned packages of requirements/wsl-torch.txt; torchao
# 0.18.0 goes into a separate folder that research/eval/run_tc.sh puts on PYTHONPATH (docs/GUIDE.md, "Baselines").
# usage: research/eval/wsl_setup.sh      (TCENV, TORCHAO_DIR override ~/tcenv and ~/tcq_extra)
set -e
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
TCENV=${TCENV:-$HOME/tcenv}
TORCHAO_DIR=${TORCHAO_DIR:-$HOME/tcq_extra}
MM="$HOME/mm/bin/micromamba"
if [ ! -x "$MM" ]; then
  mkdir -p "$HOME/mm/bin"
  curl -fsSL -o "$MM" https://github.com/mamba-org/micromamba-releases/releases/latest/download/micromamba-linux-64
  chmod +x "$MM"
fi
export MAMBA_ROOT_PREFIX="$HOME/mm/root"
if [ ! -x "$TCENV/bin/python" ]; then
  "$MM" create -y -p "$TCENV" -c conda-forge python=3.12 gxx=13 pip
fi
"$TCENV/bin/python" -m pip install -r "$ROOT/requirements/wsl-torch.txt"
"$TCENV/bin/python" -m pip install --no-deps --target "$TORCHAO_DIR" torchao==0.18.0
"$TCENV/bin/python" -c "import torch; print('torch', torch.__version__, torch.backends.cpu.get_cpu_capability())"
echo SETUP_DONE
