#!/bin/bash
# torch.compile and PT2E int8 baselines for YOLO26n on Linux or WSL (paper: "Latency against PyTorch"; docs/GUIDE.md).
# Environment, both overridable:
#   TCENV        Python environment with torch 2.15.0+cpu, ultralytics and opencv, with a g++ on its bin/ PATH
#                (Inductor's C++ backend needs one; a conda environment with gxx provides it). Default: ~/tcenv
#   TORCHAO_DIR  directory holding torchao 0.18.0 (pip install --target DIR torchao==0.18.0), put on PYTHONPATH.
#                Default: ~/tcq_extra
# usage: research/eval/run_tc.sh [ENV=VAL ...] -- <tc_int8.py arguments>
#   e.g. research/eval/run_tc.sh -- --mode fp32 --threads 1,8,16
#        research/eval/run_tc.sh -- --mode int8 --threads 1,8,16 --map --out rows.jsonl
TCENV=${TCENV:-$HOME/tcenv}
TORCHAO_DIR=${TORCHAO_DIR:-$HOME/tcq_extra}
export PATH="$TCENV/bin:$PATH"
export PYTHONPATH="$TORCHAO_DIR"
while [ "$1" != "--" ] && [ -n "$1" ]; do export "$1"; shift; done
[ "$1" = "--" ] && shift
cd "$(dirname "$0")" || exit 1
python tc_int8.py "$@" 2>&1 | grep -v -i -E "warn|_pytree|Failed to load|UserWarning" | tail -n 25
