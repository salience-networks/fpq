#!/bin/bash
# Round-1 PyTorch baselines for YOLO26n under WSL or Linux (paper: the eager and torch.compile rows of the speed
# tables; record research/results/torch_compile_wsl.jsonl). One process per configuration, threads 1, 8, 16, 24:
# eager, torch.compile (default mode), torch.compile with Inductor freezing, the same three in channels-last, and
# ONNX Runtime on the stock ONNX export (models/yolo26n.onnx, scripts/export_onnx.py).
# Environment as research/eval/run_tc.sh: TCENV (default ~/tcenv, with g++ on its bin/ PATH).
# usage: research/eval/tc_sweep.sh [OUT.jsonl]     (default research/results/torch_compile_wsl_rerun.jsonl)
TCENV=${TCENV:-$HOME/tcenv}
export PATH="$TCENV/bin:$PATH"
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
B="$ROOT/research/eval/tc_bench.py"
W="$ROOT/models/yolo26n.pt"
O="$ROOT/models/yolo26n.onnx"
OUT=${1:-$ROOT/research/results/torch_compile_wsl_rerun.jsonl}
for T in 1 8 16 24; do
  python "$B" "$W" "$T" --eager 2>/dev/null | tail -1 >> "$OUT"
  python "$B" "$W" "$T" 2>/dev/null | tail -1 >> "$OUT"
  python "$B" "$W" "$T" --freeze 2>/dev/null | tail -1 >> "$OUT"
done
for T in 1 8 16 24; do
  python "$B" "$W" "$T" --cl --eager 2>/dev/null | tail -1 >> "$OUT"
  python "$B" "$W" "$T" --cl 2>/dev/null | tail -1 >> "$OUT"
  python "$B" "$W" "$T" --cl --freeze 2>/dev/null | tail -1 >> "$OUT"
done
if [ -f "$O" ]; then
  for T in 1 8 16 24; do python "$B" "$O" "$T" 2>/dev/null | tail -1 >> "$OUT"; done
fi
cat "$OUT"
