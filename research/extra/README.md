# Supporting experiments

One-off scripts behind numbers in the paper and the reports that are not part of the converter or the main
harnesses. They were run from a scratch folder and are kept here so that every reported number has its script. Run
them from the repository root with the main environment.

| Script | Paper item | Usage |
|---|---|---|
| `abl_map.py` | accuracy ablation ("Where the accuracy goes"): fp32 PyTorch with one source of int8 error at a time; writes `research/results/abl_map.jsonl` | `python research/extra/abl_map.py TAG [--wq codes.npz] [--aq floor] [--threads 6]` |
| `gptq_seed.py` | GPTQ on other 32-image calibration slices (spread of the weight rounding, sd 0.028 points) | `python research/extra/gptq_seed.py OUT.npz OFFSET [N]` |
| `strassen_w.py` | negative result: weight sums of an exact int8 Strassen step for 1x1 layers leave int8 in 0.7-1.8% of entries but touch 60-66% of input-channel rows | `python research/extra/strassen_w.py artifacts/qnative/<build>/codes.npz` |
| `prune48.py` | negative result: 4:8 structured sparsity without retraining | `python research/extra/prune48.py IN.pt OUT.pt [min_ch] [skip_prefixes]` |
| `time_band.py` | the band-reuse timings of rounds 13-14 (`research/results/fpq_round13b_band_*.txt`): `band_bench.py` for each model and thread count with the round-13 builds | `python research/extra/time_band.py n,s,sw,m [--skip-1t]` |
| `dead_channels.py` | negative result: no post-SiLU channel of YOLO26n is constant enough to fold | `python research/extra/dead_channels.py [N images, default 32]` |

`cpu/` holds the C microbenchmarks of the test CPU behind the report's notes on instruction throughput, port
sharing and epilogue cost (`cpuid.c`, `tput.c`, `ports*.c`, `mix*.c`, `epi_bench*.c`, `pipe_bench.c`,
`ifma_asm.c`). Compile one with the bundled Zig toolchain, for example
`python -m ziglang cc -O2 -march=native research/extra/cpu/tput.c -o tput.exe`, and see the comment at the top of each
file for its arguments. They measure the machine they run on; the reports give the test machine's results.
