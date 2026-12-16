# Working reports

These are the notes of each study, written round by round while the work ran, and kept as they were apart from
path rewriting. The paper's numbers come from them and from the raw records (`docs/DATA.md`);
`paper/ledger/first-party-results.md` maps each first-party number in the paper to its section here.

| Report | Study |
|---|---|
| `2026-12-11-fpq-int8-results.md` | the main record: the FPQ int8 converter and runtime for YOLO26n/s/m, rounds 1-19, baselines, proofs, negative results; ends with a "Reproduce" section of commands |
| `2026-12-11-pt2native-results.md` | the fp32 ahead-of-time compiler the int8 engine is built on |
| `2026-12-13-yolo26-task-comparison.md` | the seven YOLO26 task variants at five scales: official numbers, speed of four engines, int8 accuracy |
| `2026-12-13-tasks-*.md` | the task study's parts: compiler work, dense operators, datasets, harness, baselines |
| `2026-12-13-model-families.md` | the older YOLO detectors and the torchvision ImageNet classifiers (Appendix D) |
| `2026-12-14-yolo-family-study.md` | the 21 YOLO detectors of the paper's Section 7: accuracy and latency of seven engines, static int8 and its GPTQ control, band reuse, NMS, profiles, certificates |

## Reading them

- Paths are relative to the repository root. `artifacts/`, `models/` and `datasets/` are the local build, checkpoint
  and data folders that the scripts create; they are not part of the repository (`docs/GUIDE.md`).
- Files said to be in a "session scratchpad", "scratch" exports, `.bak*` copies of edited files, and the per-idea
  notes of the idea rounds were working files and are not included. Scripts from the scratch folder that a paper
  number depends on were copied into `research/extra/` and `research/extra/cpu/`, and the reports point there.
- The work was done with generative AI tools (see the repository README, "Use of generative AI tools"). The reports
  mention the agents that ran parts of it, for example the parallel idea and prior-art rounds and the separate
  studies of the task variants.
- A WSL `llama-server` that was not part of this work shared the test machine and used up to 17 cores in bursts. The
  reports describe how the timing harnesses waited for quiet periods and discarded contended runs.
- Numbers changed as rounds went on. Where an early section and a later one disagree, the later one is the
  current state; the paper uses the final values.
