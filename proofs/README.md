# Lean 4 proofs

The formal results of the paper: Lean 4 (v4.37.0-rc2) with Mathlib (tag v4.37.0-rc2, pinned in
`lake-manifest.json`). 229 theorem and lemma declarations in the modules that `Proofs.lean` imports, using only
Lean's standard axioms `propext`, `Classical.choice` and `Quot.sound`, with no `sorry`.

## Build and check

```bash
cd proofs
lake exe cache get        # Mathlib's prebuilt files (several GB) instead of compiling Mathlib
lake build                # every module, including the 21 generated certificate modules
lake env lean AxiomAudit.lean   # axioms of all theorems in Proofs.* (expect "theorems using other axioms: 0")
python count_theorems.py        # declarations per module (expect "total 229")
```

Install Lean through [elan](https://github.com/leanprover/elan); `lean-toolchain` selects the version. The GitHub
workflow `.github/workflows/proofs.yml` runs the same four steps on every change under `proofs/`.

## Modules

| Module | Theorems | Content |
|---|---|---|
| `Wrap` | 6 | int32 wraparound accumulation is exact when the result fits; u8 x s8 dot products up to length 65,793 fit |
| `Q8` | 6 | the earlier engine with one dynamic grid per consumer |
| `QOnce` | 30 | FPQ arithmetic: the SiLU floor, the floor-pinned grid, re-grid, bias fold, per-layer error bounds, the surrogate licences, the upsample rewrite |
| `Fp32` | 19 | the deployed binary32 arithmetic (standard model with flush-to-zero) |
| `Fp32Cert` | 3 | exact binary32 decoding and the certificate checker |
| `Cert.*` (21 modules) | 2 each | generated per-model bias certificates, one per detector, checked by `decide +kernel` |
| `Barrier` | 8 | the 8-bit exactness barrier and the optimality of direct convolution under it |
| `Wino` | 24 | carry-sparse Winograd: exactness with 25 products, carries, the class split |
| `WrapClass` | 18 | lower bounds for wraparound-safe operands |
| `Gemm` | 5 | the same bounds for 1x1 layers |
| `Rfw` | 7 | receptive-field row windows |
| `Band` | 16 | letterbox band reuse and the deployed row plan |
| `Sparse` | 7 | the contract-exact sparse box head |
| `Head` | 11 | exact rewrites of the top-k head |
| `Twin` | 15 | the transposed twin for portrait images |
| `Attn` | 5 | int8 attention arithmetic |
| `Sched` | 7 | the scheduler's task partition |

`Basic` is the Lake project template's placeholder (no theorems). YOLO26's three certificate modules are generated from
`research/results/fp_cert_yolo26{n,s,m}_bits.jsonl` by `research/fp_cert_lean.py`, the other 18 from the family
builds by `research/families/yfam_cert.py` (data in `research/families/results/certs/`; docs/GUIDE.md, "Proofs and
certificates").

## What the proofs cover

The proofs are about the arithmetic the kernels implement, stated over integers, reals and a model of binary32. They
do not model C: that the C kernels implement the stated arithmetic is checked by reading the code, by bit-exact
comparisons and by exhaustive tests over all fp32 inputs where the input space allows (`research/kernels/*_check.c`).
The paper's "Limitations" section lists the full trust base.
