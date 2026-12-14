"""Summarize the per-model fp32 certificate written by the code generator (PT2N_FP_CERT=...jsonl, see
qnative/codegen.py _fp_cert). For every quantize-once consumer it instantiates the bias hypothesis `hb` of
proofs/Proofs/Fp32.lean (deployed_pointwise / deployed_kxk) with the exact stored-bias error eps_b, and converts the
model-specific fp32 terms of the deployed bound into code steps of the layer's own output grid:

    fp32 bias terms  = (32/25) * (u * max|bs| + eps_b)            (absolute, u = 2^-24)
    in output steps  = that / D_min,  D_min = -Lo * (1 - 1e-6) / 255  (quant_fp: 255 D >= -Lo (1 - 1e-6))

The other fp32 terms are model-independent: +1e-4 step from the output quantization (quant_fp), the activation
certificate eps_a (research/results/gce_check_d3_ftz.txt), and a relative 1.2e-4 of the input-quantization term from
the dequantization epilogue (dequant_fp: ((1+u)^3 - 1) |D sw acc| with |acc| <= 255 sum|wq|).

  python research/fp_cert_summary.py research/results/fp_cert_yolo26n.jsonl
"""
import json
import sys

U = 2.0 ** -24


def main(path):
    cons, floors = {}, {}
    for line in open(path):
        r = json.loads(line)
        if "eps_b_bs_max" in r:
            cons[r["node"]] = r
        if "qo_floor" in r:
            floors[r["node"]] = r["qo_floor"]
    rows = []
    for node, r in cons.items():
        eb, bmax = r["eps_b_bs_max"][:2]
        absb = 32 / 25 * (U * bmax + eb)
        Lo = floors.get(node)
        steps = absb / (-Lo * (1 - 1e-6) / 255) if Lo is not None else None
        rows.append((node, r["nseg"], r["kxk"], bmax, eb, absb, Lo, steps))
    rows.sort(key=lambda t: -(t[7] if t[7] is not None else -1))
    print(f"{len(rows)} quantize-once consumers, {sum(1 for t in rows if t[6] is not None)} of them also producers")
    print(f"{'node':>6} {'nseg':>4} {'kxk':>3} {'max|bs|':>9} {'eps_b':>10} {'fp32 bias (abs)':>15} {'out floor':>10} {'steps':>9}")
    for t in rows[:12]:
        st = f"{t[7]:.2e}" if t[7] is not None else "fp32 out"
        lo = f"{t[6]:.4f}" if t[6] is not None else "-"
        print(f"{t[0]:>6} {t[1]:>4} {t[2]:>3} {t[3]:>9.3f} {t[4]:>10.3e} {t[5]:>15.3e} {lo:>10} {st:>9}")
    worst = max(t[7] for t in rows if t[7] is not None)
    print(f"max eps_b {max(t[4] for t in rows):.3e}, max |bs| {max(t[3] for t in rows):.3f}; min |sw| "
          f"{min(c['eps_b_bs_max'][2] for c in cons.values()):.2e}, min nonzero |bs| "
          f"{min(c['eps_b_bs_max'][3] for c in cons.values()):.2e} (no stored subnormal: DAZ never alters an input)")
    print(f"worst model-specific fp32 term: {worst:.2e} code steps on the output grid")
    eps_a = 6.7884e-05
    print(f"deployed fp32 extras per quantize-once layer (output grid steps): output quantization 1.0e-4, "
          f"activation {255 * eps_a / 0.28:.4f}, bias <= {worst:.1e}; dequantization <= 1.2e-4 x the input term")


if __name__ == "__main__":
    main(sys.argv[1])
