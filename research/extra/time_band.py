"""round 13b timing driver: research/band_bench.py for every model and thread count, sequentially; the output of each
run is appended to research/results/fpq_round13b_band_<model>.txt and printed (each block starts with a "###" line
naming the builds, threads and arguments). Needs the round-13 builds named in PAIRS and the inputs of
research/band_inputs.py (docs/REPRODUCE.md, "Accelerations").

  python research/extra/time_band.py <n | s | sw | m | comma list> [--skip-1t | --only-1t]
"""
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))).replace("\\", "/")  # repo root
A = ROOT + "/artifacts/qnative"
INP = ROOT + "/research/results/band_inputs200.npz"
PY = sys.executable
PAIRS = {"n": ("yolo26n_q8gptq_r13rfw", "yolo26n_q8gptq_r13b"),
         "s": ("yolo26s_q8gptq_r13r", "yolo26s_q8gptq_r13b"),
         "sw": ("yolo26s_q8gptq_r13w2r", "yolo26s_q8gptq_r13bw"),
         "m": ("yolo26m_q8gptq_r13w2r", "yolo26m_q8gptq_r13bw")}
# (threads, passes or rounds, extra args); 1 thread by thread cycle time (the machine does not get quiet)
PLAN = {"n": [(1, 3, ["--n", "100"]), (8, 2, ["--n", "100"]), (16, 2, ["--n", "100"]),
              (1, 10, ["--single", "7,10", "--k", "10"]),
              (8, 10, ["--single", "7,10", "--k", "20"]), (16, 10, ["--single", "7,10", "--k", "20"])],
        "s": [(8, 2, ["--n", "100"]), (16, 2, ["--n", "100"]),
              (8, 8, ["--single", "7,10", "--k", "10"]), (16, 8, ["--single", "7,10", "--k", "10"]),
              (1, 2, ["--n", "50"]), (1, 6, ["--single", "7,10", "--k", "5"])],
        "m": [(8, 2, ["--n", "60"]), (16, 2, ["--n", "60"]),
              (8, 6, ["--single", "7,10", "--k", "6"]), (16, 6, ["--single", "7,10", "--k", "6"]),
              (1, 2, ["--n", "30"]), (1, 5, ["--single", "7,10", "--k", "3"])]}
PLAN["sw"] = PLAN["s"]

env = dict(os.environ, Q8WC_MAX_WAIT=os.environ.get("Q8WC_MAX_WAIT", "20"))
for mdl in sys.argv[1].split(","):
    a, b = PAIRS[mdl]
    out = f"{ROOT}/research/results/fpq_round13b_band_{mdl}.txt"
    for T, p, extra in PLAN[mdl]:
        if ("--skip-1t" in sys.argv and T == 1) or ("--only-1t" in sys.argv and T != 1):
            continue
        cmd = [PY, ROOT + "/research/band_bench.py", str(T), str(p), f"{A}/{a}/{a}.dll", f"{A}/{b}/{b}.dll",
               "--inputs", INP] + extra
        t0 = time.time()
        r = subprocess.run(cmd, capture_output=True, text=True, env=env)
        head = f"### {time.strftime('%Y-%m-%d %H:%M:%S')} {mdl}: A {a}, B {b}; threads {T}, {p} passes/rounds, " \
               f"{' '.join(extra)} ({time.time() - t0:.0f} s; gate: up to {env["Q8WC_MAX_WAIT"]} s of waiting for quiet per round)"
        body = "\n".join(l for l in r.stdout.splitlines() if "RuntimeWarning" not in l and "nanmin" not in l)
        txt = head + "\n" + body + (("\n[stderr]\n" + r.stderr[-1500:]) if r.returncode else "") + "\n"
        print(txt, flush=True)
        with open(out, "a") as f:
            f.write(txt)
