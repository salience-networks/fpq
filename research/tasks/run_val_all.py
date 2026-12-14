"""Accuracy sweep: ONNX Runtime fp32 vs our FPQ int8 engine on each YOLO26 task's validation data.

Runs research/eval/task_val.py per (task, scale, engine), tagged full_<task>_<scale>_<engine>[_sub<N>], and skips
tags already present in --out or the --skip-from files (resumable; re-checked before every run). Several drivers
can share one queue through --claim-dir (one exclusive claim file per run), e.g. one with --reverse.

  python research/tasks/run_val_all.py --scales n,s,m,l,x --tasks detect,segment,pose,obb,classify,semantic,depth
  python research/tasks/run_val_all.py --engines ort --threads 8 --subset obb=2000 \
      --out research/results/task_val_sweep_ort.jsonl --skip-from research/results/task_val_sweep_ort_b.jsonl \
      --claim-dir research/results/task_val_claims   (plus a second driver with the two files swapped and --reverse)
"""
import argparse
import json
import os
import subprocess
import sys
import time

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
PY = os.path.join(ROOT, "toolchain", "py", "Scripts", "python.exe")
VAL = os.path.join(ROOT, "research", "eval", "task_val.py")
OUT = os.path.join(ROOT, "research", "results", "task_val.jsonl")
TASKS = {  # task -> (weights suffix, data)
    "detect": ("", "research/eval/coco_val.yaml"),
    "segment": ("-seg", "research/eval/data/coco-seg-val.yaml"),
    "pose": ("-pose", "research/eval/data/coco-pose-val.yaml"),
    "obb": ("-obb", "research/eval/data/dota-val.yaml"),
    "classify": ("-cls", "datasets/imagenetv2-mf"),
    "semantic": ("-sem", "research/eval/data/cityscapes8-val.yaml"),
    "depth": ("-depth", "research/eval/data/nyu-depth-val.yaml"),
}


def done_tags(*outs):
    tags = set()
    for out in outs:
        if os.path.exists(out):
            for line in open(out, encoding="utf-8"):
                try:
                    tags.add(json.loads(line).get("tag"))
                except json.JSONDecodeError:
                    pass
    return tags


def claim(claim_dir, tag):
    """Exclusive claim of one run, so that several drivers can share the queue (False: another driver has it)."""
    if not claim_dir:
        return True
    os.makedirs(claim_dir, exist_ok=True)
    try:
        os.close(os.open(os.path.join(claim_dir, tag + ".claim"), os.O_CREAT | os.O_EXCL | os.O_WRONLY))
        return True
    except FileExistsError:
        return False


def release(claim_dir, tag):
    if claim_dir:
        try:
            os.remove(os.path.join(claim_dir, tag + ".claim"))
        except FileNotFoundError:
            pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scales", default="n,s,m,l,x")
    ap.add_argument("--tasks", default=",".join(TASKS))
    ap.add_argument("--engines", default="ort,native")
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--build-suffix", default="_q8t")
    ap.add_argument("--subset", default="", help="per-task subsets, e.g. obb=1500,segment=2000 (0 or absent = full)")
    ap.add_argument("--native-check", type=int, default=200)
    ap.add_argument("--out", default=OUT, help="results JSONL (one file per parallel driver)")
    ap.add_argument("--skip-from", default="", help="more result files whose tags count as done (comma list)")
    ap.add_argument("--claim-dir", default="", help="shared claim directory, for several drivers on one queue")
    ap.add_argument("--reverse", action="store_true", help="largest scale first (a second driver on the queue)")
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    subsets = dict((kv.split("=")[0], int(kv.split("=")[1])) for kv in a.subset.split(",") if "=" in kv)
    outs = [a.out] + [p for p in a.skip_from.split(",") if p]
    scales = a.scales.split(",")
    for sc in (scales[::-1] if a.reverse else scales):  # breadth first: every task at one scale, then the next
        for task in a.tasks.split(","):
            suf, data = TASKS[task]
            stem = f"yolo26{sc}{suf}"
            for eng in a.engines.split(","):
                n = subsets.get(task, 0)
                tag = f"full_{task}_{sc}_{eng}" + (f"_sub{n}" if n else "")
                if tag in done_tags(*outs):  # re-read before every run: other drivers append as they go
                    print(f"skip {tag} (done)", flush=True)
                    continue
                if not a.dry and not claim(a.claim_dir, tag):
                    print(f"skip {tag} (claimed by another driver)", flush=True)
                    continue
                cmd = [PY, VAL, "--task", task, "--engine", eng, "--weights", f"models/{stem}.pt", "--data", data,
                       "--threads", str(a.threads), "--tag", tag, "--out", a.out]
                if n:
                    cmd += ["--subset", str(n)]
                if eng == "native":
                    dll = os.path.join("artifacts", "qnative", stem + a.build_suffix, stem + a.build_suffix + ".dll")
                    if not os.path.exists(os.path.join(ROOT, dll)):
                        print(f"skip {tag}: no build {dll}", flush=True)
                        release(a.claim_dir, tag)
                        continue
                    cmd += ["--lib", dll, "--native-check", str(a.native_check)]
                print(f"run  {tag}", flush=True)
                if a.dry:
                    print("     " + " ".join(cmd))
                    continue
                t0 = time.time()
                r = subprocess.run(cmd, cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
                tail = (r.stderr or "").strip().splitlines()[-3:]
                print(f"     exit {r.returncode} in {time.time() - t0:.0f}s" + ("" if r.returncode == 0 else
                      " | " + " / ".join(tail)), flush=True)
                if r.returncode != 0:
                    release(a.claim_dir, tag)  # let a later pass retry it


if __name__ == "__main__":
    sys.exit(main())
