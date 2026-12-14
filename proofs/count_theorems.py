"""Count the theorem and lemma declarations of the Lean development, with the paper's counting rule.

Rule: declarations introduced by `theorem` or `lemma` (with or without attributes or modifiers such as `private`)
in the modules that `Proofs.lean` imports. Auxiliary theorems the elaborator generates are not counted
(AxiomAudit.lean audits those too). Prints one line per module and the total; the paper reports 193.

    python proofs/count_theorems.py
"""
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
DECL = re.compile(r"^\s*(?:@\[[^\]]*\]\s*)*(?:(?:private|protected|noncomputable|nonrec)\s+)*(?:theorem|lemma)\s")


def strip_comments(src: str) -> str:
    """Remove nested block comments /- ... -/ (including doc comments) and line comments."""
    out, depth, i = [], 0, 0
    while i < len(src):
        if src.startswith("/-", i):
            depth += 1
            i += 2
        elif depth and src.startswith("-/", i):
            depth -= 1
            i += 2
        elif depth:
            if src[i] == "\n":
                out.append("\n")
            i += 1
        else:
            out.append(src[i])
            i += 1
    return re.sub(r"--[^\n]*", "", "".join(out))


def main() -> int:
    root = open(os.path.join(HERE, "Proofs.lean"), encoding="utf-8").read()
    modules = re.findall(r"^import\s+(Proofs\.[\w.]+)", root, re.M)
    total = 0
    for mod in modules:
        path = os.path.join(HERE, *mod.split(".")) + ".lean"
        src = strip_comments(open(path, encoding="utf-8").read())
        n = sum(1 for line in src.splitlines() if DECL.match(line))
        total += n
        print(f"{mod:24s} {n:4d}")
    print(f"{'total':24s} {total:4d}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
