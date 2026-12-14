"""Static checks for a LaTeX source when no TeX toolchain is installed.

usage: python tex_lint.py main.tex references.bib
Checks: ASCII only; balanced braces (ignoring \\{ \\} and comments); \\begin/\\end nesting; unescaped % after
a digit; bare _ or ^ outside math and \\lean{...}; & outside tabular-like environments; \\ref/\\label pairs;
bib braces balanced per entry.
"""
import re
import sys

TAB_ENVS = {"tabular", "tabularx", "array", "align", "align*", "multline", "multline*"}


def strip_comments(line):
    out, i = [], 0
    while i < len(line):
        if line[i] == "\\" and i + 1 < len(line):
            out.append(line[i:i + 2])
            i += 2
            continue
        if line[i] == "%":
            break
        out.append(line[i])
        i += 1
    return "".join(out)


def main(tex_path, bib_path):
    problems = []
    raw = open(tex_path, encoding="utf-8").read()
    for n, line in enumerate(raw.splitlines(), 1):
        bad = [c for c in line if ord(c) > 126 or (ord(c) < 32 and c != "\t")]
        if bad:
            problems.append(f"{tex_path}:{n}: non-ASCII {bad[:5]!r}")
    lines = [strip_comments(l) for l in raw.splitlines()]

    depth = 0
    env_stack = []
    labels, refs = set(), []
    for n, line in enumerate(lines, 1):
        s = re.sub(r"\\[{}%&_#$^~]", "", line)
        for c in s:
            if c == "{":
                depth += 1
            elif c == "}":
                depth -= 1
                if depth < 0:
                    problems.append(f"{tex_path}:{n}: unbalanced closing brace")
                    depth = 0
        for m in re.finditer(r"\\(begin|end)\{([^}]+)\}", line):
            kind, env = m.groups()
            if kind == "begin":
                env_stack.append((env, n))
            elif not env_stack or env_stack[-1][0] != env:
                problems.append(f"{tex_path}:{n}: \\end{{{env}}} does not match "
                                f"{env_stack[-1] if env_stack else 'nothing'}")
            else:
                env_stack.pop()
        labels.update(re.findall(r"\\label\{([^}]+)\}", line))
        refs += [(r, n) for r in re.findall(r"\\ref\{([^}]+)\}", line)]
        if re.search(r"(?<!\\)\d%", line):
            problems.append(f"{tex_path}:{n}: unescaped % after a digit")
        # bare _ or ^ outside math and \lean{} / \texttt{} / \label{} / \ref{} / \cite{}
        t = re.sub(r"\\(lean|texttt|label|ref|cite|url|path|bibliography|bibliographystyle)\{[^}]*\}", "", line)
        t = re.sub(r"\$[^$]*\$", "", t)
        t = re.sub(r"\\\[.*?\\\]", "", t)
        in_math_env = any(e in ("equation", "multline", "align", "align*", "multline*") for e, _ in env_stack)
        if not in_math_env and re.search(r"(?<!\\)[_^]", t):
            problems.append(f"{tex_path}:{n}: bare _ or ^ outside math: {line.strip()[:90]}")
        if "&" in re.sub(r"\\&", "", line) and not any(e in TAB_ENVS for e, _ in env_stack):
            problems.append(f"{tex_path}:{n}: & outside a tabular environment")
    if depth != 0:
        problems.append(f"{tex_path}: brace depth at end = {depth}")
    if env_stack:
        problems.append(f"{tex_path}: unclosed environments {env_stack}")
    for r, n in refs:
        if r not in labels:
            problems.append(f"{tex_path}:{n}: \\ref{{{r}}} has no \\label")

    bib = open(bib_path, encoding="utf-8").read()
    for n, line in enumerate(bib.splitlines(), 1):
        bad = [c for c in line if ord(c) > 126]
        if bad:
            problems.append(f"{bib_path}:{n}: non-ASCII {bad[:5]!r}")
    for entry in re.split(r"\n(?=@)", bib):
        if entry.lstrip().startswith("@"):
            d = entry.count("{") - entry.count("}") - entry.count("\\{") + entry.count("\\}")
            if d != 0:
                problems.append(f"{bib_path}: unbalanced braces in entry {entry.split(',')[0][:40]}")

    print("\n".join(problems) if problems else "LINT: clean")
    print(f"labels={len(labels)} refs={len(refs)} lines={len(lines)}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
