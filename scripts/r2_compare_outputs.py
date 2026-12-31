"""Compare JSON outputs of two directories (R1 regression gate of the round-2 evaluation refactor).

    python scripts/r2_compare_outputs.py DIR_A DIR_B --files "GLOB[,GLOB]" --ignore profile,runs

Exit 0 when every JSON file of A matching the globs exists in B and equals it exactly (floats compared with
==) after the ignored top-level keys are dropped. Otherwise prints the first differing JSON paths and exits 1.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def diff(a, b, path="$", out=None, limit=10):
    """Appends up to `limit` differing JSON paths between a and b to `out`."""
    out = [] if out is None else out
    if len(out) >= limit:
        return out
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b)):
            if k not in a or k not in b:
                out.append(f"{path}.{k}: key only in {'B' if k not in a else 'A'}")
            else:
                diff(a[k], b[k], f"{path}.{k}", out, limit)
            if len(out) >= limit:
                break
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            out.append(f"{path}: length {len(a)} != {len(b)}")
        for i, (x, y) in enumerate(zip(a, b)):
            diff(x, y, f"{path}[{i}]", out, limit)
            if len(out) >= limit:
                break
    elif type(a) is not type(b) or a != b:
        out.append(f"{path}: {a!r} != {b!r}")
    return out


def compare(dir_a, dir_b, globs, ignore=()):
    """Returns the list of difference lines (empty = equal)."""
    dir_a, dir_b = Path(dir_a), Path(dir_b)
    names = sorted({p.name for g in globs for p in dir_a.glob(g)})
    if not names:
        return [f"no file in {dir_a} matches {list(globs)}"]
    lines = []
    for n in names:
        pb = dir_b / n
        if not pb.exists():
            lines.append(f"{n}: missing in {dir_b}")
            continue
        a = json.loads((dir_a / n).read_text(encoding="utf-8"))
        b = json.loads(pb.read_text(encoding="utf-8"))
        for k in ignore:
            a.pop(k, None)
            b.pop(k, None)
        lines += [f"{n}: {d}" for d in diff(a, b)]
    return lines


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("dir_a")
    ap.add_argument("dir_b")
    ap.add_argument("--files", required=True, help="comma-separated globs (JSON files)")
    ap.add_argument("--ignore", default="", help="comma-separated top-level keys to drop")
    args = ap.parse_args(argv)
    globs = [g for g in args.files.split(",") if g]
    ignore = [k for k in args.ignore.split(",") if k]
    lines = compare(args.dir_a, args.dir_b, globs, ignore)
    if lines:
        print("DIFFERENT")
        print("\n".join(lines))
        return 1
    print("EQUAL")
    return 0


if __name__ == "__main__":
    sys.exit(main())
