"""Check the local HERO-NO D2 release package (no network access, read-only).

1. Every path in release/manifest_code.txt exists (relative to the repo root).
2. Every data file in release/SHA256SUMS_data.txt exists in the data directory and its SHA-256 matches.

Usage:
    python release/check_release.py                       # data dir defaults to <repo>/../data/d2
    python release/check_release.py --data-dir PATH       # e.g. the unpacked Zenodo/Mendeley download
    python release/check_release.py --skip-data           # manifest only (seconds instead of minutes)

Exit status 0 if everything is present and matches, 1 otherwise.
"""
from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT.parent / "data" / "d2"          # same default as hero_no.d2nn.dataset.DATA_DIR


def read_lines(path: Path) -> list[str]:
    return [ln.strip() for ln in path.read_text(encoding="utf-8").splitlines()
            if ln.strip() and not ln.lstrip().startswith("#")]


def sha256(path: Path, chunk: int = 1 << 24) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def check_manifest(manifest: Path) -> int:
    paths = read_lines(manifest)
    missing = [p for p in paths if not (ROOT / p).is_file()]
    print(f"manifest: {len(paths)} files listed, {len(paths) - len(missing)} present, {len(missing)} missing")
    for p in missing:
        print(f"  MISSING {p}")
    return len(missing)


def check_data(sums: Path, data_dir: Path) -> int:
    bad = 0
    for ln in read_lines(sums):
        digest, name = ln.split(maxsplit=1)
        name = name.lstrip("*")                  # accept `sha256sum -b` output too
        f = data_dir / name
        if not f.is_file():
            print(f"  MISSING {f}")
            bad += 1
            continue
        got = sha256(f)
        ok = got == digest.lower()
        print(f"  {'OK      ' if ok else 'MISMATCH'} {name} ({f.stat().st_size} B)")
        bad += not ok
    return bad


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--manifest", type=Path, default=ROOT / "release" / "manifest_code.txt")
    ap.add_argument("--sums", type=Path, default=ROOT / "release" / "SHA256SUMS_data.txt")
    ap.add_argument("--data-dir", type=Path, default=DATA_DIR)
    ap.add_argument("--skip-data", action="store_true")
    a = ap.parse_args(argv)
    bad = check_manifest(a.manifest)
    if not a.skip_data:
        print(f"data: checking SHA-256 in {a.data_dir} (several minutes for the 3.9 GB file)")
        bad += check_data(a.sums, a.data_dir)
    print("RESULT:", "PASS" if bad == 0 else f"FAIL ({bad} problem(s))")
    return 0 if bad == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
