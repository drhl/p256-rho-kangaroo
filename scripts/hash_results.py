#!/usr/bin/env python3
"""Generate or verify SHA-256 provenance manifest for raw results (`results/SHA256SUMS`).

Usage:
    python scripts/hash_results.py --generate
    python scripts/hash_results.py --verify
"""
from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results"
MANIFEST = RESULTS_DIR / "SHA256SUMS"
DATA_SUFFIXES = {".json", ".csv", ".txt", ".log"}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def collect_files() -> list[Path]:
    files = []
    for p in sorted(RESULTS_DIR.rglob("*")):
        if not p.is_file():
            continue
        if p.name == "SHA256SUMS":
            continue
        if p.suffix.lower() in DATA_SUFFIXES:
            files.append(p)
    return files


def generate() -> int:
    files = collect_files()
    lines = []
    for p in files:
        rel = p.relative_to(RESULTS_DIR).as_posix()
        digest = sha256_file(p)
        lines.append(f"{digest}  {rel}")
    MANIFEST.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print(f"Wrote {len(lines)} SHA-256 entries to {MANIFEST}")
    return 0


def verify() -> int:
    if not MANIFEST.exists():
        print(f"ERROR: Missing manifest {MANIFEST}", file=sys.stderr)
        return 1
    expected: dict[str, str] = {}
    for lineno, raw in enumerate(MANIFEST.read_text(encoding="utf-8").splitlines(), 1):
        raw = raw.strip()
        if not raw:
            continue
        parts = raw.split(None, 1)
        if len(parts) != 2:
            print(f"ERROR: Malformed line {lineno} in {MANIFEST}: {raw}", file=sys.stderr)
            return 1
        expected[parts[1].strip()] = parts[0].strip().lower()

    actual_files = {p.relative_to(RESULTS_DIR).as_posix(): p for p in collect_files()}
    ok = True
    for rel, exp_hash in sorted(expected.items()):
        p = actual_files.get(rel)
        if p is None:
            print(f"FAIL [MISSING]  {rel}", file=sys.stderr)
            ok = False
            continue
        got = sha256_file(p)
        if got != exp_hash:
            print(f"FAIL [MISMATCH] {rel}: expected {exp_hash}, got {got}", file=sys.stderr)
            ok = False
        else:
            print(f"OK   {got[:16]}..  {rel}")

    extra = sorted(set(actual_files.keys()) - set(expected.keys()))
    for rel in extra:
        print(f"FAIL [UNTRACKED] {rel} (not listed in SHA256SUMS)", file=sys.stderr)
        ok = False

    if ok:
        print(f"\nSHA256SUMS VERIFIED: {len(expected)}/{len(expected)} PASS")
        return 0
    return 1


def main() -> int:
    ap = argparse.ArgumentParser(description="Generate or verify results/SHA256SUMS")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--generate", action="store_true", help="Regenerate results/SHA256SUMS")
    g.add_argument("--verify", action="store_true", help="Verify all files against results/SHA256SUMS")
    args = ap.parse_args()
    return generate() if args.generate else verify()


if __name__ == "__main__":
    sys.exit(main())
