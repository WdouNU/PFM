#!/usr/bin/env python3
"""Restore the exact per-study protocol files from the release bundle."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
BUNDLE = ROOT / "protocols" / "paper_protocols.json"


def materialize(*, check_only: bool = False, force: bool = False) -> int:
    payload = json.loads(BUNDLE.read_text())
    if payload.get("format_version") != 1 or not isinstance(payload.get("files"), dict):
        raise RuntimeError(f"Unsupported protocol bundle: {BUNDLE}")

    changed = 0
    protocol_root = (ROOT / "protocols").resolve()
    for relative, expected in sorted(payload["files"].items()):
        destination = (protocol_root / relative).resolve()
        if protocol_root not in destination.parents:
            raise RuntimeError(f"Unsafe protocol path in bundle: {relative}")

        if destination.exists():
            actual = destination.read_text()
            if actual == expected:
                continue
            if not force:
                raise RuntimeError(
                    f"Protocol differs from the release bundle: {destination}. "
                    "Use --force only to restore the packaged version."
                )

        if check_only:
            raise RuntimeError(f"Protocol has not been materialized: {destination}")
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(expected)
        changed += 1

    print(f"Protocol bundle verified; restored {changed} file(s).")
    return changed


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true", help="verify without writing")
    parser.add_argument("--force", action="store_true", help="restore mismatched files")
    args = parser.parse_args()
    materialize(check_only=args.check, force=args.force)


if __name__ == "__main__":
    main()
