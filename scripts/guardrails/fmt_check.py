#!/usr/bin/env python3
"""Format gate scoped to workspace members.

`cargo fmt --all` also formats local path dependencies, so in the
all_of_sotf tree (and in CI with sibling checkouts) it sweeps vendored
trees such as sotf-3rdparties and fails on code this workspace does
not own. This wrapper formats exactly the workspace's own packages.

Usage:
    fmt_check.py <workspace-dir>          # --check (CI)
    fmt_check.py <workspace-dir> --fix    # rewrite in place
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path


def member_packages(ws: Path) -> list[str]:
    result = subprocess.run(
        ["cargo", "metadata", "--format-version", "1", "--no-deps",
         "--manifest-path", str(ws / "Cargo.toml")],
        capture_output=True, text=True,
    )
    if result.returncode != 0:
        print(f"error: cargo metadata failed\n{result.stderr}", file=sys.stderr)
        raise SystemExit(2)
    meta = json.loads(result.stdout)
    names = {str(p["id"]): str(p["name"]) for p in meta.get("packages", [])}
    return sorted(names[i] for i in meta.get("workspace_members", []))


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workspace", type=Path)
    parser.add_argument("--fix", action="store_true", help="rewrite instead of --check")
    args = parser.parse_args(argv)
    ws: Path = args.workspace.resolve()
    if not (ws / "Cargo.toml").exists():
        print(f"error: {ws} has no Cargo.toml", file=sys.stderr)
        return 2
    cmd = ["cargo", "fmt", "--manifest-path", str(ws / "Cargo.toml")]
    for pkg in member_packages(ws):
        cmd += ["-p", pkg]
    if not args.fix:
        cmd += ["--", "--check"]
    print("+", " ".join(cmd), flush=True)
    return subprocess.run(cmd, cwd=ws).returncode


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
