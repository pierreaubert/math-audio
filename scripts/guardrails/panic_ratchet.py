#!/usr/bin/env python3
"""Panic-path ratchet: production unwrap/expect/index/panic may only shrink.

Runs clippy with the restriction lints `unwrap_used`, `expect_used`,
`indexing_slicing` and `panic`, counts hits per crate (tests exempt via
each workspace's clippy.toml `allow-*-in-tests`), and compares against
the checked-in baseline `<workspace>/guardrails/panic-baseline.json`.

Why a ratchet instead of `deny`: the workspaces carry thousands of
existing hits in production paths. Denying them needs a big-bang
cleanup; a ratchet stops the count growing today and lets each fix PR
pay down the sites it touches. Counts are keyed by crate name, so code
moving inside a crate does not churn the baseline; a move across
crates needs a baseline update in the same PR, where it is reviewable.

Evidence: past fixes repeatedly removed exactly these constructs from
crashing paths (index-out-of-bounds guards, degenerate-input panics);
production code at HEAD still contains thousands of them.

Usage:
    panic_ratchet.py <workspace-dir>                 # check vs baseline
    panic_ratchet.py <workspace-dir> --update        # shrink baseline
    panic_ratchet.py <workspace-dir> --update --allow-increase
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path

LINTS = ("unwrap_used", "expect_used", "indexing_slicing", "panic")
CODE_RE = re.compile(r"clippy::(" + "|".join(LINTS) + r")")


def baseline_path(ws: Path) -> Path:
    return ws / "guardrails" / "panic-baseline.json"


def resolved_cargo_env() -> dict[str, str]:
    env = dict(os.environ)
    env.pop("RUSTFLAGS", None)
    cargo_home = env.get("CARGO_HOME")
    if cargo_home:
        resolved = Path(cargo_home).expanduser().resolve()
    else:
        resolved = (Path.home() / ".cargo").resolve()
    if resolved.exists():
        env["CARGO_HOME"] = str(resolved)
    return env


def crate_names(ws: Path, offline: bool = False) -> dict[str, str]:
    """Map package id -> crate name via cargo metadata."""
    cmd = ["cargo", "metadata", "--format-version", "1", "--no-deps"]
    if offline:
        cmd.append("--offline")
    result = subprocess.run(
        cmd,
        cwd=ws, capture_output=True, text=True, env=resolved_cargo_env(),
    )
    if result.returncode != 0:
        print(f"error: cargo metadata failed\n{result.stderr}", file=sys.stderr)
        raise SystemExit(2)
    meta = json.loads(result.stdout)
    names: dict[str, str] = {}
    for pkg in meta.get("packages", []):
        names[str(pkg.get("id", ""))] = str(pkg.get("name", "?"))
    return names


def count_hits(
    ws: Path,
    exclude: list[str],
    offline: bool = False,
    features: list[str] | None = None,
) -> Counter[tuple[str, str]]:
    names = crate_names(ws, offline=offline)
    cmd = ["cargo", "clippy"]
    if offline:
        cmd.append("--offline")
    cmd += ["--workspace", "--all-targets", "--message-format", "json"]
    for pkg in exclude:
        cmd += ["--exclude", pkg]
    for feat in features or []:
        cmd += ["--features", feat]
    cmd += ["--"]
    for lint in LINTS:
        cmd += ["-W", f"clippy::{lint}"]
    proc = subprocess.run(cmd, cwd=ws, capture_output=True, text=True, env=resolved_cargo_env())
    if proc.returncode != 0:
        tail = "\n".join(proc.stderr.splitlines()[-30:])
        print(
            f"panic_ratchet: error: cargo clippy exited {proc.returncode}; refusing to treat "
            f"failed compilation as 0 hits\n{tail}",
            file=sys.stderr,
        )
        raise SystemExit(2)
    hits: Counter[tuple[str, str]] = Counter()
    for line in proc.stdout.splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            msg = json.loads(line)
        except json.JSONDecodeError:
            continue
        message = msg.get("message") or {}
        code = (message.get("code") or {}).get("code", "")
        m = CODE_RE.search(str(code))
        if not m:
            continue
        crate = names.get(str(msg.get("package_id", "")), "?")
        hits[(crate, m.group(1))] += 1
    return hits


def to_baseline(hits: Counter[tuple[str, str]]) -> dict[str, dict[str, int]]:
    out: dict[str, dict[str, int]] = {}
    for (crate, lint), n in sorted(hits.items()):
        if n > 0:
            out.setdefault(crate, {})[lint] = n
    return out


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workspace", type=Path)
    parser.add_argument("--update", action="store_true",
                        help="write current counts as the new baseline")
    parser.add_argument("--allow-increase", action="store_true",
                        help="with --update: permit counts above the old baseline")
    parser.add_argument("--offline", action="store_true",
                        help="pass --offline to cargo commands")
    parser.add_argument("--features", action="append", default=[],
                        help="extra --features passed to cargo clippy (repeatable)")
    parser.add_argument("--exclude", action="append", default=[])
    args = parser.parse_args(argv)

    ws: Path = args.workspace.resolve()
    if not (ws / "Cargo.toml").exists():
        print(f"error: {ws} has no Cargo.toml", file=sys.stderr)
        return 2

    # Reuse matrix.json exclusions so both gates see the same workspace.
    cfg_path = Path(__file__).with_name("matrix.json")
    exclude = list(args.exclude)
    if cfg_path.exists():
        cfg = json.loads(cfg_path.read_text()).get(ws.name, {})
        exclude += [str(p) for p in cfg.get("exclude", [])]
        exclude += [str(p) for p in cfg.get("exclude_ratchet", [])]

    current = to_baseline(count_hits(ws, exclude, offline=args.offline, features=args.features))
    total = sum(n for per in current.values() for n in per.values())
    bl = baseline_path(ws)

    if args.update:
        if bl.exists() and not args.allow_increase:
            old = json.loads(bl.read_text())
            grew = []
            for crate, per in current.items():
                for lint, n in per.items():
                    if n > old.get(crate, {}).get(lint, 0):
                        grew.append(f"{crate}/{lint}: {old.get(crate, {}).get(lint, 0)} -> {n}")
            if grew:
                print("panic_ratchet: refusing to raise baseline:", file=sys.stderr)
                for g in grew:
                    print(f"  {g}", file=sys.stderr)
                print("Pass --allow-increase only with a reviewed reason.",
                      file=sys.stderr)
                return 1
        bl.parent.mkdir(parents=True, exist_ok=True)
        bl.write_text(json.dumps(current, indent=2, sort_keys=True) + "\n")
        print(f"panic_ratchet: baseline written ({total} hits across "
              f"{len(current)} crates)")
        return 0

    if not bl.exists():
        print(f"panic_ratchet: no baseline at {bl}", file=sys.stderr)
        print("Create it once: panic_ratchet.py <workspace> --update",
              file=sys.stderr)
        return 2
    baseline = json.loads(bl.read_text())

    failures: list[str] = []
    tighten: list[str] = []
    for crate in sorted(set(current) | set(baseline)):
        for lint in LINTS:
            now = current.get(crate, {}).get(lint, 0)
            was = baseline.get(crate, {}).get(lint, 0)
            if now > was:
                failures.append(f"{crate}/{lint}: {was} -> {now} (+{now - was})")
            elif now < was:
                tighten.append(f"{crate}/{lint}: {was} -> {now}")
    if failures:
        print("panic_ratchet: FAILED, panic-path count grew:", file=sys.stderr)
        for f in failures:
            print(f"  {f}", file=sys.stderr)
        print("Remove the new site(s) (checked access / `?` / get()), or if a "
              "crate move caused this, update the baseline in this PR.",
              file=sys.stderr)
        return 1
    print(f"panic_ratchet: ok ({total} hits, at or under baseline)")
    if tighten:
        print("  can tighten (run --update):")
        for t in tighten:
            print(f"    {t}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
