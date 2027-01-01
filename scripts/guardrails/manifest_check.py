#!/usr/bin/env python3
"""Manifest, pin, .gitignore, and guardrail-drift gate.

Mechanically prevents manifest and dependency breakages mined from past
fixes across all_of_sotf and its 7 Rust workspaces:
  M1. Every tracked Cargo.toml, deny.toml, clippy.toml, and .cargo/config.toml
      must parse as valid TOML (prevents corrupted config commits).
  M2. Every `git = "..."` dependency in Cargo.toml must specify `rev =` or
      `tag =` (prevents floating git dependency breakage).
  M3. `.gitignore` must not contain unanchored `build/` (without leading `/`)
      which silently hides Rust modules named `build/` (e.g. `src/output/build/`).
  M4. Workspace root Cargo.toml must keep `[profile.test]` with
      `overflow-checks = true` and `debug-assertions = true`.
  M5. (Superproject `--check-sync`) Every submodule's vendored
      `scripts/guardrails/` copies must match the canonical superproject
      copies, and every submodule must carry `clippy.toml`, `deny.toml`,
      and `guardrails/panic-baseline.json`.
  M6. (Optional `--deny`) Runs `cargo deny check bans licenses sources`
      (plus `advisories` unless `--offline` is passed).

Usage:
    manifest_check.py <workspace-or-repo-dir> [--deny] [--offline]
    manifest_check.py <superproject-root> --check-sync
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import tomllib
from pathlib import Path
from typing import Any

WORKSPACES = (
    "autoeq",
    "math-audio",
    "sofa-reader",
    "sotf",
    "sotf-capture",
    "sotf-daw",
    "sotf-systemwide",
)

VENDORED_GUARDRAILS = (
    "check_fix_has_test.py",
    "design_token_check.py",
    "fmt_check.py",
    "manifest_check.py",
    "matrix.json",
    "panic_ratchet.py",
    "script_ci_check.py",
)

UNANCHORED_GITIGNORE_TRAPS = {
    "build/": "use `/build/` so nested Rust source modules like `src/.../build/` are not ignored",
    "build": "use `/build/` so nested Rust source modules like `src/.../build/` are not ignored",
}


def tracked_files(repo: Path) -> list[Path]:
    """Return tracked + non-ignored untracked files relative to repo."""
    proc = subprocess.run(
        ["git", "-C", str(repo), "ls-files", "--cached", "--others", "--exclude-standard"],
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        # Fallback for non-git temp directories in tests.
        return sorted(
            p.relative_to(repo)
            for p in repo.rglob("*")
            if p.is_file() and ".git" not in p.parts and "target" not in p.parts
        )
    out: list[Path] = []
    for line in proc.stdout.splitlines():
        if not line:
            continue
        p = repo / line
        if p.is_file():
            out.append(Path(line))
    return sorted(out)


def check_toml_file(path: Path, rel: str) -> tuple[dict[str, Any] | None, list[str]]:
    try:
        data = tomllib.loads(path.read_text(encoding="utf-8"))
        return data, []
    except (OSError, tomllib.TOMLDecodeError) as exc:
        return None, [f"{rel}: invalid TOML: {exc}"]


def find_unpinned_git_deps(data: dict[str, Any], rel: str) -> list[str]:
    """Walk all dependency and patch tables in a Cargo.toml dict."""
    errors: list[str] = []

    def inspect_dep_table(table: Any, section: str) -> None:
        if not isinstance(table, dict):
            return
        for dep_name, spec in table.items():
            if not isinstance(spec, dict):
                continue
            if "git" in spec and "rev" not in spec and "tag" not in spec:
                errors.append(
                    f"{rel} [{section}.{dep_name}]: git dependency must pin `rev` or `tag` "
                    f"(got git = {spec['git']!r})"
                )

    for key in ("dependencies", "dev-dependencies", "build-dependencies"):
        inspect_dep_table(data.get(key), key)

    ws = data.get("workspace")
    if isinstance(ws, dict):
        inspect_dep_table(ws.get("dependencies"), "workspace.dependencies")

    targets = data.get("target")
    if isinstance(targets, dict):
        for cfg_key, cfg_tbl in targets.items():
            if isinstance(cfg_tbl, dict):
                for key in ("dependencies", "dev-dependencies", "build-dependencies"):
                    inspect_dep_table(cfg_tbl.get(key), f"target.{cfg_key}.{key}")

    patches = data.get("patch")
    if isinstance(patches, dict):
        for source, patch_tbl in patches.items():
            inspect_dep_table(patch_tbl, f"patch.{source}")

    return errors


def check_gitignore_text(text: str, rel: str) -> list[str]:
    errors: list[str] = []
    for lineno, raw in enumerate(text.splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith("#") or line.startswith("!"):
            continue
        if line in UNANCHORED_GITIGNORE_TRAPS:
            errors.append(
                f"{rel}:{lineno}: unanchored `{line}` — {UNANCHORED_GITIGNORE_TRAPS[line]}"
            )
    return errors


def check_test_profile(data: dict[str, Any], rel: str) -> list[str]:
    errors: list[str] = []
    profile = data.get("profile")
    test_prof = profile.get("test") if isinstance(profile, dict) else None
    if not isinstance(test_prof, dict):
        return [
            f"{rel}: missing `[profile.test]` with `overflow-checks = true` and `debug-assertions = true`"
        ]
    if test_prof.get("overflow-checks") is not True:
        errors.append(f"{rel}: `[profile.test]` must set `overflow-checks = true`")
    if test_prof.get("debug-assertions") is not True:
        errors.append(f"{rel}: `[profile.test]` must set `debug-assertions = true`")
    return errors


def check_workspace_lint_inheritance(repo: Path, data: dict[str, Any], rel: str) -> list[str]:
    """M7: When root Cargo.toml defines [workspace.lints], every member crate
    must declare `[lints] workspace = true` so lints are never silently dropped."""
    ws = data.get("workspace")
    if not isinstance(ws, dict) or "lints" not in ws:
        return []
    members = ws.get("members")
    if not isinstance(members, list):
        return []
    errors: list[str] = []
    for member in members:
        if not isinstance(member, str) or any(ch in member for ch in "*?["):
            continue
        member_cargo = repo / member / "Cargo.toml"
        if not member_cargo.is_file():
            continue
        try:
            mdata = tomllib.loads(member_cargo.read_text(encoding="utf-8"))
        except (OSError, tomllib.TOMLDecodeError):
            continue
        lints = mdata.get("lints")
        if not (isinstance(lints, dict) and lints.get("workspace") is True):
            errors.append(
                f"{member}/Cargo.toml: workspace defines [workspace.lints] in {rel}, "
                f"but member does not inherit `[lints] workspace = true`"
            )
    return errors


def check_repo(repo: Path, require_test_profile: bool = True) -> list[str]:
    errors: list[str] = []
    files = tracked_files(repo)

    root_cargo = repo / "Cargo.toml"
    is_rust_workspace = root_cargo.is_file()
    is_superproject = (repo / "scripts" / "mono" / "generate.py").is_file()

    for rel_path in files:
        rel = rel_path.as_posix()
        full = repo / rel_path
        name = rel_path.name

        if name in {"Cargo.toml", "deny.toml", "clippy.toml"} or rel.endswith(".cargo/config.toml"):
            data, toml_errs = check_toml_file(full, rel)
            errors.extend(toml_errs)
            if data is not None and name == "Cargo.toml":
                errors.extend(find_unpinned_git_deps(data, rel))
                if rel == "Cargo.toml" and is_rust_workspace and not is_superproject:
                    if require_test_profile:
                        errors.extend(check_test_profile(data, rel))
                    errors.extend(check_workspace_lint_inheritance(repo, data, rel))

        if rel == ".gitignore" and is_rust_workspace and not is_superproject:
            try:
                errors.extend(check_gitignore_text(full.read_text(encoding="utf-8"), rel))
            except OSError as exc:
                errors.append(f"{rel}: failed to read: {exc}")

    return errors


def check_superproject_sync(root: Path) -> list[str]:
    errors: list[str] = []
    canon_dir = root / "scripts" / "guardrails"
    for ws in WORKSPACES:
        ws_dir = root / ws
        if not (ws_dir / "Cargo.toml").is_file():
            errors.append(f"{ws}: missing workspace Cargo.toml")
            continue
        for req in ("clippy.toml", "deny.toml", "guardrails/panic-baseline.json"):
            if not (ws_dir / req).is_file():
                errors.append(f"{ws}: missing required guardrail file `{req}`")
        for script in VENDORED_GUARDRAILS:
            src = canon_dir / script
            dst = ws_dir / "scripts" / "guardrails" / script
            if not src.is_file():
                errors.append(f"canonical missing: scripts/guardrails/{script}")
                continue
            if not dst.is_file():
                errors.append(f"{ws}: missing vendored scripts/guardrails/{script}")
                continue
            if src.read_bytes() != dst.read_bytes():
                errors.append(
                    f"{ws}: vendored scripts/guardrails/{script} drifted from superproject"
                )
    return errors


def run_cargo_deny(ws: Path, offline: bool) -> list[str]:
    cmd = ["cargo", "deny"]
    if offline:
        cmd.append("--offline")
        checks = ["bans", "licenses", "sources"]
    else:
        checks = ["advisories", "bans", "licenses", "sources"]
    cmd += ["check", *checks]
    proc = subprocess.run(cmd, cwd=ws, capture_output=True, text=True)
    if proc.returncode != 0:
        tail = "\n".join((proc.stdout + "\n" + proc.stderr).splitlines()[-25:])
        return [f"{ws.name}: `{' '.join(cmd)}` failed (exit {proc.returncode}):\n{tail}"]
    return []


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target", type=Path, help="workspace or superproject root")
    parser.add_argument("--check-sync", action="store_true",
                        help="verify vendored guardrails across all 7 submodules match superproject")
    parser.add_argument("--deny", action="store_true",
                        help="also run cargo-deny checks on the workspace")
    parser.add_argument("--offline", action="store_true",
                        help="pass --offline to cargo-deny (skips advisory DB fetch)")
    parser.add_argument("--no-test-profile-check", action="store_true",
                        help="skip [profile.test] overflow-checks assertion")
    args = parser.parse_args(argv)

    target = args.target.resolve()
    if not target.is_dir():
        print(f"manifest_check: not a directory: {target}", file=sys.stderr)
        return 2

    errors = check_repo(target, require_test_profile=not args.no_test_profile_check)
    if args.check_sync:
        errors.extend(check_superproject_sync(target))
    if args.deny and (target / "deny.toml").is_file():
        errors.extend(run_cargo_deny(target, offline=args.offline))

    if errors:
        print(f"manifest_check: FAILED ({len(errors)} issue(s)):", file=sys.stderr)
        for err in errors:
            print(f"  - {err}", file=sys.stderr)
        return 1

    print(f"manifest_check: ok ({target.name})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
