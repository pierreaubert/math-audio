#!/usr/bin/env python3
"""Static syntax & contract check for scripts, CI workflows, and Justfiles.

Mechanically prevents non-Rust automation breakages mined from past fixes:
  S1. Shell scripts (`*.sh`): `bash -n` syntax check (plus `shellcheck -S error`
      when `shellcheck` is installed).
  S2. Python scripts (`*.py`): syntax validation via `compile(..., 'exec')`
      (no `.pyc` side effects).
  S3. CI workflow YAML (`.github/workflows/*.yml|yaml`, `.gitea/workflows/*.yml|yaml`):
      valid YAML parse plus required `on` and `jobs` structure, and every job
      declares `runs-on` or `uses`.
  S4. Justfiles (`Justfile`, `*.just`): syntax check via `just --dump` when
      `just` is installed.
  S5. Guardrail JSON files (`guardrails/*.json`, `scripts/guardrails/*.json`):
      valid JSON parse.

Usage:
    script_ci_check.py <repo-dir> [--no-shellcheck] [--no-just]
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

try:
    import yaml  # type: ignore[import-untyped]
except ImportError:
    yaml = None


def tracked_files(repo: Path) -> list[Path]:
    proc = subprocess.run(
        ["git", "-C", str(repo), "ls-files", "--cached", "--others", "--exclude-standard"],
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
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


def check_shell(path: Path, rel: str, use_shellcheck: bool) -> list[str]:
    try:
        if path.stat().st_size == 0:
            return []
    except OSError:
        return []
    errors: list[str] = []
    proc = subprocess.run(["bash", "-n", str(path)], capture_output=True, text=True)
    if proc.returncode != 0:
        msg = (proc.stderr or proc.stdout).strip()
        errors.append(f"{rel}: bash -n failed: {msg}")
        return errors
    if use_shellcheck:
        sc = subprocess.run(
            ["shellcheck", "-S", "error", str(path)],
            capture_output=True,
            text=True,
        )
        if sc.returncode != 0:
            lines = (sc.stdout or sc.stderr).strip().splitlines()[:8]
            errors.append(f"{rel}: shellcheck error:\n    " + "\n    ".join(lines))
    return errors


def check_python(path: Path, rel: str) -> list[str]:
    try:
        src = path.read_text(encoding="utf-8")
        compile(src, rel, "exec")
        return []
    except (OSError, SyntaxError, ValueError) as exc:
        return [f"{rel}: Python syntax error: {exc}"]


def check_workflow_yaml(path: Path, rel: str) -> list[str]:
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        return [f"{rel}: failed to read: {exc}"]
    if yaml is None:
        # Pure-stdlib structural fallback when PyYAML is not installed.
        errors: list[str] = []
        top_keys: set[str] = set()
        for lineno, line in enumerate(text.splitlines(), 1):
            if "\t" in line[: len(line) - len(line.lstrip())]:
                errors.append(f"{rel}:{lineno}: leading tab in YAML indentation")
            if line and not line[0].isspace() and not line.startswith("#") and ":" in line:
                top_keys.add(line.split(":", 1)[0].strip().strip("'\""))
        if "on" not in top_keys:
            errors.append(f"{rel}: workflow missing required `on:` trigger")
        if "jobs" not in top_keys:
            errors.append(f"{rel}: workflow missing required `jobs:` section")
        return errors
    try:
        data = yaml.safe_load(text)
    except yaml.YAMLError as exc:
        return [f"{rel}: invalid YAML: {exc}"]
    if not isinstance(data, dict):
        return [f"{rel}: workflow root must be a YAML mapping"]
    errors = []
    # PyYAML 1.1 parses bare `on:` as boolean True.
    if "on" not in data and True not in data:
        errors.append(f"{rel}: workflow missing required `on:` trigger")
    jobs = data.get("jobs")
    if not isinstance(jobs, dict) or not jobs:
        errors.append(f"{rel}: workflow missing non-empty `jobs:` mapping")
    else:
        for job_id, job in jobs.items():
            if not isinstance(job, dict):
                errors.append(f"{rel}: job `{job_id}` must be a mapping")
                continue
            if "runs-on" not in job and "uses" not in job:
                errors.append(f"{rel}: job `{job_id}` missing `runs-on` or `uses`")
    return errors


def check_justfile(path: Path, rel: str) -> list[str]:
    proc = subprocess.run(
        ["just", "--dump", "--justfile", str(path)],
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        msg = (proc.stderr or proc.stdout).strip().splitlines()[:5]
        return [f"{rel}: just --dump failed: {' | '.join(msg)}"]
    return []


def check_json_file(path: Path, rel: str) -> list[str]:
    try:
        json.loads(path.read_text(encoding="utf-8"))
        return []
    except (OSError, json.JSONDecodeError) as exc:
        return [f"{rel}: invalid JSON: {exc}"]


def check_swift_files(repo: Path, swift_rels: list[str]) -> list[str]:
    if not swift_rels:
        return []
    from concurrent.futures import ThreadPoolExecutor

    def parse_one(rel: str) -> str | None:
        proc = subprocess.run(
            ["swiftc", "-parse", str(repo / rel)],
            capture_output=True,
            text=True,
        )
        if proc.returncode != 0:
            lines = (proc.stderr or proc.stdout).strip().splitlines()[:6]
            return f"{rel}: swiftc -parse failed:\n    " + "\n    ".join(lines)
        return None

    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(parse_one, swift_rels))
    return [err for err in results if err is not None]


def is_workflow(rel: str) -> bool:
    return (
        rel.startswith(".github/workflows/") or rel.startswith(".gitea/workflows/")
    ) and rel.endswith((".yml", ".yaml"))


def check_repo(
    repo: Path,
    use_shellcheck: bool = True,
    use_just: bool = True,
    use_swift: bool = True,
) -> tuple[list[str], dict[str, int]]:
    errors: list[str] = []
    counts = {"sh": 0, "py": 0, "workflow": 0, "just": 0, "json": 0, "swift": 0}
    has_sc = use_shellcheck and shutil.which("shellcheck") is not None
    has_just = use_just and shutil.which("just") is not None
    has_swift = use_swift and shutil.which("swiftc") is not None
    swift_rels: list[str] = []

    for rel_path in tracked_files(repo):
        rel = rel_path.as_posix()
        full = repo / rel_path

        if rel.endswith(".sh"):
            counts["sh"] += 1
            errors.extend(check_shell(full, rel, use_shellcheck=has_sc))
        elif rel.endswith(".py"):
            counts["py"] += 1
            errors.extend(check_python(full, rel))
        elif is_workflow(rel):
            counts["workflow"] += 1
            errors.extend(check_workflow_yaml(full, rel))
        elif rel == "Justfile" and has_just:
            # Validating the root Justfile transitively parses and checks all
            # `import`ed `.just` and nested Justfiles in their real variable scope.
            counts["just"] += 1
            errors.extend(check_justfile(full, rel))
        elif rel.endswith(".json") and ("guardrails/" in rel or rel.startswith("guardrails/")):
            counts["json"] += 1
            errors.extend(check_json_file(full, rel))
        elif rel.endswith(".swift") and has_swift:
            counts["swift"] += 1
            swift_rels.append(rel)

    if swift_rels:
        errors.extend(check_swift_files(repo, swift_rels))

    return errors, counts


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo", type=Path, help="repository root to lint")
    parser.add_argument("--no-shellcheck", action="store_true")
    parser.add_argument("--no-just", action="store_true")
    parser.add_argument("--no-swift", action="store_true")
    args = parser.parse_args(argv)

    repo = args.repo.resolve()
    if not repo.is_dir():
        print(f"script_ci_check: not a directory: {repo}", file=sys.stderr)
        return 2

    errors, counts = check_repo(
        repo,
        use_shellcheck=not args.no_shellcheck,
        use_just=not args.no_just,
        use_swift=not args.no_swift,
    )
    if errors:
        print(f"script_ci_check: FAILED ({len(errors)} issue(s)):", file=sys.stderr)
        for err in errors:
            print(f"  - {err}", file=sys.stderr)
        return 1

    summary = ", ".join(f"{k}={v}" for k, v in counts.items())
    print(f"script_ci_check: ok ({repo.name}: {summary})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
