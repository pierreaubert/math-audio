#!/usr/bin/env python3
"""Regression-test gate: a fix must ship the test that pins it.

Compares a commit range (base..head) in one repository. When any commit
subject in the range reads like a bug fix and the range changes
production Rust without touching or adding a test, the gate fails.

Evidence: 21.6% of small past fixes in these workspaces already added
their regression test in the same commit; the rest fixed the bug once
and left recurrence to chance. This gate makes the good habit uniform.

Waiver: put `[no-test]` in a commit message in the range with the
reason after it (e.g. "[no-test] pure rename, compiler-checked").
Waivers stay visible in history; use them for changes no test can pin.

Usage:
    check_fix_has_test.py [--repo PATH] <base-ref> [head-ref]
    check_fix_has_test.py --staged        # pre-commit style check
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path

FIX_SUBJECT = re.compile(
    r"(\bfix(e[ds]|ing)?\b|\bbug\b|regress|hotfix|\bpanic\b|\bcrash\b|"
    r"\bdeadlock\b|\bbroken\b)",
    re.IGNORECASE,
)
TEST_ADD = re.compile(r"^\+.*(#\[test\]|#\[cfg\(test\)\]|#\[tokio::test\]|mod tests\b)")


def is_test_path(path: str) -> bool:
    p = path.replace("\\", "/")
    name = p.rsplit("/", 1)[-1]
    return (
        "/tests/" in p
        or p.startswith("tests/")
        or name in {"tests.rs", "test.rs"}
        or name.endswith("_test.rs")
        or name.endswith("_tests.rs")
        or "/test_" in p
        or ("/scenarios/" in f"/{p}" and p.endswith(".scn"))
        or ("/suites/" in f"/{p}" and p.endswith(".toml"))
    )


def is_prod_rust(path: str) -> bool:
    return path.endswith(".rs") and not is_test_path(path)


def git(repo: Path, *args: str) -> str:
    result = subprocess.run(
        ["git", "-C", str(repo), *args], capture_output=True, text=True
    )
    if result.returncode != 0:
        print(f"error: git {' '.join(args)} failed:\n{result.stderr}", file=sys.stderr)
        raise SystemExit(2)
    return result.stdout


def evaluate(files: list[str], added_lines: list[str], subjects: list[str],
             messages: list[str]) -> int:
    """Return 0 (pass), 1 (fail). Pure logic, covered by unit tests."""
    if any("[no-test]" in m for m in messages):
        print("check_fix_has_test: waived via [no-test] in commit message")
        return 0
    fix_subjects = [s for s in subjects if FIX_SUBJECT.search(s)]
    if not fix_subjects:
        print("check_fix_has_test: no fix-like commit subjects; gate not armed")
        return 0
    prod = [f for f in files if is_prod_rust(f)]
    if not prod:
        print("check_fix_has_test: fix touches no production Rust; gate not armed")
        return 0
    touched_test = any(is_test_path(f) for f in files)
    added_test = any(TEST_ADD.match(line) for line in added_lines)
    if touched_test or added_test:
        print("check_fix_has_test: regression test present")
        return 0
    print("check_fix_has_test: FAILED", file=sys.stderr)
    print(f"  fix-like commits: {len(fix_subjects)} (first: {fix_subjects[0]!r})",
          file=sys.stderr)
    print("  production Rust changed without any test change:", file=sys.stderr)
    for f in prod[:20]:
        print(f"    {f}", file=sys.stderr)
    print("  Add a regression test, or waive with '[no-test] <reason>' in a "
          "commit message.", file=sys.stderr)
    return 1


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path.cwd())
    parser.add_argument("--staged", action="store_true",
                        help="check staged changes against HEAD")
    parser.add_argument("base", nargs="?", help="base ref (exclusive)")
    parser.add_argument("head", nargs="?", default="HEAD")
    args = parser.parse_args(argv)
    repo: Path = args.repo.resolve()

    if args.staged:
        files = git(repo, "diff", "--cached", "--name-only").splitlines()
        diff = git(repo, "diff", "--cached")
        subjects: list[str] = []
        messages: list[str] = []
        # Staged mode has no commit subject yet; arm the gate whenever
        # production Rust is staged without a test, waiver via env.
        import os
        if os.environ.get("GUARDRAIL_NO_TEST"):
            messages.append("[no-test] env waiver")
        else:
            subjects.append("fix: staged changes")
    else:
        if not args.base:
            parser.error("base ref required (or use --staged)")
        rng = f"{args.base}..{args.head}"
        files = git(repo, "diff", "--name-only", rng).splitlines()
        diff = git(repo, "diff", rng)
        log = git(repo, "log", "--format=%s%x1f%b%x1e", rng)
        subjects = []
        messages = []
        for record in log.split("\x1e"):
            record = record.strip("\n")
            if not record.strip():
                continue
            subject, _, body = record.partition("\x1f")
            subjects.append(subject.strip())
            messages.append(subject + "\n" + body)

    added = [line for line in diff.splitlines()
             if line.startswith("+") and not line.startswith("+++")]
    return evaluate(files, added, subjects, messages)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
