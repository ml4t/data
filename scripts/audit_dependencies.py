"""Scan Data dependency profiles and apply the pinned ecosystem audit policy."""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import tempfile
import tomllib
from pathlib import Path

PROFILES = {
    "default": ("--no-default-groups",),
    "contributor": ("--all-extras", "--all-groups"),
}


def prepare_baseline(sha: str, directory: Path) -> None:
    if not re.fullmatch(r"[0-9a-f]{40}", sha) or sha == "0" * 40:
        raise ValueError("Expected a full nonzero baseline commit SHA")
    subprocess.run(["git", "merge-base", "--is-ancestor", sha, "HEAD"], check=True)
    for name in ("pyproject.toml", "uv.lock"):
        (directory / name).write_bytes(subprocess.check_output(["git", "show", f"{sha}:{name}"]))


def scan(project: Path, profile: str, report: Path, *, baseline: bool = False) -> int:
    requirements = report.with_suffix(".txt")
    if profile == "build":
        metadata = tomllib.loads((project / "pyproject.toml").read_text(encoding="utf-8"))
        build_input = report.with_suffix(".in")
        build_input.write_text("\n".join(metadata["build-system"]["requires"]) + "\n")
        command = [
            "uv",
            "pip",
            "compile",
            "--python",
            sys.executable,
            "--only-binary",
            ":all:",
            "--generate-hashes",
            "--output-file",
            str(requirements),
            str(build_input),
        ]
    else:
        command = [
            "uv",
            "export",
            "--project",
            str(project),
            "--python",
            sys.executable,
            "--frozen" if baseline else "--locked",
            *PROFILES[profile],
            "--no-emit-project",
            "--output-file",
            str(requirements),
        ]
    subprocess.run(command, check=True, stdout=subprocess.DEVNULL)
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "pip_audit",
            "--strict",
            "--require-hashes",
            "--disable-pip",
            "--vulnerability-service",
            "pypi",
            "--format",
            "json",
            "--progress-spinner",
            "off",
            "--requirement",
            str(requirements),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    report.write_text(result.stdout, encoding="utf-8")
    report.with_suffix(".log").write_text(result.stderr, encoding="utf-8")
    print(result.stderr, end="", flush=True)
    data = json.loads(result.stdout)
    dependencies = data["dependencies"]
    if data["fixes"] != [] or not isinstance(dependencies, list) or not dependencies:
        raise ValueError(f"Missing unfiltered dependency inventory in {report.name}")
    if any("skip_reason" in dep or not isinstance(dep["vulns"], list) for dep in dependencies):
        raise ValueError(f"Incomplete package scan in {report.name}")
    expected = int(any(dep["vulns"] for dep in dependencies))
    if result.returncode != expected:
        raise ValueError(
            f"Scanner exited {result.returncode}, expected {expected} for {report.name}"
        )
    for dep in dependencies:
        for finding in dep["vulns"]:
            print(f"{report.stem}: {dep['name']} {dep['version']} {finding['id']}", flush=True)
    return expected


def checked_scan(project: Path, profile: str, report: Path, *, baseline: bool = False) -> int:
    try:
        return scan(project, profile, report, baseline=baseline)
    except (OSError, ValueError, KeyError, TypeError, subprocess.SubprocessError) as exc:
        print(f"{report.name}: invalid scan: {exc}", file=sys.stderr, flush=True)
        return 2


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--baseline-sha", default="")
    parser.add_argument("--evaluator", type=Path)
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True)
    project = Path.cwd()
    results = {
        profile: checked_scan(project, profile, output / f"{profile}-candidate.json")
        for profile in (*PROFILES, "build")
    }
    decisions = dict(results)
    sha = args.baseline_sha
    if sha and sha != "0" * 40:
        try:
            with tempfile.TemporaryDirectory(prefix="audit-baseline-", dir=output.parent) as temp:
                baseline = Path(temp)
                prepare_baseline(sha, baseline)
                baseline_report = output / "contributor-baseline.json"
                results["contributor-baseline"] = checked_scan(
                    baseline, "contributor", baseline_report, baseline=True
                )
            if 2 in (results["contributor"], results["contributor-baseline"]):
                raise ValueError("Contributor comparison requires two complete scans")
            if args.evaluator is None:
                raise ValueError("Contributor comparison requires the pinned evaluator")
            decision = subprocess.run(
                [
                    sys.executable,
                    str(args.evaluator.resolve()),
                    "--scope",
                    "data/contributor",
                    "--candidate",
                    str(output / "contributor-candidate.json"),
                    "--baseline",
                    str(baseline_report),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            log = decision.stdout + decision.stderr
            (output / "contributor-decision.log").write_text(log, encoding="utf-8")
            print(log, end="", flush=True)
            decisions["contributor"] = (
                decision.returncode if decision.returncode in (0, 1, 2) else 2
            )
        except (OSError, ValueError, subprocess.SubprocessError) as exc:
            print(f"Contributor comparison failed: {exc}", file=sys.stderr, flush=True)
            decisions["contributor"] = 2
    (output / "summary.json").write_text(
        json.dumps(
            {"baseline_sha": sha or None, "scans": results, "decisions": decisions}, indent=2
        )
        + "\n",
        encoding="utf-8",
    )
    return max(decisions.values())


if __name__ == "__main__":
    raise SystemExit(main())
