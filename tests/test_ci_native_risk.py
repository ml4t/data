"""Exercise native test selection against real Git changes."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "ci_native_risk.py"


def git(repo: Path, *args: str) -> str:
    return subprocess.check_output(["git", *args], cwd=repo, text=True).strip()


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    git(tmp_path, "init", "--initial-branch=main")
    git(tmp_path, "config", "user.name", "CI test")
    git(tmp_path, "config", "user.email", "ci-test@example.invalid")
    for path in ("docs/index.md", "src/ml4t/data/storage/backend.py"):
        file = tmp_path / path
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text("initial content\n", encoding="utf-8")
    git(tmp_path, "add", ".")
    git(tmp_path, "commit", "-m", "base")
    return tmp_path


def run_selector(
    repo: Path, baseline: str, *, docs_only: str = "false", event: str = "push"
) -> str:
    event_path = repo / "event.json"
    output = repo / "github-output"
    head = git(repo, "rev-parse", "HEAD")
    payload = (
        {"before": baseline, "after": head}
        if event == "push"
        else {"pull_request": {"base": {"sha": baseline}, "head": {"sha": head}}}
    )
    event_path.write_text(json.dumps(payload), encoding="utf-8")
    subprocess.run(
        [sys.executable, str(SCRIPT)],
        cwd=repo,
        env={
            **os.environ,
            "DOCS_ONLY": docs_only,
            "GITHUB_EVENT_NAME": event,
            "GITHUB_EVENT_PATH": str(event_path),
            "GITHUB_OUTPUT": str(output),
        },
        check=True,
    )
    return output.read_text(encoding="utf-8").strip()


def test_prose_change_does_not_request_native_runners(repo: Path) -> None:
    base = git(repo, "rev-parse", "HEAD")
    (repo / "docs/index.md").write_text("updated prose\n", encoding="utf-8")
    git(repo, "commit", "-am", "docs")
    assert run_selector(repo, base, docs_only="true") == "native_risk=false"


def test_platform_neutral_code_change_does_not_request_native_runners(repo: Path) -> None:
    base = git(repo, "rev-parse", "HEAD")
    path = repo / "src/ml4t/data/adjustments/splits.py"
    path.parent.mkdir()
    path.write_text("def split(): return 2\n", encoding="utf-8")
    git(repo, "add", str(path.relative_to(repo)))
    git(repo, "commit", "-m", "algorithm")
    assert run_selector(repo, base) == "native_risk=false"


def test_renaming_storage_code_into_docs_retains_native_risk(repo: Path) -> None:
    base = git(repo, "rev-parse", "HEAD")
    git(repo, "mv", "src/ml4t/data/storage/backend.py", "docs/backend.md")
    git(repo, "commit", "-m", "rename")
    assert run_selector(repo, base, event="pull_request") == "native_risk=true"


def test_dependency_lock_change_requests_native_runner_matrix(repo: Path) -> None:
    base = git(repo, "rev-parse", "HEAD")
    (repo / "uv.lock").write_text("version = 1\n", encoding="utf-8")
    git(repo, "add", "uv.lock")
    git(repo, "commit", "-m", "dependency update")
    assert run_selector(repo, base) == "native_risk=true"


def test_missing_baseline_conservatively_requests_native_runners(repo: Path) -> None:
    assert run_selector(repo, "0" * 40) == "native_risk=true"


def test_invalid_docs_classification_fails_closed(repo: Path) -> None:
    with pytest.raises(subprocess.CalledProcessError):
        run_selector(repo, git(repo, "rev-parse", "HEAD"), docs_only="")
