"""Select native-platform tests for changes to platform-sensitive Data code."""

import json
import os
import re
import subprocess
from collections.abc import Iterable
from pathlib import Path

NATIVE_FILES = frozenset(
    {
        "pyproject.toml",
        "uv.lock",
        ".python-version",
        ".github/workflows/compatibility.yml",
        "scripts/verify_distribution.py",
        "scripts/verify_bundle_migration.py",
        "src/ml4t/data/cli_interface.py",
        "src/ml4t/data/providers/async_base.py",
        "src/ml4t/data/providers/binance_public.py",
        "src/ml4t/data/provider_updater.py",
        "src/ml4t/data/managers/batch_manager.py",
        "src/ml4t/data/utils/atomic.py",
        "src/ml4t/data/utils/locking.py",
        "src/ml4t/data/utils/global_rate_limit.py",
        "src/ml4t/data/utils/rate_limit.py",
        "tests/test_distribution_verification.py",
        "tests/test_offline_network_policy.py",
    }
)
NATIVE_PREFIXES = (
    "src/ml4t/data/storage/",
    "src/ml4t/data/security/",
    "src/ml4t/data/config/",
    "src/ml4t/data/cli/",
    "tests/storage/",
    "tests/test_storage",
    "tests/test_chunked_storage",
    "tests/test_hive_storage",
    "tests/test_data_manager_storage",
    "tests/test_path_validator",
    "tests/test_config",
    "tests/test_async_",
    "tests/test_portable_snapshot",
)


def native_risk(paths: Iterable[str] | None) -> bool:
    """Treat an unavailable change list conservatively; otherwise match actual paths."""
    return paths is None or any(
        path in NATIVE_FILES or path.startswith(NATIVE_PREFIXES) for path in paths
    )


def changed_paths(event_name: str, event: dict) -> list[str] | None:
    if event_name == "pull_request":
        baseline = event["pull_request"]["base"]["sha"]
        head = event["pull_request"]["head"]["sha"]
    elif event_name == "push":
        baseline = event["before"]
        head = event["after"]
    else:
        return None
    if not all(re.fullmatch(r"[0-9a-f]{40}", sha) and int(sha, 16) for sha in (baseline, head)):
        return None
    checkout = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    revisions = (
        [f"{baseline}...{head}"] if event_name == "pull_request" else [f"{baseline}..{head}"]
    )
    if checkout != head:
        if event_name != "pull_request":
            return None
        parents = subprocess.check_output(["git", "show", "-s", "--format=%P", "HEAD"], text=True)
        if parents.split() != [baseline, head]:
            return None
        revisions.append(f"{baseline}..{checkout}")
    paths = []
    for revision in revisions:
        diff = subprocess.check_output(
            ["git", "diff", "--name-only", "--no-renames", "-z", revision, "--"]
        )
        paths.extend(os.fsdecode(path) for path in diff.split(b"\0") if path)
    return paths


def main() -> None:
    docs_only = os.environ["DOCS_ONLY"]
    if docs_only not in {"true", "false"}:
        raise ValueError("Invalid documentation-only classification")
    paths = None
    if docs_only == "false":
        try:
            event = json.loads(Path(os.environ["GITHUB_EVENT_PATH"]).read_bytes())
            paths = changed_paths(os.environ["GITHUB_EVENT_NAME"], event)
        except (KeyError, TypeError, ValueError, OSError, subprocess.CalledProcessError) as exc:
            print(f"Uncertain native risk, require platform checks: {exc}")
    result = docs_only == "false" and native_risk(paths)
    with Path(os.environ["GITHUB_OUTPUT"]).open("a", encoding="utf-8") as output:
        output.write(f"native_risk={str(result).lower()}\n")


if __name__ == "__main__":
    main()
