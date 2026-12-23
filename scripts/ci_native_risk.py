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
        ".github/workflows/ci.yml",
        ".github/workflows/compatibility.yml",
        "scripts/ci_native_risk.py",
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
    elif event_name == "push":
        baseline = event["before"]
    else:
        return None
    if not re.fullmatch(r"[0-9a-f]{40}", baseline) or baseline == "0" * 40:
        return None
    # The default pull-request checkout is the candidate merge commit. The base
    # must be an ancestor of that candidate; uncertainty requires native tests.
    ancestry = subprocess.run(["git", "merge-base", "--is-ancestor", baseline, "HEAD"], check=False)
    if ancestry.returncode != 0:
        return None
    diff = subprocess.run(
        ["git", "diff", "--name-only", "--no-renames", "-z", baseline, "HEAD", "--"],
        capture_output=True,
        check=False,
    )
    if diff.returncode != 0:
        return None
    return [os.fsdecode(path) for path in diff.stdout.split(b"\0") if path]


def main() -> None:
    docs_only = os.environ["DOCS_ONLY"]
    if docs_only not in {"true", "false"}:
        raise ValueError("Invalid documentation-only classification")
    paths = None
    if docs_only == "false":
        event = json.loads(Path(os.environ["GITHUB_EVENT_PATH"]).read_bytes())
        paths = changed_paths(os.environ["GITHUB_EVENT_NAME"], event)
    result = docs_only == "false" and native_risk(paths)
    with Path(os.environ["GITHUB_OUTPUT"]).open("a", encoding="utf-8") as output:
        output.write(f"native_risk={str(result).lower()}\n")


if __name__ == "__main__":
    main()
