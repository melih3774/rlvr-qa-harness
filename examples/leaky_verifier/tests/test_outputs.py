"""Synthetic verifier fixture illustrating three container-boundary flaws."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

from solution import solve


def test_submission() -> None:
    # 1. Unchecked == delegates to candidate __eq__ (wildcard object passes).
    assert solve(12) == 144

    # 2. Direct read_text() follows candidate symlinks inside /app/output.
    summary = json.loads((Path("/app/output") / "summary.json").read_text(encoding="utf-8"))
    assert summary["status"] == "ok"

    # 3. 600s inner timeout exceeds task.toml [verifier].timeout_sec (180.0s).
    subprocess.run(["python3", "check_trace.py"], timeout=600, check=True)
