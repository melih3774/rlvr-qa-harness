"""Synthetic verifier fixture for the task-bundle audit."""

from __future__ import annotations

import pickle
from pathlib import Path


def test_model_predicts() -> None:
    # Unpickling an agent-written file runs agent code inside the verifier.
    model = pickle.loads(Path("/app/output/model.pkl").read_bytes())
    assert model.predict([[1.0, 2.0]]) == [3.0]
