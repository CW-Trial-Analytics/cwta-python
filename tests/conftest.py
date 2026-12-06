from pathlib import Path

import pandas as pd
import pytest

import cwta


@pytest.fixture
def templates() -> Path:
    return Path(__file__).parent


@pytest.fixture
def long_df() -> pd.DataFrame:
    """Small trial with a death, a recovery, a two-grade jump, and early exits."""
    states = {
        ("a1", "A"): [0, 1, 2, 3],
        ("a2", "A"): [0, 2, 2, 1],
        ("a3", "A"): [1, 1],
        ("b1", "B"): [0, 0, 1, 1],
        ("b2", "B"): [0, 0, 0],
        ("b3", "B"): [1, 0, 0, 0],
    }
    rows = [
        (patient, arm, time, state)
        for (patient, arm), values in states.items()
        for time, state in enumerate(values)
    ]
    return pd.DataFrame(rows, columns=["Patient ID", "Arm", "Serial Time", "State"])


@pytest.fixture
def result(long_df) -> cwta.AnalysisResult:
    return cwta.analyze(long_df, control="A", experimental="B", max_stage=3, max_absorbing=True)
