import numpy as np
import pytest


def test_state_counts(result):
    counts = result.state_counts()
    assert counts["State"].tolist() == [0, 1, 2, 3]
    # Each state lasts until the next time step and the last observation adds no time,
    # so a patient followed from 0 to 3 has 3 units of time, not 4.
    assert counts["Control"].tolist() == [2, 2, 3, 0]
    assert counts["Experimental"].tolist() == [6, 2, 0, 0]
    assert counts["Total"].tolist() == [8, 4, 3, 0]


def test_normalized_state_counts_are_per_patient(result):
    counts = result.state_counts(normalize=True)
    np.testing.assert_allclose(counts["Control"], np.array([2, 2, 3, 0]) / 3)
    np.testing.assert_allclose(counts["Total"], np.array([8, 4, 3, 0]) / 6)


def test_time_in_state(result):
    stats = result.time_in_state().set_index("State")
    # Control patients spend 1, 0 and 1 units of time in state 1.
    assert stats.loc[1, "Control Mean"] == pytest.approx(2 / 3)
    assert stats.loc[1, "Control Std"] == pytest.approx(np.std([1, 0, 1], ddof=1))
    assert stats.loc[0, "Experimental Mean"] == pytest.approx(2)


def test_time_is_elapsed_not_observation_count():
    import pandas as pd

    from cwta.summaries import time_per_state

    states = pd.DataFrame([[0, 0, 1, 1, 2, 2, 3]], dtype=float)  # follow-up 0..6
    assert time_per_state(states, 3).tolist() == [[2, 2, 2, 0]]  # 6 units, death adds none


def test_states_over_time(result):
    control = result.states_over_time("control")
    assert control.loc[1].tolist() == [1, 2, 0, 1]
    assert control.sum().tolist() == [3, 3, 2, 2]
    assert result.states_over_time("experimental").loc[0].tolist() == [2, 3, 2, 1]
    with pytest.raises(ValueError, match="arm must be"):
        result.states_over_time("B")


def test_last_states(result):
    last = result.last_states()
    assert last["Control"].tolist() == [0, 2, 0, 1]
    assert last["Experimental"].tolist() == [2, 1, 0, 0]


def test_at_risk(result):
    at_risk = result.at_risk()
    assert at_risk["Control"].tolist() == [3, 3, 2, 2]
    assert at_risk["Experimental"].tolist() == [3, 3, 3, 2]


def test_censor_times(result):
    control, experimental = result.censor_times()
    assert control.tolist() == [1, 3]
    assert experimental.tolist() == [2, 3]


def test_curve_points_trace_steps(result):
    points = result.curve_points()
    curve = result.control_curve
    assert points["Control Time"].tolist() == [0, 1, 1, 2, 2, 3, 3]
    expected = [curve[0], curve[0], curve[1], curve[1], curve[2], curve[2], curve[3]]
    assert points["Control Status"].tolist() == expected
    assert points["Control Censor Time"].dropna().tolist() == [1, 3]
    assert points["Control Censor Status"].dropna().tolist() == [curve[1], curve[3]]
