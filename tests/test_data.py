import numpy as np
import pandas as pd
import pytest

import cwta
from cwta.data import fill_gaps, split_arms

NAN = np.nan


def test_fill_gaps_stops_at_last_observation():
    filled = fill_gaps([[1, NAN, 2, NAN], [NAN, 3, NAN, NAN], [NAN, NAN, NAN, NAN]])
    np.testing.assert_array_equal(
        filled, [[1, 1, 2, NAN], [NAN, 3, NAN, NAN], [NAN, NAN, NAN, NAN]]
    )


def test_fill_gaps_empty():
    assert fill_gaps(np.empty((0, 0))).shape == (0, 0)


def test_split_arms_fills_missing_times_and_keeps_censoring():
    df = pd.DataFrame(
        {
            "Patient ID": [1, 1, 2, 3],
            "Arm": ["A", "A", "B", "B"],
            "Serial Time": [0, 3, 0, 0],
            "State": [0, 2, 1, None],
        }
    )
    control, experimental = split_arms(df, "A", "B", max_stage=2)
    assert list(control.columns) == [0, 1, 2, 3]
    np.testing.assert_array_equal(control, [[0, 0, 0, 2]])
    np.testing.assert_array_equal(experimental, [[1, NAN, NAN, NAN]])


@pytest.mark.parametrize(("in_data", "asked"), [(1, "1"), ("1", 1), (1, 1)])
def test_arm_matches_as_number_or_text(long_df, in_data, asked):
    df = long_df.assign(Arm=long_df["Arm"].map({"A": in_data, "B": "other"}).astype(object))
    control, _ = split_arms(df, asked, "other", max_stage=3)
    assert len(control) == 3


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda df: df.drop(columns="State"), "Missing columns"),
        (lambda df: df.assign(Arm="A"), "No data for arm 'B'"),
        (lambda df: pd.concat([df, df.iloc[[0]]]), "only one state per time"),
        (lambda df: pd.concat([df, df.iloc[[0]].assign(Arm="B")]), "only one state per time"),
        (
            lambda df: pd.concat([df, df.iloc[[0]].assign(Arm="B", **{"Serial Time": 9})]),
            "both arms",
        ),
        (lambda df: df.assign(State=df["State"] + 1), "from 0 to 3"),
        (lambda df: df.assign(State=df["State"] / 2), "whole numbers"),
        (lambda df: df.assign(State="bad"), "whole numbers"),
        (lambda df: df.assign(**{"Serial Time": df["Serial Time"] / 2}), "'Serial Time'"),
        (lambda df: df[df["Serial Time"] > 0], "time 0"),
        (lambda df: df.assign(**{"Patient ID": df["Patient ID"].where(df.index > 0)}), "missing"),
    ],
)
def test_bad_trial_data_raises(long_df, change, message):
    with pytest.raises(ValueError, match=message):
        cwta.analyze(
            change(long_df), control="A", experimental="B", max_stage=3, max_absorbing=True
        )


def test_wide_data_gives_the_same_result(long_df, result):
    wide = long_df.pivot(index=["Patient ID", "Arm"], columns="Serial Time", values="State")
    wide = wide.reset_index().assign(Notes="ignored")
    for columns in (wide, wide.rename(columns=str)):
        again = cwta.analyze(
            columns, control="A", experimental="B", max_stage=3, max_absorbing=True
        )
        assert again.p_value == result.p_value


def test_numbers_stored_as_text_and_repeated_index_are_fine(long_df, result):
    text = long_df.astype({"Serial Time": str, "State": str}).set_axis([0] * len(long_df))
    assert (
        cwta.analyze(text, control="A", experimental="B", max_stage=3, max_absorbing=True).p_value
        == result.p_value
    )


def test_bad_arguments_raise(long_df):
    with pytest.raises(ValueError, match="different arms"):
        cwta.analyze(long_df, control="A", experimental="A", max_stage=3, max_absorbing=True)
    with pytest.raises(ValueError, match="max_stage"):
        cwta.analyze(long_df, control="A", experimental="B", max_stage=0, max_absorbing=True)


def states_for(events, *, end_time=10, died=False, max_stage=4):
    """State at every time for a single patient with the given (start, end, level) events."""
    patients = pd.DataFrame(
        {"Patient ID": [1], "Arm": ["A"], "End Time": [end_time], "Died": [died]}
    )
    frame = pd.DataFrame(events, columns=["Start", "End", "Level"]).assign(**{"Patient ID": 1})
    long = cwta.build_states(patients, frame, max_stage)
    assert list(long.columns) == ["Patient ID", "Arm", "Serial Time", "State"]
    assert long["Serial Time"].iloc[-1] == end_time
    filled = long.set_index("Serial Time")["State"].reindex(range(end_time + 1)).ffill()
    return filled.astype(int).tolist()


@pytest.mark.parametrize(
    ("events", "expected"),
    [
        pytest.param([], [0, 0, 0, 0, 0, 0], id="no events"),
        pytest.param([(2, None, 1)], [0, 0, 1, 1, 1, 1], id="permanent"),
        pytest.param([(1, 3, 2)], [0, 2, 2, 0, 0, 0], id="recovers"),
        pytest.param([(0, 2, 1)], [1, 1, 0, 0, 0, 0], id="present at the start"),
        pytest.param([(1, 4, 1), (2, None, 2)], [0, 1, 3, 3, 2, 2], id="overlapping"),
        pytest.param([(1, 3, 1), (3, None, 2)], [0, 1, 1, 2, 2, 2], id="one ends as one starts"),
        pytest.param([(2, None, 1), (2, None, 1)], [0, 0, 2, 2, 2, 2], id="same start"),
        pytest.param([(1, None, 3), (2, None, 3)], [0, 3, 3, 3, 3, 3], id="capped below death"),
        pytest.param([(2, 5, 1)], [0, 0, 1, 1, 1, 1], id="recovery at last visit is ignored"),
        pytest.param([(2, 9, 1)], [0, 0, 1, 1, 1, 1], id="recovery after follow-up is ignored"),
        pytest.param([(5, None, 1)], [0, 0, 0, 0, 0, 1], id="starts at last visit"),
        pytest.param([(6, None, 1)], [0, 0, 0, 0, 0, 0], id="starts after follow-up"),
    ],
)
def test_build_states(events, expected):
    assert states_for(events, end_time=5) == expected


def test_build_states_death_is_max_stage():
    assert states_for([(1, None, 1)], end_time=3, died=True) == [0, 1, 1, 4]
    assert states_for([], end_time=0, died=True) == [4]


def test_build_states_accepts_numbers_stored_as_text():
    assert states_for([("1", "3", "2")], end_time=4) == [0, 2, 2, 0, 0]


def test_build_states_output_can_be_analyzed():
    patients = pd.DataFrame(
        {
            "Patient ID": ["p1", "p2", "p3", "p4"],
            "Arm": ["A", "A", "B", "B"],
            "End Time": [4, 2, 4, 3],
            "Died": [True, False, False, False],
        }
    )
    events = pd.DataFrame(
        {"Patient ID": ["p1", "p3"], "Start": [1, 2], "End": [None, 3], "Level": [1, 1]}
    )
    result = cwta.analyze(
        cwta.build_states(patients, events, max_stage=2),
        control="A",
        experimental="B",
        max_stage=2,
        max_absorbing=True,
    )
    np.testing.assert_array_equal(result.control_states, [[0, 1, 1, 1, 2], [0, 0, 0, NAN, NAN]])
    np.testing.assert_array_equal(result.experimental_states, [[0, 0, 1, 0, 0], [0, 0, 0, 0, NAN]])


@pytest.mark.parametrize(
    ("patient_change", "event_change", "message"),
    [
        ({"End Time": -1}, {}, "End Time"),
        ({"Died": "maybe"}, {}, "Died"),
        ({}, {"Patient ID": 2}, "not in patients"),
        ({}, {"Start": 0.5}, "Start"),
        ({}, {"Start": 5, "End": 3}, "ends before it starts"),
        ({}, {"Level": 0}, "Level"),
        ({}, {"Level": None}, "Level"),
    ],
)
def test_build_states_checks_input(patient_change, event_change, message):
    patients = {"Patient ID": 1, "Arm": "A", "End Time": 10, "Died": False} | patient_change
    events = {"Patient ID": 1, "Start": 1, "End": 3, "Level": 1} | event_change
    with pytest.raises(ValueError, match=message):
        cwta.build_states(pd.DataFrame([patients]), pd.DataFrame([events]), max_stage=3)


def test_build_states_needs_one_row_per_patient():
    patients = pd.DataFrame(
        {"Patient ID": [1, 1], "Arm": ["A", "B"], "End Time": [1, 1], "Died": [False, False]}
    )
    events = pd.DataFrame(columns=["Patient ID", "Start", "End", "Level"])
    with pytest.raises(ValueError, match="exactly one row"):
        cwta.build_states(patients, events, max_stage=3)
