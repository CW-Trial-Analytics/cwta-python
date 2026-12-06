import dataclasses

import numpy as np
import pandas as pd
import pytest
from scipy.stats import chi2

import cwta

NAN = np.nan


def reference_test(control, experimental, max_stage):
    """The test as published: a full covariance matrix of jump sizes at each time."""
    difference = variance = 0.0
    for time in range(control.shape[1] - 1):
        n_control = np.sum(~np.isnan(control[:, time]))
        n_experimental = np.sum(~np.isnan(experimental[:, time]))
        n = n_control + n_experimental
        if n < 2:
            continue
        control_jumps = control[:, time + 1] - control[:, time]
        jumps = np.concatenate([control_jumps, experimental[:, time + 1] - experimental[:, time]])
        difference += np.nansum(control_jumps) - n_control / n * np.nansum(jumps)
        sizes = range(-max_stage, max_stage + 1)
        counts = {size: np.sum(jumps == size) for size in sizes}
        scale = n_control * n_experimental / (n**2 * (n - 1))
        for i in sizes:
            for j in sizes:
                cell = (n - counts[i]) * counts[i] if i == j else -counts[i] * counts[j]
                variance += i * j * scale * cell
    statistic = difference**2 / variance
    return statistic, chi2.sf(statistic, 1)


def random_arm(rng, n_patients, n_times, max_stage):
    """Random states with jumps of any size, recoveries, deaths, and censoring."""
    states = rng.integers(0, max_stage + 1, size=(n_patients, n_times)).astype(float)
    for row in states:
        row[rng.integers(1, n_times + 1) :] = NAN
        deaths = np.flatnonzero(row == max_stage)
        if deaths.size:
            row[deaths[0] + 1 :] = NAN
    return states


def test_hand_calculated_case():
    # Two patients per arm. One control patient worsens by 1, nobody else changes.
    # Expected control change: 1 * 2/4 = 0.5. Variance: 2*2 / (4^2 * 3) * (4*1 - 1^2) = 0.25.
    statistic, p_value = cwta.weighted_logrank_test([[0, 1], [0, 0]], [[0, 0], [0, 0]])
    assert statistic == pytest.approx((1 - 0.5) ** 2 / 0.25)
    assert p_value == pytest.approx(0.31731050786291415)


def test_patients_who_leave_next_still_count_as_at_risk():
    # As above, but one experimental patient is never seen after time 0.
    with_leaver = cwta.weighted_logrank_test([[0, 1], [0, 0]], [[0, 0], [0, NAN]])
    without_leaver = cwta.weighted_logrank_test([[0, 1], [0, 0]], [[0, 0]])
    assert with_leaver[0] == pytest.approx(1.0)
    assert without_leaver[0] == pytest.approx(0.5)


@pytest.mark.parametrize("seed", range(20))
def test_matches_published_covariance_form(seed):
    rng = np.random.default_rng(seed)
    control, experimental = random_arm(rng, 15, 8, 4), random_arm(rng, 11, 8, 4)
    actual = cwta.weighted_logrank_test(control, experimental)
    assert actual == pytest.approx(reference_test(control, experimental, 4), rel=1e-10)


def test_swapping_arms_gives_the_same_p_value(long_df, result):
    swapped = cwta.analyze(long_df, control="B", experimental="A", max_stage=3, max_absorbing=True)
    assert swapped.p_value == pytest.approx(result.p_value)


def test_arms_can_have_different_lengths():
    short = cwta.weighted_logrank_test([[0, 1, 2]], [[0, 1], [0, 0]])
    padded = cwta.weighted_logrank_test([[0, 1, 2]], [[0, 1, NAN], [0, 0, NAN]])
    assert short == padded


def test_no_state_changes_means_no_evidence():
    assert cwta.weighted_logrank_test([[0, 0], [1, 1]], [[0, 0]]) == (0.0, 1.0)
    assert cwta.weighted_logrank_test([[0], [1]], [[0]]) == (0.0, 1.0)


@pytest.mark.parametrize(
    ("control", "message"),
    [
        ([0, 1], "patient x time"),
        (np.empty((0, 3)), "patient x time"),
        ([[0, NAN, 1]], "no gaps"),
        ([[NAN, 0, 1]], "no gaps"),
        ([[0, 0.5]], "whole numbers"),
        ([[0, -1]], "negative"),
        ([[-2, 0]], "negative"),
    ],
)
def test_array_input_is_checked(control, message):
    with pytest.raises(ValueError, match=message):
        cwta.weighted_logrank_test(control, [[0, 1]])


def test_array_states_above_max_stage_are_rejected():
    with pytest.raises(ValueError, match="above max_stage"):
        cwta.weighted_logrank_test([[0, 5]], [[0, 1]], max_stage=4)
    with pytest.raises(ValueError, match="above max_stage"):
        cwta.weighted_logrank_test([[0, 1]], [[0, 5]], max_stage=4)
    assert cwta.weighted_logrank_test([[0, 4]], [[0, 1]], max_stage=4) == (
        cwta.weighted_logrank_test([[0, 4]], [[0, 1]])
    )


def test_analyze_and_array_test_agree(result):
    control = [[0, 1, 2, 3], [0, 2, 2, 1], [1, 1, NAN, NAN]]
    experimental = [[0, 0, 1, 1], [0, 0, 0, NAN], [1, 0, 0, 0]]
    expected = cwta.weighted_logrank_test(control, experimental)
    assert (result.statistic, result.p_value) == expected


def test_only_changes_in_state_are_needed(long_df, result):
    changed = long_df.groupby("Patient ID")["State"].diff() != 0
    last = ~long_df.duplicated("Patient ID", keep="last")
    sparse = long_df[changed | last]
    assert len(sparse) < len(long_df)
    again = cwta.analyze(sparse, control="A", experimental="B", max_stage=3, max_absorbing=True)
    assert again.p_value == result.p_value


def test_other_arms_are_ignored(long_df, result):
    extra = long_df[long_df["Arm"] == "A"].assign(Arm="C")
    extra["Patient ID"] += "-c"
    extra["Serial Time"] *= 5
    combined = cwta.analyze(
        pd.concat([long_df, extra]), control="A", experimental="B", max_stage=3, max_absorbing=True
    )
    assert combined.p_value == result.p_value


def test_custom_columns_and_names(long_df, result):
    columns = {"Patient ID": "id", "Arm": "group", "Serial Time": "month", "State": "grade"}
    renamed = cwta.analyze(
        long_df.rename(columns=columns),
        control="A",
        experimental="B",
        max_stage=3,
        max_absorbing=True,
        control_name="Placebo",
        patient_col="id",
        arm_col="group",
        time_col="month",
        state_col="grade",
    )
    assert renamed.p_value == result.p_value
    assert (renamed.control_name, renamed.experimental_name) == ("Placebo", "B")


def test_health_curve(result):
    # Control burden over time is 1, 4, 5, 5 out of 3 patients x 3 stages.
    np.testing.assert_allclose(result.control_curve, 1 - np.array([1, 4, 5, 5]) / 9)
    np.testing.assert_allclose(result.experimental_curve, 1 - np.array([1, 0, 1, 1]) / 9)


def test_curve_stops_when_the_arm_does(long_df):
    short = long_df[(long_df["Arm"] == "A") | (long_df["Serial Time"] < 2)]
    result = cwta.analyze(short, control="A", experimental="B", max_stage=3, max_absorbing=True)
    assert list(result.control_curve.index) == [0, 1, 2, 3]
    assert list(result.experimental_curve.index) == [0, 1]


def test_max_absorbing_only_changes_censoring_when_death_is_the_last_row(long_df, result):
    other = cwta.analyze(long_df, control="A", experimental="B", max_stage=3, max_absorbing=False)
    assert other.p_value == result.p_value
    # a1 dies and a2 is censored, both at time 3, so drop a2 to tell them apart.
    without_a2 = long_df[long_df["Patient ID"] != "a2"]
    for absorbing, expected in ((True, [1]), (False, [1, 3])):
        arms = cwta.analyze(
            without_a2, control="A", experimental="B", max_stage=3, max_absorbing=absorbing
        )
        assert arms.censor_times()[0].tolist() == expected


def with_rows_after_death(long_df):
    """long_df plus rows that repeat a1's death (state 3 at time 3) up to time 6."""
    extra = pd.DataFrame([("a1", "A", time, 3) for time in (4, 6)], columns=long_df.columns)
    return pd.concat([long_df, extra], ignore_index=True)


def test_patients_leave_at_an_absorbing_state(long_df, result):
    # As in the manuscript's simulations, a death ends the patient's row, so rows after it
    # change nothing.
    with pytest.warns(UserWarning, match=r"after max_stage \(3\) for 1 patient\(s\), such as 'a1'"):
        again = cwta.analyze(
            with_rows_after_death(long_df),
            control="A",
            experimental="B",
            max_stage=3,
            max_absorbing=True,
        )
    assert (again.statistic, again.p_value) == (result.statistic, result.p_value)
    pd.testing.assert_frame_equal(again.control_states, result.control_states)
    pd.testing.assert_frame_equal(again.at_risk(), result.at_risk())
    assert again.censor_times()[0].tolist() == result.censor_times()[0].tolist()


def test_wide_data_with_death_carried_to_the_end(long_df):
    wide = long_df.pivot(index=["Patient ID", "Arm"], columns="Serial Time", values="State")
    wide.loc[("a1", "A"), [4, 5, 6]] = 3
    wide.loc[("b1", "B"), [4, 5, 6]] = 1  # keeps time 6 in the data
    with pytest.warns(UserWarning, match="such as 'a1'"):
        again = cwta.analyze(
            wide.reset_index(), control="A", experimental="B", max_stage=3, max_absorbing=True
        )
    assert again.control_states.loc["a1"].isna().tolist() == [False] * 4 + [True] * 3
    assert again.at_risk()["Control"].tolist()[3:] == [2, 0, 0, 0]


def test_trailing_times_after_death_are_dropped(long_df):
    with pytest.warns(UserWarning):
        again = cwta.analyze(
            with_rows_after_death(long_df),
            control="A",
            experimental="B",
            max_stage=3,
            max_absorbing=True,
        )
    assert list(again.control_states.columns) == [0, 1, 2, 3]


def test_rows_after_a_recoverable_max_stage_are_kept(long_df):
    data = with_rows_after_death(long_df)
    kept = cwta.analyze(data, control="A", experimental="B", max_stage=3, max_absorbing=False)
    assert kept.at_risk()["Control"].tolist() == [3, 3, 2, 2, 1, 1, 1]


def test_leaving_an_absorbing_state_is_an_error(long_df):
    data = pd.concat(
        [long_df, pd.DataFrame([("a1", "A", 5, 1)], columns=long_df.columns)],
        ignore_index=True,
    )
    with pytest.raises(ValueError, match=r"leave max_stage \(3\): \['a1'\]"):
        cwta.analyze(data, control="A", experimental="B", max_stage=3, max_absorbing=True)
    cwta.analyze(data, control="A", experimental="B", max_stage=3, max_absorbing=False)


def test_result_is_read_only(result):
    with pytest.raises(dataclasses.FrozenInstanceError):
        result.p_value = 0.01
