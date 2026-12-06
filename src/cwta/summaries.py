"""Summaries of patient x time state tables.

Every function takes tables like :attr:`cwta.AnalysisResult.control_states`: one row per
patient, one column per time from 0, whole-number states, and NaN after a patient leaves.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# Column and axis labels shared by the summary tables and the plots.
CONTROL = "Control"
EXPERIMENTAL = "Experimental"
TOTAL = "Total"
STATE = "State"
TIME = "Time"


def last_observed(states: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Time and state of each patient's last observation.

    :param states: Patient x time state table.
    :return: ``(times, states)``, one value per patient.
    """
    values = states.to_numpy()
    last = (~np.isnan(values)).sum(axis=1) - 1
    return last, values[np.arange(len(values)), last]


def at_risk(control: pd.DataFrame, experimental: pd.DataFrame) -> pd.DataFrame:
    """Number of patients still observed at each time.

    :param control: Control arm state table.
    :param experimental: Experimental arm state table.
    :return: ``Control`` and ``Experimental`` columns, indexed by ``Time``.
    """
    return pd.DataFrame({CONTROL: control.count(), EXPERIMENTAL: experimental.count()}).rename_axis(
        TIME
    )


def censor_times(states: pd.DataFrame, absorbing_stage: int | None) -> np.ndarray:
    """Distinct times at which patients were censored.

    :param states: Patient x time state table.
    :param absorbing_stage: A final state, such as death. Patients whose last state is
        this one left because of it and are not censored. ``None`` censors everyone at
        their last observation.
    :return: Sorted censoring times.
    """
    times, last = last_observed(states)
    if absorbing_stage is not None:
        times = times[last != absorbing_stage]
    return np.unique(times)


def time_per_state(states: pd.DataFrame, max_stage: int) -> np.ndarray:
    """Elapsed time each patient spends in each state.

    A state recorded at time ``t`` holds until time ``t + 1``, so each time step before a
    patient's last observation adds one unit to that state. The last observation itself
    adds nothing: a patient followed from 0 to 6 has 6 units of time, not 7. Death (or any
    final state) at a patient's last observation therefore counts as no time at all.

    :param states: Patient x time state table.
    :param max_stage: The worst possible state.
    :return: Patient x state array of elapsed time, with states 0 to ``max_stage`` as
        columns.
    """
    values = states.to_numpy().copy()
    last, _ = last_observed(states)
    values[np.arange(len(values)), last] = np.nan  # no time elapses after the last observation
    return np.stack([(values == stage).sum(axis=1) for stage in range(max_stage + 1)], axis=1)


def state_counts(
    control: pd.DataFrame, experimental: pd.DataFrame, max_stage: int, *, normalize: bool
) -> pd.DataFrame:
    """Total elapsed time spent in each state, by arm.

    See :func:`time_per_state` for how time is counted.

    :param control: Control arm state table.
    :param experimental: Experimental arm state table.
    :param max_stage: The worst possible state.
    :param normalize: Divide each arm's totals by its number of patients, giving the
        time per patient.
    :return: ``State``, ``Control``, ``Experimental`` and ``Total`` columns.
    """
    control_counts = time_per_state(control, max_stage).sum(axis=0)
    experimental_counts = time_per_state(experimental, max_stage).sum(axis=0)
    total = control_counts + experimental_counts
    if normalize:
        total = total / (len(control) + len(experimental))
        control_counts = control_counts / len(control)
        experimental_counts = experimental_counts / len(experimental)
    return pd.DataFrame(
        {
            STATE: np.arange(max_stage + 1),
            CONTROL: control_counts,
            EXPERIMENTAL: experimental_counts,
            TOTAL: total,
        }
    )


def time_in_state(
    control: pd.DataFrame, experimental: pd.DataFrame, max_stage: int
) -> pd.DataFrame:
    """Mean and sample standard deviation of the elapsed time each patient spends in each state.

    See :func:`time_per_state` for how time is counted.

    :param control: Control arm state table.
    :param experimental: Experimental arm state table.
    :param max_stage: The worst possible state.
    :return: ``State`` plus a ``Mean`` and ``Std`` column for each arm.
    """
    columns = {STATE: np.arange(max_stage + 1)}
    for name, states in ((CONTROL, control), (EXPERIMENTAL, experimental)):
        times = pd.DataFrame(time_per_state(states, max_stage))
        columns[f"{name} Mean"] = times.mean()
        columns[f"{name} Std"] = times.std()
    return pd.DataFrame(columns)


def states_over_time(states: pd.DataFrame, max_stage: int) -> pd.DataFrame:
    """Number of patients in each state at each time.

    :param states: Patient x time state table.
    :param max_stage: The worst possible state.
    :return: One row per state (index ``State``) and one column per time (``Time``).
    """
    values = states.to_numpy()
    counts = np.stack([(values == stage).sum(axis=0) for stage in range(max_stage + 1)])
    return pd.DataFrame(
        counts,
        index=pd.RangeIndex(max_stage + 1, name=STATE),
        columns=pd.Index(states.columns, name=TIME),
    )


def last_states(control: pd.DataFrame, experimental: pd.DataFrame, max_stage: int) -> pd.DataFrame:
    """Number of patients whose last observed state is each state.

    :param control: Control arm state table.
    :param experimental: Experimental arm state table.
    :param max_stage: The worst possible state.
    :return: ``State``, ``Control`` and ``Experimental`` columns.
    """

    def count(states: pd.DataFrame) -> np.ndarray:
        return np.bincount(last_observed(states)[1].astype(int), minlength=max_stage + 1)

    return pd.DataFrame(
        {
            STATE: np.arange(max_stage + 1),
            CONTROL: count(control),
            EXPERIMENTAL: count(experimental),
        }
    )


def curve_points(
    control_curve: pd.Series,
    experimental_curve: pd.Series,
    control_censored: np.ndarray,
    experimental_censored: np.ndarray,
) -> pd.DataFrame:
    """Step-plot coordinates and censor markers for both arms.

    :param control_curve: Control arm health status, indexed by time.
    :param experimental_curve: Experimental arm health status, indexed by time.
    :param control_censored: Control arm censoring times.
    :param experimental_censored: Experimental arm censoring times.
    :return: For each arm, ``Time`` and ``Status`` columns that a plain line plot draws as
        steps, and ``Censor Time`` and ``Censor Status`` columns for the markers. Shorter
        columns are padded with NaN.
    """
    columns = {}
    for name, curve, censored in (
        (CONTROL, control_curve, control_censored),
        (EXPERIMENTAL, experimental_curve, experimental_censored),
    ):
        # Repeat each point so that a plain line plot draws horizontal, then vertical steps.
        columns[f"{name} Time"] = np.repeat(curve.index, 2)[1:]
        columns[f"{name} Status"] = np.repeat(curve.to_numpy(), 2)[:-1]
        columns[f"{name} Censor Time"] = censored
        columns[f"{name} Censor Status"] = curve.loc[censored].to_numpy()
    return pd.DataFrame({key: pd.Series(value) for key, value in columns.items()})
