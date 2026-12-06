"""The CWTA test and its result."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Literal

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from numpy.typing import ArrayLike
from scipy.stats import chi2

from . import plotting, summaries
from .data import ARM_COL, PATIENT_COL, STATE_COL, TIME_COL, split_arms

Arm = Literal["control", "experimental"]

# The test compares two arms, so its chi-square statistic has one degree of freedom.
DEGREES_OF_FREEDOM = 1


@dataclass(frozen=True, eq=False)
class AnalysisResult:
    """The outcome of a two-arm analysis, with its summaries and plots.

    :param p_value: Two-sided p-value of the weighted log-rank test.
    :param statistic: The chi-square test statistic.
    :param control_name: Label for the control arm in tables and plots.
    :param experimental_name: Label for the experimental arm in tables and plots.
    :param max_stage: The worst possible state.
    :param max_absorbing: Whether ``max_stage`` is final, such as death.
    :param control_states: Patient x time states for the control arm, NaN after a
        patient leaves.
    :param experimental_states: The same for the experimental arm.
    :param control_curve: Weighted health status over time for the control arm, where 1
        means every patient is in state 0 and 0 means every patient is in ``max_stage``.
    :param experimental_curve: The same for the experimental arm.
    :param plot_options: Labels, colors, font and censor marker from an Excel template, used by
        the ``plot*`` methods.
    """

    p_value: float
    statistic: float
    control_name: str
    experimental_name: str
    max_stage: int
    max_absorbing: bool
    control_states: pd.DataFrame = field(repr=False)
    experimental_states: pd.DataFrame = field(repr=False)
    control_curve: pd.Series = field(repr=False)
    experimental_curve: pd.Series = field(repr=False)
    plot_options: Mapping[str, str] = field(default_factory=dict, repr=False)

    def at_risk(self) -> pd.DataFrame:
        """Number of patients still observed at each time.

        :return: ``Control`` and ``Experimental`` columns, indexed by ``Time``.
        """
        return summaries.at_risk(self.control_states, self.experimental_states)

    def censor_times(self) -> tuple[np.ndarray, np.ndarray]:
        """Times at which patients were censored, for the control and experimental arms.

        Patients who end in ``max_stage`` are not censored when ``max_absorbing`` is true.

        :return: ``(control_times, experimental_times)``, each sorted and distinct.
        """
        absorbing_stage = self.max_stage if self.max_absorbing else None
        return (
            summaries.censor_times(self.control_states, absorbing_stage),
            summaries.censor_times(self.experimental_states, absorbing_stage),
        )

    def state_counts(self, normalize: bool = False) -> pd.DataFrame:
        """Total elapsed time spent in each state, by arm.

        A state holds until the next time step, and the last observation adds no time, so a
        patient followed from 0 to 6 contributes 6 units of time in total.

        :param normalize: Give the time per patient instead of the total.
        :return: ``State``, ``Control``, ``Experimental`` and ``Total`` columns.
        """
        return summaries.state_counts(
            self.control_states, self.experimental_states, self.max_stage, normalize=normalize
        )

    def time_in_state(self) -> pd.DataFrame:
        """Mean and standard deviation of the elapsed time each patient spends in each state.

        Time is counted as in :meth:`state_counts`.

        :return: ``State`` plus a ``Mean`` and ``Std`` column for each arm.
        """
        return summaries.time_in_state(
            self.control_states, self.experimental_states, self.max_stage
        )

    def states_over_time(self, arm: Arm) -> pd.DataFrame:
        """Number of patients in each state (rows) at each time (columns), for one arm.

        :param arm: ``"control"`` or ``"experimental"``.
        :return: Counts indexed by ``State``, with one column per ``Time``.
        :raises ValueError: If ``arm`` is not one of the two arms.
        """
        return summaries.states_over_time(self._arm(arm), self.max_stage)

    def last_states(self) -> pd.DataFrame:
        """Number of patients whose last observed state is each state.

        :return: ``State``, ``Control`` and ``Experimental`` columns.
        """
        return summaries.last_states(self.control_states, self.experimental_states, self.max_stage)

    def curve_points(self) -> pd.DataFrame:
        """Step-plot coordinates and censor markers, for use in other plotting tools.

        :return: See :func:`cwta.summaries.curve_points`.
        """
        control_censored, experimental_censored = self.censor_times()
        return summaries.curve_points(
            self.control_curve, self.experimental_curve, control_censored, experimental_censored
        )

    def plot(
        self,
        *,
        title: str | None = None,
        x_title: str | None = None,
        y_title: str | None = None,
        control_color: str | None = None,
        experimental_color: str | None = None,
        width: int | None = None,
        height: int | None = None,
    ) -> go.Figure:
        """Plot both trajectories with censor markers and the number at risk.

        Any label or color left as ``None`` uses the Excel template's setting, if there is
        one, and then :data:`cwta.plotting.DEFAULTS`.

        :param title: Figure title.
        :param x_title: x-axis title.
        :param y_title: y-axis title.
        :param control_color: Control arm color, as any CSS color.
        :param experimental_color: Experimental arm color, as any CSS color.
        :param width: Figure width in pixels, or ``None`` to fit the page.
        :param height: Figure height in pixels, or ``None`` for Plotly's default.
        :return: The figure. Call ``.show()`` to display it.
        """
        given = {
            "title": title,
            "x_title": x_title,
            "y_title": y_title,
            "control_color": control_color,
            "experimental_color": experimental_color,
        }
        options = {
            **plotting.DEFAULTS,
            **self.plot_options,
            **{key: value for key, value in given.items() if value is not None},
        }
        return plotting.plot_trajectories(self, options, width=width, height=height)

    def plot_state_counts(self, normalize: bool = False) -> go.Figure:
        """Plot time spent in each state as grouped bars.

        :param normalize: Plot the time per patient instead of the total.
        :return: The figure.
        """
        colors = {**plotting.DEFAULTS, **self.plot_options}
        fig = plotting.plot_state_counts(
            self.state_counts(normalize=normalize),
            names=(self.control_name, self.experimental_name),
            colors=(colors["control_color"], colors["experimental_color"]),
            normalize=normalize,
        )
        return self._with_font(fig)

    def plot_states_over_time(self, arm: Arm) -> go.Figure:
        """Plot the number of patients in each state over time for one arm.

        :param arm: ``"control"`` or ``"experimental"``.
        :return: The figure.
        :raises ValueError: If ``arm`` is not one of the two arms.
        """
        counts = self.states_over_time(arm)
        name = self.control_name if arm == "control" else self.experimental_name
        return self._with_font(plotting.plot_states_over_time(counts, name))

    def _with_font(self, fig: go.Figure) -> go.Figure:
        """Apply the template's font, if it sets one.

        :param fig: A figure.
        :return: The same figure.
        """
        if "font" in self.plot_options:
            fig.update_layout(font={"family": self.plot_options["font"]})
        return fig

    def _arm(self, arm: Arm) -> pd.DataFrame:
        """State table of one arm.

        :param arm: ``"control"`` or ``"experimental"``.
        :return: That arm's patient x time states.
        :raises ValueError: If ``arm`` is not one of the two arms.
        """
        if arm == "control":
            return self.control_states
        if arm == "experimental":
            return self.experimental_states
        raise ValueError("arm must be 'control' or 'experimental'.")


def analyze(
    df: pd.DataFrame,
    control: object,
    experimental: object,
    max_stage: int,
    *,
    max_absorbing: bool,
    control_name: str | None = None,
    experimental_name: str | None = None,
    patient_col: str = PATIENT_COL,
    arm_col: str = ARM_COL,
    time_col: str = TIME_COL,
    state_col: str = STATE_COL,
) -> AnalysisResult:
    """Compare the trajectories of two trial arms.

    :param df: One row per patient and time. Only changes in state are needed, plus a
        row at time 0 and one at the patient's last follow-up. Wide data also works: one
        row per patient, with the state at each time in columns named 0, 1, 2 and so on.
    :param control: Value of ``arm_col`` for the control arm.
    :param experimental: Value of ``arm_col`` for the experimental arm.
    :param max_stage: The worst possible state. States run from 0 (best) to this.
    :param max_absorbing: Whether ``max_stage`` is final, such as death. If so, a patient
        leaves the analysis when they first reach it, as in the original manuscript: they
        are not at risk afterwards and are not marked as censored. Rows after it are
        ignored with a warning, and a patient who goes back to a lower state is an error.
    :param control_name: Label for the control arm in plots. Defaults to ``control``.
    :param experimental_name: Label for the experimental arm in plots. Defaults to
        ``experimental``.
    :param patient_col: Column holding patient IDs.
    :param arm_col: Column holding the arm of each patient.
    :param time_col: Column holding whole-number times from 0, in long data.
    :param state_col: Column holding whole-number states from 0 to ``max_stage``, in long
        data.
    :return: The p-value, the state tables and curves, and methods for summaries and plots.
    :raises ValueError: If the data cannot be read as two arms of valid trajectories.
    """
    control_states, experimental_states = split_arms(
        df,
        control,
        experimental,
        max_stage,
        max_absorbing=max_absorbing,
        patient_col=patient_col,
        arm_col=arm_col,
        time_col=time_col,
        state_col=state_col,
    )
    statistic, p_value = logrank(control_states.to_numpy(), experimental_states.to_numpy())
    return AnalysisResult(
        p_value=p_value,
        statistic=statistic,
        control_name=str(control if control_name is None else control_name),
        experimental_name=str(experimental if experimental_name is None else experimental_name),
        max_stage=max_stage,
        max_absorbing=max_absorbing,
        control_states=control_states,
        experimental_states=experimental_states,
        control_curve=health_curve(control_states, max_stage),
        experimental_curve=health_curve(experimental_states, max_stage),
    )


def weighted_logrank_test(
    control: ArrayLike, experimental: ArrayLike, *, max_stage: int | None = None
) -> tuple[float, float]:
    """Run the CWTA test on patient x time arrays.

    This is the same calculation :func:`analyze` uses, for data already in array form.

    :param control: One row per control patient: their state at every time from 0, then
        NaN after they leave. A patient who reaches a final state such as death leaves
        there: put NaN after it, as :func:`analyze` does when ``max_absorbing`` is true.
    :param experimental: The same for the experimental arm. The arms may have different
        numbers of times.
    :param max_stage: The worst possible state. If given, states above it are rejected.
        States below 0 are always rejected.
    :return: ``(statistic, p_value)``.
    :raises ValueError: If an array is empty, has a gap before a patient leaves, or holds a
        state that is not a whole number, is negative, or is above ``max_stage``.
    """
    arms = []
    for name, values in (("control", control), ("experimental", experimental)):
        states = np.asarray(values, dtype=float)
        if states.ndim != 2 or 0 in states.shape:
            raise ValueError(f"{name} must be a non-empty patient x time array.")
        observed = ~np.isnan(states)
        if not observed[:, 0].all() or (observed[:, 1:] & ~observed[:, :-1]).any():
            raise ValueError(f"{name} must have no gaps: use NaN only after a patient leaves.")
        if (states[observed] % 1 != 0).any():  # also catches infinities
            raise ValueError(f"{name} states must be whole numbers.")
        if (states[observed] < 0).any():
            raise ValueError(f"{name} states must not be negative.")
        if max_stage is not None and (states[observed] > max_stage).any():
            raise ValueError(f"{name} states must not be above max_stage ({max_stage}).")
        arms.append(states)

    width = max(states.shape[1] for states in arms)
    padded = [
        np.pad(states, ((0, 0), (0, width - states.shape[1])), constant_values=np.nan)
        for states in arms
    ]
    return logrank(*padded)


def logrank(control: np.ndarray, experimental: np.ndarray) -> tuple[float, float]:
    """Weighted log-rank test on gap-free arrays with the same number of times.

    The variance is the hypergeometric covariance of all jump sizes, summed with the
    jump sizes as weights. That sum simplifies to the expression below.

    :param control: Control patient x time states, NaN after a patient leaves.
    :param experimental: Experimental states, with the same number of columns.
    :return: ``(statistic, p_value)``. ``(0.0, 1.0)`` if no patient changes state.
    """
    # Everyone observed at a time is at risk, including patients who leave right after it.
    n_control = (~np.isnan(control)).sum(axis=0)[:-1]
    n = n_control + (~np.isnan(experimental)).sum(axis=0)[:-1]

    control_jumps = np.diff(control, axis=1)
    jumps = np.vstack([control_jumps, np.diff(experimental, axis=1)])
    total = np.nansum(jumps, axis=0)
    total_squared = np.nansum(jumps**2, axis=0)

    # A time with one patient left has no variance, and its expected value is exact.
    share = n_control / np.maximum(n, 1)
    difference = np.nansum(control_jumps) - np.sum(share * total)
    variance = np.sum(share * (1 - share) * (n * total_squared - total**2) / np.maximum(n - 1, 1))
    if variance <= 0:
        return 0.0, 1.0  # no state changes to compare
    statistic = float(difference**2 / variance)
    return statistic, float(chi2.sf(statistic, DEGREES_OF_FREEDOM))


def health_curve(states: pd.DataFrame, max_stage: int) -> pd.Series:
    """Weighted health status of one arm, up to its last observation.

    Patients who leave keep their last state, so only observed changes move the curve.

    :param states: Patient x time states, NaN after a patient leaves.
    :param max_stage: The worst possible state.
    :return: ``1 - (sum of states) / (patients * max_stage)`` at each time, indexed by time.
    """
    values = states.to_numpy()
    n_times = int((~np.isnan(values)).any(axis=0).sum())
    burden = np.nansum(values[:, 0]) + np.concatenate(
        [[0.0], np.cumsum(np.nansum(np.diff(values, axis=1), axis=0))]
    )
    curve = 1 - burden / (len(values) * max_stage)
    return pd.Series(curve[:n_times], index=states.columns[:n_times], name="Health Status")
