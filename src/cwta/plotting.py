"""Plotly figures of an analysis.

Use these through :class:`cwta.AnalysisResult`'s ``plot*`` methods, which fill in the
labels and colors.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from .summaries import CONTROL, EXPERIMENTAL, STATE, TIME

if TYPE_CHECKING:
    from .analysis import AnalysisResult

# Labels and colors used when neither the caller nor the template sets them.
DEFAULTS = {
    "title": "Chauhan Weighted Trajectory Analysis",
    "x_title": "Time",
    "y_title": "Weighted Health Status",
    "control_color": "#000000",
    "experimental_color": "#0000FF",
    "censor_symbol": "x",
}

# Trajectory plot layout. Positions given as fractions of the plot area ("paper" units).
MAX_TICKS = 13  # most x-axis ticks, each with a number-at-risk count below it
TICK_STEPS = (1, 2, 5)  # tick spacing is one of these times a power of ten
AT_RISK_ROWS_Y = (-0.2, -0.27)  # control row, experimental row
AT_RISK_LABEL_X = -0.05
P_VALUE_X = P_VALUE_Y = 0.05
P_VALUE_FLOOR = 0.001  # smaller p-values are shown as "p < 0.001"
P_VALUE_DECIMALS = 3
P_VALUE_BOX = {"bordercolor": "#c7c7c7", "borderwidth": 2, "borderpad": 4, "bgcolor": "white"}
CENSOR_MARKER_SIZE = 7
CENSOR_LINE_WIDTH = 1.5  # line symbols such as "line-ns" are drawn with the marker outline
Y_AXIS_MAX = 1.05  # a little headroom above full health (1)
MARGINS = {"l": 200, "b": 160}  # room for the number-at-risk rows and their labels
AXIS_STYLE = {"showgrid": False, "showline": True, "linecolor": "black", "mirror": True}
BACKGROUND = "white"

# State-count bar labels: up to three decimals, without trailing zeros.
BAR_TEXT = "%{y:.3~f}"


def plot_trajectories(
    result: AnalysisResult,
    options: Mapping[str, str],
    *,
    width: int | None,
    height: int | None,
) -> go.Figure:
    """Plot both arms' health status over time, with censor marks and number at risk.

    :param result: The analysis to plot.
    :param options: Every key of :data:`DEFAULTS`: the title, axis titles, arm colors and
        censor marker symbol (``"none"`` hides the markers). May also have ``font``, the
        font family for all text.
    :param width: Figure width in pixels, or ``None`` to fit the page.
    :param height: Figure height in pixels, or ``None`` for Plotly's default.
    :return: The figure.
    """
    at_risk = result.at_risk()
    last = len(at_risk) - 1
    step = tick_step(last)
    ticks = np.arange(0, last + 1, step)
    fig = go.Figure()
    arms = [
        (result.control_name, result.control_curve, options["control_color"]),
        (result.experimental_name, result.experimental_curve, options["experimental_color"]),
    ]
    for name, curve, color in arms:
        fig.add_scatter(
            x=curve.index, y=curve, mode="lines", name=name, line={"color": color, "shape": "hv"}
        )
    symbol = options["censor_symbol"]
    for (name, curve, color), censored in zip(arms, result.censor_times(), strict=True):
        if symbol == "none":
            continue
        fig.add_scatter(
            x=censored,
            y=curve.loc[censored],
            mode="markers",
            name=f"{name} censored",
            marker={
                "color": color,
                "symbol": symbol,
                "size": CENSOR_MARKER_SIZE,
                "line": {"color": color, "width": CENSOR_LINE_WIDTH},
            },
        )

    # Number at risk, in one row per arm below the plot.
    below = {"showarrow": False, "yref": "paper", "yanchor": "top"}
    for (name, _, _), column, y in zip(arms, (CONTROL, EXPERIMENTAL), AT_RISK_ROWS_Y, strict=True):
        fig.add_annotation(
            x=AT_RISK_LABEL_X, y=y, xref="paper", xanchor="right", text=name, **below
        )
        counts = at_risk[column].to_numpy()
        for tick in ticks:
            fig.add_annotation(x=tick, y=y, text=str(counts[tick]), **below)

    fig.add_annotation(
        x=P_VALUE_X,
        y=P_VALUE_Y,
        xref="paper",
        yref="paper",
        xanchor="left",
        yanchor="bottom",
        text=format_p_value(result.p_value),
        showarrow=False,
        **P_VALUE_BOX,
    )
    fig.update_layout(
        title={"text": options["title"], "x": 0.5, "xanchor": "center"},
        xaxis={
            "title": options["x_title"],
            "range": [0, last + step / 2],
            "tickvals": ticks,
            **AXIS_STYLE,
        },
        yaxis={"title": options["y_title"], "range": [0, Y_AXIS_MAX], **AXIS_STYLE},
        plot_bgcolor=BACKGROUND,
        margin=MARGINS,
        width=width,
        height=height,
    )
    if options.get("font"):
        fig.update_layout(font={"family": options["font"]})
    return fig


def tick_step(last: int) -> int:
    """The spacing of x-axis ticks from 0 to ``last``: evenly spaced, at most MAX_TICKS.

    :param last: The last time on the axis.
    :return: The smallest of 1, 2, 5, 10, 20, 50, ... that fits.
    """
    scale = 1
    while True:
        for base in TICK_STEPS:
            step = base * scale
            if last // step + 1 <= MAX_TICKS:
                return step
        scale *= 10


def format_p_value(p_value: float) -> str:
    """Write a p-value for a plot, without ever showing it as zero.

    :param p_value: The p-value.
    :return: ``"p = 0.123"``, or ``"p < 0.001"`` below :data:`P_VALUE_FLOOR`.
    """
    if p_value < P_VALUE_FLOOR:
        return f"p < {P_VALUE_FLOOR}"
    return f"p = {p_value:.{P_VALUE_DECIMALS}f}"


def plot_state_counts(
    counts: pd.DataFrame, names: tuple[str, str], colors: tuple[str, str], *, normalize: bool
) -> go.Figure:
    """Plot time spent in each state as grouped bars, one color per arm.

    :param counts: Output of :func:`cwta.summaries.state_counts`.
    :param names: Control and experimental arm labels.
    :param colors: Control and experimental arm colors.
    :param normalize: Whether ``counts`` are per patient, which sets the y-axis title.
    :return: The figure.
    """
    fig = go.Figure()
    for column, name, color in zip((CONTROL, EXPERIMENTAL), names, colors, strict=True):
        fig.add_bar(
            x=counts[STATE],
            y=counts[column],
            name=name,
            marker_color=color,
            texttemplate=BAR_TEXT,
            textposition="outside",
        )
    fig.update_layout(
        title="Time in Each State",
        xaxis={"title": STATE, "dtick": 1},
        yaxis_title="Time per patient" if normalize else "Total patient time",
        barmode="group",
    )
    return fig


def plot_states_over_time(counts: pd.DataFrame, arm_name: str) -> go.Figure:
    """Plot the number of patients in each state over time, one line per state.

    :param counts: Output of :func:`cwta.summaries.states_over_time` for one arm.
    :param arm_name: Arm label for the title.
    :return: The figure.
    """
    fig = go.Figure()
    for state, row in counts.iterrows():
        fig.add_scatter(
            x=counts.columns, y=row, mode="lines", name=f"{STATE} {state}", line_shape="hv"
        )
    fig.update_layout(
        title=f"Patients in Each State: {arm_name}", xaxis_title=TIME, yaxis_title="Patients"
    )
    return fig
