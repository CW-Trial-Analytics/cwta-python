"""Analysis of CWTA Excel templates."""

from __future__ import annotations

import warnings
from dataclasses import replace
from os import PathLike

import pandas as pd

from .analysis import AnalysisResult, analyze
from .data import require_columns

# Sheet names and config-sheet columns of the CWTA Excel template.
DATA_SHEET = "Rapid Analysis Data"
CONFIG_SHEET = "Configs"
KEY_COL = "Format Category"
VALUE_COL = "Preference"

# Settings every config sheet must have.
REQUIRED_KEYS = frozenset({"control_arm", "experimental_arm", "max_stage", "max_absorbing"})

# Older templates call the experimental arm the treatment arm.
LEGACY_PREFIX = "treatment_"
CURRENT_PREFIX = "experimental_"

# Plot option -> key in the template's config sheet.
PLOT_KEYS = {
    "title": "figure_title",
    "x_title": "x_axis_title",
    "y_title": "y_axis_title",
    "control_color": "control_colour",
    "experimental_color": "experimental_colour",
}

# Censor-marker choices in the template's drop-down -> Plotly marker symbols. "None" hides the
# markers. (Excel's "None" is read as a blank cell, so it has the same effect as the default.)
CENSOR_SYMBOLS = {
    "vertical line (|)": "line-ns",
    "x (x)": "x",
    "tri down (⅄)": "y-down",
    "tri up (y)": "y-up",
    "none": "none",
}

# Settings that only matter when exporting a figure or rescaling time, which this package does
# not do, mapped to the value the shipped templates use. Other values are reported.
UNUSED_SETTINGS = {"time_interval": 1, "figure_format": "PNG", "figure_dpi": 600}

TRUE_TEXT = frozenset({"true", "yes", "1", "1.0", "t", "y"})
FALSE_TEXT = frozenset({"false", "no", "0", "0.0", "f", "n", ""})

# Colors are written as "Name: #RRGGBB" in the template's drop-down.
COLOR_SEPARATOR = ": "


def analyze_template(
    path: str | PathLike[str],
    *,
    data_sheet: str = DATA_SHEET,
    config_sheet: str = CONFIG_SHEET,
) -> AnalysisResult:
    """Analyze an Excel template, using the arms, labels and colors in its config sheet.

    :param path: The ``.xlsx`` file.
    :param data_sheet: Sheet holding the trial data, in long or wide format.
    :param config_sheet: Sheet of ``Format Category`` / ``Preference`` settings. It must
        set ``control_arm``, ``experimental_arm`` (or ``treatment_arm``), ``max_stage`` and
        ``max_absorbing``.
    :return: The analysis, with the template's labels, colors, font and censor marker as
        plot defaults. A blank ``x_axis_title`` falls back to ``Time (<time_unit>s)``.
    :raises ValueError: If a required setting is missing or the data are invalid.

    ``time_interval``, ``figure_format`` and ``figure_dpi`` are not used: the x-axis shows
    measurement numbers, and figures are Plotly objects you export yourself. A
    :class:`UserWarning` is raised if one of them is set to something other than the
    shipped templates' values (1, ``PNG`` and 600).
    """
    sheets = pd.read_excel(path, sheet_name=[data_sheet, config_sheet], engine="openpyxl")
    config = read_config(sheets[config_sheet])
    missing = REQUIRED_KEYS - config.keys()
    if missing:
        raise ValueError(f"The config sheet is missing: {sorted(missing)}.")

    result = analyze(
        sheets[data_sheet],
        control=config["control_arm"],
        experimental=config["experimental_arm"],
        max_stage=parse_max_stage(config["max_stage"]),
        max_absorbing=parse_bool(config["max_absorbing"]),
        control_name=config.get("control_name"),
        experimental_name=config.get("experimental_name"),
    )
    options = {
        option: parse_color(config[key]) if option.endswith("_color") else str(config[key])
        for option, key in PLOT_KEYS.items()
        if key in config
    }
    if "text_font" in config:
        options["font"] = str(config["text_font"])
    if "censoring_symbol" in config:
        options["censor_symbol"] = parse_censor_symbol(config["censoring_symbol"])
    if "x_title" not in options and "time_unit" in config:
        options["x_title"] = f"Time ({str(config['time_unit']).strip().lower()}s)"
    warn_unused(config)
    return replace(result, plot_options=options)


def read_config(sheet: pd.DataFrame) -> dict[str, object]:
    """Read the config sheet as a dictionary, leaving out blank settings.

    Older templates use ``treatment_*`` keys, which become ``experimental_*``.

    :param sheet: The config sheet, with ``Format Category`` and ``Preference`` columns.
    :return: ``{setting: value}``.
    :raises ValueError: If a column is missing.
    """
    require_columns(sheet, [KEY_COL, VALUE_COL])
    rows = sheet[[KEY_COL, VALUE_COL]].dropna()
    config = dict(rows.itertuples(index=False, name=None))
    for key in [key for key in config if str(key).startswith(LEGACY_PREFIX)]:
        config.setdefault(key.replace(LEGACY_PREFIX, CURRENT_PREFIX, 1), config.pop(key))
    return config


def parse_max_stage(value: object) -> int:
    """Read the ``max_stage`` setting, accepting whole numbers such as ``4``, ``4.0`` or ``"4.0"``.

    :param value: The setting.
    :return: The worst possible state.
    :raises ValueError: If the value is not a whole number.
    """
    try:
        number = float(str(value).strip())
    except ValueError:
        number = float("nan")
    if not number.is_integer():  # also rejects NaN and infinity
        raise ValueError(f"max_stage must be a whole number, got {value!r}.")
    return int(number)


def parse_bool(value: object) -> bool:
    """Read a yes/no setting.

    :param value: ``True``/``False``, ``1``/``0``, or text such as ``"yes"`` or ``"no"``.
    :return: The setting.
    :raises ValueError: If the value is not recognized.
    """
    text = str(value).strip().lower()
    if text in TRUE_TEXT:
        return True
    if text in FALSE_TEXT:
        return False
    raise ValueError(f"Expected true or false, got {value!r}.")


def parse_color(value: object) -> str:
    """Read a color written as ``Blue: #0000FF`` or just ``#0000FF``.

    :param value: The setting.
    :return: The color, such as ``#0000FF``.
    """
    return str(value).split(COLOR_SEPARATOR, 1)[-1].strip()


def parse_censor_symbol(value: object) -> str:
    """Read the template's censor-marker choice as a Plotly marker symbol.

    :param value: Text such as ``"Vertical Line (|)"`` or ``"X (x)"``.
    :return: A Plotly symbol, or ``"none"`` for no markers. An unrecognized choice warns
        and gives ``"x"``.
    """
    symbol = CENSOR_SYMBOLS.get(str(value).strip().lower())
    if symbol is None:
        warnings.warn(
            f"Unknown censoring_symbol {value!r}; using 'x'. Choose from "
            f"{[name.title() for name in CENSOR_SYMBOLS]}.",
            UserWarning,
            stacklevel=3,
        )
        return "x"
    return symbol


def warn_unused(config: dict[str, object]) -> None:
    """Warn about config settings that this package does not use.

    :param config: The template's settings.
    """
    ignored = [
        f"{key}={config[key]!r}"
        for key, usual in UNUSED_SETTINGS.items()
        if key in config and str(config[key]).strip().upper() != str(usual).upper()
    ]
    if ignored:
        warnings.warn(
            f"These template settings are not used by cwta: {', '.join(ignored)}.",
            UserWarning,
            stacklevel=3,
        )
