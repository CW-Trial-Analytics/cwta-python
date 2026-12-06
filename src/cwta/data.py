"""Input checks and conversion of trial data into patient x time state tables."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

# Columns of long-format trial data, as written by the CWTA Excel template.
PATIENT_COL = "Patient ID"
ARM_COL = "Arm"
TIME_COL = "Serial Time"
STATE_COL = "State"

# Columns of the patient and event tables read by :func:`build_states`.
END_TIME_COL = "End Time"
DIED_COL = "Died"
START_COL = "Start"
END_COL = "End"
LEVEL_COL = "Level"


def fill_gaps(values: np.ndarray) -> np.ndarray:
    """Carry each state forward between visits, but never past a row's last observation.

    :param values: Patient x time array with NaN where no state was recorded.
    :return: A float array of the same shape. A NaN is replaced by the last state before
        it, unless the row has no later observation, in which case it stays NaN.
    """
    values = np.asarray(values, dtype=float)
    n_rows, n_times = values.shape
    if n_times == 0:
        return values.copy()
    observed = ~np.isnan(values)
    columns = np.arange(n_times)
    last_seen = np.maximum.accumulate(np.where(observed, columns, 0), axis=1)
    filled = values[np.arange(n_rows)[:, None], last_seen]
    last_observed = n_times - 1 - observed[:, ::-1].argmax(axis=1)
    filled[columns > last_observed[:, None]] = np.nan
    return filled


def split_arms(
    df: pd.DataFrame,
    control: object,
    experimental: object,
    max_stage: int,
    *,
    max_absorbing: bool = False,
    patient_col: str = PATIENT_COL,
    arm_col: str = ARM_COL,
    time_col: str = TIME_COL,
    state_col: str = STATE_COL,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Turn long or wide trial data into one patient x time state table per arm.

    :param df: Long data (one row per patient and time) or wide data (one row per
        patient, with the state at each time in columns named 0, 1, 2 and so on).
    :param control: Value of ``arm_col`` for the control arm.
    :param experimental: Value of ``arm_col`` for the experimental arm.
    :param max_stage: The worst possible state.
    :param max_absorbing: Whether ``max_stage`` is final, such as death. If so, each
        patient's row ends at their first ``max_stage``: later rows are ignored with a
        warning, and a later, lower state is an error.
    :param patient_col: Column holding patient IDs.
    :param arm_col: Column holding the arm of each patient.
    :param time_col: Column holding the time of each row, in long data. Times must be whole
        numbers from 0.
    :param state_col: Column holding the state at that time, in long data.
    :return: ``(control_states, experimental_states)``: tables indexed by patient, with one
        column per time from 0 to the last time in either arm. States are carried forward
        between rows and are NaN after a patient's last row (or their first
        ``max_stage``, if it is absorbing).
    :raises ValueError: If the data are missing columns, an arm has no rows, any time,
        state or patient is invalid, or a patient leaves an absorbing ``max_stage``.
    """
    if max_stage < 1:
        raise ValueError("max_stage must be at least 1.")
    if str(control) == str(experimental):
        raise ValueError("control and experimental must be different arms.")
    if time_col not in df.columns and state_col not in df.columns:
        times = [column for column in df.columns if str(column).isdecimal()]
        if times:  # wide format
            require_columns(df, [patient_col, arm_col])
            df = df.melt([patient_col, arm_col], times, var_name=time_col, value_name=state_col)
    require_columns(df, [patient_col, arm_col, time_col, state_col])

    df = df.dropna(subset=[state_col]).reset_index(drop=True)
    arm_text = df[arm_col].astype(str)
    is_arm = []
    for name in (control, experimental):
        # Excel may store an arm as a number in one sheet and as text in another.
        match = df[arm_col].isin([name, str(name)]) | (arm_text == str(name))
        if not match.any():
            found = sorted(df[arm_col].dropna().astype(str).unique())
            raise ValueError(f"No data for arm {name!r}. Arms in the data: {found}.")
        is_arm.append(match.to_numpy())

    keep = is_arm[0] | is_arm[1]
    used = df[keep]
    used = used.assign(
        **{
            time_col: to_integers(used[time_col], time_col, minimum=0),
            state_col: to_integers(used[state_col], state_col, minimum=0, maximum=max_stage),
        }
    )
    if used[patient_col].isna().any():
        raise ValueError(f"{patient_col!r} has missing values.")
    if used.duplicated([patient_col, time_col]).any():
        raise ValueError("Each patient can have only one state per time, in one arm.")
    if (used.groupby(patient_col)[arm_col].nunique() > 1).any():
        raise ValueError("A patient appears in both arms.")
    if (used.groupby(patient_col)[time_col].min() > 0).any():
        raise ValueError("Every patient needs a state at time 0.")

    n_times = int(used[time_col].max()) + 1
    grids, indexes = [], []
    for match in is_arm:
        rows = used[match[keep]]
        codes, patients = pd.factorize(rows[patient_col], sort=True)
        grid = np.full((len(patients), n_times), np.nan)
        grid[codes, rows[time_col].to_numpy()] = rows[state_col].to_numpy()
        index = pd.Index(patients, name=patient_col)
        grid = fill_gaps(grid)
        if max_absorbing:
            grid = end_at_absorbing(grid, index, max_stage)
        grids.append(grid)
        indexes.append(index)

    # Rows cut at max_stage may leave late times that no patient reaches.
    n_times = max(int((~np.isnan(grid)).any(axis=0).sum()) for grid in grids)
    return tuple(
        pd.DataFrame(grid[:, :n_times], index=index, columns=range(n_times))
        for grid, index in zip(grids, indexes, strict=True)
    )


def end_at_absorbing(grid: np.ndarray, patients: pd.Index, max_stage: int) -> np.ndarray:
    """End each patient's row at the first time they reach an absorbing ``max_stage``.

    A patient who reaches a final state such as death leaves the analysis there, as in the
    original manuscript's simulations, so they are not at risk at later times.

    :param grid: Gap-free patient x time states, NaN after a patient leaves.
    :param patients: Patient IDs, one per row, for messages.
    :param max_stage: The absorbing state.
    :return: A copy of ``grid`` with NaN after each patient's first ``max_stage``.
    :raises ValueError: If a patient goes from ``max_stage`` to a lower state.
    """
    reached = grid == max_stage
    first = np.where(reached.any(axis=1), reached.argmax(axis=1), grid.shape[1])
    after = np.arange(grid.shape[1]) > first[:, None]
    later = np.where(after, grid, np.nan)
    recovered = (later < max_stage).any(axis=1)
    if recovered.any():
        raise ValueError(
            f"max_absorbing is true, but these patients leave max_stage ({max_stage}): "
            f"{list(patients[recovered][:5])}. Fix the data, or set max_absorbing=False."
        )
    trimmed = (~np.isnan(later)).any(axis=1)
    if trimmed.any():
        warnings.warn(
            f"Ignored rows after max_stage ({max_stage}) for {int(trimmed.sum())} patient(s), "
            f"such as {patients[trimmed][0]!r}: an absorbing state ends a patient's follow-up.",
            UserWarning,
            stacklevel=4,
        )
    grid = grid.copy()
    grid[after] = np.nan
    return grid


def build_states(patients: pd.DataFrame, events: pd.DataFrame, max_stage: int) -> pd.DataFrame:
    """Combine events such as toxicity and progression into one trajectory per patient.

    A patient's state is the sum of the levels of their active events, capped at
    ``max_stage - 1``, so events alone never reach ``max_stage``: only death does, at
    ``End Time`` when ``Died`` is true. ``End Time``, ``Start``, ``End`` and ``Level`` must
    be whole numbers. An event is active from ``Start`` up to,
    but not including, ``End``. Events that start after follow-up ends are ignored, and
    a recovery only counts if it happens before follow-up ends.

    :param patients: One row per patient: ``Patient ID``, ``Arm``, ``End Time`` (last
        follow-up) and ``Died`` (whether the patient died at ``End Time``).
    :param events: One row per event: ``Patient ID``, ``Start``, ``End``, ``Level``.
        Leave ``End`` blank for a permanent event.
    :param max_stage: The state used for death.
    :return: Long-format rows (``Patient ID``, ``Arm``, ``Serial Time``, ``State``) at time
        0, at each change in state and at each patient's last follow-up, in the order of
        ``patients``. Ready for :func:`cwta.analyze`.
    :raises ValueError: If a table is missing columns, a patient is listed twice or not at
        all, or a time, level or ``Died`` value is invalid.
    """
    if max_stage < 1:
        raise ValueError("max_stage must be at least 1.")
    require_columns(patients, [PATIENT_COL, ARM_COL, END_TIME_COL, DIED_COL])
    require_columns(events, [PATIENT_COL, START_COL, END_COL, LEVEL_COL])
    patient_ids = patients[PATIENT_COL]
    if patient_ids.isna().any() or patient_ids.duplicated().any():
        raise ValueError("patients needs exactly one row, with an ID, per patient.")
    events = events.reset_index(drop=True)
    unknown = set(events[PATIENT_COL]) - set(patient_ids)
    if unknown:
        raise ValueError(
            f"events has patients that are not in patients: {sorted(unknown, key=str)}."
        )
    if not patients[DIED_COL].isin([0, 1]).all():
        raise ValueError(f"{DIED_COL!r} must be True or False.")
    last = to_integers(patients[END_TIME_COL], END_TIME_COL, minimum=0).to_numpy()
    died = patients[DIED_COL].astype(bool).to_numpy()
    start = to_integers(events[START_COL], START_COL, minimum=0).to_numpy()
    recovered = events[END_COL].dropna()
    end = to_integers(recovered, END_COL, minimum=0).reindex(events.index).to_numpy(dtype=float)
    level = to_integers(events[LEVEL_COL], LEVEL_COL, minimum=1).to_numpy()
    if (end < start).any():
        raise ValueError("An event ends before it starts.")

    # Each event adds its level at its start and removes it at its end. Recoveries at or
    # after the last follow-up never happen, and every patient has a row at 0 and at the end.
    owner = pd.Index(patient_ids).get_indexer(events[PATIENT_COL])
    recovers = end < last[owner]
    n_patients = len(patients)
    everyone = np.arange(n_patients)
    who = np.concatenate([everyone, everyone, owner, owner[recovers]])
    time = np.concatenate([np.zeros(n_patients, int), last, start, end[recovers].astype(int)])
    change = np.concatenate([np.zeros(2 * n_patients, int), level, -level[recovers]])
    in_followup = time <= last[who]
    who, time, change = who[in_followup], time[in_followup], change[in_followup]

    order = np.lexsort((time, who))
    who, time, change = who[order], time[order], change[order]
    running = np.cumsum(change)
    first = np.flatnonzero(np.r_[True, who[1:] != who[:-1]])
    active = running - np.repeat(running[first] - change[first], np.diff(np.r_[first, len(who)]))
    # Several changes at one time collapse to the state after all of them.
    final = np.r_[(who[1:] != who[:-1]) | (time[1:] != time[:-1]), True]
    who, time, active = who[final], time[final], active[final]

    state = np.where(died[who] & (time == last[who]), max_stage, np.minimum(active, max_stage - 1))
    return pd.DataFrame(
        {
            PATIENT_COL: patient_ids.to_numpy()[who],
            ARM_COL: patients[ARM_COL].to_numpy()[who],
            TIME_COL: time.astype(int),
            STATE_COL: state.astype(int),
        }
    )


def require_columns(df: pd.DataFrame, columns: list[str]) -> None:
    """Check that a table has the given columns.

    :param df: The table to check.
    :param columns: Column names that must be present.
    :raises ValueError: Naming every missing column.
    """
    missing = [column for column in columns if column not in df.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}.")


def to_integers(
    values: pd.Series, name: str, *, minimum: int, maximum: int | None = None
) -> pd.Series:
    """Convert a column to whole numbers in a range, accepting numbers stored as text.

    :param values: The column to convert.
    :param name: Column name, used in the error message.
    :param minimum: Smallest allowed value.
    :param maximum: Largest allowed value, or ``None`` for no upper limit.
    :return: The values as integers, with the same index.
    :raises ValueError: If any value is missing, not a whole number, or out of range.
    """
    numbers = pd.to_numeric(values, errors="coerce").astype(float)
    in_range = numbers.between(minimum, np.inf if maximum is None else maximum)
    if not (in_range & (numbers % 1 == 0)).all():
        limit = f"of {minimum} or more" if maximum is None else f"from {minimum} to {maximum}"
        raise ValueError(f"{name!r} must contain whole numbers {limit}.")
    return numbers.astype(int)
