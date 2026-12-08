"""Lab metadata: names, units, reference ranges and lab codes."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).parent / "data"

_LABS = {lab["short_name"]: lab for lab in json.loads((DATA_DIR / "labs.json").read_text())}

_COLUMNS = [
    "short_name",
    "long_name",
    "units",
    "default_units",
    "low_male",
    "high_male",
    "low_female",
    "high_female",
    "clalit_code",
    "ukbb_code",
    "ukbb_units",
]

LAB_DETAILS: pd.DataFrame = pd.DataFrame([[lab[c] for c in _COLUMNS] for lab in _LABS.values()], columns=_COLUMNS)
"""The available labs: one row per lab, with its units (a list), default units, reference ranges
(in the default units, NaN when missing) and its Clalit and UKBB codes."""


def _is_na(x) -> bool:
    return x is None or (pd.api.types.is_scalar(x) and pd.isna(x))


def _lab(lab: str) -> dict:
    if not isinstance(lab, str) or lab not in _LABS:
        raise ValueError(
            f"Lab {lab} is not available. Available labs can be found in LAB_DETAILS.short_name. "
            "Examples are Hemoglobin and Creatinine."
        )
    return _LABS[lab]


def _lab_file(lab: str) -> str:
    return _lab(lab)["file"]


def _conversions(lab: str) -> dict[str, tuple[float, float]]:
    """Unit to (multiplier, offset) that converts a value in that unit to the lab's default units."""
    return {unit: tuple(mo) for unit, mo in _lab(lab).get("conversions", {}).items()}


def lab_units(lab: str) -> list[str | None]:
    """Get the available units for a lab.

    Parameters
    ----------
    lab : str
        The lab name. See ``LAB_DETAILS.short_name`` for the available labs.

    Returns
    -------
    list of str or None
        The units of the lab. ``None`` stands for a lab without units.
    """
    return list(_lab(lab)["units"])


def lab_default_units(lab: str) -> str | None:
    """Get the default units for a lab.

    Parameters
    ----------
    lab : str
        The lab name. See ``LAB_DETAILS.short_name`` for the available labs.

    Returns
    -------
    str or None
        The default units of the lab, or ``None`` if the lab has none (e.g. ratios).
    """
    return _lab(lab)["default_units"]


def ukbb_labs() -> pd.DataFrame:
    """Get the labs available in the UK Biobank.

    Returns
    -------
    pandas.DataFrame
        The columns ``short_name``, ``long_name``, ``ukbb_code`` and ``ukbb_units`` of the labs with a UKBB code.
    """
    cols = ["short_name", "long_name", "ukbb_code", "ukbb_units"]
    return LAB_DETAILS.loc[LAB_DETAILS["ukbb_code"].notna(), cols].reset_index(drop=True)


def _code_key(code) -> str | None:
    # codes are compared as strings, as R does with "30020" %in% 30020
    if _is_na(code):
        return None
    if isinstance(code, (float, np.floating)) and float(code).is_integer():
        code = int(code)
    return str(code)


def _by_code(column: str) -> dict[str, dict]:
    return {lab[column]: lab for lab in _LABS.values() if lab[column] is not None}


_BY_CLALIT = _by_code("clalit_code")
_BY_UKBB = _by_code("ukbb_code")


def _clalit_lab_code_exists(code) -> bool:
    return _code_key(code) in _BY_CLALIT


def _ukbb_lab_code_exists(code) -> bool:
    return _code_key(code) in _BY_UKBB


def _clalit_name(code) -> str | None:
    lab = _BY_CLALIT.get(_code_key(code))
    return lab and lab["short_name"]


def _ukbb_name(code) -> str | None:
    lab = _BY_UKBB.get(_code_key(code))
    return lab and lab["short_name"]


def _ukbb_units(code) -> str | None:
    lab = _BY_UKBB.get(_code_key(code))
    return lab and lab["ukbb_units"]


def _load_example(name: str) -> pd.DataFrame:
    return pd.read_csv(DATA_DIR / f"{name}.csv")


def load_hemoglobin_data() -> pd.DataFrame:
    """Example Hemoglobin values (g/dL) of 1000 patients.

    Returns
    -------
    pandas.DataFrame
        Columns ``age``, ``sex`` and ``value``.
    """
    return _load_example("hemoglobin_data")


def load_creatinine_data() -> pd.DataFrame:
    """Example Creatinine values (mg/dL) of 1000 patients.

    Returns
    -------
    pandas.DataFrame
        Columns ``age``, ``sex`` and ``value``.
    """
    return _load_example("creatinine_data")
