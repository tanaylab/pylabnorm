"""Normalization of several labs at once, and by Clalit or UKBB lab codes."""

import warnings
from collections.abc import Callable

import numpy as np
import pandas as pd

from ._labs import _clalit_lab_code_exists, _clalit_name, _ukbb_lab_code_exists, _ukbb_name, _ukbb_units
from ._normalize import normalize
from ._validate import _as_array, _na_to_none


def _normalize_by_lab(
    df: pd.DataFrame, lab_col: str, na_rm: bool, normalize_lab: Callable[[object, pd.DataFrame], np.ndarray]
) -> np.ndarray:
    """Split ``df`` by ``lab_col`` and normalize the rows of each lab with ``normalize_lab(lab, rows)``."""
    missing = [c for c in ("value", "age", "sex", lab_col) if c not in df.columns]
    if missing:
        raise ValueError(f"df must have a column named {', '.join(missing)}.")

    labs = _na_to_none(_as_array(df[lab_col]))
    if not na_rm and None in labs.tolist():
        raise ValueError(f"Missing values in {lab_col}.")

    out = np.full(len(df), np.nan)
    for lab in dict.fromkeys(lab for lab in labs.tolist() if lab is not None):
        idx = np.flatnonzero(labs == lab)
        out[idx] = normalize_lab(lab, df.iloc[idx])
    return out


def _units_column(df: pd.DataFrame):
    # the exact column name: a column such as "units_note" is not the units
    return df["units"] if "units" in df.columns else None


def normalize_multi(df: pd.DataFrame, reference: str = "Clalit", na_rm: bool = False) -> np.ndarray:
    """Normalize the values of several labs to age and sex.

    Parameters
    ----------
    df : pandas.DataFrame
        The columns ``value``, ``age``, ``sex`` and ``lab`` (the lab name of each row), and optionally
        ``units``. See ``normalize`` for each column.
    reference : {"Clalit", "UKBB", "Clalit-demo"}
        The reference distribution.
    na_rm : bool
        If True, missing values (including a missing lab) give NaN. Otherwise they raise ValueError.

    Returns
    -------
    numpy.ndarray
        The quantile of each row.
    """
    return _normalize_by_lab(
        df,
        "lab",
        na_rm,
        lambda lab, rows: normalize(
            rows["value"], rows["age"], rows["sex"], lab, _units_column(rows), reference=reference, na_rm=na_rm
        ),
    )


def normalize_clalit(
    values,
    age,
    sex,
    lab_code,
    reference: str = "Clalit",
    na_rm: bool = False,
    units=None,
) -> np.ndarray:
    """Normalize lab values to age and sex, by Clalit lab code.

    Parameters
    ----------
    values, age, sex, reference, na_rm
        See ``normalize``.
    lab_code : str
        The Clalit lab code, e.g. "lab.103" for Hemoglobin (``LAB_DETAILS.clalit_code``).
    units : str or array-like, optional
        The units of ``values``. Defaults to the lab's default units (which are the Clalit units).

    Returns
    -------
    numpy.ndarray
        The quantile of each value; all NaN, with a warning, if the lab code does not exist.
    """
    if not _clalit_lab_code_exists(lab_code):
        warnings.warn(
            f"Lab code {lab_code} does not exist in the Clalit reference. Returning NA.", UserWarning, stacklevel=2
        )
        return np.full(len(_as_array(values)), np.nan)
    return normalize(values, age, sex, _clalit_name(lab_code), units=units, reference=reference, na_rm=na_rm)


def normalize_ukbb(
    values,
    age,
    sex,
    lab_code,
    reference: str = "UKBB",
    na_rm: bool = False,
    units=None,
) -> np.ndarray:
    """Normalize lab values to age and sex, by UK Biobank lab code.

    Parameters
    ----------
    values, age, sex, reference, na_rm
        See ``normalize``.
    lab_code : str or int
        The UKBB lab code, e.g. "30020" for Hemoglobin (see ``ukbb_labs()``).
    units : str or array-like, optional
        The units of ``values``. Defaults to the UKBB units of the lab (the ``ukbb_units`` column of
        ``ukbb_labs()``), not its default units.

    Returns
    -------
    numpy.ndarray
        The quantile of each value; all NaN, with a warning, if the lab code does not exist.
    """
    if not _ukbb_lab_code_exists(lab_code):
        warnings.warn(
            f"Lab code {lab_code} does not exist in the UKBB reference. Returning NA.", UserWarning, stacklevel=2
        )
        return np.full(len(_as_array(values)), np.nan)
    if units is None:
        units = _ukbb_units(lab_code)
    return normalize(values, age, sex, _ukbb_name(lab_code), units=units, reference=reference, na_rm=na_rm)


def normalize_multi_clalit(df: pd.DataFrame, reference: str = "Clalit", na_rm: bool = False) -> np.ndarray:
    """Normalize the values of several labs to age and sex, by Clalit lab code.

    Parameters
    ----------
    df : pandas.DataFrame
        The columns ``value``, ``age``, ``sex`` and ``lab_code`` (the Clalit lab code of each row), and
        optionally ``units``.
    reference, na_rm
        See ``normalize_multi``.

    Returns
    -------
    numpy.ndarray
        The quantile of each row.
    """
    return _normalize_by_lab(
        df,
        "lab_code",
        na_rm,
        lambda code, rows: normalize_clalit(
            rows["value"], rows["age"], rows["sex"], code, reference=reference, na_rm=na_rm, units=_units_column(rows)
        ),
    )


def normalize_multi_ukbb(df: pd.DataFrame, reference: str = "UKBB", na_rm: bool = False) -> np.ndarray:
    """Normalize the values of several labs to age and sex, by UK Biobank lab code.

    Parameters
    ----------
    df : pandas.DataFrame
        The columns ``value``, ``age``, ``sex`` and ``lab_code`` (the UKBB lab code of each row), and
        optionally ``units`` (default: the UKBB units of each lab).
    reference, na_rm
        See ``normalize_multi``.

    Returns
    -------
    numpy.ndarray
        The quantile of each row.
    """
    return _normalize_by_lab(
        df,
        "lab_code",
        na_rm,
        lambda code, rows: normalize_ukbb(
            rows["value"], rows["age"], rows["sex"], code, reference=reference, na_rm=na_rm, units=_units_column(rows)
        ),
    )
