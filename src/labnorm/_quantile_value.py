"""Lab values at given quantiles of the reference distributions."""

import warnings

import numpy as np
import pandas as pd

from ._labs import _lab
from ._reference import _check_reference, _edge_quantiles, _group_points, _quantile_to_value, _validate_reference
from ._validate import _as_float, _as_sex, _validate_age_and_sex


def patients_quantile_value(
    quantiles,
    age,
    sex,
    lab: str,
    reference: str = "Clalit",
    allow_edge_quantiles: bool = False,
) -> np.ndarray:
    """Compute the lab value at a quantile for each patient.

    Parameters
    ----------
    quantiles : array-like
        A quantile (0-1) per patient.
    age : float or array-like
        An age per patient, or one age for all. Ages are floored.
    sex : str or array-like
        "male" or "female" per patient, or one for all.
    lab : str
        The lab name. See ``LAB_DETAILS.short_name`` for the available labs.
    reference : {"Clalit", "UKBB", "Clalit-demo"}
        The reference distribution.
    allow_edge_quantiles : bool
        If False, quantiles below 0.01 or above 0.99 (0.05 and 0.95 for "Clalit-demo") give NaN, as their
        values are not reliable.

    Returns
    -------
    numpy.ndarray
        The value of each patient in the lab's default units; NaN where the age, sex or quantile is missing,
        the age is outside the reference's range or the reference has no data.
    """
    _validate_reference(reference)
    _lab(lab)
    quantiles = _as_float(quantiles)
    age = _as_float(age)
    sex = _as_sex(sex)
    n = len(quantiles)
    if len(age) == 1:
        age = np.repeat(age, n)
    if len(sex) == 1:
        sex = np.repeat(sex, n)
    age = np.floor(age)

    _validate_age_and_sex(age, sex, reference)
    if n != len(age):
        raise ValueError(
            "The length of quantiles must be the same as the length of age. Did you mean to use quantile_value instead?"
        )

    values = np.full(n, np.nan)
    if not _check_reference(lab, reference):
        return values

    # rows with a missing age, sex or quantile stay NaN
    good = np.flatnonzero(~np.isnan(quantiles) & ~np.isnan(age) & np.array([s is not None for s in sex], dtype=bool))
    groups = pd.DataFrame({"age": age[good], "sex": sex[good]}).groupby(["age", "sex"], sort=False).indices
    for (cur_age, cur_sex), pos in groups.items():
        points = _group_points(lab, cur_age, cur_sex, reference)
        if points is not None:
            idx = good[pos]
            values[idx] = _quantile_to_value(points, quantiles[idx])

    if not allow_edge_quantiles:
        min_q, max_q = _edge_quantiles(reference)
        values[(quantiles < min_q) | (quantiles > max_q)] = np.nan
    return values


def quantile_value(
    quantiles,
    age,
    sex,
    lab: str,
    reference: str = "Clalit",
    allow_edge_quantiles: bool = False,
) -> pd.DataFrame:
    """Compute the lab values at given quantiles, for every combination of quantile, age and sex.

    Values of extreme quantiles (below 0.01 or above 0.99, or 0.05 and 0.95 for "Clalit-demo") may not be
    reliable, as they may be outliers.

    Parameters
    ----------
    quantiles : array-like
        Quantiles in the range 0-1.
    age : float or array-like
        Ages. Ages are floored.
    sex : str or array-like
        "male", "female" or ["male", "female"].
    lab : str
        The lab name. See ``LAB_DETAILS.short_name`` for the available labs.
    reference : {"Clalit", "UKBB", "Clalit-demo"}
        The reference distribution.
    allow_edge_quantiles : bool
        See ``patients_quantile_value``.

    Returns
    -------
    pandas.DataFrame
        The columns ``age``, ``sex``, ``quantile``, ``value`` (in the lab's default units, NaN without data),
        ``unit`` and ``lab``, one row per combination: quantile varies fastest, then age, then sex.
    """
    info = _lab(lab)
    quantiles = _as_float(quantiles)
    if np.any(quantiles < 0) or np.any(quantiles > 1):
        raise ValueError("All quantiles must be in the range 0-1.")
    if len(pd.unique(quantiles)) != len(quantiles):
        warnings.warn(
            "The quantiles vector contains duplicate values. Did you mean to use patients_quantile_value?",
            UserWarning,
            stacklevel=2,
        )

    age = np.floor(_as_float(age))
    if len(pd.unique(age)) != len(age):
        warnings.warn(
            "The age vector contains duplicate values. Did you mean to use patients_quantile_value?",
            UserWarning,
            stacklevel=2,
        )

    sex = _as_sex(sex)
    if len(sex) > 2:
        raise ValueError(
            'sex can be either "male", "female" or ["male", "female"]. '
            "If you have multiple patients, please run patients_quantile_value."
        )

    # the order of R's expand.grid(quantile, age, sex)
    ages = pd.unique(age)
    sexes = np.array(list(dict.fromkeys(sex.tolist())), dtype=object)
    res = pd.DataFrame(
        {
            "age": np.tile(np.repeat(ages, len(quantiles)), len(sexes)),
            "sex": np.repeat(sexes, len(quantiles) * len(ages)),
            "quantile": np.tile(quantiles, len(ages) * len(sexes)),
        }
    )
    res["value"] = patients_quantile_value(
        res["quantile"], res["age"], res["sex"], lab, reference=reference, allow_edge_quantiles=allow_edge_quantiles
    )
    res["unit"] = info["default_units"]
    res["lab"] = lab
    return res
