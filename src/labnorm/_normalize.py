"""Normalize lab values to age- and sex-specific quantiles."""

import numpy as np
import pandas as pd

from ._labs import _lab
from ._reference import _check_reference, _group_points, _validate_reference, _value_to_quantile
from ._units import convert_units
from ._validate import _as_float, _as_sex, _validate_age_and_sex, _validate_na


def normalize(
    values,
    age,
    sex,
    lab: str,
    units=None,
    reference: str = "Clalit",
    na_rm: bool = False,
) -> np.ndarray:
    """Normalize lab values to age and sex.

    Each value is placed in the reference distribution of its lab, age and sex, as described in
    "Personalized lab test models to quantify disease potentials in healthy individuals"
    (https://doi.org/10.1038/s41591-021-01468-6). The result is a quantile between 0 and 1.

    The "Clalit" reference is based on 2.1B lab measurements of 2.8M individuals (2002-2019), and the
    "UKBB" reference on the UK Biobank; both were filtered to exclude severe chronic diseases and medication
    effects. They are downloaded on first use (see ``download_data``). "Clalit-demo" ships with the package:
    it has only some of the labs, at a resolution of 20 quantile bins, and may be off by up to 0.05,
    particularly at the edges of the distribution.

    Parameters
    ----------
    values : array-like
        Lab values.
    age : float or array-like
        Ages, 20-89 for "Clalit" and 35-80 for "UKBB"; one age for all values or one per value.
        Ages are floored. The UKBB data has no ages below 40, and only BMI and blood pressure have ages 75-80;
        other ages return NaN.
    sex : str or array-like
        "male" or "female"; one for all values or one per value.
    lab : str
        The lab name. See ``LAB_DETAILS.short_name`` for the available labs.
    units : str or array-like, optional
        The units of ``values``, one for all values or one per value (see ``lab_units(lab)``).
        Defaults to the lab's default units (``lab_default_units(lab)``).
    reference : {"Clalit", "UKBB", "Clalit-demo"}
        The reference distribution.
    na_rm : bool
        If True, missing ages, sexes or values give NaN. Otherwise they raise ValueError.

    Returns
    -------
    numpy.ndarray
        The quantile of each value; NaN where the reference has no data (e.g. Estradiol for males, labs
        missing from UKBB) or the age is outside the reference's age range.

    Raises
    ------
    ValueError
        For an unknown lab, units or reference, a sex other than "male" or "female", missing values
        (unless ``na_rm``) or inputs of different lengths.
    """
    _validate_reference(reference)
    values = _as_float(values)
    age = _as_float(age)
    sex = _as_sex(sex)
    if not na_rm:
        _validate_na(age, sex, values)

    info = _lab(lab)
    n = len(values)
    if len(age) == 1:
        age = np.repeat(age, n)
    if len(sex) == 1:
        sex = np.repeat(sex, n)
    age = np.floor(age)

    _validate_age_and_sex(age, sex, reference)
    if n != len(age):
        raise ValueError("The length of values must be the same as the length of age.")

    if units is None:
        units = info["default_units"]
    values = convert_units(values, units, lab)

    out = np.full(n, np.nan)
    if not _check_reference(lab, reference):
        return out

    good = np.flatnonzero(~np.isnan(values) & ~np.isnan(age) & np.array([s is not None for s in sex], dtype=bool))
    groups = pd.DataFrame({"age": age[good], "sex": sex[good]}).groupby(["age", "sex"], sort=False).indices
    for (cur_age, cur_sex), pos in groups.items():
        points = _group_points(lab, cur_age, cur_sex, reference)
        if points is not None:
            idx = good[pos]
            out[idx] = _value_to_quantile(points, values[idx])
    return out
