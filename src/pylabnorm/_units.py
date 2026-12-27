"""Unit conversion to the default units of a lab."""

import logging

import numpy as np

from ._labs import _conversions, _lab
from ._validate import _as_array, _as_float, _fmt, _na_to_none

logger = logging.getLogger("pylabnorm")


def _validate_units(units, lab: str) -> np.ndarray:
    """The units as an object array (missing units as None); raise ValueError if any is not a unit of ``lab``."""
    info = _lab(lab)
    units = _na_to_none(_as_array(units))
    valid = list(info["units"])
    # labs without default units (e.g. ratios such as Total:HDL) also accept missing units
    if info["default_units"] is None:
        valid.append(None)
    bad = list(dict.fromkeys(u for u in units if u not in valid))
    if bad:
        raise ValueError(f"Invalid units: {_fmt(bad)} for lab {lab}. Available units are: {_fmt(info['units'])}.")
    return units


def convert_units(values, units, lab: str) -> np.ndarray:
    """Convert values to the default units of a lab.

    Parameters
    ----------
    values : array-like
        Lab values.
    units : str, None or array-like
        The units of ``values``: one unit for all values, or one per value. See ``lab_units(lab)``.
        ``None`` stands for a missing unit, which only labs without default units accept.
    lab : str
        The lab name. See ``LAB_DETAILS.short_name`` for the available labs.

    Returns
    -------
    numpy.ndarray
        The values in the default units of the lab (``lab_default_units(lab)``).

    Raises
    ------
    ValueError
        If the lab is not available, a unit is not a unit of the lab, or ``units`` has a length other than 1
        or ``len(values)``.
    """
    default = _lab(lab)["default_units"]
    units = _validate_units(units, lab)
    values = _as_float(values)
    if len(units) == 1:
        units = np.repeat(units, len(values))
    if len(units) != len(values):
        raise ValueError("The number of units must be 1 or the same as the number of values.")

    if default is not None:
        conversions = _conversions(lab)
        values = values.copy()
        for unit in dict.fromkeys(units):
            if unit == default:
                continue
            logger.info("Converting %s to %s for lab %s", unit, default, lab)
            multiplier, offset = conversions[unit]
            idx = units == unit
            values[idx] = values[idx] * multiplier + offset
    return values
