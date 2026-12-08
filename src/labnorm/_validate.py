"""Input handling and validation shared by the public functions."""

import warnings

import numpy as np
import pandas as pd

from ._labs import _is_na
from ._reference import AGE_LIMITS


def _as_array(x, n: int | None = None) -> np.ndarray:
    """A 1-D array of ``x`` by position (a pandas index is ignored); a scalar is repeated ``n`` times (default 1)."""
    if pd.api.types.is_scalar(x) or x is None:
        return np.array([x] * (1 if n is None else n), dtype=object)
    if isinstance(x, (pd.Series, pd.Index)):
        x = x.to_numpy()
    arr = np.asarray(x)
    if arr.dtype.kind not in "biuf":
        # convert again from the input: a string array would turn NaN in ["male", np.nan] into "nan"
        arr = np.asarray(x, dtype=object)
    return arr.reshape(-1)


def _as_float(x, n: int | None = None) -> np.ndarray:
    """Like ``_as_array``, as float64 with missing values (None, NaN, pd.NA) as NaN."""
    arr = _as_array(x, n)
    if arr.dtype == object:
        arr = np.array([np.nan if _is_na(v) else v for v in arr], dtype=np.float64)
    return arr.astype(np.float64)


def _na_to_none(arr: np.ndarray) -> np.ndarray:
    """An object array with every missing value (None, NaN, pd.NA) as None."""
    return np.array([None if _is_na(v) else v for v in arr], dtype=object)


def _fmt(values) -> str:
    return ", ".join("NA" if v is None else f'"{v}"' for v in values)


def _as_sex(sex, n: int | None = None) -> np.ndarray:
    return _na_to_none(_as_array(sex, n))


def _validate_na(age: np.ndarray, sex: np.ndarray, values: np.ndarray) -> None:
    for name, missing in (
        ("age", np.isnan(age).any()),
        ("sex", None in sex.tolist()),
        ("values", np.isnan(values).any()),
    ):
        if missing:
            raise ValueError(f"Missing values in {name}.")


def _validate_quantiles(quantiles) -> np.ndarray:
    """The quantiles as float64; raise ValueError if any is missing or outside 0-1 (R stops on both)."""
    quantiles = _as_float(quantiles)
    if np.isnan(quantiles).any():
        raise ValueError("Missing values in quantiles.")
    if np.any(quantiles < 0) or np.any(quantiles > 1):
        raise ValueError("All quantiles must be in the range 0-1.")
    return quantiles


def _validate_age_and_sex(age: np.ndarray, sex: np.ndarray, reference: str) -> None:
    lo, hi = AGE_LIMITS[reference]
    if np.any(age < lo):
        warnings.warn(f"Age must be at least {lo} for {reference}.", UserWarning, stacklevel=3)
    if np.any(age > hi):
        warnings.warn(f"Age must be at most {hi} for {reference}.", UserWarning, stacklevel=3)
    bad = list(dict.fromkeys(s for s in sex if s is not None and s not in ("male", "female")))
    if bad:
        raise ValueError(f'Invalid sex values: {_fmt(bad)}. Sex can only be "male" or "female".')
    if len(age) != len(sex):
        raise ValueError("The length of age must be the same as the length of sex.")
