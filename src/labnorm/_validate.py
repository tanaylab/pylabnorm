"""Input handling and validation shared by the public functions."""

import numpy as np
import pandas as pd

from ._labs import _is_na


def _as_array(x, n: int | None = None) -> np.ndarray:
    """A 1-D array of ``x`` by position (a pandas index is ignored); a scalar is repeated ``n`` times (default 1)."""
    if pd.api.types.is_scalar(x) or x is None:
        return np.array([x] * (1 if n is None else n), dtype=object)
    if isinstance(x, (pd.Series, pd.Index)):
        x = x.to_numpy()
    arr = np.asarray(x)
    if arr.dtype.kind not in "biuf":
        arr = arr.astype(object)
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
