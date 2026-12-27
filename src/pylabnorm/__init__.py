"""Normalize laboratory measurements by age and sex.

A Python port of the R package labNorm (Mendelson Cohen et al. 2021,
https://doi.org/10.1038/s41591-021-01468-6).
"""

import importlib.metadata

from ._labs import (
    LAB_DETAILS,
    lab_default_units,
    lab_units,
    load_creatinine_data,
    load_hemoglobin_data,
    ukbb_labs,
)
from ._multi import normalize_clalit, normalize_multi, normalize_multi_clalit, normalize_multi_ukbb, normalize_ukbb
from ._normalize import normalize
from ._plot import plot_dist
from ._quantile_value import patients_quantile_value, quantile_value
from ._reference import data_downloaded, download_data
from ._units import convert_units

__version__ = importlib.metadata.version("pylabnorm")

__all__ = [
    "LAB_DETAILS",
    "convert_units",
    "data_downloaded",
    "download_data",
    "lab_default_units",
    "lab_units",
    "load_creatinine_data",
    "load_hemoglobin_data",
    "normalize",
    "normalize_clalit",
    "normalize_multi",
    "normalize_multi_clalit",
    "normalize_multi_ukbb",
    "normalize_ukbb",
    "patients_quantile_value",
    "plot_dist",
    "quantile_value",
    "ukbb_labs",
]
