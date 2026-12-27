"""Compare pylabnorm with R labNorm on the fixtures written by fixtures/make_fixtures.R.

Rows of the Clalit and UKBB references need the full reference data (PYLABNORM_DATA_DIR); Clalit-demo rows always run.
"""

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import pylabnorm

FIXTURES = Path(__file__).parent / "fixtures"
REFERENCES = ["Clalit-demo", "Clalit", "UKBB"]


def read(name: str) -> pd.DataFrame:
    df = pd.read_csv(FIXTURES / name, dtype=str, keep_default_na=False)
    # every grid point must have an R result: an R error is a finding, not a row to skip
    errors = df[df["expected"] == "ERROR"]
    assert errors.empty, f"R raised an error for these rows of {name}:\n{errors}"
    return df


def num(col: pd.Series) -> np.ndarray:
    return np.array([np.nan if v == "NA" else float(v) for v in col])


def units(u: str) -> str | None:
    return None if u == "<NA>" else u


def check(got: np.ndarray, expected: pd.Series, what: str) -> None:
    np.testing.assert_allclose(got, num(expected), rtol=0, atol=1e-12, equal_nan=True, err_msg=what)


def use_reference(reference: str, request) -> None:
    if reference != "Clalit-demo":
        request.getfixturevalue("full_data")


@pytest.mark.parametrize("reference", REFERENCES)
def test_normalize(reference, request):
    use_reference(reference, request)
    df = read("parity_normalize.csv.gz")
    df = df[df["reference"] == reference]
    for (lab, unit), rows in df.groupby(["lab", "units"], sort=False):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            got = pylabnorm.normalize(
                num(rows["value"]), num(rows["age"]), rows["sex"], lab, units=units(unit), reference=reference
            )
        check(got, rows["expected"], f"{reference} {lab} {unit}")


@pytest.mark.parametrize("reference", REFERENCES)
def test_patients_quantile_value(reference, request):
    use_reference(reference, request)
    df = read("parity_quantile_value.csv.gz")
    df = df[df["reference"] == reference]
    for (lab, allow_edge), rows in df.groupby(["lab", "allow_edge"], sort=False):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            got = pylabnorm.patients_quantile_value(
                num(rows["quantile"]),
                num(rows["age"]),
                rows["sex"],
                lab,
                reference=reference,
                allow_edge_quantiles=allow_edge == "TRUE",
            )
        check(got, rows["expected"], f"{reference} {lab} allow_edge={allow_edge}")


def test_convert_units():
    df = read("parity_convert.csv.gz")
    for (lab, unit), rows in df.groupby(["lab", "units"], sort=False):
        check(pylabnorm.convert_units(num(rows["value"]), units(unit), lab), rows["expected"], f"{lab} {unit}")
