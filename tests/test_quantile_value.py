import numpy as np
import pytest

import pylabnorm


def test_round_trip():
    q = pylabnorm.normalize([12.0, 14.0], 50, "male", "Hemoglobin", reference="Clalit-demo")
    v = pylabnorm.patients_quantile_value(
        q, 50, "male", "Hemoglobin", reference="Clalit-demo", allow_edge_quantiles=True
    )
    assert v == pytest.approx([12.0, 14.0])


def test_missing_rows_are_nan():
    v = pylabnorm.patients_quantile_value(
        [0.5, 0.5, 0.5], [50, None, 50], ["male", "male", None], "Hemoglobin", reference="Clalit-demo"
    )
    assert not np.isnan(v[0]) and np.isnan(v[1:]).all()
    v = pylabnorm.patients_quantile_value([0.5, 0.5], [50, 60], ["male", np.nan], "Hemoglobin", reference="Clalit-demo")
    assert not np.isnan(v[0]) and np.isnan(v[1])


def test_edge_quantiles():
    v = pylabnorm.patients_quantile_value([0.01, 0.5, 0.99], 50, "male", "Hemoglobin", reference="Clalit-demo")
    assert np.isnan(v[0]) and not np.isnan(v[1]) and np.isnan(v[2])


def test_quantile_value_table():
    df = pylabnorm.quantile_value([0.25, 0.75], [50, 60], ["male", "female"], "Hemoglobin", reference="Clalit-demo")
    assert list(df.columns) == ["age", "sex", "quantile", "value", "unit", "lab"]
    assert df["quantile"].tolist() == [0.25, 0.75] * 4
    assert df["age"].tolist() == [50, 50, 60, 60] * 2
    assert df["sex"].tolist() == ["male"] * 4 + ["female"] * 4
    assert set(df["unit"]) == {"g/dL"}
    with pytest.raises(ValueError):
        pylabnorm.quantile_value([1.5], 50, "male", "Hemoglobin", reference="Clalit-demo")


def test_missing_quantile_raises():
    # R stops too (validate_quantiles cannot compare NA)
    for q in ([0.5, np.nan], [None], [0.5, float("nan")]):
        with pytest.raises(ValueError, match="Missing values in quantiles"):
            pylabnorm.quantile_value(q, 50, "male", "Hemoglobin", reference="Clalit-demo")


@pytest.mark.parametrize("allow_edge", [False, True])
def test_patients_quantiles_outside_0_1(allow_edge):
    for bad in (50, -1):  # e.g. percentages
        with pytest.raises(ValueError, match="in the range 0-1"):
            pylabnorm.patients_quantile_value(
                [bad, np.nan], 50, "male", "Hemoglobin", reference="Clalit-demo", allow_edge_quantiles=allow_edge
            )
