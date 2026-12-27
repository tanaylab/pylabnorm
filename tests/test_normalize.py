import numpy as np
import pandas as pd
import pytest

import pylabnorm
from pylabnorm import _reference as ref


def demo(values, age, sex, lab="Hemoglobin", **kw):
    return pylabnorm.normalize(values, age, sex, lab, reference="Clalit-demo", **kw)


def test_matches_group_interpolation():
    value, quantile = ref._group_points("Hemoglobin", 50, "male", "Clalit-demo")
    assert demo([12.0, 14.0, 16.0], 50, "male") == pytest.approx(np.interp([12.0, 14.0, 16.0], value, quantile))


def test_units_and_broadcast():
    assert demo([140.0], 50, "male", units="g/L") == pytest.approx(demo([14.0], 50, "male"))
    assert demo([14.0, 14.0], [50.7, 50.2], ["male", "male"]).tolist() == demo([14.0], 50, "male").tolist() * 2


def test_series_with_index_is_positional():
    s = pd.Series([14.0, 15.0], index=[10, 3])
    assert demo(s, 50, "male") == pytest.approx(demo([14.0, 15.0], 50, "male"))


def test_age_out_of_range():
    with pytest.warns(UserWarning, match="at least 20"):
        out = demo([14.0, 14.0], [10, 50], "male")
    assert np.isnan(out[0]) and not np.isnan(out[1])


def test_missing_values():
    for kw in ({"values": [np.nan]}, {"age": [None]}, {"sex": [pd.NA]}):
        args = {"values": [14.0], "age": [50], "sex": ["male"], **kw}
        with pytest.raises(ValueError, match="Missing values"):
            demo(args["values"], args["age"], args["sex"])
        assert np.isnan(demo(args["values"], args["age"], args["sex"], na_rm=True)[0])


def test_nan_in_list_of_strings_is_missing():
    out = demo([14.0, 13.0], [50, 60], ["male", np.nan], na_rm=True)
    assert out[0] == pytest.approx(demo([14.0], 50, "male")[0]) and np.isnan(out[1])
    with pytest.raises(ValueError, match="Missing values in sex"):
        demo([14.0, 13.0], [50, 60], ["male", np.nan])


def test_errors():
    with pytest.raises(ValueError, match="Male"):
        demo([14.0], 50, "Male")
    with pytest.raises(ValueError):
        demo([1.0, 2.0, 3.0], [25, 30], "male")
    with pytest.raises(ValueError, match="not available"):
        demo([1.0], 50, "male", lab="savta")


def test_lab_missing_from_reference():
    with pytest.warns(UserWarning, match="no data for lab"):
        out = pylabnorm.normalize([1.0, 2.0], 50, "male", "MPXI", reference="Clalit-demo")
    assert np.isnan(out).all()


def test_masked_values_are_missing():
    values = np.ma.array([14.0, 99.0], mask=[False, True])
    with pytest.raises(ValueError, match="Missing values in values"):
        demo(values, 50, "male")
    out = demo(values, 50, "male", na_rm=True)
    assert out[0] == demo([14.0], 50, "male")[0] and np.isnan(out[1])
