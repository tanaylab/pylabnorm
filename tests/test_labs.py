import numpy as np
import pytest

import pylabnorm


def test_lab_details_shape():
    assert pylabnorm.LAB_DETAILS.shape == (93, 11)
    assert list(pylabnorm.LAB_DETAILS.columns)[:4] == ["short_name", "long_name", "units", "default_units"]


def test_lab_units():
    assert pylabnorm.lab_units("Hemoglobin") == ["mmol/L", "g/dL", "g/L", "mg/mL"]
    assert pylabnorm.lab_default_units("Hemoglobin") == "g/dL"
    assert pylabnorm.lab_default_units("MPXI") is None
    with pytest.raises(ValueError, match="not available"):
        pylabnorm.lab_units("savta")


def test_ukbb_labs():
    df = pylabnorm.ukbb_labs()
    assert list(df.columns) == ["short_name", "long_name", "ukbb_code", "ukbb_units"]
    assert df.loc[df.ukbb_code == "30020", "short_name"].item() == "Hemoglobin"


def test_example_data():
    df = pylabnorm.load_hemoglobin_data()
    assert df.shape == (1000, 3)
    assert df.iloc[0].tolist() == [20, "male", 9.39]


def test_code_lookup_handles_int_and_missing():
    from pylabnorm._labs import _clalit_lab_code_exists, _ukbb_lab_code_exists

    assert _ukbb_lab_code_exists(30020) and _ukbb_lab_code_exists("30020")
    assert all(_ukbb_lab_code_exists(code) for code in (30020.0, np.float32(30020), np.float64(30020), np.int32(30020)))
    assert not _ukbb_lab_code_exists(None)
    assert not _clalit_lab_code_exists(float("nan"))
