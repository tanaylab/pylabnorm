import numpy as np
import pandas as pd
import pytest

import pylabnorm


def hgb(v):
    return pylabnorm.normalize([v], 50, "male", "Hemoglobin", reference="Clalit-demo")[0]


def test_units_column_everywhere():
    df = pd.DataFrame(
        {
            "value": [140.0],
            "age": [50],
            "sex": ["male"],
            "units": ["g/L"],
            "lab": ["Hemoglobin"],
            "lab_code": ["lab.103"],
        }
    )
    assert pylabnorm.normalize_multi(df, reference="Clalit-demo")[0] == pytest.approx(hgb(14.0))
    assert pylabnorm.normalize_multi_clalit(df, reference="Clalit-demo")[0] == pytest.approx(hgb(14.0))
    df["lab_code"] = [30020]
    assert pylabnorm.normalize_multi_ukbb(df, reference="Clalit-demo")[0] == pytest.approx(hgb(14.0))


def test_ukbb_default_units_are_ukbb_units():
    # Creatinine: UKBB units umol/L, default mg/dL
    out = pylabnorm.normalize_ukbb([88.4], 50, "male", "30700", reference="Clalit-demo")
    ref = pylabnorm.normalize([88.4 * 0.011312], 50, "male", "Creatinine", reference="Clalit-demo")
    assert out == pytest.approx(ref)


def test_missing_and_unknown_labs():
    df = pd.DataFrame({"value": [14.0, 14.0], "age": [50, 50], "sex": ["male", "male"], "lab": ["Hemoglobin", None]})
    with pytest.raises(ValueError, match="Missing values in lab"):
        pylabnorm.normalize_multi(df, reference="Clalit-demo")
    out = pylabnorm.normalize_multi(df, reference="Clalit-demo", na_rm=True)
    assert out[0] == pytest.approx(hgb(14.0)) and np.isnan(out[1])
    with pytest.warns(UserWarning, match="does not exist"):
        assert np.isnan(pylabnorm.normalize_clalit([14.0], 50, "male", None, reference="Clalit-demo")).all()


def test_units_prefix_column_is_ignored():
    df = pd.DataFrame({"value": [14.0], "age": [50], "sex": ["male"], "lab": ["Hemoglobin"], "units_note": ["g/L"]})
    assert pylabnorm.normalize_multi(df, reference="Clalit-demo")[0] == pytest.approx(hgb(14.0))
