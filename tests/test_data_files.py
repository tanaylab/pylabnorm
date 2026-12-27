import json
from importlib.resources import files

import numpy as np

DATA = files("pylabnorm") / "data"


def test_labs_json():
    labs = json.loads((DATA / "labs.json").read_text())
    assert len(labs) == 93
    names = [lab["short_name"] for lab in labs]
    assert "Large unstained cells, %" not in names
    hgb = next(lab for lab in labs if lab["short_name"] == "Hemoglobin")
    assert hgb["units"] == ["mmol/L", "g/dL", "g/L", "mg/mL"]
    assert hgb["conversions"]["g/L"] == [0.1, 0.0]
    a1c = next(lab for lab in labs if lab["short_name"] == "Hemoglobin A1c")
    assert np.isclose(a1c["conversions"]["mmol/mol"][0], 1 / 10.929)
    assert np.isclose(a1c["conversions"]["mmol/mol"][1], 2.15)
    mpxi = next(lab for lab in labs if lab["short_name"] == "MPXI")
    assert mpxi["default_units"] is None and "conversions" not in mpxi


def test_demo_npz_format():
    with np.load(DATA / "Clalit-demo" / "HGB.npz") as z:
        assert len(z["offsets"]) == len(z["groups"]) + 1
        assert "50.male" in set(z["groups"].tolist())
        assert z["value"].dtype == np.float64


def test_hematocrit_has_no_empty_unit():
    labs = json.loads((DATA / "labs.json").read_text())
    hct = next(lab for lab in labs if lab["short_name"] == "Hematocrit")
    assert hct["units"] == ["ratio units", "L/L", "%"]
    # every lab with default units can convert each of its units
    assert all(set(lab["conversions"]) == set(lab["units"]) for lab in labs if lab["default_units"] is not None)


def test_demo_has_no_negative_values():
    # no lab except MPXI (which has no demo data) can be negative
    for npz in (DATA / "Clalit-demo").iterdir():
        with np.load(npz) as z:
            assert z["value"].min() >= 0, npz.name
