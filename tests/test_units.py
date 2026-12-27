import pytest

from pylabnorm import convert_units


def test_issue_15_factors():
    assert convert_units([70], "g/L", "Total Protein") == pytest.approx([7.0])
    assert convert_units([30], "g/L", "Total Globulin") == pytest.approx([3.0])
    assert convert_units([2.5], "g/L", "Transferrin") == pytest.approx([250.0])
    assert convert_units([2.5], "mg/mL", "Transferrin") == pytest.approx([250.0])
    assert convert_units([0.42], "L/L", "Hematocrit") == pytest.approx([42.0])
    assert convert_units([300, 50], ["pmol/L", "pg/mL"], "Estradiol") == pytest.approx([300, 50 * 3.6713])
    assert convert_units([53], "mmol/mol", "Hemoglobin A1c") == pytest.approx([53 / 10.929 + 2.15])


def test_default_units_unchanged_and_errors():
    assert convert_units([14.0], "g/dL", "Hemoglobin") == pytest.approx([14.0])
    with pytest.raises(ValueError, match="Invalid units"):
        convert_units([1, 2, 3], "mg/L", "Hemoglobin")
    with pytest.raises(ValueError):
        convert_units([1, 2, 3], ["g/dL", "g/L"], "Hemoglobin")


def test_labs_without_default_units():
    assert convert_units([1, 2, 3], None, "MPXI") == pytest.approx([1, 2, 3])
    assert convert_units([1, 2, 3], ["ratio units", None, ""], "Total:HDL") == pytest.approx([1, 2, 3])
    assert convert_units([1, 2], ["ratio units", float("nan")], "Total:HDL") == pytest.approx([1, 2])
    with pytest.raises(ValueError):
        convert_units([1.0], "mg/dL", "Total:HDL")
    with pytest.raises(ValueError):
        convert_units([1.0], None, "Hemoglobin")
