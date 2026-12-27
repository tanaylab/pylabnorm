import io

import numpy as np
import pandas as pd
import pytest

import pylabnorm

plt = pytest.importorskip("matplotlib.pyplot")


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


def test_layout():
    assert len(pylabnorm.plot_dist("Hemoglobin", reference="Clalit-demo").axes) == 2
    assert len(pylabnorm.plot_dist("Hemoglobin", sex="female", reference="Clalit-demo").axes) == 1


def test_ylim_ignores_missing_ages():
    ax = pylabnorm.plot_dist("PSA", reference="Clalit-demo").axes[0]
    assert not np.isnan(ax.get_ylim()).any()


def test_patients_filtered():
    pts = pd.DataFrame(
        {
            "value": [14, 12, 1.1],
            "age": [50, 50, 50],
            "sex": ["male", "female", "male"],
            "lab": ["Hemoglobin", "Hemoglobin", "Creatinine"],
        }
    )
    fig = pylabnorm.plot_dist("Hemoglobin", sex="male", patients=pts, reference="Clalit-demo")
    assert (
        sum(
            len(c.get_offsets())
            for c in fig.axes[0].collections
            if hasattr(c, "get_offsets") and c.get_label() == "patients"
        )
        == 1
    )
    pylabnorm.plot_dist("Hemoglobin", patients=pts[pts.lab == "Creatinine"], reference="Clalit-demo")


def test_validation():
    with pytest.raises(ValueError, match="identical"):
        pylabnorm.plot_dist("Hemoglobin", quantiles=[0.01, 0.03, 0.5, 0.97], pal=["grey"] * 3, reference="Clalit-demo")
    with pytest.raises(ValueError):
        pylabnorm.plot_dist("Hemoglobin", pal=["red", "green"], reference="Clalit-demo")
    with pytest.raises(ValueError, match="Nothing to plot"):
        pylabnorm.plot_dist("MPXI", reference="Clalit-demo")
    with pytest.raises(ValueError, match="Missing values in quantiles"):
        pylabnorm.plot_dist("Hemoglobin", quantiles=[0.1, np.nan, 0.9], pal=["grey"] * 2, reference="Clalit-demo")


def test_figure_is_open_in_pyplot_except_in_jupyter(monkeypatch):
    fig = pylabnorm.plot_dist("Hemoglobin", reference="Clalit-demo")
    assert plt.get_fignums() == [fig.number]  # plt.show() shows it
    plt.close(fig)
    # the inline backend shows open figures at the end of the cell, in addition to the cell's result
    monkeypatch.setattr(plt, "get_backend", lambda: "module://matplotlib_inline.backend_inline")
    fig = pylabnorm.plot_dist("Hemoglobin", reference="Clalit-demo")
    assert plt.get_fignums() == []
    out = io.BytesIO()
    fig.savefig(out, format="png")
    assert out.getvalue().startswith(b"\x89PNG")


def test_patients_with_missing_lab():
    pts = pd.DataFrame({"value": [14.0, 12.0], "age": [50, 50], "sex": ["male", "male"]})
    pts["lab"] = pd.array(["Hemoglobin", pd.NA], dtype="string")
    ax = pylabnorm.plot_dist("Hemoglobin", sex="male", patients=pts, reference="Clalit-demo").axes[0]
    assert [len(c.get_offsets()) for c in ax.collections if c.get_label() == "patients"] == [1]


def test_single_quantile_has_no_legend(recwarn):
    fig = pylabnorm.plot_dist("Hemoglobin", quantiles=[0.5], pal=[], reference="Clalit-demo")
    assert all(ax.get_legend() is None for ax in fig.axes)
    assert not recwarn.list
