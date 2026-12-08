import io

import numpy as np
import pandas as pd
import pytest

import labnorm

pytest.importorskip("matplotlib")


def test_layout():
    assert len(labnorm.plot_dist("Hemoglobin", reference="Clalit-demo").axes) == 2
    assert len(labnorm.plot_dist("Hemoglobin", sex="female", reference="Clalit-demo").axes) == 1


def test_ylim_ignores_missing_ages():
    ax = labnorm.plot_dist("PSA", reference="Clalit-demo").axes[0]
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
    fig = labnorm.plot_dist("Hemoglobin", sex="male", patients=pts, reference="Clalit-demo")
    assert (
        sum(
            len(c.get_offsets())
            for c in fig.axes[0].collections
            if hasattr(c, "get_offsets") and c.get_label() == "patients"
        )
        == 1
    )
    labnorm.plot_dist("Hemoglobin", patients=pts[pts.lab == "Creatinine"], reference="Clalit-demo")


def test_validation():
    with pytest.raises(ValueError, match="identical"):
        labnorm.plot_dist("Hemoglobin", quantiles=[0.01, 0.03, 0.5, 0.97], pal=["grey"] * 3, reference="Clalit-demo")
    with pytest.raises(ValueError):
        labnorm.plot_dist("Hemoglobin", pal=["red", "green"], reference="Clalit-demo")
    with pytest.raises(ValueError, match="Nothing to plot"):
        labnorm.plot_dist("MPXI", reference="Clalit-demo")
    with pytest.raises(ValueError, match="Missing values in quantiles"):
        labnorm.plot_dist("Hemoglobin", quantiles=[0.1, np.nan, 0.9], pal=["grey"] * 2, reference="Clalit-demo")


def test_figure_is_not_kept_by_pyplot():
    # a figure registered with pyplot is shown twice in a notebook and stays open in a loop
    import matplotlib.pyplot as plt

    before = plt.get_fignums()
    fig = labnorm.plot_dist("Hemoglobin", reference="Clalit-demo")
    assert plt.get_fignums() == before
    out = io.BytesIO()
    fig.savefig(out, format="png")
    assert out.getvalue().startswith(b"\x89PNG")
