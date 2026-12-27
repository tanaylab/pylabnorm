"""Plot the age-sex distribution of a lab."""

import warnings
from collections.abc import Sequence

import numpy as np
import pandas as pd

from ._labs import _lab
from ._quantile_value import quantile_value
from ._reference import AGE_LIMITS, _check_reference, _edge_quantiles, _validate_reference
from ._units import convert_units
from ._validate import _as_array, _as_float, _as_sex, _na_to_none, _validate_age_and_sex, _validate_quantiles

DEFAULT_QUANTILES = (0.03, 0.1, 0.15, 0.25, 0.35, 0.65, 0.75, 0.85, 0.9, 0.97)
DEFAULT_PAL = ("#D7DCE7", "#B0B9D0", "#8997B9", "#6274A2", "#3B528B", "#6274A2", "#8997B9", "#B0B9D0", "#D7DCE7")


def _patients(df, lab: str, reference: str) -> pd.DataFrame:
    """The patients of ``lab`` with values in its default units and NaN ages outside the reference's range."""
    df = pd.DataFrame(df)
    if "lab" in df.columns:
        df = df[_na_to_none(_as_array(df["lab"])) == lab]
    age = np.floor(_as_float(df["age"]))
    sex = _as_sex(df["sex"])
    _validate_age_and_sex(age, sex, reference)
    units = df["units"] if "units" in df.columns else _lab(lab)["default_units"]
    lo, hi = AGE_LIMITS[reference]
    return pd.DataFrame(
        {
            "age": np.where((age >= lo) & (age <= hi), age, np.nan),
            "sex": sex,
            "value": convert_units(df["value"], units, lab),
        }
    )


def plot_dist(
    lab: str,
    quantiles: Sequence[float] = DEFAULT_QUANTILES,
    reference: str = "Clalit",
    pal: Sequence[str] = DEFAULT_PAL,
    sex: str | None = None,
    patients: pd.DataFrame | None = None,
    patient_color: str = "yellow",
    patient_point_size: float = 2,
    ylim: Sequence[float] | None = None,
    show_reference: bool = True,
):
    """Plot the age-sex distribution of a lab.

    Requires matplotlib (``pip install pylabnorm[plot]``).

    Parameters
    ----------
    lab : str
        The lab name. See ``LAB_DETAILS.short_name`` for the available labs.
    quantiles : sequence of float
        The quantiles to plot, without 0 and 1. Quantiles below 0.01 or above 0.99 (0.05 and 0.95 for
        "Clalit-demo") are rounded to these values. The median is always plotted as a line.
    reference : {"Clalit", "UKBB", "Clalit-demo"}
        The reference distribution.
    pal : sequence of str
        The colors of the bands between consecutive quantiles, from the top band down; one less than
        ``len(quantiles)``.
    sex : {"male", "female"}, optional
        Plot only this sex. By default both are plotted side by side.
    patients : pandas.DataFrame, optional
        Patients to plot as points, with the columns ``value``, ``age``, ``sex`` and optionally ``units``.
        If it has a ``lab`` column, only the rows of ``lab`` are plotted.
    patient_color : str
        The color of the patient points.
    patient_point_size : float
        The size of the patient points (as ggplot2's size, in mm).
    ylim : sequence of two floats, optional
        The limits of the y axis. Defaults to the range of the edge quantiles over all ages, and the
        reference range.
    show_reference : bool
        Plot the reference range (when the lab has one) as dashed lines.

    Returns
    -------
    matplotlib.figure.Figure
        One axes per sex (female, male), or one axes when ``sex`` is given.
        Outside Jupyter, ``plt.show()`` shows it. In Jupyter it is shown when it is the result of a cell; use
        ``display(fig)`` elsewhere in a cell.
    """
    try:
        import matplotlib.pyplot as plt
    except ImportError as e:
        raise ImportError("plot_dist requires matplotlib: pip install pylabnorm[plot]") from e

    info = _lab(lab)
    _validate_reference(reference)
    quantiles = _validate_quantiles(quantiles)
    if np.any((quantiles == 0) | (quantiles == 1)):
        warnings.warn(
            "The quantiles should not contain 0 or 1. (The 0 and 1 quantiles are always plotted.)",
            UserWarning,
            stacklevel=2,
        )

    min_q, max_q = _edge_quantiles(reference)
    rounded = np.clip(quantiles, min_q, max_q)
    if len(np.unique(rounded)) != len(rounded):
        raise ValueError(
            f"The quantiles are rounded to the {min_q}-{max_q} range of the {reference} reference, which makes "
            f"some of them identical: {quantiles.tolist()} become {rounded.tolist()}."
        )
    quantiles = np.sort(rounded)

    pal = list(pal)
    if len(pal) != len(quantiles) - 1:
        raise ValueError("The length of the pal should be one less than the length of quantiles.")
    if sex is not None and sex not in ("male", "female"):
        raise ValueError('The sex can be either "male" or "female".')
    if not _check_reference(lab, reference, warn=False):
        raise ValueError(f"Nothing to plot: the {reference} reference has no data for lab {lab}.")

    lo, hi = AGE_LIMITS[reference]
    ages = np.arange(lo, hi + 1)
    sexes = ["male", "female"]
    qs = sorted({min_q, *quantiles.tolist(), 0.5, max_q})
    values = quantile_value(qs, ages, sexes, lab, reference=reference)["value"].to_numpy()
    values = values.reshape(len(sexes), len(ages), len(qs))  # quantile_value's order: quantile, then age, then sex

    def curve(s, q):
        return values[sexes.index(s), :, qs.index(q)]

    # facets in R's order (alphabetical)
    panels = [sex] if sex is not None else ["female", "male"]
    refs = {s: [r for r in (info[f"low_{s}"], info[f"high_{s}"]) if r is not None] for s in panels}
    show_reference = show_reference and any(refs.values())

    if ylim is None:
        low = np.concatenate([curve(s, min_q) for s in panels] + [refs[s] for s in panels])
        high = np.concatenate([curve(s, max_q) for s in panels] + [refs[s] for s in panels])
        if np.isfinite(low).any() and np.isfinite(high).any():
            ylim = (np.nanmin(low), np.nanmax(high))
    elif len(ylim) != 2:
        raise ValueError("The ylim should be a vector of length 2.")

    pts = _patients(patients, lab, reference) if patients is not None else None

    fig, axes = plt.subplots(
        1, len(panels), sharey=True, squeeze=False, figsize=(1.5 + 3.5 * len(panels), 4), layout="constrained"
    )
    # Jupyter's inline backend shows every open figure at the end of the cell, which would show this one twice
    if "inline" in plt.get_backend():
        plt.close(fig)
    axes = axes[0]
    for ax, s in zip(axes, panels):
        # as in R, the top band gets the first color of pal
        for i in range(len(quantiles) - 1):
            ax.fill_between(
                ages,
                curve(s, quantiles[i]),
                curve(s, quantiles[i + 1]),
                color=pal[len(pal) - 1 - i],
                linewidth=0,
                label=f"{quantiles[i + 1] * 100:g}%",
            )
        ax.plot(ages, curve(s, 0.5), color="black", linewidth=1)
        if show_reference:
            for r in refs[s]:
                ax.axhline(r, color="black", linewidth=0.75, linestyle="--")
        if pts is not None:
            p = pts[pts["sex"].to_numpy() == s]
            ax.scatter(
                p["age"],
                p["value"],
                color=patient_color,
                s=(patient_point_size * 72.27 / 25.4) ** 2,
                label="patients",
                zorder=3,
            )
        if len(panels) > 1:
            ax.set_title(s)
        ax.set_xlabel("Age")
        ax.set_xticks(np.arange(lo, hi + 1, 10))
        ax.set_xlim(lo, hi)
        ax.grid(True, color="black", linewidth=0.2, alpha=0.5)
        ax.set_axisbelow(False)
    if ylim is not None:
        # expanded by 5% on each side, as ggplot2's coord_cartesian
        pad = 0.05 * (ylim[1] - ylim[0])
        axes[0].set_ylim(ylim[0] - pad, ylim[1] + pad)
    units = info["default_units"]
    axes[0].set_ylabel(f"{lab} ({units})" if units is not None else lab)
    handles, labels = axes[-1].get_legend_handles_labels()
    bands = [(h, lab_) for h, lab_ in zip(handles, labels) if lab_ != "patients"][::-1]
    if bands:
        axes[-1].legend(*zip(*bands), title="Percentile", loc="upper left", bbox_to_anchor=(1.02, 1), frameon=False)
    return fig
