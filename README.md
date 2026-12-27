# pylabnorm

`pylabnorm` normalizes standard laboratory measurements (e.g. hemoglobin, cholesterol levels) according to age and sex. The normalizations are based on the algorithms described in ["Personalized lab test models to quantify disease potentials in healthy individuals"](https://doi.org/10.1038/s41591-021-01468-6) (Mendelson Cohen et al., Nature Medicine 2021).

It is a Python port of the R package [labNorm](https://github.com/tanaylab/labNorm) and gives the same results as labNorm 1.0.4. Values can be normalized against reference distributions from Clalit HMO or the UK Biobank. For more information go to <https://tanaylab.weizmann.ac.il/labs/>.

## Installation

```bash
pip install pylabnorm
```

`plot_dist` needs matplotlib:

```bash
pip install "pylabnorm[plot]"
```

## Reference data

The Clalit and UKBB reference distributions (about 55 MB to download, 112 MB on disk) are downloaded the first time they are needed, to `platformdirs.user_data_dir("pylabnorm")` (e.g. `~/.local/share/pylabnorm` on Linux). To keep them elsewhere, set the `PYLABNORM_DATA_DIR` environment variable, or download them yourself:

```python
import pylabnorm

pylabnorm.download_data("/path/to/dir")  # used for the rest of the session
pylabnorm.data_downloaded()
```

A small demo reference, `"Clalit-demo"`, ships with the package. It has 65 of the labs at a resolution of 20 quantile bins, so it can be off by up to 0.05, particularly at the edges of the distribution.

## Examples

Normalize hemoglobin values of a group of subjects:

```python
import pylabnorm

hemoglobin_data = pylabnorm.load_hemoglobin_data()  # columns age, sex, value

hemoglobin_data["quantile"] = pylabnorm.normalize(
    hemoglobin_data["value"],
    hemoglobin_data["age"],
    hemoglobin_data["sex"],
    "Hemoglobin",
)
hemoglobin_data.head()
```

Plot the quantiles vs the values for ages 50-60:

```python
import matplotlib.pyplot as plt

df = hemoglobin_data[hemoglobin_data["age"].between(50, 60)]
fig, ax = plt.subplots()
for sex, rows in df.groupby("sex"):
    ax.scatter(rows["value"], rows["quantile"], label=sex, s=8)
ax.set_xlabel("value")
ax.set_ylabel("quantile")
ax.legend()
```

Values in other units are converted to the lab's default units (`pylabnorm.lab_units("Hemoglobin")` lists the units, `pylabnorm.lab_default_units("Hemoglobin")` the default):

```python
pylabnorm.normalize(
    hemoglobin_data["value"] * 10, hemoglobin_data["age"], hemoglobin_data["sex"], "Hemoglobin", units="g/L"
)

creatinine_data = pylabnorm.load_creatinine_data()
pylabnorm.normalize(
    list(creatinine_data["value"][:500] / 0.011312) + list(creatinine_data["value"][500:] / 11.312),
    creatinine_data["age"],
    creatinine_data["sex"],
    "Creatinine",
    units=["umol/L"] * 500 + ["mmol/L"] * 500,
)
```

Use the UK Biobank reference (ages 35-80). The UKBB data has no ages below 40, and only BMI and blood pressure have ages 75-80; other ages return NaN:

```python
ukbb = hemoglobin_data[hemoglobin_data["age"].between(40, 74)]
pylabnorm.normalize(ukbb["value"], ukbb["age"], ukbb["sex"], "Hemoglobin", reference="UKBB")
```

Several labs at once, or by lab code:

```python
import pandas as pd

multi = pd.concat(
    [
        hemoglobin_data.assign(lab="Hemoglobin"),
        creatinine_data.assign(lab="Creatinine"),
    ]
)
multi["quantile"] = pylabnorm.normalize_multi(multi)

pylabnorm.normalize_clalit(hemoglobin_data["value"], hemoglobin_data["age"], hemoglobin_data["sex"], "lab.103")
pylabnorm.ukbb_labs()  # the UKBB codes; normalize_ukbb takes values in the lab's UKBB units by default
```

The lab values at given quantiles:

```python
pylabnorm.quantile_value([0.05, 0.5, 0.95], 50, "male", "WBC")
pylabnorm.quantile_value([0, 0.05, 0.1, 0.4, 0.5, 0.6, 0.9, 1], [50, 60], ["male", "female"], "Glucose")
pylabnorm.patients_quantile_value(
    hemoglobin_data["quantile"], hemoglobin_data["age"], hemoglobin_data["sex"], "Hemoglobin"
)
```

Plot the age-sex distribution of a lab, optionally with patients on top:

```python
pylabnorm.plot_dist("Hemoglobin")
pylabnorm.plot_dist("Creatinine", sex="female", ylim=(0, 2))
pylabnorm.plot_dist("Hemoglobin", patients=hemoglobin_data.sample(3))
```

The available labs are in `pylabnorm.LAB_DETAILS`. Every function also accepts `reference="Clalit-demo"`, which needs no download.

## R to Python

| R | Python |
|---|---|
| `ln_normalize(values, age, sex, lab, units, reference, na.rm)` | `pylabnorm.normalize(values, age, sex, lab, units=None, reference="Clalit", na_rm=False)` |
| `ln_normalize_multi(labs_df, ...)` | `pylabnorm.normalize_multi(df, ...)` |
| `ln_normalize_ukbb`, `ln_normalize_multi_ukbb` | `pylabnorm.normalize_ukbb`, `pylabnorm.normalize_multi_ukbb` |
| `ln_normalize_clalit`, `ln_normalize_multi_clalit` | `pylabnorm.normalize_clalit`, `pylabnorm.normalize_multi_clalit` |
| `ln_convert_units(values, units, lab)` | `pylabnorm.convert_units(values, units, lab)` |
| `ln_quantile_value`, `ln_patients_quantile_value` | `pylabnorm.quantile_value`, `pylabnorm.patients_quantile_value` |
| `ln_plot_dist` | `pylabnorm.plot_dist` (returns a matplotlib Figure) |
| `ln_download_data`, `ln_data_downloaded` | `pylabnorm.download_data`, `pylabnorm.data_downloaded` |
| `ln_lab_units`, `ln_lab_default_units` | `pylabnorm.lab_units`, `pylabnorm.lab_default_units` |
| `ln_ukbb_labs` | `pylabnorm.ukbb_labs` |
| `LAB_DETAILS` | `pylabnorm.LAB_DETAILS` (a pandas DataFrame) |
| `hemoglobin_data`, `creatinine_data` | `pylabnorm.load_hemoglobin_data()`, `pylabnorm.load_creatinine_data()` |

Vector functions return numpy arrays, with NaN where R returns `NA`. Errors raise `ValueError`; problems that R reports with a warning (e.g. ages outside the reference's range) are `UserWarning`s.
