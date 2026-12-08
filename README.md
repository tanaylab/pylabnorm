# labnorm

`labnorm` normalizes standard laboratory measurements (e.g. hemoglobin, cholesterol levels) according to age and sex. The normalizations are based on the algorithms described in ["Personalized lab test models to quantify disease potentials in healthy individuals"](https://doi.org/10.1038/s41591-021-01468-6) (Mendelson Cohen et al., Nature Medicine 2021).

It is a Python port of the R package [labNorm](https://github.com/tanaylab/labNorm) and gives the same results as labNorm 1.0.4. Values can be normalized against reference distributions from Clalit HMO or the UK Biobank. For more information go to <https://tanaylab.weizmann.ac.il/labs/>.

## Installation

```bash
pip install labnorm
```

`plot_dist` needs matplotlib:

```bash
pip install "labnorm[plot]"
```

## Reference data

The Clalit and UKBB reference distributions (about 55 MB to download, 112 MB on disk) are downloaded the first time they are needed, to `platformdirs.user_data_dir("labnorm")` (e.g. `~/.local/share/labnorm` on Linux). To keep them elsewhere, set the `LABNORM_DATA_DIR` environment variable, or download them yourself:

```python
import labnorm

labnorm.download_data("/path/to/dir")  # used for the rest of the session
labnorm.data_downloaded()
```

A small demo reference, `"Clalit-demo"`, ships with the package. It has 65 of the labs at a resolution of 20 quantile bins, so it can be off by up to 0.05, particularly at the edges of the distribution.

## Examples

Normalize hemoglobin values of a group of subjects:

```python
import labnorm

hemoglobin_data = labnorm.load_hemoglobin_data()  # columns age, sex, value

hemoglobin_data["quantile"] = labnorm.normalize(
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

Values in other units are converted to the lab's default units (`labnorm.lab_units("Hemoglobin")` lists the units, `labnorm.lab_default_units("Hemoglobin")` the default):

```python
labnorm.normalize(
    hemoglobin_data["value"] * 10, hemoglobin_data["age"], hemoglobin_data["sex"], "Hemoglobin", units="g/L"
)

creatinine_data = labnorm.load_creatinine_data()
labnorm.normalize(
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
labnorm.normalize(ukbb["value"], ukbb["age"], ukbb["sex"], "Hemoglobin", reference="UKBB")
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
multi["quantile"] = labnorm.normalize_multi(multi)

labnorm.normalize_clalit(hemoglobin_data["value"], hemoglobin_data["age"], hemoglobin_data["sex"], "lab.103")
labnorm.ukbb_labs()  # the UKBB codes; normalize_ukbb takes values in the lab's UKBB units by default
```

The lab values at given quantiles:

```python
labnorm.quantile_value([0.05, 0.5, 0.95], 50, "male", "WBC")
labnorm.quantile_value([0, 0.05, 0.1, 0.4, 0.5, 0.6, 0.9, 1], [50, 60], ["male", "female"], "Glucose")
labnorm.patients_quantile_value(
    hemoglobin_data["quantile"], hemoglobin_data["age"], hemoglobin_data["sex"], "Hemoglobin"
)
```

Plot the age-sex distribution of a lab, optionally with patients on top:

```python
labnorm.plot_dist("Hemoglobin")
labnorm.plot_dist("Creatinine", sex="female", ylim=(0, 2))
labnorm.plot_dist("Hemoglobin", patients=hemoglobin_data.sample(3))
```

The available labs are in `labnorm.LAB_DETAILS`. Every function also accepts `reference="Clalit-demo"`, which needs no download.

## R to Python

| R | Python |
|---|---|
| `ln_normalize(values, age, sex, lab, units, reference, na.rm)` | `labnorm.normalize(values, age, sex, lab, units=None, reference="Clalit", na_rm=False)` |
| `ln_normalize_multi(labs_df, ...)` | `labnorm.normalize_multi(df, ...)` |
| `ln_normalize_ukbb`, `ln_normalize_multi_ukbb` | `labnorm.normalize_ukbb`, `labnorm.normalize_multi_ukbb` |
| `ln_normalize_clalit`, `ln_normalize_multi_clalit` | `labnorm.normalize_clalit`, `labnorm.normalize_multi_clalit` |
| `ln_convert_units(values, units, lab)` | `labnorm.convert_units(values, units, lab)` |
| `ln_quantile_value`, `ln_patients_quantile_value` | `labnorm.quantile_value`, `labnorm.patients_quantile_value` |
| `ln_plot_dist` | `labnorm.plot_dist` (returns a matplotlib Figure) |
| `ln_download_data`, `ln_data_downloaded` | `labnorm.download_data`, `labnorm.data_downloaded` |
| `ln_lab_units`, `ln_lab_default_units` | `labnorm.lab_units`, `labnorm.lab_default_units` |
| `ln_ukbb_labs` | `labnorm.ukbb_labs` |
| `LAB_DETAILS` | `labnorm.LAB_DETAILS` (a pandas DataFrame) |
| `hemoglobin_data`, `creatinine_data` | `labnorm.load_hemoglobin_data()`, `labnorm.load_creatinine_data()` |

Vector functions return numpy arrays, with NaN where R returns `NA`. Errors raise `ValueError`; problems that R reports with a warning (e.g. ages outside the reference's range) are `UserWarning`s, except an invalid `reference`, which raises `ValueError` where R warns and returns `NA`.
