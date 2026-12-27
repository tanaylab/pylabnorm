# Building the data

The data comes from the R package [labNorm](https://github.com/tanaylab/labNorm). Two steps turn it into the files this package reads.

1. `export_from_r.R` loads labNorm from its source directory, reads the R reference data from `<r_data_dir>` (default `<out_dir>/r-data`, where it downloads `Clalit.tar.gz` and `UKBB.tar.gz` if they are not there yet) and writes:
   - `labs.json`: one object per `LAB_DETAILS` row, with the file name of the lab's reference data (`LAB_TO_FILENAME`) and its unit conversions. Every conversion formula in R is linear, so each is stored as a (multiplier, offset) pair, computed as `offset = f(0)`, `multiplier = f(1) - f(0)`.
   - `examples/hemoglobin_data.csv`, `examples/creatinine_data.csv`.
   - `csv/<Reference>/<file>.csv.gz` with the columns `group,value,quantile` for `Clalit`, `UKBB` and `Clalit-demo`: the interpolation points (`x` and `y`) of each `approxfun` in R's reference data, as labNorm's `load_quantiles()` returns them (it drops the negative values of every lab except MPXI).
2. `build_data.py` turns these into:
   - `src/pylabnorm/data/labs.json`, `src/pylabnorm/data/hemoglobin_data.csv`, `src/pylabnorm/data/creatinine_data.csv` and `src/pylabnorm/data/Clalit-demo/<file>.npz` (shipped in the wheel);
   - `<out_dir>/v1/Clalit/<file>.npz`, `<out_dir>/v1/UKBB/<file>.npz` and the tarballs `<out_dir>/Clalit-python-v1.tar.gz` and `<out_dir>/UKBB-python-v1.tar.gz`, which are uploaded next to `Clalit.tar.gz` and `UKBB.tar.gz` at `https://labnorm.s3.eu-west-1.amazonaws.com/`.

Each `.npz` file holds the arrays `groups` (R's group names, such as `50.male` for Clalit or `[50,55).male` for UKBB; groups without data are left out), `offsets` (int64, one more than the number of groups), `value` and `quantile` (float64, all groups concatenated: group `i` is `[offsets[i]:offsets[i + 1]]`).

The version (`v1`) is part of the file names and of the local path. When the Clalit or UKBB data changes, give it a new version in `build_data.py` and in `src/pylabnorm/_reference.py` and keep the old files on S3: older versions of the package still download them.

## Commands

Requires R with labNorm's dependencies and `pkgload`, `jsonlite` and `data.table`, and a Python environment with this package's dependencies.

```bash
LABNORM_SRC=/path/to/labNorm            # an R labNorm source tree
OUT=/path/to/pylabnorm-data        # large files go here, not into the repository
REPO=/path/to/pylabnorm

Rscript $REPO/data-raw/export_from_r.R $LABNORM_SRC $OUT [$R_DATA_DIR]
python -I $REPO/data-raw/build_data.py $OUT $REPO
```

The data in this repository was built from labNorm's `fix/review-2026-12` branch at commit 20cda3d (`git -C <labNorm> archive 20cda3d | tar -x -C $LABNORM_SRC`), with `$R_DATA_DIR` holding the Clalit data with its negative values already removed (the same values `load_quantiles()` gives) and the downloaded UKBB data.
