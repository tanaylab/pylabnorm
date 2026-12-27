"""Build pylabnorm's data files from the output of export_from_r.R.

Usage: python build_data.py <out_dir> <repo>

Reads <out_dir>/labs.json, <out_dir>/examples/*.csv and <out_dir>/csv/<Reference>/<file>.csv.gz.
Writes into <repo>/src/pylabnorm/data/: labs.json, the example CSVs and Clalit-demo/<file>.npz.
Writes <out_dir>/<version>/<Reference>/<file>.npz and <out_dir>/<Reference>-python-<version>.tar.gz for Clalit and UKBB.

Each <file>.npz holds the arrays groups (R group names such as "50.male" or "[50,55).male"),
offsets (int64, len(groups) + 1), value and quantile (float64, concatenated in group order:
group i is [offsets[i]:offsets[i + 1]]).
"""

import json
import sys
import tarfile
from pathlib import Path

import numpy as np
import pandas as pd

DATA_VERSION = "v1"  # as _DATA_VERSION in src/pylabnorm/_reference.py


def read_csv(path, numeric):
    # parse numbers with Python's float, which gives the closest double for every pandas version
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    for col in numeric:
        df[col] = df[col].map(float).astype(np.float64)
    return df


def build_reference(csv_dir: Path, npz_dir: Path) -> int:
    npz_dir.mkdir(parents=True, exist_ok=True)
    n = 0
    for csv in sorted(csv_dir.glob("*.csv.gz")):
        df = read_csv(csv, ["value", "quantile"])
        groups = df["group"].unique()  # order of appearance, as in R
        assert (df["group"] != df["group"].shift()).sum() == len(groups), f"{csv}: groups are not contiguous"
        sizes = df.groupby("group", sort=False).size().loc[groups].to_numpy()
        np.savez(
            npz_dir / (csv.name.removesuffix(".csv.gz") + ".npz"),
            groups=np.array(groups, dtype=str),
            offsets=np.concatenate([[0], np.cumsum(sizes)]).astype(np.int64),
            value=df["value"].to_numpy(np.float64),
            quantile=df["quantile"].to_numpy(np.float64),
        )
        n += 1
    return n


def anonymous(info: tarfile.TarInfo) -> tarfile.TarInfo:
    info.uid = info.gid = 0
    info.uname = info.gname = ""
    return info


def main(out_dir: Path, repo: Path) -> None:
    data = repo / "src" / "pylabnorm" / "data"
    data.mkdir(parents=True, exist_ok=True)

    labs = json.loads((out_dir / "labs.json").read_text())
    for lab in labs:
        if "conversions" in lab:
            lab["conversions"] = {unit: [multiplier, offset] for unit, multiplier, offset in lab["conversions"]}
    (data / "labs.json").write_text(json.dumps(labs, indent=1) + "\n")

    for name in ("hemoglobin_data", "creatinine_data"):
        read_csv(out_dir / "examples" / f"{name}.csv", ["age", "value"]).to_csv(data / f"{name}.csv", index=False)

    print("Clalit-demo:", build_reference(out_dir / "csv" / "Clalit-demo", data / "Clalit-demo"))
    for reference in ("Clalit", "UKBB"):
        npz_dir = out_dir / DATA_VERSION / reference
        n = build_reference(out_dir / "csv" / reference, npz_dir)
        with tarfile.open(out_dir / f"{reference}-python-{DATA_VERSION}.tar.gz", "w:gz") as tar:
            for npz in sorted(npz_dir.glob("*.npz")):
                tar.add(npz, arcname=f"{reference}/{npz.name}", filter=anonymous)
        print(f"{reference}: {n}")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
