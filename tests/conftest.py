import os
import shutil
import tarfile
from pathlib import Path

# the plot tests open no windows; set before matplotlib is imported
os.environ["MPLBACKEND"] = "Agg"

import numpy as np
import pytest

from pylabnorm import _reference as ref
from pylabnorm._labs import DATA_DIR

VERSION = ref._DATA_VERSION
DEMO_WBC = DATA_DIR / "Clalit-demo" / "WBC.npz"


@pytest.fixture(autouse=True)
def _isolate_data(monkeypatch, tmp_path):
    monkeypatch.setattr(ref, "_session_dir", None)
    # no test downloads from the real bucket: fake_bucket points the URL at a local copy
    monkeypatch.setattr(ref, "_BASE_URL", (tmp_path / "no-bucket").as_uri() + "/")


@pytest.fixture
def fake_data_dir(tmp_path, monkeypatch):
    """A data directory with a WBC.npz for Clalit and UKBB (copies of the demo WBC)."""
    data = tmp_path / "data"
    for reference in ("Clalit", "UKBB"):
        (data / VERSION / reference).mkdir(parents=True)
        shutil.copy(DEMO_WBC, data / VERSION / reference / "WBC.npz")
    monkeypatch.setenv("PYLABNORM_DATA_DIR", str(data))
    return data


@pytest.fixture
def fake_bucket(tmp_path, monkeypatch):
    """A local bucket with the Clalit and UKBB tarballs, each holding the demo WBC."""
    bucket = tmp_path / "bucket"
    bucket.mkdir()
    for reference in ("Clalit", "UKBB"):
        with tarfile.open(bucket / f"{reference}-python-{VERSION}.tar.gz", "w:gz") as tar:
            tar.add(DEMO_WBC, arcname=f"{reference}/WBC.npz")
    monkeypatch.setattr(ref, "_BASE_URL", bucket.as_uri() + "/")
    return bucket


@pytest.fixture
def full_data():
    """Skip unless PYLABNORM_DATA_DIR holds the full Clalit and UKBB data."""
    data = os.environ.get("PYLABNORM_DATA_DIR")
    hgb = Path(data) / VERSION / "Clalit" / "HGB.npz" if data else None
    if hgb is None or not hgb.exists() or not (Path(data) / VERSION / "UKBB" / "WBC.npz").exists():
        pytest.skip("the full reference data is not available (set PYLABNORM_DATA_DIR)")
    with np.load(hgb) as z:
        i = z["groups"].tolist().index("50.male")
        if z["offsets"][i + 1] - z["offsets"][i] <= 21:
            pytest.skip("PYLABNORM_DATA_DIR holds the demo data, not the full reference data")
    return Path(data)
