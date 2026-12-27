import os
import shutil
import tarfile
from pathlib import Path

# the plot tests open no windows; set before matplotlib is imported
os.environ["MPLBACKEND"] = "Agg"

import numpy as np
import pytest

from labnorm import _reference as ref
from labnorm._labs import DATA_DIR

DEMO_WBC = DATA_DIR / "Clalit-demo" / "WBC.npz"


@pytest.fixture(autouse=True)
def _isolate_data(monkeypatch, tmp_path):
    monkeypatch.setattr(ref, "_session_dir", None)
    # no test downloads from the real bucket: fake_bucket points the URL at a local copy
    monkeypatch.setattr(ref, "_BASE_URL", (tmp_path / "no-bucket").as_uri() + "/")


@pytest.fixture
def fake_data_dir(tmp_path, monkeypatch):
    """A data directory with Clalit/WBC.npz and UKBB/WBC.npz (copies of the demo WBC)."""
    data = tmp_path / "data"
    for reference in ("Clalit", "UKBB"):
        (data / reference).mkdir(parents=True)
        shutil.copy(DEMO_WBC, data / reference / "WBC.npz")
    monkeypatch.setenv("LABNORM_DATA_DIR", str(data))
    return data


@pytest.fixture
def fake_bucket(tmp_path, monkeypatch):
    """A local bucket with Clalit-python.tar.gz and UKBB-python.tar.gz, each holding the demo WBC."""
    bucket = tmp_path / "bucket"
    bucket.mkdir()
    for reference in ("Clalit", "UKBB"):
        with tarfile.open(bucket / f"{reference}-python.tar.gz", "w:gz") as tar:
            tar.add(DEMO_WBC, arcname=f"{reference}/WBC.npz")
    monkeypatch.setattr(ref, "_BASE_URL", bucket.as_uri() + "/")
    return bucket


@pytest.fixture
def full_data():
    """Skip unless LABNORM_DATA_DIR holds the full Clalit and UKBB data."""
    data = os.environ.get("LABNORM_DATA_DIR")
    hgb = Path(data) / "Clalit" / "HGB.npz" if data else None
    if hgb is None or not hgb.exists() or not (Path(data) / "UKBB" / "WBC.npz").exists():
        pytest.skip("the full reference data is not available (set LABNORM_DATA_DIR)")
    with np.load(hgb) as z:
        i = z["groups"].tolist().index("50.male")
        if z["offsets"][i + 1] - z["offsets"][i] <= 21:
            pytest.skip("LABNORM_DATA_DIR holds the demo data, not the full reference data")
    return Path(data)
