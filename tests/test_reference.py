import ssl
import subprocess
import sys
import tarfile
import urllib.error
import urllib.request

import numpy as np
import pytest

from pylabnorm import _reference as ref
from pylabnorm._labs import DATA_DIR


def test_data_dir_resolution(tmp_path, monkeypatch):
    monkeypatch.setenv("PYLABNORM_DATA_DIR", str(tmp_path))
    assert ref._data_dir() == tmp_path
    assert not ref._has_reference("Clalit")
    (tmp_path / ref._DATA_VERSION / "Clalit").mkdir(parents=True)
    np.savez(
        tmp_path / ref._DATA_VERSION / "Clalit" / "WBC.npz",
        groups=np.array([], dtype=str),
        offsets=np.array([0]),
        value=np.array([]),
        quantile=np.array([]),
    )
    assert ref._has_reference("Clalit")
    assert not ref._has_reference("UKBB")


def test_ukbb_bins():
    assert ref._ukbb_group(35, "male") == "[35,40).male"
    assert ref._ukbb_group(79, "female") == "[75,80).female"
    assert ref._ukbb_group(80, "male") == "[75,80).male"


def test_demo_interpolation_clamps():
    value, quantile = ref._group_points("Hemoglobin", 50, "male", "Clalit-demo")
    out = ref._value_to_quantile((value, quantile), [value.min() - 1, value.max() + 1])
    assert out.tolist() == [quantile.min(), quantile.max()]


def test_interpolation_is_rs():
    # R: approxfun(c(0.38367755426188344, 0.997209935789211), c(11132.519068841684, 28850.120326573808),
    #              rule = 2)(0.7827553831170186) is 22657.09716014787; numpy.interp gives 22657.097160147874
    points = (np.array([0.38367755426188344, 0.997209935789211]), np.array([11132.519068841684, 28850.120326573808]))
    assert ref._value_to_quantile(points, [0.7827553831170186]).tolist() == [22657.09716014787]
    # knots give their own value, NaN stays NaN
    out = ref._value_to_quantile(points, [0.997209935789211, np.nan])
    assert out[0] == 28850.120326573808 and np.isnan(out[1])


def test_inverse_collapses_ties():
    points = (np.array([1.0, 2.0, 3.0, 4.0]), np.array([0.1, 0.5, 0.5, 0.9]))
    assert ref._quantile_to_value(points, [0.5]) == pytest.approx([2.5])


def test_missing_lab_warns(fake_data_dir):
    with pytest.warns(UserWarning, match="no data for lab"):
        assert ref._check_reference("Ferritin", "UKBB") is False


def test_cache_follows_data_dir(fake_data_dir, tmp_path, monkeypatch):
    assert len(ref._group_points("WBC", 50, "male", "Clalit")[0]) == 21
    other = tmp_path / "other"
    (other / ref._DATA_VERSION / "Clalit").mkdir(parents=True)
    np.savez(
        other / ref._DATA_VERSION / "Clalit" / "WBC.npz",
        groups=np.array(["50.male"]),
        offsets=np.array([0, 2]),
        value=np.array([0.0, 1.0]),
        quantile=np.array([0.0, 1.0]),
    )
    monkeypatch.setenv("PYLABNORM_DATA_DIR", str(other))
    assert ref._group_points("WBC", 50, "male", "Clalit")[0].tolist() == [0.0, 1.0]


def test_download(fake_bucket, tmp_path, caplog):
    caplog.set_level("INFO", logger="pylabnorm")
    target = tmp_path / "dl"
    assert ref.download_data(target) == target
    assert ref.data_downloaded() and ref._data_dir() == target
    assert str(target) in caplog.text


def test_download_replaces_loaded_data(fake_bucket, tmp_path):
    target = ref.download_data(tmp_path / "dl")
    assert len(ref._group_points("WBC", 50, "male", "Clalit")[0]) == 21
    new = tmp_path / "WBC.npz"
    points = np.array([0.0, 1.0])
    np.savez(new, groups=np.array(["50.male"]), offsets=np.array([0, 2]), value=points, quantile=points)
    for reference in ("Clalit", "UKBB"):
        with tarfile.open(fake_bucket / f"{reference}-python-{ref._DATA_VERSION}.tar.gz", "w:gz") as tar:
            tar.add(new, arcname=f"{reference}/WBC.npz")
    ref.download_data(target)
    assert ref._group_points("WBC", 50, "male", "Clalit")[0].tolist() == [0.0, 1.0]


def test_archive_without_the_data_replaces_nothing(fake_bucket, tmp_path):
    target = ref.download_data(tmp_path / "dl")
    wbc = target / ref._DATA_VERSION / "Clalit" / "WBC.npz"
    before = wbc.read_bytes()
    other = tmp_path / "other.npz"
    other.write_bytes(b"")
    with tarfile.open(fake_bucket / f"Clalit-python-{ref._DATA_VERSION}.tar.gz", "w:gz") as tar:
        tar.add(other, arcname="Clalit/HGB.npz")
    with pytest.raises(ValueError, match="does not contain Clalit/WBC.npz"):
        ref.download_data(target)
    assert wbc.read_bytes() == before
    assert [f.name for f in wbc.parent.iterdir()] == ["WBC.npz"]


def test_other_data_versions_are_not_used(fake_bucket, tmp_path, monkeypatch):
    ref.download_data(tmp_path / "dl")
    assert ref.data_downloaded()
    monkeypatch.setattr(ref, "_DATA_VERSION", "v2")
    assert not ref.data_downloaded()
    assert ref._url("UKBB").endswith("/UKBB-python-v2.tar.gz")


def test_download_expands_home(fake_bucket, tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    assert ref.download_data("~/dl") == tmp_path / "dl"
    assert (tmp_path / "dl" / ref._DATA_VERSION / "Clalit" / "WBC.npz").exists()


def test_download_failure_names_url(fake_bucket, tmp_path, monkeypatch):
    monkeypatch.setattr(ref, "_BASE_URL", (tmp_path / "nowhere").as_uri() + "/")
    with pytest.raises(ValueError, match="nowhere"):
        ref.download_data(tmp_path / "dl")


def test_download_http_error_gives_status(fake_bucket, tmp_path, monkeypatch):
    def forbidden(url, **kwargs):
        raise urllib.error.HTTPError(url, 403, "Forbidden", None, None)

    monkeypatch.setattr(urllib.request, "urlopen", forbidden)
    with pytest.raises(ValueError, match="HTTP error 403") as e:
        ref.download_data(tmp_path / "dl")
    assert "internet" not in str(e.value)


def test_download_without_system_certificates(fake_bucket, tmp_path, monkeypatch):
    # some Python installations find no certificate authorities, and every HTTPS download fails
    monkeypatch.setenv("SSL_CERT_FILE", str(tmp_path / "missing.pem"))
    monkeypatch.setenv("SSL_CERT_DIR", str(tmp_path / "missing"))
    contexts = []
    urlopen = urllib.request.urlopen

    def spy(url, **kwargs):
        contexts.append(kwargs.get("context"))
        return urlopen(url, **kwargs)

    monkeypatch.setattr(urllib.request, "urlopen", spy)
    ref.download_data(tmp_path / "dl")
    assert len(contexts) == 2
    assert all(c is not None and c.cert_store_stats()["x509_ca"] > 0 for c in contexts)
    assert all(c.verify_mode == ssl.CERT_REQUIRED and c.check_hostname for c in contexts)


def test_unwritable_dir_is_not_a_network_error(fake_bucket, tmp_path):
    not_a_dir = tmp_path / "file"
    not_a_dir.write_text("")
    with pytest.raises(ValueError, match="Could not write") as e:
        ref.download_data(not_a_dir)
    assert "internet" not in str(e.value)


def test_truncated_download_names_url(fake_bucket, tmp_path):
    archive = fake_bucket / f"Clalit-python-{ref._DATA_VERSION}.tar.gz"
    archive.write_bytes(archive.read_bytes()[: archive.stat().st_size // 2])
    with pytest.raises(ValueError, match="Clalit-python-.*.tar.gz is incomplete or damaged"):
        ref.download_data(tmp_path / "dl")


def test_first_use_downloads(fake_bucket, tmp_path, monkeypatch, caplog):
    monkeypatch.setenv("PYLABNORM_DATA_DIR", str(tmp_path / "empty"))
    with caplog.at_level("WARNING", logger="pylabnorm"):
        assert ref._check_reference("WBC", "Clalit")
    assert f"Clalit-python-{ref._DATA_VERSION}.tar.gz" in caplog.text


READER = """
import pathlib, sys
import numpy as np

reference_dir = pathlib.Path(sys.argv[1])
print("ready", flush=True)
while not (reference_dir / "stop").exists():
    for npz in reference_dir.glob("*.npz"):
        with np.load(npz) as z:
            z["groups"]
"""


def test_download_while_another_process_reads(tmp_path, monkeypatch):
    # a process using the data must never see a partly written file while another process downloads it
    bucket = tmp_path / "bucket"
    bucket.mkdir()
    for reference in ("Clalit", "UKBB"):
        with tarfile.open(bucket / f"{reference}-python-{ref._DATA_VERSION}.tar.gz", "w:gz") as tar:
            for npz in sorted((DATA_DIR / "Clalit-demo").glob("*.npz")):
                tar.add(npz, arcname=f"{reference}/{npz.name}")
    monkeypatch.setattr(ref, "_BASE_URL", bucket.as_uri() + "/")
    target = tmp_path / "shared"
    ref.download_data(target)
    reader = subprocess.Popen(
        [sys.executable, "-c", READER, str(target / ref._DATA_VERSION / "Clalit")],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    try:
        assert reader.stdout.readline() == "ready\n"
        for _ in range(3):
            ref.download_data(target)
    finally:
        (target / ref._DATA_VERSION / "Clalit" / "stop").touch()
    output = reader.communicate(timeout=60)[0]
    assert reader.returncode == 0, output


def test_relative_dirs_are_made_absolute(fake_bucket, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert ref.download_data("dl") == tmp_path / "dl"
    monkeypatch.chdir(tmp_path / "dl")
    assert ref.data_downloaded() and ref._data_dir() == tmp_path / "dl"
    monkeypatch.setenv("PYLABNORM_DATA_DIR", "env")
    assert ref._default_dir() == tmp_path / "dl" / "env"
