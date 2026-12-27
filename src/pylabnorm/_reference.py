"""Reference distributions: where they are, downloading them, loading them and interpolating."""

import functools
import gzip
import logging
import os
import shutil
import ssl
import tarfile
import tempfile
import urllib.error
import urllib.request
import uuid
import warnings
import zlib
from pathlib import Path

import certifi
import numpy as np
import platformdirs

from ._labs import DATA_DIR, _lab_file

logger = logging.getLogger("pylabnorm")

_BASE_URL = "https://labnorm.s3.eu-west-1.amazonaws.com/"
# in the file names and in the local path, so that a version of the package with new data downloads it;
# change it here and in data-raw/build_data.py whenever the data changes
_DATA_VERSION = "v1"
_DOWNLOADED = ("Clalit", "UKBB")
REFERENCES = ("Clalit", "UKBB", "Clalit-demo")
AGE_LIMITS = {"Clalit": (20, 89), "UKBB": (35, 80), "Clalit-demo": (20, 89)}

# the directory last given to download_data (as R sets options(labNorm.dir))
_session_dir: Path | None = None


def _validate_reference(reference: str) -> None:
    if reference not in REFERENCES:
        raise ValueError(f"Invalid reference: {reference}. The reference can be one of: {', '.join(REFERENCES)}.")


def _edge_quantiles(reference: str) -> tuple[float, float]:
    return (0.05, 0.95) if reference == "Clalit-demo" else (0.01, 0.99)


def _default_dir() -> Path:
    env = os.environ.get("PYLABNORM_DATA_DIR")
    return (Path(env).expanduser() if env else Path(platformdirs.user_data_dir("pylabnorm"))).absolute()


def _data_dir() -> Path:
    return _session_dir if _session_dir is not None else _default_dir()


def _reference_dir(reference: str, data_dir: Path | None = None) -> Path:
    return (data_dir if data_dir is not None else _data_dir()) / _DATA_VERSION / reference


def _url(reference: str) -> str:
    return f"{_BASE_URL}{reference}-python-{_DATA_VERSION}.tar.gz"


def download_data(dir: str | os.PathLike | None = None) -> Path:
    """Download the Clalit and UKBB reference distributions.

    Parameters
    ----------
    dir : str or path-like, optional
        The directory to download to. Defaults to the ``PYLABNORM_DATA_DIR`` environment variable if it is set,
        else the user data directory (``platformdirs.user_data_dir("pylabnorm")``). The data in this directory
        is used for the rest of the session; to use it in future sessions, set ``PYLABNORM_DATA_DIR``.

    Returns
    -------
    pathlib.Path
        The directory the data was downloaded to, as an absolute path.

    Raises
    ------
    ValueError
        If the download fails or the data cannot be written to the directory.
    """
    global _session_dir
    target = Path(dir).expanduser().absolute() if dir is not None else _default_dir()
    # certifi's certificates in addition to the system's, which some Python installations do not find
    context = ssl.create_default_context()
    context.load_verify_locations(certifi.where())
    for reference in _DOWNLOADED:
        url = _url(reference)
        dest = _reference_dir(reference, target)
        logger.info("Downloading %s to %s", url, target)
        try:
            dest.mkdir(parents=True, exist_ok=True)
        except OSError as e:
            raise ValueError(f"Could not write the data to {dest} ({e}).") from e
        with tempfile.TemporaryDirectory() as tmp:
            archive = Path(tmp) / "data.tar.gz"
            try:
                with urllib.request.urlopen(url, timeout=60, context=context) as response, open(archive, "wb") as out:
                    shutil.copyfileobj(response, out)
            except urllib.error.HTTPError as e:
                raise ValueError(
                    f"There was an error downloading the data from {url} (HTTP error {e.code}: {e.reason})."
                ) from e
            # no connection, a timeout, a dropped connection or an incomplete read (http.client.IncompleteRead)
            except Exception as e:
                raise ValueError(
                    f"There was an error downloading the data from {url} ({e}). "
                    "Please check your internet connection and try again."
                ) from e
            try:
                _extract(archive, dest, reference)
            # gzip.BadGzipFile is an OSError, so the archive errors come first
            except (EOFError, zlib.error, tarfile.TarError, gzip.BadGzipFile) as e:
                raise ValueError(
                    f"The data downloaded from {url} is incomplete or damaged ({e}). Please try again."
                ) from e
            except OSError as e:
                raise ValueError(f"Could not write the data to {dest} ({e}).") from e
    _session_dir = target
    # the new files may replace ones already loaded from the same directory
    _load.cache_clear()
    logger.info("Data downloaded to %s", target)
    return target


def _extract(archive: Path, dest: Path, reference: str) -> None:
    # only <reference>/<name>.npz regular files are written, by name, so nothing lands outside dest. Each file is
    # written under a temporary name and renamed into place, so another process using the data never reads a partly
    # written file, and WBC.npz, which _has_reference takes to mean the reference is there, is written last.
    with tarfile.open(archive) as tar:
        members = []
        for member in tar.getmembers():
            parts = Path(member.name).parts
            if member.isfile() and len(parts) == 2 and parts[0] == reference and parts[1].endswith(".npz"):
                members.append((parts[1], member))
        if "WBC.npz" not in [name for name, _ in members]:
            raise ValueError(f"The data downloaded from {_url(reference)} does not contain {reference}/WBC.npz.")
        for name, member in sorted(members, key=lambda m: m[0] == "WBC.npz"):
            tmp = dest / f"{name}.{uuid.uuid4().hex}.tmp"
            try:
                with tar.extractfile(member) as src, open(tmp, "wb") as dst:
                    shutil.copyfileobj(src, dst)
                os.replace(tmp, dest / name)
            finally:
                tmp.unlink(missing_ok=True)


def _has_reference(reference: str) -> bool:
    if reference == "Clalit-demo":
        return True
    return (_reference_dir(reference) / "WBC.npz").exists()


def data_downloaded() -> bool:
    """Check whether the Clalit and UKBB reference distributions were downloaded.

    Returns
    -------
    bool
        True if both are in the data directory.
    """
    return all(_has_reference(reference) for reference in _DOWNLOADED)


def _lab_path(lab: str, reference: str) -> Path:
    base = DATA_DIR / reference if reference == "Clalit-demo" else _reference_dir(reference)
    return base / f"{_lab_file(lab)}.npz"


def _lab_in_reference(lab: str, reference: str) -> bool:
    return _lab_path(lab, reference).exists()


def _check_reference(lab: str, reference: str, warn: bool = True) -> bool:
    """Download the reference if needed; return False (with a warning if ``warn``) if it has no data for the lab."""
    if reference in _DOWNLOADED and not _has_reference(reference):
        logger.warning(
            "The reference data is not in %s. Downloading %s and %s there.",
            _default_dir(),
            _url("Clalit"),
            _url("UKBB"),
        )
        download_data()
    if not _lab_in_reference(lab, reference):
        if warn:
            warnings.warn(
                f"The {reference} reference has no data for lab {lab}. Returning NA.", UserWarning, stacklevel=3
            )
        return False
    return True


@functools.cache
def _load(path: str) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    with np.load(path) as z:
        groups, offsets, value, quantile = z["groups"].tolist(), z["offsets"], z["value"], z["quantile"]
    return {g: (value[a:b], quantile[a:b]) for g, a, b in zip(groups, offsets[:-1], offsets[1:])}


def _ukbb_group(age: float, sex: str) -> str:
    # 5-year bins from 35 to 80; age 80 belongs to the last bin
    lo = int(35 + 5 * ((min(age, 79) - 35) // 5))
    return f"[{lo},{lo + 5}).{sex}"


def _group_points(lab: str, age: float, sex: str, reference: str) -> tuple[np.ndarray, np.ndarray] | None:
    """The (value, quantile) points of a lab for an (already floored) age and a sex, or None if there are none."""
    lo, hi = AGE_LIMITS[reference]
    if not lo <= age <= hi:
        return None
    key = _ukbb_group(age, sex) if reference == "UKBB" else f"{int(age)}.{sex}"
    # the cache is keyed by the file's path, so a new data directory is never served old data
    return _load(str(_lab_path(lab, reference).resolve())).get(key)


def _approx(x: np.ndarray, y: np.ndarray, v) -> np.ndarray:
    """Linear interpolation of (x, y) at v, constant beyond the ends: R's approxfun(rule = 2).

    The same result as numpy.interp up to rounding; this uses R's formula, so results are identical to R's.
    """
    v = np.asarray(v, dtype=np.float64)
    if len(x) == 1:
        return np.where(np.isnan(v), np.nan, y[0])
    i = np.clip(np.searchsorted(x, v, side="right") - 1, 0, len(x) - 2)
    j = i + 1
    out = y[i] + (y[j] - y[i]) * ((v - x[i]) / (x[j] - x[i]))
    out = np.where(v == x[j], y[j], out)
    return np.where(v < x[0], y[0], np.where(v > x[-1], y[-1], out))


def _value_to_quantile(points: tuple[np.ndarray, np.ndarray], values) -> np.ndarray:
    value, quantile = points
    return _approx(value, quantile, values)


def _quantile_to_value(points: tuple[np.ndarray, np.ndarray], quantiles) -> np.ndarray:
    value, quantile = points
    # tied quantiles are collapsed to the mean of their values, as R's approxfun(ties = mean)
    q, idx = np.unique(quantile, return_inverse=True)
    v = np.bincount(idx, weights=value) / np.bincount(idx)
    return _approx(q, v, quantiles)
