import importlib.metadata
from pathlib import Path

import pylabnorm


def test_version_comes_from_the_package_metadata():
    assert pylabnorm.__version__ == importlib.metadata.version("pylabnorm")


def test_typed():
    assert (Path(pylabnorm.__file__).parent / "py.typed").exists()
