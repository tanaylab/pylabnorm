import importlib.metadata
from pathlib import Path

import labnorm


def test_version_comes_from_the_package_metadata():
    assert labnorm.__version__ == importlib.metadata.version("labnorm")


def test_typed():
    assert (Path(labnorm.__file__).parent / "py.typed").exists()
