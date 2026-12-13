"""Every module referenced by the manifest must import."""

import importlib

import pytest


def test_package_exposes_input_browser():
    import big5_napari

    assert big5_napari.InputBrowser.__name__ == "InputBrowser"


@pytest.mark.parametrize(
    "name",
    ["big5_napari.widgets", "big5_napari.core", "big5_napari.readers"],
)
def test_registered_modules_import(name):
    importlib.import_module(name)


def test_package_no_longer_ships_the_siibra_branch():
    """ClusterBrowser and friends were a relic of the siibra-napari plugin.

    They were never registered in napari.yaml and were unreachable from
    InputBrowser. A future siibra integration starts fresh rather than
    reviving them.
    """
    for name in ("clusters", "regions", "features", "_atlas", "input"):
        with pytest.raises(ModuleNotFoundError):
            importlib.import_module(f"big5_napari.{name}")


def test_the_console_entry_point_is_importable():
    """The big5-napari command resolves to this callable."""
    from big5_napari.__main__ import main

    assert callable(main)


def test_the_entry_point_is_declared():
    """setup.cfg must name it, or the command is not installed."""
    import configparser
    from pathlib import Path

    config = configparser.ConfigParser()
    config.read(Path(__file__).parent.parent / "setup.cfg")
    scripts = config["options.entry_points"]["console_scripts"]
    assert "big5_napari.__main__:main" in scripts
