"""The plugin is discoverable by napari and declares the expected contributions."""

from npe2 import PluginManifest

PLUGIN_NAME = "big5-napari"
"""The distribution name, which stays as it is."""

DISPLAY_NAME = "BIG5M"
"""What napari puts in its menu."""


def _manifest() -> PluginManifest:
    return PluginManifest.from_distribution(PLUGIN_NAME)


def test_manifest_is_discoverable():
    assert _manifest().name == PLUGIN_NAME


def test_commands_are_declared():
    ids = {c.id for c in _manifest().contributions.commands}
    assert ids == {
        f"{PLUGIN_NAME}.read_nifti",
        f"{PLUGIN_NAME}.input",
    }


def test_readers_cover_nifti():
    patterns = {
        pattern
        for reader in _manifest().contributions.readers
        for pattern in reader.filename_patterns
    }
    assert patterns == {"*.nii", "*.nii.gz"}


def test_single_widget_is_registered():
    widgets = _manifest().contributions.widgets
    assert [w.display_name for w in widgets] == [DISPLAY_NAME]
    assert widgets[0].command == f"{PLUGIN_NAME}.input"


def test_widget_command_points_at_input_browser():
    commands = {c.id: c.python_name for c in _manifest().contributions.commands}
    assert commands[f"{PLUGIN_NAME}.input"] == "big5_napari.widgets:InputBrowser"
