"""Check an installed BIG5M environment: imports work, napari finds the plugin.

Run with the installed environment's Python, as the CI does after a silent
install. Exits non-zero on the first failure.
"""

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import napari  # noqa: E402
import npe2  # noqa: E402
import siibra  # noqa: E402

from big5_napari import login_check, widgets  # noqa: E402, F401

manager = npe2.PluginManager.instance()
manager.discover()
names = [w.display_name for w in manager.iter_widgets()]
assert "BIG5M" in names, f"BIG5M widget not registered: {names}"
print(f"OK napari {napari.__version__}, siibra {siibra.__version__}, {names[0]}")
