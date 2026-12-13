"""Headless setup, a minimal viewer stub and synthetic data for the smoke tests.

The Qt platform must be chosen before anything imports Qt, which is why it
happens here rather than in the individual test modules.

napari's canvas queries the OpenGL texture size while it is being constructed,
and the offscreen Qt platform provides no GL context, so building a real
``napari.Viewer`` segfaults under ``QT_QPA_PLATFORM=offscreen``. The analysis
panels only ever touch ``viewer.layers``, so they are exercised against
:class:`StubViewer` instead; tests that genuinely need a real viewer use the
``gl_viewer`` fixture, which skips itself when no GL context is available.
"""

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import matplotlib  # noqa: E402
import nibabel as nib  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402
from napari.components import LayerList  # noqa: E402
from napari.layers import Image, Labels  # noqa: E402

from big5_napari import sources  # noqa: E402

matplotlib.use("Agg")

SHAPE = (12, 12, 12)


class StubTextOverlay:
    """napari's canvas message; off until something writes to it."""

    def __init__(self) -> None:
        self.text = ""
        self.visible = False
        self.position = "bottom_right"
        self.font_size = 10


class StubScaleBar:
    """napari's own overlay; off until something turns it on."""

    def __init__(self) -> None:
        self.visible = False
        self.unit: str | None = None
        self.position = "bottom_right"


class StubGrid:
    def __init__(self) -> None:
        self.enabled = False
        self.shape = (-1, -1)
        self.stride = 1

    def actual_shape(self, nlayers: int = 1) -> tuple[int, int]:
        """Rows and columns napari would use, as its GridCanvas does."""
        if not self.enabled or nlayers == 0:
            return (1, 1)
        import math

        cells = math.ceil(nlayers / abs(self.stride))
        rows, columns = self.shape
        if rows == -1 and columns == -1:
            columns = math.ceil(math.sqrt(cells))
            rows = math.ceil(cells / columns)
        elif rows == -1:
            rows = math.ceil(cells / columns)
        elif columns == -1:
            columns = math.ceil(cells / rows)
        return (max(1, int(rows)), max(1, int(columns)))


class StubDock:
    """Stands in for one of napari's own dock widgets."""

    def __init__(self) -> None:
        self.visible = True

    def setVisible(self, shown: bool) -> None:
        self.visible = shown


class StubQtViewer:
    """napari builds these docks lazily; here they just exist."""

    def __init__(self) -> None:
        self.dockLayerList = StubDock()
        self.dockLayerControls = StubDock()
        # The slice slider below the view; shown and hidden like a dock.
        self.dims = StubDock()


class StubQtWindow:
    def __init__(self) -> None:
        self.title: str | None = None

    def setWindowTitle(self, title: str) -> None:  # noqa: N802 (Qt naming)
        self.title = title


class StubWindow:
    def __init__(self) -> None:
        self._qt_window = StubQtWindow()
        self._qt_viewer = StubQtViewer()


class StubCamera:
    def __init__(self) -> None:
        self.angles = (0.0, 0.0, 0.0)
        self.zoom = 1.0
        self.center = (0.0, 0.0, 0.0)
        self.orientation = ("towards", "down", "right")


class StubDims:
    """The slice geometry the plane switch touches."""

    def __init__(self) -> None:
        self.ndisplay = 3
        self.order = (0, 1, 2)
        self.point = (0.0, 0.0, 0.0)

    def set_point(self, axis: int, value: float) -> None:
        """Move the shown slice along one axis, as napari's Dims does."""
        point = list(self.point)
        point[axis] = float(value)
        self.point = tuple(point)

    @property
    def displayed(self):
        """The axes on screen, in the order napari draws them."""
        return tuple(self.order[-self.ndisplay :])


class StubViewer:
    """A viewer stand-in built on napari's real layer machinery.

    Only the GUI parts are faked. ``layers`` is a genuine
    :class:`napari.components.LayerList` holding genuine
    :class:`napari.layers.Image` objects, so layer events, validation and
    rejection of malformed data behave exactly as they do in napari. Building
    a real ``Viewer`` is what needs an OpenGL context; the layers do not.
    """

    def __init__(self) -> None:
        self.scale_bar = StubScaleBar()
        self.text_overlay = StubTextOverlay()
        self.reset_view_calls = 0
        self.fit_calls = 0
        self.layers = LayerList()
        self.grid = StubGrid()
        self.window = StubWindow()
        self.camera = StubCamera()
        self.dims = StubDims()
        self.theme = "dark"

    def reset_view(self) -> None:
        """Count the camera reframings; napari moves the camera here."""
        self.reset_view_calls += 1

    def fit_to_view(self, *, margin: float = 0.05) -> None:
        """Frame every layer. The real one works out a zoom from the
        canvas; here it is fixed so a test can do the arithmetic."""
        self.fit_calls += 1
        self.camera.zoom = 1.0

    def add_layer(self, name: str, data: np.ndarray) -> Image:
        """Add a layer, naming a known role the way the widget would."""
        from big5_napari.widgets import LAYER_TITLES, layer_title

        if name in LAYER_TITLES:
            name = layer_title(name, "test")
        return self.add_image(data, name=name)

    def add_labels(self, data: np.ndarray, name: str = "Labels", **kwargs) -> Labels:
        """Mirror ``napari.Viewer.add_labels`` for the hand-drawn mask."""
        kwargs.pop("opacity", None)
        layer = Labels(data, name=name, **kwargs)
        self.layers.append(layer)
        return layer

    def add_image(self, data: np.ndarray, name: str = "Image", **kwargs) -> Image:
        """Mirror ``napari.Viewer.add_image`` for the attributes in use."""
        layer = Image(data, name=name, **kwargs)
        self.layers.append(layer)
        return layer


@pytest.fixture(autouse=True)
def isolated_cache(tmp_path, monkeypatch):
    """Keep downloads out of the user's real cache directory."""
    monkeypatch.setattr(sources, "CACHE_DIR", tmp_path / "cache")


@pytest.fixture
def rng() -> np.random.Generator:
    """Seeded generator, so correlation values stay reproducible."""
    return np.random.default_rng(0)


@pytest.fixture
def affine() -> np.ndarray:
    """A plain 2 mm isotropic affine."""
    return np.diag([2.0, 2.0, 2.0, 1.0])


@pytest.fixture
def write_nifti(tmp_path, affine):
    """Return a factory writing a synthetic NIfTI volume and yielding its path.

    Parameters
    ----------
    data : numpy.ndarray
        Voxel data to store.
    name : str, optional
        File name, including the ``.nii`` or ``.nii.gz`` suffix.

    Returns
    -------
    callable
        Factory returning the path of the written file as ``str``.
    """

    def _write(data: np.ndarray, name: str = "volume.nii.gz") -> str:
        path = tmp_path / name
        nib.save(nib.Nifti1Image(np.asarray(data, dtype=np.float32), affine), path)
        return str(path)

    return _write


@pytest.fixture
def volumes(rng) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Three same-shaped arrays standing in for BIGBRAIN, 5M and MASK.

    The two intensity volumes are correlated but not identical, and the mask is
    a solid cuboid so that cropping in the gradient panel stays NaN-free.
    """
    bigbrain = rng.normal(loc=100.0, scale=10.0, size=SHAPE)
    m5 = bigbrain * 0.8 + rng.normal(loc=0.0, scale=2.0, size=SHAPE)
    mask = np.zeros(SHAPE, dtype=np.float32)
    mask[2:10, 2:10, 2:10] = 1.0
    return bigbrain, m5, mask


@pytest.fixture
def stub_viewer(qapp) -> StubViewer:
    """A viewer stub; ``qapp`` supplies the QApplication every QWidget needs."""
    return StubViewer()


@pytest.fixture
def loaded_viewer(qapp, volumes) -> StubViewer:
    """A stub viewer carrying the three layers the analysis panels expect."""
    viewer = StubViewer()
    for name, data in zip(("BIGBRAIN", "5M", "MASK"), volumes, strict=True):
        viewer.add_layer(name, data)
    return viewer


@pytest.fixture
def gl_viewer(request):
    """A real napari viewer, skipped where no OpenGL context exists.

    napari's own fixture is requested lazily, because merely setting it up
    installs teardown machinery that then trips over the skipped test.
    """
    if os.environ.get("QT_QPA_PLATFORM") == "offscreen":
        pytest.skip("napari's vispy canvas needs an OpenGL context")
    return request.getfixturevalue("make_napari_viewer")()
