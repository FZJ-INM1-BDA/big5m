"""Qt widgets for the BigBrain/5M comparison.

The panels hold no analysis logic of their own: each one pulls three layers
out of the viewer, hands them to :mod:`big5_napari.core` and renders the
result into its own figure.
"""

import contextlib
import functools
import html
import json
import logging
import textwrap
import webbrowser
from pathlib import Path

import nibabel as nib
import numpy as np
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.colors import to_hex
from matplotlib.figure import Figure
from matplotlib.layout_engine import ConstrainedLayoutEngine
from matplotlib.patches import Rectangle
from matplotlib.widgets import RectangleSelector
from napari.utils import notifications
from napari.utils.theme import get_theme
from qtpy.QtCore import (
    QEvent,
    QPointF,
    QRectF,
    QSize,
    QStandardPaths,
    Qt,
    QTimer,
    QUrl,
    Signal,
)
from qtpy.QtGui import (
    QColor,
    QDesktopServices,
    QFontMetrics,
    QIcon,
    QPainter,
    QPen,
    QPixmap,
    QPolygonF,
)
from qtpy.QtWidgets import (
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLayout,
    QLineEdit,
    QMenu,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSizePolicy,
    QSlider,
    QTabWidget,
    QToolButton,
    QVBoxLayout,
    QWidget,
    QWidgetAction,
)

from . import core, spatial
from .core import display_range
from .display import Display, load_rules, override, resolve
from .sources import (
    DATA_PROXY_PREFIX,
    HISTOLOGY_PREFIX,
    LAMINAR_ORDER,
    NETWORK_ORDER,
    NETWORKS_PARCELLATION,
    STATISTICAL_PARCELLATIONS,
    BackgroundTask,
    DataProxySource,
    DeviceLogin,
    EbrainsSession,
    LocalNiftiSource,
    NotSignedIn,
    VolumeSource,
    area_networks,
    cached_index,
    cached_listing,
    cortex_types,
    ebrains_token,
    list_catalog,
    parcellation_labels,
    parcellation_names,
    parcellation_sides,
    with_fresh_token,
)

logger = logging.getLogger(__name__)


@contextlib.contextmanager
def _blocked(widget):
    """Fill a combo box without firing its change signal for every item."""
    widget.blockSignals(True)
    try:
        yield
    finally:
        widget.blockSignals(False)


LAYERS = ("BIGBRAIN", "5M", "MASK")
VIEW_ROLES = ("BIGBRAIN", "5M")
"""The volumes with a view of their own in the grid, top to bottom."""
"""Roles a volume can play. Internal keys, not what the viewer shows."""

LAYER_TITLES = {
    "BIGBRAIN": "Histology",
    "5M": "5M",
    "MASK": "Region of interest",
    "ROIFILE": "ROI from file",
    "DRAWN": "Drawn ROI",
}
"""What each role is called in the viewer, ahead of the source description."""


RESOURCES = Path(__file__).parent / "resources"
"""Files shipped with the package; see resources/PROVENANCE.md."""

EBRAINS_LOGO = RESOURCES / "ebrains-logo-negative.svg"
EBRAINS_URL = "https://www.ebrains.eu"
SAVE_ICON = RESOURCES / "icon-save.svg"
LOAD_ICON = RESOURCES / "icon-load.svg"
EXPORT_ICON = RESOURCES / "icon-export.svg"
ZOOM_RESET_ICON = RESOURCES / "icon-zoom-reset.svg"
LAYERS_ICON = RESOURCES / "icon-layers.svg"
ICON_SIZE = 22
"""Edge of the icons in the header, in pixels."""

MARKER_SIZE = 10
"""Shown size of a category's dot in the filter menu, in pixels."""

PROGRESS_WIDTH = 56
"""Width of the busy indicator beside the mark, in pixels."""

LOGO_HEIGHT = 32
"""How tall the EBRAINS mark is drawn, in pixels."""

DISPLAY_NAME = "BIG5M"
"""What the tool calls itself on screen. The package, the distribution
and the console command keep their longer names."""

FIRST_START_HINT = (
    "Later, the cloud icon at the top right of this panel updates the maps. "
    'Your own NIfTI files open through "Load from file..." in the lists.'
)
"""Said on a first start, where nothing else in the panel would say it."""


def holding_canvas(method):
    """Run a method of the browser with the viewer's canvas held still.

    Swapping a layer is several steps - the old one goes, the new one
    arrives, the grid regroups around it - and anything that processes
    events in between (a panel saying it is busy, say) lets the canvas
    draw a half-built grid: one layer alone in a cell, framed as if it
    were the whole picture, which looks like a zoom into a few pixels.
    Held, it draws once, when the grid is whole again.
    """

    @functools.wraps(method)
    def held(self, *args, **kwargs):
        with self.canvas_held():
            return method(self, *args, **kwargs)

    return held


def fit_toggle(button: QToolButton) -> None:
    """Style a toggle and keep its text whole.

    macOS lays out a styled tool button tighter than its size hint allows
    for and elides the text, the chosen one first.
    """
    button.setStyleSheet(TOGGLE_STYLE)
    button.setMinimumWidth(button.fontMetrics().horizontalAdvance(button.text()) + 18)


def marker_icon(colour: str, hollow: bool, size: int = 2 * MARKER_SIZE) -> QIcon:
    """A dot or a ring, as a category's points are drawn in the plot.

    Parameters
    ----------
    colour : str
        Any colour QColor reads.
    hollow : bool
        A ring, as for the points outside every category, else a dot.
    size : int, optional
        Edge length in pixels; drawn at twice the shown size.

    Returns
    -------
    QIcon
    """
    pixmap = QPixmap(size, size)
    pixmap.fill(Qt.transparent)
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.Antialiasing)
    edge = size / 8
    if hollow:
        painter.setPen(QPen(QColor(colour), edge))
        painter.setBrush(Qt.NoBrush)
    else:
        painter.setPen(Qt.NoPen)
        painter.setBrush(QColor(colour))
    painter.drawEllipse(QRectF(edge, edge, size - 2 * edge, size - 2 * edge))
    painter.end()
    return QIcon(pixmap)


def filter_icon(color, filled: bool, size: int = ICON_SIZE) -> QIcon:
    """Draw a funnel, the common sign for a filter.

    Parameters
    ----------
    color : QColor
        Colour of the stroke, and of the fill if there is one.
    filled : bool
        Filled while the filter holds something back, so the plot's
        incompleteness shows at a glance.
    size : int, optional
        Edge length in pixels.

    Returns
    -------
    QIcon
    """
    pixmap = QPixmap(size, size)
    pixmap.fill(Qt.transparent)
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.Antialiasing)
    painter.setPen(QPen(color, max(1.4, size / 14), join=Qt.RoundJoin))
    painter.setBrush(color if filled else Qt.NoBrush)
    unit = size / 18
    funnel = [(2.5, 3.5), (15.5, 3.5), (10.5, 9.5), (10.5, 15), (7.5, 13.5), (7.5, 9.5)]
    painter.drawPolygon(QPolygonF([QPointF(x * unit, y * unit) for x, y in funnel]))
    painter.end()
    return QIcon(pixmap)


def cloud_icon(color, size: int = ICON_SIZE) -> QIcon:
    """Draw a cloud with an arrow coming down out of it.

    A neutral sign for fetching from a remote store. Not the EBRAINS
    logo: that is their mark to license and place, and a hand-drawn
    lookalike would be worse than none.

    Parameters
    ----------
    color : QColor
        Colour of the strokes.
    size : int, optional
        Edge length in pixels.

    Returns
    -------
    QIcon
    """
    pixmap = QPixmap(size, size)
    pixmap.fill(Qt.transparent)
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.Antialiasing)
    painter.setPen(QPen(color, 1.4, cap=Qt.RoundCap, join=Qt.RoundJoin))
    unit = size / 18
    painter.drawArc(QRectF(2 * unit, 4 * unit, 9 * unit, 7 * unit), 30 * 16, 180 * 16)
    painter.drawArc(QRectF(7 * unit, 5 * unit, 9 * unit, 7 * unit), -60 * 16, 190 * 16)
    painter.drawLine(QPointF(9 * unit, 10 * unit), QPointF(9 * unit, 16 * unit))
    painter.drawLine(QPointF(6.5 * unit, 13.5 * unit), QPointF(9 * unit, 16 * unit))
    painter.drawLine(QPointF(11.5 * unit, 13.5 * unit), QPointF(9 * unit, 16 * unit))
    painter.end()
    return QIcon(pixmap)


class LinkLabel(QLabel):
    """A label that opens a web page when clicked.

    Through :class:`QDesktopServices`, i.e. the system's default browser,
    on macOS, Windows and Linux alike. Opening is on release, like a
    button, so a press dragged off the label opens nothing.
    """

    def __init__(self, url: str = "") -> None:
        super().__init__()
        self.url = url
        if url:
            self.setCursor(Qt.PointingHandCursor)

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802 (Qt naming)
        """Open :attr:`url` after a left click inside the label."""
        if (
            self.url
            and event.button() == Qt.LeftButton
            and self.rect().contains(event.pos())
        ):
            QDesktopServices.openUrl(QUrl(self.url))
        super().mouseReleaseEvent(event)


def logo_label(path: Path, height: int = LOGO_HEIGHT, url: str = "") -> QLabel:
    """Render an SVG mark into a right-aligned label.

    Rendered at the size it is shown at rather than scaled from a bitmap,
    so it stays sharp on any display. An empty label if the file or the
    SVG support is missing: a mark is not worth failing to open over.

    Parameters
    ----------
    path : pathlib.Path
        The SVG file.
    height : int, optional
        Height in pixels; the width follows the artwork's proportions.
    url : str, optional
        A page to open when the mark is clicked; none by default.

    Returns
    -------
    QLabel
    """
    label = LinkLabel(url)
    label.setAlignment(Qt.AlignLeft | Qt.AlignVCenter)
    try:
        from qtpy.QtSvg import QSvgRenderer

        renderer = QSvgRenderer(str(path))
        if not renderer.isValid():
            raise ValueError(f"{path.name} is not a usable SVG")
        size = renderer.defaultSize()
        width = max(1, round(height * size.width() / size.height()))
        pixmap = QPixmap(width, height)
        pixmap.fill(Qt.transparent)
        painter = QPainter(pixmap)
        renderer.render(painter)
        painter.end()
        label.setPixmap(pixmap)
    except (ImportError, ValueError, OSError):
        logger.debug("Could not draw %s", path.name)
    return label


def wrap_to(text: str, length: float, size: float) -> str:
    """Break ``text`` into lines that fit ``length``.

    With an average glyph at :data:`GLYPH_WIDTH` of the font size; at
    least :data:`MIN_LINE_CHARACTERS` per line, so a tiny axis does not
    stack the name a word per line.

    Parameters
    ----------
    text : str
        The label.
    length : float
        Room along the axis, in the unit of ``size``.
    size : float
        The font size.

    Returns
    -------
    str
    """
    characters = max(MIN_LINE_CHARACTERS, int(length / (GLYPH_WIDTH * size)))
    return "\n".join(textwrap.wrap(text, characters, break_on_hyphens=False))


def downloads_path(name: str) -> str:
    """Where a save dialog first offers to put ``name``: the downloads.

    A bare name would land in the working directory, which for an
    installed program is anywhere. The home folder if the system names no
    downloads folder.

    Parameters
    ----------
    name : str
        The file name to offer.

    Returns
    -------
    str
    """
    folder = QStandardPaths.writableLocation(QStandardPaths.DownloadLocation)
    return str(Path(folder or Path.home()) / name)


def theme_icon(path: Path, colour: str, size: int = ICON_SIZE) -> QIcon:
    """Render a line icon in one colour.

    The SVG strokes in ``currentColor``, which is replaced by ``colour``
    before rendering, so one file serves a light and a dark theme. Drawn
    at twice the size for sharp edges on a high-density display. An empty
    icon if the file or the SVG support is missing.

    Parameters
    ----------
    path : pathlib.Path
        The SVG file.
    colour : str
        Any colour Qt's SVG renderer reads, e.g. ``"#d1d2d4"``.
    size : int, optional
        Edge length in device-independent pixels.

    Returns
    -------
    QIcon
    """
    try:
        from qtpy.QtCore import QByteArray
        from qtpy.QtSvg import QSvgRenderer

        svg = path.read_text(encoding="utf-8").replace("currentColor", colour)
        renderer = QSvgRenderer(QByteArray(svg.encode("utf-8")))
        if not renderer.isValid():
            raise ValueError(f"{path.name} is not a usable SVG")
    except (ImportError, ValueError, OSError):
        logger.debug("Could not draw %s", path.name)
        return QIcon()
    pixmap = QPixmap(2 * size, 2 * size)
    pixmap.fill(Qt.transparent)
    painter = QPainter(pixmap)
    renderer.render(painter)
    painter.end()
    pixmap.setDevicePixelRatio(2)
    return QIcon(pixmap)


def slice_through(viewer, centre) -> None:
    """Move the shown slice onto a world point.

    Centring the camera is not enough: the plane on screen stays where it
    was, and a point a few centimetres away from it is simply not in that
    slice.

    Parameters
    ----------
    viewer : napari.Viewer
        The viewer to move.
    centre : sequence of float
        World coordinate to cut through.
    """
    try:
        for axis, value in enumerate(centre):
            viewer.dims.set_point(axis, float(value))
    except (AttributeError, IndexError, ValueError):
        logger.debug("Viewer cannot be moved to a slice")


def point_camera_at(viewer, centre) -> None:
    """Move the camera to a world point, in the order napari wants it.

    ``camera.center`` is read in the displayed axes' order, not in world
    axis order, so the same three numbers mean different places depending
    on which plane is shown.

    Parameters
    ----------
    viewer : napari.Viewer
        The viewer to move.
    centre : sequence of float
        World coordinate, one entry per world axis.
    """
    displayed = tuple(viewer.dims.displayed)
    ordered = [float(centre[axis]) for axis in displayed]
    while len(ordered) < 3:
        ordered.insert(0, 0.0)
    viewer.camera.center = tuple(ordered)


def canvas_size(viewer) -> tuple[float, float]:
    """Height and width of the canvas in pixels.

    napari keeps this on ``_canvas_size``, which the public-only proxy a
    dock widget sees refuses, so it is read off the Qt canvas the window
    already hands us elsewhere. Where neither is reachable, napari's own
    default is used: a box drawn from it is the wrong size rather than
    absent, and absent is harder to notice.

    Parameters
    ----------
    viewer : napari.Viewer

    Returns
    -------
    tuple of float
        Height and width, in that order, as napari counts them.
    """
    qt_viewer = getattr(viewer.window, "_qt_viewer", None)
    canvas = getattr(qt_viewer, "canvas", None)
    size = getattr(canvas, "size", None)
    if size is not None and len(tuple(size)) == 2:
        width, height = tuple(size)
        return float(height), float(width)
    logger.debug("Canvas size unknown; assuming napari's default")
    return DEFAULT_CANVAS


def viewbox_size(viewer) -> tuple[float, float]:
    """Height and width in pixels of one view, as the grid divides it."""
    height, width = canvas_size(viewer)
    grid = getattr(viewer, "grid", None)
    if grid is not None and getattr(grid, "enabled", False):
        try:
            rows, columns = grid.actual_shape(len(viewer.layers))
            height, width = height / max(rows, 1), width / max(columns, 1)
        except (AttributeError, TypeError, ValueError):
            logger.debug("Grid shape unknown; measuring the whole canvas")
    return height, width


def visible_world_size(viewer) -> tuple[float, float]:
    """Width and height of what one viewbox shows, in world units.

    The camera's zoom is canvas pixels per world unit, so the visible
    extent is the viewbox divided by it.

    Parameters
    ----------
    viewer : napari.Viewer

    Returns
    -------
    tuple of float
        Width and height along the displayed axes, horizontal first.
    """
    height, width = viewbox_size(viewer)
    zoom = float(getattr(viewer.camera, "zoom", 0.0) or 0.0)
    if zoom <= 0:
        return 0.0, 0.0
    return width / zoom, height / zoom


def zoom_to_box(viewer, width: float, height: float) -> None:
    """Zoom so that a region this wide and this tall fits the view.

    Computed from the canvas rather than by framing everything and
    scaling the result: the zoom is canvas pixels per world unit, so it
    is one division once the viewbox is known. Taking the smaller of the
    two fits both dimensions, which is why a region dragged out of a cut
    is never cropped by the window's proportions - the view shows that
    much and whatever the shape of the window adds.

    Parameters
    ----------
    viewer : napari.Viewer
        The viewer to zoom.
    width, height : float
        Extent in world units along the displayed axes.
    """
    if width <= 0 or height <= 0:
        return
    pixels_down, pixels_across = viewbox_size(viewer)
    viewer.camera.zoom = ZOOM_MARGIN * min(pixels_across / width, pixels_down / height)


def _layer_description(viewer, role: str) -> str:
    """What is loaded for ``role``, as its layer title names it; "" if none."""
    layer = find_layer(viewer, role)
    if layer is None:
        return ""
    return layer.name.partition(": ")[2] or layer.name


def layer_title(role: str, description: str = "") -> str:
    """Name a layer after its role and what was actually loaded."""
    title = LAYER_TITLES[role]
    return f"{title}: {description}" if description else title


def layer_colormap(viewer, role: str, fallback: str = "gray") -> str:
    """The matplotlib name of a role's colormap, for drawing it in a panel.

    napari and matplotlib share the common names (gray, gray_r, magma,
    viridis, ...); a napari-only colormap falls back to ``fallback``.
    """
    from matplotlib import colormaps

    layer = find_layer(viewer, role)
    name = getattr(getattr(layer, "colormap", None), "name", None)
    return name if name in colormaps else fallback


def role_of(name: str) -> str | None:
    """Return the role a layer name stands for, or None if it is ours."""
    for role, title in LAYER_TITLES.items():
        if name == title or name.startswith(f"{title}:"):
            return role
    return None


def find_layer(viewer, role: str):
    """Return the layer holding ``role``, whatever its description says.

    There is one layer per role, so matching the title prefix identifies it
    without the caller needing to know which volume was loaded.
    """
    prefix = LAYER_TITLES[role]
    for layer in viewer.layers:
        if layer.name == prefix or layer.name.startswith(f"{prefix}:"):
            return layer
    return None


NIFTI_FILTER = "Images (*.nii *.nii.gz)"

"""Upper bound for the contrast slider.

At 1.0 the lower limit would equal the upper one and napari rejects the
pair as not monotonically increasing.
"""

FALLBACK_COLORS = ("#23242b", "#f0f1f2")

IMAGE_BACKGROUND = "#000000"
"""Slice panels sit on black whatever the theme, so the cuts read as one
continuous field rather than six tiles with seams between them."""

IMAGE_FOREGROUND = "#f0f1f2"
"""Labels drawn over that black."""

DEFAULT_CANVAS = (600.0, 800.0)
"""Height and width napari assumes when it has no canvas of its own."""

FOV_DELAY_MS = 60
"""How long to let a pan or zoom settle before redrawing its box."""

MARKING_COLOR = "#ffd400"
"""Colour of the boxes drawn over the cuts. Yellow, not white: BigBrain's
background is white, and a white line on it is not a line."""

MESSAGE_POSITION = "top_center"
"""Where a message sits on the canvas. napari offers no true centre, and
the bottom right is where its own warnings pile up."""

MESSAGE_SIZE = 18
"""Font size of that message, in points."""

WORLD_UNITS = ("mm", "mm", "mm")

DISPLAY_ROLES = {"BIGBRAIN": "histology", "5M": "5m"}
"""Layer role -> its section in resources/display.yaml."""
ROLE_FOLDERS = {"BIGBRAIN": HISTOLOGY_PREFIX, "5M": DATA_PROXY_PREFIX}
"""Layer role -> the bucket folder its maps, and their index, are in."""
"""The unit the affines are in. napari assumes pixels unless a layer
says otherwise, and its scale bar then counts pixels."""

DRAG_MIN_VOXELS = 3.0
"""Below this a drag counts as a click: a rectangle two voxels wide is a
slipped hand, and zooming to it would land somewhere unrecognisable."""

ROW_MARK_WIDTH = 0.012
"""Width of a row's colour bar, as a fraction of the figure's width."""

PLANE_COLORS = {"sagittal": "#ff5a4a", "coronal": "#55d47a", "axial": "#5aa9ff"}
"""One colour per plane, in the order of the axis each one fixes. Red,
green and blue for the first, second and third axis, as anatomical axes
are usually drawn."""

FIGURE_FILTER = "PNG (*.png);;PDF (*.pdf);;SVG (*.svg)"

TABLE_FILTER = "CSV table (*.csv);;TSV table (*.tsv)"
"""Offered beside the figure formats where a panel has a table to give."""

TABLE_DELIMITERS = {".csv": ",", ".tsv": "\t"}

FIGURE_DPI = 200
"""Enough for a figure in a talk without producing huge files."""
"""Background and text colour used when the viewer exposes no theme."""

PLANES = {
    "Axial": (2, 1, 0),
    "Coronal": (1, 2, 0),
    "Sagittal": (0, 2, 1),
}
"""Axis order per plane, for canonical (RAS) data.

Axis 0 runs left to right, 1 posterior to anterior, 2 inferior to superior.
napari draws order[-2] vertically and order[-1] horizontally, so each entry
puts the anatomically upward axis on the vertical and leaves left on the
left - the neurological convention of siibra-explorer.
"""

CANONICAL_ORIENTATION = ("towards", "up", "right")
"""Camera orientation. napari's default points the vertical axis down,
which turns every brain upside down. This only changes the view: the data
and its affine are untouched."""

LOCAL_PREFIX = "file://"
"""Marks a dropdown entry that points at a local file, not a bucket object."""

MASK_FILL = (1.0, 0.25, 0.2, 0.35)
"""Colour of the ROI's interior: visible, but the tissue stays readable."""

MASK_EDGE = (1.0, 0.25, 0.2, 1.0)
"""Colour of its boundary, opaque so the extent is unambiguous."""

MASK_OVERLAY = "Region of interest (overlay)"
ROIFILE_OVERLAY = "ROI from file (overlay)"
DRAWN_OVERLAY = "Drawn ROI (overlay)"
"""Second-cell copies of the other two kinds of region in the grid."""
MASK_LABEL_LIMIT = 2
"""How many distinct values a region file may hold: in and out, no more."""
ACCENT = "#2a78d6"
"""The blue that marks a choice in force: a chosen toggle, a filter that
holds something back. 4.6:1 against white."""

TOGGLE_STYLE = f"""
QToolButton {{ border: 1px solid palette(mid); border-radius: 3px; padding: 2px 6px; }}
QToolButton:checked {{
    background-color: {ACCENT};
    color: white;
    border-color: {ACCENT};
}}
"""
"""A row of toggles whose chosen one is filled blue, as macOS draws a
checked push button; a checked tool button is only a shade darker there.
A fixed blue: Qt 5 on macOS has no accent role (Highlight is the pale
text selection), and napari's light theme marks in a blue too pale for
white text."""


PAINT_DELAY_MS = 300
"""Quiet time after a brush stroke before the region is analysed again."""
"""Second mask layer, so the grid can pair one with each volume."""

ATLAS_TITLE = "Atlas"
"""Prefix of the layer holding the parcellation the Regions panel walks.
Not a role: no analysis reads it, so adding it recomputes nothing."""
ATLAS_OVERLAY = "Atlas (overlay)"
"""Second atlas layer, for the grid, like :data:`MASK_OVERLAY`."""
HIGHLIGHT_COLOR = "#00e5ff"
"""The area under the mouse in the Regions plot. Cyan stands apart from
the red region of interest and from both gray_r and magma."""
HOVER_PIXELS = 8
"""How close the mouse must come to a point in the plot to pick it."""

WAITING_TEXT = "Load BIGBRAIN and 5M, then pick an area."

VOLUMES_TEXT = "Load BIGBRAIN and 5M layers first."
"""What a panel says when it can manage without a region."""
"""Shown by a panel that has nothing to compute from yet."""

SMALLEST_NORMAL = 1e-308
"""Roughly the smallest normal double; below it scipy returns a flat zero."""


SETUP_SCHEMA = "big5-napari/setup"
"""Identifies a saved setup, so a stray JSON file is not mistaken for one."""

SETUP_VERSION = 2
"""Raised when a change makes an older file unreadable."""

SETUP_FILTER = "Setup (*.json)"

RENAMED_TABS = {
    "Ortho": "Across atlas",
    "Navigation": "Across atlas",
    "Regions": "Across atlas",
    "Areas": "Across atlas",
    "Area analysis": "Across atlas",
    "ROI": "Within region of interest",
    "Region of interest": "Within region of interest",
}
"""Tab names of earlier setup files -> today's. Navigation is no longer a
tab; a setup that showed it opens on the analysis across the atlas."""
"""Tab names older setup files may carry."""


PANEL_MARGINS = (2, 2, 2, 2)
"""Inner margins of an analysis panel; the tab already frames it."""

SECTION_MARGINS = (0, 10, 0, 4)
"""Around a section: room above its heading, none at the sides."""

SECTION_TITLE_SCALE = 1.15
"""A section's title against the panel's text, so it outranks the tabs."""

GROUP_SPACING = 3
"""Gap between rows inside a group."""

SHARED_GAP = 12

PLOT_MIN_HEIGHT = 220
"""Least height of the across-atlas scatter plot, in pixels."""

OVERLAY_SLIDER_MIN = 60
"""Narrowest the fade slider on the main view gets, in pixels."""

PATCH_SPACING = 6
"""Gap between the overlay toggle and its fade, in pixels."""

PATCH_COLOUR = "rgba(110, 110, 110, 110)"
"""Translucent grey under the switches on the main view."""

GLYPH_WIDTH = 0.6
"""Average glyph width of the plot font, as a fraction of its size."""

MIN_LINE_CHARACTERS = 16
"""Fewest characters :func:`wrap_to` puts on a line."""

COLORBAR_SIZE = (8, 90)
"""Width and length of a volume's colour bar in the main view, in pixels."""

COLORBAR_FONT_SIZE = 8
"""Point size of the colour bar's tick labels."""

NAV_TOGGLE_INSET = 4
"""Distance of the 5M toggle from the cuts' bottom left corner, in pixels."""

CANVAS_INSET = 8
"""Distance of the switches on the main view from its edges, in pixels."""

NAV_MAX_HEIGHT = 140
"""Tallest the navigation's three cuts get, in pixels."""

PLANE_SHORT = {"Axial": "Ax", "Coronal": "Cor", "Sagittal": "Sag"}
"""Labels of the main view's plane toggles; their tooltips say it in full."""
"""Space between the controls above the analysis tabs and the tabs."""
LABEL_WIDTH = 74
"""Width of every row label in the Data group. Fixed, not a minimum:
a minimum lets the longest label widen its own row, and then the
controls beside them start at different places, which is the whole thing
a label column is for."""

ZOOM_MARGIN = 0.9
"""Fraction of the canvas the region fills when zoomed to."""

MIN_SHARED_EXTENT = 0.5
"""How much of the smaller volume must sit inside the other before the
two count as the same space."""

BLEND_STEPS = 100
"""Slider resolution of the cross-fade between the two volumes."""

GRID_SHAPE = (-1, 1)
"""Grid rows and columns: as many rows as needed, always one column."""

PANEL_WIDTH = 300
COMBO_MIN_CHARS = 8
"""Characters a dropdown keeps when two share a row in a narrow dock."""
"""Width the dock opens at, about napari's own side panel. A starting
point, not a limit: the splitter still moves."""

LOAD_FILE_LABEL = "Load from file..."
"""Last entry in the BigBrain and 5M dropdowns."""

LOAD_FILE_ENTRY = "<file dialog>"
"""Its data, distinct from any bucket object name or local path."""


REGION_PREFIX = "Area "
"""Two thirds of Julich-Brain's region names open with this."""


def region_label(name: str) -> str:
    """Shorten a region name for the dropdown.

    The prefix carries no information when every second entry has it, and
    it costs the width that tells "Area hOc3v (LingG)" from "Area hOc4v
    (LingG)". Only the label is shortened: the full name travels with the
    item as its data, because that is what siibra is asked for.

    Parameters
    ----------
    name : str
        Region name as the parcellation gives it.

    Returns
    -------
    str
        The name without a leading "Area ", if anything would be left.
    """
    if name.lower().startswith(REGION_PREFIX.lower()):
        shortened = name[len(REGION_PREFIX) :]
        if shortened:
            return shortened
    return name


def format_p_value(p: float) -> str:
    """Render a p-value as a complete term, including its relation.

    Over a million voxels the true p-value routinely falls below what a
    double can hold, and scipy then returns ``0.0``. Printing "p = 0" claims
    an exact zero that was never computed, so underflow is reported as a
    bound instead. The relation is part of the result because it differs
    between the two cases.

    Parameters
    ----------
    p : float
        The p-value to render.

    Returns
    -------
    str
        Either ``"p < 1e-308"`` or ``"p = <value>"``.
    """
    if p == 0:
        return f"p < {SMALLEST_NORMAL:g}"
    return f"p = {p:.3g}"


class StatusLabel(QLabel):
    """A label that takes no room when silent and no width when wordy.

    It is empty most of the time, and a blank line is a line the plots do
    not get. When it does have something to say it shares a row with the
    EBRAINS mark, where there is no width to spare, so the text is cut to
    fit rather than pushing the panel wider. :meth:`text` still returns
    what was set, not what is drawn.
    """

    def __init__(self, text: str = "") -> None:
        super().__init__(text)
        self._full = text
        self.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        self.setVisible(bool(text))

    def text(self) -> str:
        """What was set, whatever is on screen."""
        return self._full

    def setText(self, text: str) -> None:
        self._full = text
        self._draw_elided()
        self.setVisible(bool(text))

    def resizeEvent(self, event) -> None:  # noqa: N802 (Qt naming)
        super().resizeEvent(event)
        self._draw_elided()

    def _draw_elided(self) -> None:
        metrics = QFontMetrics(self.font())
        super().setText(
            metrics.elidedText(self._full, Qt.ElideRight, max(self.width(), 1))
        )


class Section(QWidget):
    """A titled stretch of the panel: a heading with a rule, then its rows.

    A rule rather than a frame. Frames cost width at both sides and,
    nested around the analysis tabs, made the tabs the strongest shape in
    the panel; a heading on its own line does not compete with them.

    Parameters
    ----------
    title : str
        Shown as the heading.
    *rows : QWidget or QLayout
        Put under the heading in order.
    beside_title : sequence of QWidget, optional
        Small controls right after the title, before the rule.
    after_rule : sequence of QWidget, optional
        Controls at the right end of the heading, after the rule.
    """

    def __init__(
        self, title: str, *rows, beside_title: tuple = (), after_rule: tuple = ()
    ) -> None:
        super().__init__()
        self._title = title
        heading = QLabel(title)
        font = heading.font()
        font.setBold(True)
        font.setPointSizeF(font.pointSizeF() * SECTION_TITLE_SCALE)
        heading.setFont(font)
        rule = QFrame()
        rule.setFixedHeight(1)
        rule.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        rule.setStyleSheet("background-color: palette(mid);")
        row = QHBoxLayout()
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(8)
        row.addWidget(heading)
        for widget in beside_title:
            row.addWidget(widget)
        row.addWidget(rule, 1, Qt.AlignVCenter)
        for widget in after_rule:
            row.addWidget(widget)
        self.header = QWidget()
        self.header.setLayout(row)

        layout = QVBoxLayout()
        layout.setContentsMargins(*SECTION_MARGINS)
        layout.setSpacing(GROUP_SPACING)
        layout.addWidget(self.header)
        for row in rows:
            if isinstance(row, QWidget):
                layout.addWidget(row)
            else:
                layout.addLayout(row)
        self.setLayout(layout)

    def title(self) -> str:
        """The heading, as given."""
        return self._title


class AnalysisPanel(QWidget):
    """Shared scaffolding for the comparison panels.

    Subclasses declare their labels and figure size, then implement
    :meth:`analyze`, :meth:`summarize` and :meth:`plot`.
    """

    title = "Result"
    busy_subject = "plot"
    """What :meth:`show_busy` says is being updated."""
    figsize = (4, 4)
    dark_canvas = False
    needs_mask = True
    """Whether the panel is meaningless without a region of interest."""
    """Panels showing slices override this: images belong on black."""
    controls_above = False
    """Settings first: :meth:`extra_controls` above the plot, the caption
    and the save button below it, so the panel reads from what is chosen
    to what came out."""
    figure_layout = "constrained"
    """Keeps axis labels inside a narrow docked canvas. A panel that wants
    to control its own margins has to switch it off: the engine silently
    discards subplots_adjust."""

    def __init__(self, viewer) -> None:
        super().__init__()
        self.viewer = viewer

        self.result_label = QLabel(WAITING_TEXT)

        self.fig = Figure(figsize=self.figsize, layout=self.figure_layout)
        self.canvas = FigureCanvas(self.fig)
        # A canvas asks for its figure's size in pixels, which for the
        # nine-inch panels is most of a screen and would drag the whole
        # dock that wide. The figure size still sets the saved aspect; on
        # screen the canvas takes whatever room the dock has.
        self.canvas.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Expanding)
        self.result = None

        # An icon, like the other seldom-used actions: the row is narrow.
        self.save_button = QToolButton()
        self.save_button.setAutoRaise(True)
        self.save_button.setIconSize(QSize(ICON_SIZE, ICON_SIZE))
        self.save_button.setToolTip(
            "Save figure... - write this plot to a PNG, PDF or SVG"
        )
        self.save_button.setEnabled(False)
        self.save_button.clicked.connect(self.save_figure)

        # The caption and the button share a row: two rows of chrome
        # above a plot in a narrow dock is one too many.
        top = QHBoxLayout()
        top.addWidget(self.result_label, 1)
        top.addWidget(self.save_button)
        self.caption_row = top
        """The caption and the save button; a panel may add buttons to it."""

        layout = QVBoxLayout()
        layout.setContentsMargins(*PANEL_MARGINS)
        layout.setSpacing(GROUP_SPACING)
        extra = self.extra_controls()
        if self.controls_above:
            if extra is not None:
                layout.addLayout(extra)
            layout.addWidget(self.canvas, 1)
            layout.addLayout(top)
        else:
            layout.addLayout(top)
            layout.addWidget(self.canvas, 1)
            if extra is not None:
                layout.addLayout(extra)
        self.setLayout(layout)

        self._computed_for = None
        self.grid_affine = np.eye(4)

        self.show_placeholder(WAITING_TEXT)
        self.connect_layers()

    def connect_layers(self) -> None:
        """Recompute whenever the layer list changes, if currently visible."""
        events = getattr(self.viewer.layers, "events", None)
        if events is None:
            return
        for name in ("inserted", "removed", "changed"):
            emitter = getattr(events, name, None)
            if emitter is not None:
                emitter.connect(self._on_layers_changed)

    def _on_layers_changed(self, event=None) -> None:
        """Recompute, unless the event concerns a layer we do not read.

        Without this filter any layer the user adds alongside the three
        would retrigger every panel, including the expensive one.
        """
        name = getattr(getattr(event, "value", None), "name", None)
        if name is not None and role_of(name) is None:
            return
        # isHidden(), not isVisible(): the latter is also False whenever a
        # parent is hidden or no event loop has run yet, which would silently
        # disable the whole mechanism. What matters is whether the user has
        # this panel expanded.
        if not self.isHidden():
            self.compute()

    def theme_colors(self) -> tuple[str, str]:
        """Return the panel's background and text colour as hex."""
        if self.dark_canvas:
            return IMAGE_BACKGROUND, IMAGE_FOREGROUND
        try:
            theme = get_theme(self.viewer.theme)
        except (AttributeError, KeyError, ValueError):
            return FALLBACK_COLORS
        return theme.background.as_hex(), theme.text.as_hex()

    def show_placeholder(self, message: str) -> None:
        """Fill the empty canvas with ``message`` instead of a blank sheet."""
        background, text = self.theme_colors()
        self.fig.clear()
        self.fig.patch.set_facecolor(background)
        ax = self.fig.add_subplot(111)
        ax.set_facecolor(background)
        ax.axis("off")
        ax.text(
            0.5,
            0.5,
            message,
            transform=ax.transAxes,
            ha="center",
            va="center",
            color=text,
            fontsize=9,
            wrap=True,
        )
        self.canvas.draw_idle()

    def apply_theme(self) -> None:
        """Recolour the rendered figure to match the viewer theme."""
        background, text = self.theme_colors()
        self.paint_buttons(text)
        self.fig.patch.set_facecolor(background)
        for ax in self.fig.axes:
            ax.set_facecolor(background)
            ax.tick_params(colors=text, labelsize=8)
            ax.xaxis.label.set_color(text)
            ax.yaxis.label.set_color(text)
            ax.title.set_color(text)
            for spine in ax.spines.values():
                spine.set_color(text)
            for annotation in ax.texts:
                annotation.set_color(text)
            legend = ax.get_legend()
            if legend is not None:
                legend.get_frame().set_facecolor(background)
                legend.get_frame().set_edgecolor(text)
                for entry in legend.get_texts():
                    entry.set_color(text)
                legend.get_title().set_color(text)

    def label_axes(self, ax) -> None:
        """Put :meth:`axis_labels` on ``ax``, broken to fit its sides.

        A volume's full name is longer than a narrow dock. The breaks are
        explicit newlines, not matplotlib's ``wrap``: the layout engine
        measures those, and a wrapped label ran into what lies below.
        """
        figure_width, figure_height = self.fig.get_size_inches()
        box = ax.get_position()
        size = ax.xaxis.label.get_size() / 72  # points to inches
        x_label, y_label = self.axis_labels()
        ax.set_xlabel(wrap_to(x_label, box.width * figure_width, size))
        ax.set_ylabel(wrap_to(y_label, box.height * figure_height, size))

    def axis_labels(self) -> tuple[str, str]:
        """The two volumes as their layers are named, e.g. "5M: FA".

        So the plot says what it compares, and shows at once whether it
        followed a change of data. The bare role title while nothing is
        loaded for it.
        """
        labels = []
        for role in self.roles()[:2]:
            layer = find_layer(self.viewer, role)
            labels.append(layer.name if layer is not None else LAYER_TITLES[role])
        return labels[0], labels[1]

    def paint_buttons(self, colour: str) -> None:
        """Draw the panel's icon buttons in the theme's text colour."""
        self.save_button.setIcon(theme_icon(EXPORT_ICON, colour))

    def figure_name(self) -> str:
        """Default file name offered when saving this panel."""
        return f"{self.title.lower().replace(' ', '_')}.png"

    def save_figure(self) -> None:
        """Write the rendered panel, or the numbers behind it, to a file.

        One button for both: the file type chosen in the dialog decides.
        CSV and TSV are offered where the panel has a :meth:`table`.
        """
        filters = FIGURE_FILTER
        if self.table() is not None:
            filters = f"{filters};;{TABLE_FILTER}"
        path, chosen = QFileDialog.getSaveFileName(
            self, f"Save {self.title}", downloads_path(self.figure_name()), filters
        )
        if not path:
            return
        path = Path(path)
        # A name typed without the chosen filter's extension gets it.
        wanted = chosen.rpartition("*")[2].rstrip(")")
        if wanted and path.suffix.lower() != wanted:
            if path.suffix.lower() not in (*TABLE_DELIMITERS, ".png", ".pdf", ".svg"):
                path = path.with_name(path.name + wanted)
        if path.suffix.lower() in TABLE_DELIMITERS:
            self.write_table(path)
        else:
            self.write_figure(path)
        notifications.show_info(f"Saved {path.name}")

    def table(self) -> tuple[list[str], list[list]] | None:
        """The numbers behind the plot: a header and rows, or None.

        None by default and while there is no result.
        """
        return None

    def write_table(self, path) -> None:
        """Write :meth:`table` as CSV or TSV, chosen by the file's suffix."""
        import csv

        header, rows = self.table()
        delimiter = TABLE_DELIMITERS[Path(path).suffix.lower()]
        with open(path, "w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle, delimiter=delimiter)
            writer.writerow(header)
            writer.writerows(rows)

    def write_figure(self, path) -> None:
        """Write the figure as it is drawn; a panel may add to it first.

        ``facecolor`` has to be passed explicitly: matplotlib saves on white
        by default, which would drop the black the slices are drawn against.
        """
        self.fig.savefig(path, dpi=FIGURE_DPI, facecolor=self.fig.get_facecolor())

    def volumes(self):
        """Return the BIGBRAIN, 5M and MASK arrays.

        A panel that does not need a region gets an empty mask instead of
        an error, so it has something to show while one is being chosen.

        Raises
        ------
        ValueError
            If a layer it cannot manage without is missing.
        """
        layers = [find_layer(self.viewer, role) for role in self.roles()]
        if any(layer is None for layer in layers[:2]):
            raise ValueError(WAITING_TEXT if self.needs_mask else VOLUMES_TEXT)
        if layers[2] is None:
            if self.needs_mask:
                raise ValueError(self.waiting_text())
            layers[2] = None
        images = [
            nib.Nifti1Image(
                np.asarray(layer.data), np.asarray(layer.affine.affine_matrix)
            )
            for layer in layers
            if layer is not None
        ]
        if layers[2] is None:
            # Nothing marked rather than everything: an empty mask leaves
            # the cuts unannotated and puts them through the middle of the
            # volume, which is where one looks first anyway.
            images.append(
                nib.Nifti1Image(
                    np.zeros(images[0].shape, dtype=np.uint8), images[0].affine
                )
            )
        # The layers keep their own resolution on screen; only the numbers
        # are computed on a shared grid. The mask is index 2 and must not be
        # interpolated.
        #
        # The grid's own geometry is kept: a panel that lets one point at a
        # voxel has to say where in the world that voxel is.
        self.grid_affine = np.asarray(core.reference_image(images).affine)
        return core.align_volumes(images, nearest=(2,))

    def show_busy(self) -> None:
        """Say what is being computed before the slow part starts.

        Resampling onto a shared grid takes long enough that switching
        tabs looks like a click that did not register. ``repaint`` draws
        this widget there and then; processing events instead would let
        the switch that got us here run again.
        """
        message = f"Updating the {self.busy_subject}..."
        self.result_label.setText(message)
        self.show_placeholder(message)
        self.result_label.repaint()
        self.canvas.repaint()

    def data_signature(self) -> tuple:
        """What the result depends on, as something comparable.

        Which three volumes, how big, where in the world, and which array
        object holds them. The array identity catches data replaced in
        place, which a name cannot.

        What it would miss: a different volume loaded under the same name,
        onto the same grid, into an array that happens to land at the
        address the previous one was freed from. Hashing the voxels on
        every tab change would be the alternative, and that is the cost
        this exists to avoid.

        Returns
        -------
        tuple
            One entry per role, ``None`` where a layer is missing.
        """
        return tuple(self.layer_signature(role) for role in self.roles())

    def layer_signature(self, role: str):
        """One role's part of :meth:`data_signature`, None if it is missing."""
        layer = find_layer(self.viewer, role)
        if layer is None:
            return None
        return (
            layer.name,
            id(layer.data),
            tuple(np.shape(layer.data)),
            np.asarray(layer.affine.affine_matrix).tobytes(),
        )

    def compute(self, force: bool = False) -> None:
        """Run the analysis and render it, reporting failures in the label.

        Nothing is recomputed for data that has not changed: switching
        between tabs costs nothing the second time round, while loading a
        volume or choosing another area invalidates the panels reading it.

        The outcome is kept in :attr:`result`, or ``None`` if it failed.

        Parameters
        ----------
        force : bool, optional
            Recompute even if the inputs are unchanged.
        """
        signature = self.data_signature()
        if not force and self.result is not None and signature == self._computed_for:
            return
        self.show_busy()
        try:
            self.result = self.analyze(*self.volumes())
        except ValueError as error:
            self.result = None
            self._computed_for = None
            self.result_label.setText(str(error))
            self.show_placeholder(str(error))
            self.save_button.setEnabled(False)
            return

        self._computed_for = signature
        self.result_label.setText(self.summarize(self.result))
        self.fig.clear()
        self.plot(self.result)
        self.apply_theme()
        self.canvas.draw()
        self.save_button.setEnabled(True)

    def extra_controls(self):
        """Controls a panel adds under its canvas, or None for most of them."""
        return None

    def roles(self) -> tuple[str, str, str]:
        """The two volumes and the region this panel reads, by role."""
        return LAYERS

    def waiting_text(self) -> str:
        """What to do when the region is missing."""
        return WAITING_TEXT

    def analyze(self, bigbrain, m5, mask):
        raise NotImplementedError

    def summarize(self, result) -> str:
        raise NotImplementedError

    def plot(self, result) -> None:
        raise NotImplementedError


class RoiWidget(AnalysisPanel):
    """Voxel by voxel, inside the region of interest.

    The joint distribution of the two volumes, with each one's own
    distribution along its axis. The shape is the finding: a diagonal
    ridge means one volume tracks the other, two blobs mean the area
    holds two kinds of tissue, a horizontal smear means the 5M map says
    nothing about the histology there.

    Descriptive only. Neighbouring voxels are the same tissue seen
    several times, so a p-value over thousands of them is always tiny
    and says nothing; the test belongs to Across atlas, where the null model
    keeps the spatial autocorrelation.
    """

    title = "Within region of interest"
    figsize = (5, 5)
    controls_above = True
    SOURCES = {"Area": "MASK", "File": "ROIFILE", "Drawn": "DRAWN"}
    """Where the region comes from -> the role of the layer holding it."""
    WAITING = {
        "Area": WAITING_TEXT,
        "File": "Open a region file: a NIfTI of zeros and ones.",
        "Drawn": "Press Draw, then paint the region in the viewer.",
    }

    def __init__(self, viewer, browser=None) -> None:
        super().__init__(viewer)
        self.browser = browser
        # One analysis after a stroke, not one per brush dab.
        self._paint_timer = QTimer(self)
        self._paint_timer.setSingleShot(True)
        self._paint_timer.setInterval(PAINT_DELAY_MS)
        self._paint_timer.timeout.connect(self._on_painted)
        # The controls were built by the base class, before the browser
        # was known; whether they can act depends on it.
        self._sync_source_controls()
        # Save at the right end of the controls, as in Across atlas.
        self.caption_row.removeWidget(self.save_button)
        self.source_row.addWidget(self.save_button)
        self.paint_buttons(self.theme_colors()[1])

    def extra_controls(self):
        """Where the region comes from, and what that source needs."""
        self.source_buttons: dict[str, QToolButton] = {}
        self._source_group = QButtonGroup(self)
        self._source_group.setExclusive(True)
        toggles = QHBoxLayout()
        toggles.setSpacing(0)
        for source, tip in (
            ("Area", "Region of interest: the area picked above or in Across atlas"),
            ("File", "Region of interest: a mask from a NIfTI file"),
            ("Drawn", "Region of interest: a region painted in the viewer"),
        ):
            button = QToolButton()
            button.setText(source)
            button.setCheckable(True)
            button.setToolTip(tip)
            fit_toggle(button)
            self._source_group.addButton(button)
            self.source_buttons[source] = button
            toggles.addWidget(button)
        self.source_buttons["Area"].setChecked(True)
        self._source_group.buttonClicked.connect(self._on_source_chosen)

        # Tool buttons, as the toggles: macOS push buttons are wide enough
        # to squeeze the toggles to an ellipsis at the dock's width.
        self.open_button = QToolButton()
        self.open_button.setText("Open...")
        self.open_button.setToolTip("Read the region from a NIfTI mask")
        self.open_button.clicked.connect(self.open_file)
        self.draw_button = QToolButton()
        self.draw_button.setText("Draw")
        self.draw_button.setToolTip(
            "Paint the region in the viewer: brush on the drawn layer"
        )
        self.draw_button.clicked.connect(self.start_drawing)
        self.clear_button = QToolButton()
        self.clear_button.setText("Clear")
        self.clear_button.setToolTip("Erase the painted region")
        self.clear_button.clicked.connect(self.clear_drawing)

        # No "Source" label: the row has no width to spare at the dock's
        # narrowest, and the toggles name the sources themselves.
        row = QHBoxLayout()
        row.addLayout(toggles)
        row.addStretch(1)
        for button in (self.open_button, self.draw_button, self.clear_button):
            row.addWidget(button)
        self.source_row = row
        self._sync_source_controls()
        return row

    def source(self) -> str:
        """Where the region comes from, one of :attr:`SOURCES`."""
        for source, button in self.source_buttons.items():
            if button.isChecked():
                return source
        return "Area"

    def set_source(self, source: str) -> None:
        """Take the region from ``source``; unknown names are ignored."""
        if source in self.source_buttons:
            self.source_buttons[source].setChecked(True)
            self._on_source_chosen()

    def roles(self) -> tuple[str, str, str]:
        return ("BIGBRAIN", "5M", self.SOURCES[self.source()])

    def waiting_text(self) -> str:
        return self.WAITING[self.source()]

    def _sync_source_controls(self) -> None:
        source = self.source()
        self.open_button.setVisible(source == "File")
        self.draw_button.setVisible(source == "Drawn")
        self.clear_button.setVisible(source == "Drawn")
        for button in (self.open_button, self.draw_button, self.clear_button):
            button.setEnabled(getattr(self, "browser", None) is not None)

    def _on_source_chosen(self, *_args) -> None:
        self._sync_source_controls()
        if not self.isHidden() or self.browser is None:
            self.compute(force=True)

    def open_file(self) -> None:
        """Ask for a mask file and make it the region."""
        path, _ = QFileDialog.getOpenFileName(
            self, "Open a region of interest", "", NIFTI_FILTER
        )
        if not path or self.browser is None:
            return
        self.browser.run_task(
            LocalNiftiSource(path).fetch,
            "Loading the region...",
            lambda image: self.browser.show_roi_file(image, Path(path).name),
            "Failed to load the region",
        )

    def start_drawing(self) -> None:
        if self.browser is not None:
            self.browser.start_drawing()

    def clear_drawing(self) -> None:
        if self.browser is not None:
            self.browser.clear_drawing()

    def painted(self) -> None:
        """A stroke landed: analyse again once the brush rests."""
        self._paint_timer.start()

    def _on_painted(self) -> None:
        # The array is painted in place, so its signature cannot tell.
        if not self.isHidden() and self.source() == "Drawn":
            self.compute(force=True)

    def analyze(self, bigbrain, m5, mask):
        # A fresh drawing is empty: say what to do, not that it is empty.
        if self.source() == "Drawn" and not np.asarray(mask).any():
            raise ValueError(self.waiting_text())
        layer = find_layer(self.viewer, self.roles()[2])
        name = ""
        if layer is not None:
            name = layer.name.partition(": ")[2] or layer.name
        return {
            "name": name,
            "correlation": core.correlation(bigbrain, m5, mask),
            "joint": core.joint_histogram(bigbrain, m5, mask),
        }

    def table(self) -> tuple[list[str], list[list]] | None:
        """One row per voxel of the region: its histology and 5M value."""
        result = self.result
        if not result:
            return None
        correlation = result["correlation"]
        rows = [
            [float(a), float(b)]
            for a, b in zip(correlation.a, correlation.b, strict=True)
        ]
        return ["histology", "5m"], rows

    def summarize(self, result) -> str:
        correlation, joint = result["correlation"], result["joint"]
        return (
            f"{result['name']}: {correlation.a.size} voxels, "
            f"r = {correlation.r:.3f}, rho = {correlation.rho:.3f}, "
            f"NMI = {joint.normalized:.3f}"
        )

    def plot(self, result) -> None:
        joint = result["joint"]
        _, text = self.theme_colors()
        grid = self.fig.add_gridspec(
            2, 2, width_ratios=(4, 1), height_ratios=(1, 4), wspace=0.05, hspace=0.05
        )
        ax = self.fig.add_subplot(grid[1, 0])
        top = self.fig.add_subplot(grid[0, 0], sharex=ax)
        side = self.fig.add_subplot(grid[1, 1], sharey=ax)
        # Counts span orders of magnitude between the dense ridge and the
        # tails; on a linear scale everything but the ridge reads as empty.
        ax.imshow(
            np.log1p(joint.histogram).T,
            origin="lower",
            aspect="auto",
            cmap="magma",
            extent=(
                joint.edges_a[0],
                joint.edges_a[-1],
                joint.edges_b[0],
                joint.edges_b[-1],
            ),
        )
        self.label_axes(ax)
        # Each volume's own distribution in the region, in ink: they
        # belong to the axis, not to a series.
        top.stairs(joint.histogram.sum(axis=1), joint.edges_a, color=text, fill=True,
                   alpha=0.5)  # fmt: skip
        side.stairs(joint.histogram.sum(axis=0), joint.edges_b, color=text, fill=True,
                    alpha=0.5, orientation="horizontal")  # fmt: skip
        for marginal in (top, side):
            marginal.set_axis_off()
        top.set_title(f"{result['name']}, voxels (log count)", fontsize=9)


LAMINAR_COLORS = {
    "light": ("#D55E00", "#E69F00", "#009E73", "#0072B2"),
    "dark": ("#D55E00", "#F0E442", "#009E73", "#56B4E9"),
}
"""One colour per class in :data:`LAMINAR_ORDER`, from Okabe & Ito's
palette for colour-vision deficiency: vermillion, orange or yellow, green,
blue. Warm to cool follows agranular to koniocortex, so the order still
shows. Checked all-pairs against napari's surfaces (#ebe7e6, #23242b):
worst pair Delta E 11 under deuteranopia, 15.6 with normal vision. On the
light surface orange is faint (1.8:1); the legend and the filter menu
name every colour."""

UNTYPED_COLOR = "#8a8a85"
"""Neutral grey for areas off the granularity scale or not in the table."""
UNTYPED_CATEGORY = "not isocortex / untyped"
"""The category of areas off the laminar scale or not in the table."""
UNASSIGNED_CATEGORY = "mixed / no network"
"""The category of areas no single network holds."""
NO_AREA = "<no area>"
"""The area list's entry for no selection."""

NETWORK_COLORS = {"light": "#6250d6", "dark": "#9085e9"}
"""The one network shown, against grey for the rest. Seven networks at once
cannot be told apart in a scatter; one against the others can. Checked
against UNTYPED_COLOR on napari's surfaces, colour-blind vision included."""

BY_TYPE = "Cortex type"
"""The colour entry that shows the cortex types rather than a network."""

DRAFT_SUFFIX = " (draft)"
"""Marks the categorizations whose tables are not reviewed yet: the cortex
types and the Yeo networks, both drafts (resources/PROVENANCE.md). Shown,
not stored: a setup file keeps the plain name."""

DRAFT_NOTE = (
    "Draft assignment, not yet reviewed by anatomists - "
    "do not report results based on it as final."
)
"""Tooltip for the draft categorizations, in the list and the legend."""


def is_dark(colour: str) -> bool:
    """Whether a hex background is dark enough to want light marks."""
    red, green, blue = (int(colour.lstrip("#")[i : i + 2], 16) for i in (0, 2, 4))
    return 0.2126 * red + 0.7152 * green + 0.0722 * blue < 128


def wheel_notches(event) -> float:
    """How far a wheel event scrolled, in notches of a mouse wheel.

    Matplotlib's ``step`` is in pixels wherever Qt reports them, as on
    macOS, so one swipe counts as dozens of notches. Qt's angle delta is
    120 per notch on every platform; fractions come from a trackpad.
    """
    gui = getattr(event, "guiEvent", None)
    if gui is not None and hasattr(gui, "angleDelta"):
        return gui.angleDelta().y() / 120
    return getattr(event, "step", 0) or 0


class RegionsWidget(AnalysisPanel):
    """One point per area of a parcellation, rather than per voxel.

    Voxels inside an area are the same tissue seen several times, so a
    coefficient over them counts one measurement many times and its
    p-value says nothing. Areas are near enough independent, and there
    are a couple of hundred of them - which is also a picture one can
    read, instead of a cloud too dense to see through.

    The atlas is chosen here, under the plot: nothing else uses it. A
    mask chosen above narrows every area to the voxels it keeps.
    Clicking a point makes that area the region of interest, for the
    ROI and Ortho panels; clicking it again lets it go.
    """

    title = "Across atlas"
    figsize = (5, 4)
    needs_mask = False
    controls_above = True
    MINIMUM_VOXELS = 100
    POINT_SIZE = 24
    """Marker area of a point, in points squared."""
    PICKED_SIZE = 30
    """Marker area of the network picked out, a little above the rest."""
    LABEL_SIZE = 8
    """Font size of area names and the legend."""
    HOVER_SIZE = 9
    """Font size of the name under the mouse."""
    MIN_AREAS_FOR_TEST = 10
    """Fewer areas shown than this, and the spatial test is not run."""
    ZOOM_STEP = 1.15
    """Zoom per wheel notch; a trackpad's fractional steps scale it."""
    DRAG_MIN_PIXELS = 5
    """A press and release further apart than this is a rectangle to zoom
    to; closer, it is a click on an area."""
    HEMISPHERES = ("Both", "Left", "Right")
    N_SURROGATES = 1000

    def __init__(self, viewer, browser=None) -> None:
        super().__init__(viewer)
        self.browser = browser
        self._parcellations: dict = {}
        self._sides: dict = {}
        self._types: dict | None = None
        self._networks: dict | None = None
        self._ax = None
        self._hovered: int | None = None
        self._hover_artists: tuple = ()
        self.selected: int | None = None
        """Label of the area that is the region of interest, if any."""
        self.pending_area: str | None = None
        """An area name to select once a result has it, from a setup."""
        self._selection_artists: tuple = ()
        """The ring and name of the selected point, while drawn."""
        self._full_view: tuple | None = None
        """The limits of the plot as drawn; zooming out stops there."""
        self.shown: dict | None = None
        """The result as plotted: the categories the filter lets through."""
        self._subset: tuple | None = None
        """(result, categorization, categories) -> its subset, kept once."""
        self.canvas.mpl_connect("motion_notify_event", self._on_hover)
        self.canvas.mpl_connect("axes_leave_event", self._on_leave)
        self.canvas.mpl_connect("scroll_event", self._on_scroll)
        self.canvas.mpl_connect("draw_event", self._freeze_frame)
        self.canvas.mpl_connect("resize_event", self._thaw_frame)
        # The panel's main result: the controls above must not squeeze it
        # to a strip when the dock is wide and the window short.
        self.canvas.setMinimumHeight(PLOT_MIN_HEIGHT)
        self.reset_zoom_button = QToolButton()
        self.reset_zoom_button.setAutoRaise(True)
        self.reset_zoom_button.setIconSize(QSize(ICON_SIZE, ICON_SIZE))
        self.reset_zoom_button.setToolTip(
            "Reset zoom - show all areas again. Scrolling down over the plot"
            " zooms out too."
        )
        self.reset_zoom_button.setEnabled(False)
        self.reset_zoom_button.clicked.connect(self.reset_zoom)
        # Beside the filter: they act on the plot, as it does, and the
        # caption keeps its row to itself.
        self.caption_row.removeWidget(self.save_button)
        self.category_row.addWidget(self.reset_zoom_button)
        self.category_row.addWidget(self.save_button)
        # Under the plot, not in it: inside, it covered points and names.
        # A label wraps to the dock's width by itself.
        self.legend_label = QLabel()
        self.legend_label.setWordWrap(True)
        self.legend_label.setTextFormat(Qt.RichText)
        self.legend_label.hide()
        layout = self.layout()
        layout.insertWidget(layout.indexOf(self.canvas) + 1, self.legend_label)
        self.paint_buttons(self.theme_colors()[1])
        self._selector = None
        """Kept: a RectangleSelector nobody holds is collected and goes dead."""

    def compute(self, force: bool = False) -> None:
        """Compute as every panel does, then show the atlas it walked.

        Only after a new result: the selection redraws the region of
        interest, and a redraw on every call would answer its own layer
        event forever.
        """
        before = self.result
        super().compute(force)
        if self.result is None or self.result is before or self.browser is None:
            return
        side = self.result["hemisphere"]
        title = self.parcellation_title() + (
            "" if side == "Both" else f", {side.lower()}"
        )
        self.browser.show_atlas(self.result["labels"], self.grid_affine, title)
        self._fill_area_box()
        self._carry_selection()

    def data_signature(self) -> tuple:
        """The volumes, the atlas and the side - not the ROI.

        The region of interest is made here; counting it would recompute
        the whole panel, surrogates and all, at every click.
        """
        return (
            *(self.layer_signature(role) for role in ("BIGBRAIN", "5M")),
            self.parcellation(),
            self.hemisphere(),
        )

    def parcellation_title(self) -> str:
        """The atlas as the selector names it."""
        return self.atlas_box.currentText() or self.parcellation()

    def _on_setting_changed(self, *_args) -> None:
        """Recompute for a new atlas or side.

        Under the browser always: atlas and side sit above the tabs and
        decide the areas the other tab picks from, too. Alone, only if
        anyone is looking.
        """
        self._sync_colour_box()
        if self.browser is not None or not self.isHidden():
            self.compute(force=True)

    def extra_controls(self):
        """Categorization and filter, the row the tab itself shows.

        Atlas, hemisphere and area are made here too, as this panel reads
        them, in :attr:`shared_controls`. The browser moves that above the
        tabs, as they decide what both tabs show; alone, the panel shows
        it above its own row.
        """
        self.atlas_box = QComboBox()
        self.atlas_box.setToolTip("Atlas: the parcellation whose areas are compared")
        for parcellation in STATISTICAL_PARCELLATIONS:
            self.atlas_box.addItem(parcellation, parcellation)
        self.atlas_box.currentIndexChanged.connect(self._on_setting_changed)

        # Two toggles, L and R, rather than three: both on is both
        # hemispheres, and one of them always stays on. They fit in the
        # row of the atlas and the area.
        self.hemisphere_buttons: dict[str, QToolButton] = {}
        self.hemisphere_controls = QWidget()
        self.hemisphere_row = QHBoxLayout(self.hemisphere_controls)
        self.hemisphere_row.setContentsMargins(0, 0, 0, 0)
        self.hemisphere_row.setSpacing(0)
        for side in ("Left", "Right"):
            button = QToolButton()
            button.setText(side[0])
            button.setCheckable(True)
            button.setChecked(True)
            fit_toggle(button)
            button.setToolTip(
                f"Hemisphere: the {side.lower()} one; both on averages each"
                " area over both"
            )
            button.clicked.connect(self._on_hemisphere_clicked)
            self.hemisphere_buttons[side] = button
            self.hemisphere_row.addWidget(button)

        self.area_box = QComboBox()
        self.area_box.setToolTip(
            "Area: the region of interest; a click on its point in the plot"
            " picks it too"
        )
        self.area_box.addItem(NO_AREA, None)
        self.area_box.activated.connect(self._on_area_chosen)

        self.colour_box = QComboBox()
        self.colour_box.addItem(BY_TYPE + DRAFT_SUFFIX, None)
        for network in NETWORK_ORDER:
            self.colour_box.addItem(network + DRAFT_SUFFIX, network)
        for index in range(self.colour_box.count()):
            self.colour_box.setItemData(index, DRAFT_NOTE, Qt.ToolTipRole)
        self.colour_box.currentIndexChanged.connect(self._recolour)

        self._shown_categories: frozenset | None = None
        """The categories the filter lets through; None for all of them."""
        self._menu_categories: tuple = ()
        # A funnel rather than "Show all" and an arrow: the row is narrow,
        # and a filled funnel says at a glance that points are held back.
        self.show_button = QToolButton()
        self.show_button.setPopupMode(QToolButton.InstantPopup)
        self.show_button.setToolButtonStyle(Qt.ToolButtonIconOnly)
        self.show_button.setAutoRaise(True)
        self.show_button.setIconSize(QSize(ICON_SIZE, ICON_SIZE))
        self.show_button.setStyleSheet("QToolButton::menu-indicator { image: none; }")
        self.show_menu = QMenu(self.show_button)
        self.show_button.setMenu(self.show_menu)
        self._category_boxes: dict[str, QCheckBox] = {}

        # Both boxes may shrink below their longest entry: the row has to
        # fit the narrowest dock, and the full name is in the open list.
        for box in (self.atlas_box, self.colour_box, self.area_box):
            box.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
            box.setMinimumContentsLength(COMBO_MIN_CHARS)
        # Atlas and area in one row, without labels: the area list says
        # what it is when empty, and both name themselves in tooltips.
        # The area gets more of the width; its names are the longer ones.
        # The margin below sets the tabs apart from what both of them read.
        self.shared_controls = QWidget()
        shared = QHBoxLayout(self.shared_controls)
        shared.setContentsMargins(0, 0, 0, SHARED_GAP)
        for box in (self.atlas_box, self.area_box):
            box.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        shared.addWidget(self.atlas_box, 2)
        shared.addWidget(self.area_box, 3)
        shared.addWidget(self.hemisphere_controls)

        # No label: with the filter and two icons beside it, a narrow dock
        # had no room left for one. The tooltip says what the list is.
        self.colour_box.setToolTip(
            "Categorization: what the points are coloured and filtered by"
        )
        row = QHBoxLayout()
        row.addWidget(self.colour_box, 1)
        row.addWidget(self.show_button)
        self.category_row = row
        self._sync_colour_box()
        self._fill_show_menu()

        column = QVBoxLayout()
        column.addWidget(self.shared_controls)
        column.addLayout(row)
        return column

    def categories(self) -> tuple[str, ...]:
        """The categories of the current categorization, in legend order."""
        if self.colour_network() is None:
            return (*LAMINAR_ORDER, UNTYPED_CATEGORY)
        return (*NETWORK_ORDER, UNASSIGNED_CATEGORY)

    def category_of(self, result) -> np.ndarray:
        """Each area's category under the current categorization."""
        if self.colour_network() is None:
            laminar = np.asarray(result["laminar"], dtype=object)
            return np.where(np.isin(laminar, LAMINAR_ORDER), laminar, UNTYPED_CATEGORY)
        network = np.asarray(
            result.get("network", [""] * len(result["a"])), dtype=object
        )
        return np.where(np.isin(network, NETWORK_ORDER), network, UNASSIGNED_CATEGORY)

    def shown_categories(self) -> frozenset:
        """The categories plotted."""
        if self._shown_categories is None:
            return frozenset(self.categories())
        return self._shown_categories

    def _fill_show_menu(self) -> None:
        """One checkbox per category, for the categorization now chosen.

        Checkboxes rather than checkable actions: a menu closes on every
        action, and narrowing to two categories would take two trips.
        A new set of categories starts with all of them shown.
        """
        categories = self.categories()
        if categories == self._menu_categories:
            return
        self._menu_categories = categories
        self._shown_categories = None
        self.show_menu.clear()
        self._category_boxes = {}
        for category in categories:
            box = QCheckBox(category)
            box.setChecked(True)
            box.toggled.connect(self._on_filter_changed)
            action = QWidgetAction(self.show_menu)
            action.setDefaultWidget(box)
            self.show_menu.addAction(action)
            self._category_boxes[category] = box
        self._label_show_button()

    def _label_show_button(self) -> None:
        shown, total = len(self.shown_categories()), len(self.categories())
        filtered = shown != total
        self.show_button.setText(f"Show {shown} of {total}" if filtered else "Show all")
        what = (
            f"Filter: {shown} of {total} categories plotted"
            if filtered
            else "Filter the categories plotted"
        )
        self.show_button.setToolTip(f"{what}; the line, r, rho and the test follow")
        # The theme's text colour, not the palette's: napari themes by
        # stylesheet, and the palette stays black on a dark panel.
        colour = QColor(ACCENT if filtered else self.theme_colors()[1])
        self.show_button.setIcon(
            filter_icon(colour, filled=filtered, size=2 * ICON_SIZE)
        )

    def set_shown_categories(self, categories) -> None:
        """Plot only these categories; None or every one of them for all."""
        self._fill_show_menu()
        wanted = set(self.categories()) if categories is None else set(categories)
        for category, box in self._category_boxes.items():
            with _blocked(box):
                box.setChecked(category in wanted)
        self._on_filter_changed()

    def _on_filter_changed(self, *_args) -> None:
        """Plot the categories now checked, with their own statistics."""
        checked = frozenset(
            c for c, box in self._category_boxes.items() if box.isChecked()
        )
        self._shown_categories = (
            None if checked == frozenset(self.categories()) else checked
        )
        self._label_show_button()
        if self.result is None:
            return
        self.result_label.setText(self.summarize(self.result))
        self.fig.clear()
        self.plot(self.result)
        self.apply_theme()
        self.canvas.draw_idle()

    def filtered(self, result) -> dict:
        """The result as the plot shows it.

        The areas of the categories the filter lets through, with r, rho
        and the spatial test over just those: the surrogates are drawn for
        the subset, so the null model has the subset's own spatial
        autocorrelation. Below :attr:`MIN_AREAS_FOR_TEST` areas there is no
        test, and below three no coefficient either.
        """
        keep = np.isin(self.category_of(result), list(self.shown_categories()))
        if keep.all():
            return {**result, "total": len(keep)}
        key = (self.colour_network() is None, self.shown_categories())
        if self._subset is not None and self._subset[0] is result:
            if self._subset[1] == key:
                return self._subset[2]
        index = np.flatnonzero(keep)
        subset = {**result, "total": len(keep)}
        for name in ("names", "laminar", "network"):
            if name in result:
                subset[name] = [result[name][i] for i in index]
        for name in ("a", "b", "counts", "found"):
            subset[name] = np.asarray(result[name])[index]
        subset["test"] = None
        subset["r"] = subset["rho"] = float("nan")
        if len(index) >= self.MIN_AREAS_FOR_TEST and "distances" in result:
            test = spatial.spatial_test(
                subset["a"],
                subset["b"],
                np.asarray(result["distances"])[np.ix_(index, index)],
                n_surrogates=self.N_SURROGATES,
            )
            subset.update(test=test, r=test.r, rho=test.rho)
        elif len(index) >= 3:
            from scipy import stats

            subset["r"] = float(stats.pearsonr(subset["a"], subset["b"])[0])
            subset["rho"] = float(stats.spearmanr(subset["a"], subset["b"])[0])
        self._subset = (result, key, subset)
        return subset

    def name_atlases(self, names: dict) -> None:
        """Show the atlases by name, the full name as the tooltip.

        Only the text changes: the entries keep the siibra key as their
        data, which is what is fetched and what a setup stores.

        Parameters
        ----------
        names : dict
            ``{key: (short name, full name)}``, as
            :func:`~big5_napari.sources.parcellation_names` returns.
        """
        for index in range(self.atlas_box.count()):
            key = self.atlas_box.itemData(index)
            if key in names:
                short, full = names[key]
                self.atlas_box.setItemText(index, short)
                self.atlas_box.setItemData(index, full, Qt.ToolTipRole)

    def _fill_area_box(self) -> None:
        """List the areas of the new result, by name."""
        names = sorted(
            self.result["names"], key=lambda name: region_label(name).lower()
        )
        with _blocked(self.area_box):
            self.area_box.clear()
            self.area_box.addItem(NO_AREA, None)
            for name in names:
                self.area_box.addItem(region_label(name), name)
                self.area_box.setItemData(
                    self.area_box.count() - 1, name, Qt.ToolTipRole
                )
        self._sync_area_box()

    def _sync_area_box(self) -> None:
        """Show the selected area in the list, without acting on it."""
        index = self.area_box.findData(self.selected_name())
        with _blocked(self.area_box):
            self.area_box.setCurrentIndex(max(index, 0))

    def _on_area_chosen(self, _index: int = 0) -> None:
        """Make the area picked in the list the region of interest."""
        name = self.area_box.currentData()
        if self.result is None or self.browser is None:
            return
        if name is None:
            self.selected = None
            self.browser.clear_roi()
        elif self.select_named(name):
            self.browser.go_to_area(
                self.result["labels"], self.selected, self.grid_affine
            )
        self._mark_selection()
        self.canvas.draw_idle()

    def hemisphere(self) -> str:
        """ "Both", "Left" or "Right", as the two toggles are set."""
        left, right = (
            self.hemisphere_buttons[s].isChecked() for s in ("Left", "Right")
        )
        if left and not right:
            return "Left"
        if right and not left:
            return "Right"
        return "Both"

    def set_hemisphere(self, side: str, notify: bool = True) -> None:
        """Set the toggles to "Both", "Left" or "Right"; others are ignored.

        With ``notify`` the panel follows as after a click; a setup being
        restored sets everything first and computes once.
        """
        if side not in self.HEMISPHERES:
            return
        for name, button in self.hemisphere_buttons.items():
            button.setChecked(side in ("Both", name))
        if notify:
            self._on_setting_changed()

    def _on_hemisphere_clicked(self, _checked=None) -> None:
        """Keep at least one side on: turning off the last one does nothing."""
        if not any(button.isChecked() for button in self.hemisphere_buttons.values()):
            self.sender().setChecked(True)
            return
        self._on_setting_changed()

    def sides(self, parcellation: str, atlas) -> nib.Nifti1Image:
        """Which hemisphere each voxel of the parcellation is in, fetched once.

        From siibra's hemisphere maps where there are any, else split at
        the midline, which for Julich-Brain misplaces about 0.2 % of voxels.
        """
        if parcellation not in self._sides:
            try:
                sides = parcellation_sides(parcellation)
            except (RuntimeError, OSError, ValueError) as error:
                logger.warning("No hemisphere maps for %s: %s", parcellation, error)
                sides = None
            if sides is None:
                sides = nib.Nifti1Image(
                    spatial.sides_from_midline(atlas.shape, atlas.affine),
                    atlas.affine,
                )
            self._sides[parcellation] = sides
        return self._sides[parcellation]

    def _recolour(self, *_args) -> None:
        """Draw the same result in other colours; nothing is recomputed,
        and a zoomed view stays where it is."""
        if self.result is None:
            return
        was_filtered = self._shown_categories is not None
        self._fill_show_menu()
        view = self.view()
        if was_filtered and self._shown_categories is None:
            # Other categories drop the filter: all points are back, and
            # with them the full view and the statistics over all areas.
            view = None
            self.result_label.setText(self.summarize(self.result))
        self.fig.clear()
        self.plot(self.result)
        if view is not None:
            self._ax.set_xlim(*view[0])
            self._ax.set_ylim(*view[1])
        self._sync_reset()
        self.apply_theme()
        self.canvas.draw_idle()

    def colour_name(self) -> str:
        """The categorization chosen, without the draft mark the list shows."""
        return self.colour_box.currentText().removesuffix(DRAFT_SUFFIX)

    def _sync_colour_box(self) -> None:
        """Offer the networks only for the atlas their table assigns.

        Elsewhere the box falls back to the cortex types, without a redraw
        of its own: the atlas change recomputes anyway.
        """
        offered = self.parcellation() == NETWORKS_PARCELLATION
        self.colour_box.setEnabled(offered)
        if offered:
            self.colour_box.setToolTip(
                "Categorize the areas by cortex type, or pick out one Yeo network"
            )
            return
        self.colour_box.setToolTip(
            f"Yeo networks are assigned for {NETWORKS_PARCELLATION} only"
        )
        self.colour_box.blockSignals(True)
        self.colour_box.setCurrentIndex(0)
        self.colour_box.blockSignals(False)

    def colour_network(self) -> str | None:
        """The network picked out, or None for the cortex types."""
        if not self.colour_box.isEnabled():
            return None
        return self.colour_box.currentData()

    def networks(self) -> dict:
        """The area-to-network table, read once; empty if unreadable."""
        if self._networks is None:
            try:
                self._networks = area_networks()
            except (OSError, KeyError, ValueError) as error:
                logger.warning("Networks unavailable: %s", error)
                self._networks = {}
        return self._networks

    def types(self) -> dict:
        """The area-to-type table, read once. Empty if it cannot be read:
        the points are then all grey, which is a picture, not an error."""
        if self._types is None:
            try:
                self._types = cortex_types()
            except (OSError, KeyError, ValueError) as error:
                logger.warning("Cortex types unavailable: %s", error)
                self._types = {}
        return self._types

    def parcellation(self) -> str:
        """Which parcellation to walk, as the atlas selector says."""
        return self.atlas_box.currentData() or STATISTICAL_PARCELLATIONS[0]

    def labelled(self, parcellation: str) -> tuple:
        """The parcellation as a labelled volume, fetched once."""
        if parcellation not in self._parcellations:
            self._parcellations[parcellation] = parcellation_labels(parcellation)
        return self._parcellations[parcellation]

    def volumes(self):
        """The two volumes, the parcellation and its sides, on one grid.

        No region of interest: the parcellation takes its place.
        """
        layers = [find_layer(self.viewer, role) for role in ("BIGBRAIN", "5M")]
        if any(layer is None for layer in layers):
            raise ValueError(VOLUMES_TEXT)
        parcellation = self.parcellation()
        try:
            atlas, names = self.labelled(parcellation)
        except (RuntimeError, OSError) as error:
            raise ValueError(f"Could not read {parcellation}: {error}") from error

        images = [
            nib.Nifti1Image(
                np.asarray(layer.data), np.asarray(layer.affine.affine_matrix)
            )
            for layer in layers
        ]
        images.append(atlas)
        images.append(self.sides(parcellation, atlas))
        self.grid_affine = np.asarray(core.reference_image(images).affine)
        aligned = core.align_volumes(images, nearest=(2, 3))
        return aligned[0], aligned[1], aligned[2], aligned[3], names

    def analyze(self, bigbrain, m5, atlas, sides, names):
        atlas = np.asarray(atlas).astype(np.int64)
        sides = np.asarray(sides)
        per_side = {
            side: np.where(sides == value, atlas, 0)
            for side, value in (("Left", spatial.LEFT), ("Right", spatial.RIGHT))
        }
        hemisphere = self.hemisphere()
        labels = atlas if hemisphere == "Both" else per_side[hemisphere]
        found, mean_a, mean_b, counts = core.region_table(
            labels, bigbrain, m5, minimum=self.MINIMUM_VOXELS
        )

        # Where the areas are, for the null model: one hemisphere at a time.
        used = per_side.values() if hemisphere == "Both" else [per_side[hemisphere]]
        distances = spatial.centroid_distances(
            *(spatial.area_centroids(part, self.grid_affine, found) for part in used)
        )
        test = spatial.spatial_test(
            mean_a, mean_b, distances, n_surrogates=self.N_SURROGATES
        )
        found_names = [names.get(int(label), str(label)) for label in found]
        types = self.types()
        untyped = [name for name in found_names if name not in types]
        if untyped:
            logger.info(
                "No cortex type for %d of %d areas: %s",
                len(untyped),
                len(found_names),
                ", ".join(untyped),
            )
        return {
            "names": found_names,
            "laminar": [
                types[name].laminar if name in types else "" for name in found_names
            ],
            "network": [self.networks().get(name, "") for name in found_names],
            "a": mean_a,
            "b": mean_b,
            "counts": counts,
            "hemisphere": hemisphere,
            "labels": labels,
            "found": found,
            "test": test,
            "r": test.r,
            "rho": test.rho,
            "distances": distances,
        }

    def summarize(self, result) -> str:
        self._fill_show_menu()
        shown = self.filtered(result)
        test = shown["test"]
        where = (
            ""
            if result["hemisphere"] == "Both"
            else f", {result['hemisphere'].lower()}"
        )
        n, total = len(shown["names"]), shown["total"]
        over = f"{n} areas" if n == total else f"{n} of {total} areas"
        if test is None:
            self.result_label.setToolTip(
                f"Too few areas for a spatial test: {n}, at least"
                f" {self.MIN_AREAS_FOR_TEST} needed."
            )
            if n < 3:
                return f"{over} shown, too few for r{where}"
            return f"r = {shown['r']:.3f}, rho = {shown['rho']:.3f} over {over}{where}"
        self.result_label.setToolTip(
            "\n".join(
                [
                    f"Spearman, spatial null ({test.n_surrogates} surrogates): "
                    f"{format_p_value(test.p_surrogate)}",
                    f"Spearman, Dutilleul: {format_p_value(test.p_dutilleul)}, "
                    f"effective n = {test.effective_n:.0f} of {test.n}",
                    f"Spearman, areas as independent: {format_p_value(test.p_naive)}",
                    "",
                    "Neighbouring areas resemble each other, so the last",
                    "is optimistic. Surrogates keep the map's spatial",
                    "autocorrelation (Burt et al. 2020); Dutilleul shrinks",
                    "the sample to what that autocorrelation leaves.",
                ]
            )
        )
        return f"r = {shown['r']:.3f}, rho = {shown['rho']:.3f} over {over}{where}"

    def _freeze_frame(self, _event=None) -> None:
        """Keep the axes where the first draw of a plot put them.

        The constrained layout makes room for the tick labels on every
        draw, and zooming changes them: the frame would jump with each
        step. So it lays out once, and then stays.
        """
        engine = self.fig.get_layout_engine()
        if self._ax is not None and isinstance(engine, ConstrainedLayoutEngine):
            self.fig.set_layout_engine("none")

    def _thaw_frame(self, _event=None) -> None:
        """Lay out again for a new canvas size, then freeze once more."""
        self.fig.set_layout_engine(self.figure_layout)

    def plot(self, result) -> None:
        self._thaw_frame()
        self._fill_show_menu()
        result = self.shown = self.filtered(result)
        ax = self.fig.add_subplot(111)
        self._ax = ax
        self._hovered = None
        self._hover_artists = ()
        a, b = result["a"], result["b"]
        background, text = self.theme_colors()
        network = self.colour_network()
        if network is None:
            self._draw_types(ax, result, background)
        else:
            self._draw_network(ax, result, network, background)

        if len(a) > 2:
            slope, intercept = np.polyfit(a, b, 1)
            line = np.array([a.min(), a.max()])
            # In ink, not in a series colour: it belongs to no class.
            ax.plot(line, slope * line + intercept, linewidth=1, alpha=0.5, color=text)

        # Area means; the line under the plot says over how many areas.
        self.label_axes(ax)
        self.show_legend(ax)
        # Cleared with the figure; nothing left to remove.
        self._selection_artists = ()
        self._mark_selection()
        self._full_view = (ax.get_xlim(), ax.get_ylim())
        self._sync_reset()
        # The rings for selection and hover are artists too; without this
        # each one would widen the limits a little and move the points.
        ax.set_autoscale_on(False)
        self._selector = RectangleSelector(
            ax,
            self._on_select,
            useblit=True,
            button=[1],
            # Negative, so a click reaches _on_select too; see
            # OrthoWidget.arm_selectors.
            minspanx=-1,
            minspany=-1,
            props={"facecolor": "none", "edgecolor": text, "linewidth": 0.8},
        )

    def _on_select(self, press, release) -> None:
        """A drag zooms to its rectangle, a click picks the area under it."""
        dragged = (
            max(abs(release.x - press.x), abs(release.y - press.y))
            >= self.DRAG_MIN_PIXELS
        )
        if not dragged:
            self._on_click(press)
            return
        if None in (press.xdata, press.ydata, release.xdata, release.ydata):
            return
        self._ax.set_xlim(*sorted((press.xdata, release.xdata)))
        self._ax.set_ylim(*sorted((press.ydata, release.ydata)))
        self._sync_reset()
        self.canvas.draw_idle()

    def zoomed(self) -> bool:
        """Whether the plot shows less than all of it."""
        view = self.view()
        if view is None or self._full_view is None:
            return False
        return not np.allclose(np.ravel(view), np.ravel(self._full_view))

    def reset_zoom(self) -> None:
        """Back to the whole plot."""
        if self._ax is None or self._full_view is None:
            return
        self._ax.set_xlim(*self._full_view[0])
        self._ax.set_ylim(*self._full_view[1])
        self._sync_reset()
        self.canvas.draw_idle()

    def paint_buttons(self, colour: str) -> None:
        """The reset icon too, once it exists."""
        super().paint_buttons(colour)
        button = getattr(self, "reset_zoom_button", None)
        if button is not None:
            button.setIcon(theme_icon(ZOOM_RESET_ICON, colour))

    def legend_entries(self, ax=None) -> list[tuple[str, str, bool]]:
        """The plot's categories as (label, colour, hollow), in plot order."""
        ax = ax if ax is not None else self._ax
        if ax is None:
            return []
        entries = []
        for handle, label in zip(*ax.get_legend_handles_labels(), strict=True):
            faces = np.atleast_2d(handle.get_facecolor())
            hollow = faces.size == 0 or faces[0][3] == 0
            colours = handle.get_edgecolor() if hollow else faces
            entries.append((label, to_hex(np.atleast_2d(colours)[0]), hollow))
        return entries

    def table(self) -> tuple[list[str], list[list]] | None:
        """One row per area of the last result, whether plotted or not.

        ``shown`` says whether the filter lets the area through; r, rho and
        the test in the caption are over those. The two map columns name
        the volumes, so a table read later still says what was compared.
        """
        result = self.result
        if not result or not len(result.get("names", ())):
            return None
        shown = set(self.shown_categories())
        categories = self.category_of(result)
        maps = [_layer_description(self.viewer, role) for role in self.roles()[:2]]
        header = [
            "area",
            "hemisphere",
            "cortex_type",
            "network",
            "histology_mean",
            "5m_mean",
            "voxels",
            "shown",
            "atlas",
            "histology_map",
            "5m_map",
        ]
        rows = [
            [
                name,
                result["hemisphere"].lower(),
                laminar,
                network,
                float(a),
                float(b),
                int(count),
                category in shown,
                self.parcellation_title(),
                *maps,
            ]
            for name, laminar, network, a, b, count, category in zip(
                result["names"],
                result["laminar"],
                result["network"],
                result["a"],
                result["b"],
                result["counts"],
                categories,
                strict=True,
            )
        ]
        return header, rows

    def show_legend(self, ax) -> None:
        """Name the categories under the plot, a marker and label each."""
        entries = self.legend_entries(ax)
        self.legend_label.setText(
            "&nbsp;&nbsp; ".join(
                f'<span style="color:{colour}">{"○" if hollow else "●"}</span>'
                # Unbroken within an entry: a line ends between entries.
                f"&nbsp;{html.escape(label).replace(' ', '&nbsp;')}"
                for label, colour, hollow in entries
            )
        )
        self.legend_label.setToolTip(DRAFT_NOTE if entries else "")
        self.legend_label.setVisible(bool(entries))
        self._colour_menu(entries)

    def _colour_menu(self, entries) -> None:
        """Put each category's marker before its name in the filter menu.

        So the menu doubles as the legend. A category filtered out is not
        plotted and has no entry; it keeps the marker it had. Networks other
        than the chosen one share the "other networks" marker.
        """
        markers = {label.rpartition(" (")[0]: (c, h) for label, c, h in entries}
        others = markers.get("other networks")
        for category, box in self._category_boxes.items():
            marker = markers.get(category)
            if marker is None and category != UNASSIGNED_CATEGORY:
                marker = others if self.colour_network() is not None else None
            if marker is not None:
                box.setIcon(marker_icon(*marker))

    def write_figure(self, path) -> None:
        """Save with the legend in the plot: a file has no panel around it."""
        ax = self._ax
        legend = None
        if ax is not None and ax.get_legend_handles_labels()[0]:
            legend = ax.legend(
                fontsize=self.LABEL_SIZE,
                frameon=False,
                loc="best",
                title="Categories" + DRAFT_SUFFIX,
                title_fontsize=self.LABEL_SIZE,
            )
            self.apply_theme()
        try:
            super().write_figure(path)
        finally:
            if legend is not None:
                legend.remove()

    def _sync_reset(self) -> None:
        """The reset button is live only while there is something to undo."""
        button = getattr(self, "reset_zoom_button", None)
        if button is not None:
            button.setEnabled(self.zoomed())

    def show_placeholder(self, message: str) -> None:
        """No plot, so nothing to zoom, reset or point at."""
        self._ax = None
        self._full_view = None
        self.shown = None
        super().show_placeholder(message)
        self._sync_reset()
        legend = getattr(self, "legend_label", None)
        if legend is not None:
            legend.hide()

    def view(self) -> tuple | None:
        """The shown limits, ``((x0, x1), (y0, y1))``, or None without a plot."""
        if self._ax is None:
            return None
        return self._ax.get_xlim(), self._ax.get_ylim()

    def _on_scroll(self, event) -> None:
        """Zoom about the pointer: in on scrolling up, out down to the full
        plot. The point under the pointer stays where it is."""
        if self._ax is None or self._full_view is None or event.inaxes is not self._ax:
            return
        step = wheel_notches(event)
        if step == 0:
            return
        factor = self.ZOOM_STEP ** (-step)
        limits = []
        for (low, high), (full_low, full_high), centre in zip(
            self.view(), self._full_view, (event.xdata, event.ydata), strict=True
        ):
            low = centre - (centre - low) * factor
            high = centre + (high - centre) * factor
            # Never wider than the full plot, and shifted back inside it.
            if high - low >= full_high - full_low:
                low, high = full_low, full_high
            elif low < full_low:
                low, high = full_low, full_low + (high - low)
            elif high > full_high:
                low, high = full_high - (high - low), full_high
            limits.append((low, high))
        self._ax.set_xlim(*limits[0])
        self._ax.set_ylim(*limits[1])
        self._sync_reset()
        self.canvas.draw_idle()

    def _draw_types(self, ax, result, background: str) -> None:
        """One colour per laminar class, hollow grey off the scale."""
        a, b = result["a"], result["b"]
        laminar = np.asarray(result["laminar"])
        ramp = LAMINAR_COLORS["dark" if is_dark(background) else "light"]

        # Off the scale first, so the typed points are drawn on top of it.
        other = ~np.isin(laminar, LAMINAR_ORDER)
        if other.any():
            ax.scatter(
                a[other],
                b[other],
                s=self.POINT_SIZE,
                facecolor="none",
                edgecolor=UNTYPED_COLOR,
                linewidth=1,
                label=f"{UNTYPED_CATEGORY} ({other.sum()})",
            )
        for name, colour in zip(LAMINAR_ORDER, ramp, strict=True):
            chosen = laminar == name
            if chosen.any():
                ax.scatter(
                    a[chosen],
                    b[chosen],
                    s=self.POINT_SIZE,
                    color=colour,
                    edgecolor="none",
                    label=f"{name} ({chosen.sum()})",
                )

    def _draw_network(self, ax, result, network: str, background: str) -> None:
        """One network in colour, the other networks grey, the rest hollow."""
        a, b = result["a"], result["b"]
        assigned = np.asarray(result.get("network", [""] * len(a)))
        chosen = assigned == network
        others = np.isin(assigned, NETWORK_ORDER) & ~chosen
        rest = ~chosen & ~others
        if rest.any():
            ax.scatter(
                a[rest],
                b[rest],
                s=self.POINT_SIZE,
                facecolor="none",
                edgecolor=UNTYPED_COLOR,
                linewidth=1,
                label=f"{UNASSIGNED_CATEGORY} ({rest.sum()})",
            )
        if others.any():
            ax.scatter(
                a[others],
                b[others],
                s=self.POINT_SIZE,
                color=UNTYPED_COLOR,
                edgecolor="none",
                label=f"other networks ({others.sum()})",
            )
        if chosen.any():
            ax.scatter(
                a[chosen],
                b[chosen],
                s=self.PICKED_SIZE,
                color=NETWORK_COLORS["dark" if is_dark(background) else "light"],
                edgecolor="none",
                label=f"{network} ({chosen.sum()})",
            )

    def _point_under(self, event) -> int | None:
        """The index of the point under the mouse, or None."""
        if self.shown is None or self._ax is None or event.inaxes is not self._ax:
            return None
        if not len(self.shown["a"]):
            return None
        points = np.c_[self.shown["a"], self.shown["b"]]
        screen = self._ax.transData.transform(points)
        distance = np.hypot(screen[:, 0] - event.x, screen[:, 1] - event.y)
        nearest = int(np.argmin(distance))
        return nearest if distance[nearest] <= HOVER_PIXELS else None

    def _on_hover(self, event) -> None:
        """Mark the point under the mouse and light its area in the viewer."""
        index = self._point_under(event)
        if index == self._hovered:
            return
        self._hovered = index
        self._mark(index)
        if self.browser is not None:
            label = None if index is None else int(self.shown["found"][index])
            self.browser.highlight_area(label)

    def _on_leave(self, _event=None) -> None:
        if self._hovered is None:
            return
        self._hovered = None
        self._mark(None)
        if self.browser is not None:
            self.browser.highlight_area(None)

    def _on_click(self, event) -> None:
        """Make the clicked area the region of interest, or let it go."""
        index = self._point_under(event)
        if index is None or self.browser is None:
            return
        label = int(self.shown["found"][index])
        if label == self.selected:
            self.selected = None
            self.browser.clear_roi()
            self._sync_area_box()
        else:
            self.select(label)
            self.browser.go_to_area(self.result["labels"], label, self.grid_affine)
        self._mark_selection()
        self.canvas.draw_idle()

    def area_name(self, label: int) -> str:
        """The area as the ROI layer names it, with its side if only one."""
        index = int(np.flatnonzero(self.result["found"] == label)[0])
        name = region_label(self.result["names"][index])
        side = self.result["hemisphere"]
        return name if side == "Both" else f"{name}, {side.lower()}"

    def select(self, label: int) -> None:
        """Make one area of the current result the region of interest."""
        self.selected = label
        self.browser.select_area(
            self.result["labels"], label, self.grid_affine, self.area_name(label)
        )
        self._sync_area_box()

    def select_named(self, name: str) -> bool:
        """Select an area by its name in the parcellation, if it is there."""
        if self.result is None or name not in self.result["names"]:
            return False
        self.select(int(self.result["found"][self.result["names"].index(name)]))
        self._mark_selection()
        self.canvas.draw_idle()
        return True

    def selected_name(self) -> str | None:
        """The parcellation's name of the selected area, if any."""
        if self.selected is None or self.result is None:
            return None
        index = np.flatnonzero(self.result["found"] == self.selected)
        return self.result["names"][int(index[0])] if len(index) else None

    def _carry_selection(self) -> None:
        """Keep the selection on a new result, or drop it if it fell out.

        The new result may cut the area differently - another side, another
        mask - so the region of interest is drawn again from it.
        """
        if self.pending_area is not None:
            name, self.pending_area = self.pending_area, None
            if self.select_named(name):
                return
        if self.selected is None:
            return
        if self.selected in self.result["found"]:
            self.select(self.selected)
        else:
            self.selected = None
            self.browser.clear_roi()
            self._sync_area_box()

    def _mark_selection(self) -> None:
        """A ring in the region's colour around the selected point, named.

        No other point carries its name: two hundred labels are the cloud
        this panel exists to replace, and the hover names any point.
        """
        for artist in self._selection_artists:
            artist.remove()
        self._selection_artists = ()
        if self.selected is None or self._ax is None or self.shown is None:
            return
        # Filtered out, it stays the region of interest without a ring.
        index = np.flatnonzero(self.shown["found"] == self.selected)
        if not len(index):
            return
        i = int(index[0])
        x, y = self.shown["a"][i], self.shown["b"][i]
        ring = self._ax.scatter(
            [x], [y], s=130, facecolor="none", edgecolor=MASK_EDGE, linewidth=2
        )
        # Reading away from the nearer edge, and outside the layout: a long
        # name must not have the axes shrink to make room for it.
        x0, x1 = self._ax.get_xlim()
        leftwards = x > (x0 + x1) / 2
        name = self._ax.annotate(
            region_label(self.shown["names"][i]),
            (x, y),
            fontsize=self.LABEL_SIZE,
            color=self.theme_colors()[1],
            xytext=(-7 if leftwards else 7, 5),
            textcoords="offset points",
            ha="right" if leftwards else "left",
            annotation_clip=True,
            clip_on=True,
        )
        name.set_in_layout(False)
        self._selection_artists = (ring, name)

    def _mark(self, index: int | None) -> None:
        """A ring around one point and its name, or neither."""
        for artist in self._hover_artists:
            artist.remove()
        self._hover_artists = ()
        if index is not None and self._ax is not None:
            _, text = self.theme_colors()
            x, y = self.shown["a"][index], self.shown["b"][index]
            ring = self._ax.scatter(
                [x],
                [y],
                s=100,
                facecolor="none",
                edgecolor=HIGHLIGHT_COLOR,
                linewidth=1.5,
            )
            name = self._ax.annotate(
                f"{region_label(self.shown['names'][index])}\n{x:.3g}, {y:.3g}",
                (x, y),
                fontsize=self.HOVER_SIZE,
                color=text,
                xytext=(6, -14),
                textcoords="offset points",
            )
            self._hover_artists = (ring, name)
        self.canvas.draw_idle()


class InputBrowser(QWidget):
    """Loads the three volumes and hosts the analysis panels."""

    def __init__(self, napari_viewer) -> None:
        super().__init__()
        self.viewer = napari_viewer
        self.viewer.grid.enabled = True
        # One column: BigBrain above the 5M map rather than beside it. A
        # row count of -1 lets napari work it out, so a single pair and a
        # lone volume both land right.
        self.viewer.grid.shape = GRID_SHAPE
        self.show_scale_bar()
        self.viewer.window._qt_window.setWindowTitle(DISPLAY_NAME)

        # An icon like save and load; it spells itself out only while
        # nothing is cached, when fetching the maps is the first step.
        self.sign_in_button = QToolButton()
        self.sign_in_button.setAutoRaise(True)
        self.sign_in_button.setIconSize(QSize(ICON_SIZE, ICON_SIZE))
        self.sign_in_button.clicked.connect(self.sign_in)
        # Elided rather than wrapped: it shares the heading row now.
        self.login_status = StatusLabel("")
        self.login_status.hide()
        self.login_url = QLineEdit()
        self.login_url.setReadOnly(True)
        self.login_url.setPlaceholderText("Verification URL appears here")
        self.login_url.hide()
        self._login: DeviceLogin | None = None
        # Kept past the login, to renew the token when it expires.
        self._session: EbrainsSession | None = None
        self._first_start_box: QMessageBox | None = None
        self._login_url_opened = False
        self._login_timer = QTimer(self)
        self._login_timer.timeout.connect(self._poll_login)

        self._tasks: list[tuple[BackgroundTask, object, str]] = []
        # Rescaling runs after napari has finished switching slices, not
        # during: see rescale_sliced_contrast.
        self._contrast_timer = QTimer(self)
        self._contrast_timer.setSingleShot(True)
        self._contrast_timer.setInterval(0)
        self._contrast_timer.timeout.connect(self.rescale_sliced_contrast)

        self._task_timer = QTimer(self)
        self._task_timer.timeout.connect(self._poll_tasks)
        # Every running task, one per line; the heading shows the first.
        self.task_text = ""
        # What is loading, counted through one burst of work: "2/3: ...".
        self.task_status = StatusLabel("")
        self.task_status.hide()
        self._batch_total = 0
        self._batch_done = 0
        self.task_progress = QProgressBar()
        # A range of 0..0 makes Qt draw a busy indicator: the work has no
        # measurable progress, only a duration.
        self.task_progress.setRange(0, 0)
        self.task_progress.setTextVisible(False)
        self.task_progress.hide()

        self.resolution_box = QComboBox()
        self.resolution_box.setToolTip("BigBrain variants in ICBM space")
        self.resolution_box.currentIndexChanged.connect(self._on_resolution_chosen)
        self.resolution_box.activated.connect(self._on_resolution_activated)
        self._histology_listed = False

        try:
            self._display_rules = load_rules()
        except (OSError, ValueError) as error:
            logger.warning("Display rules unavailable, using defaults: %s", error)
            self._display_rules = {}
        self._display: dict[str, Display] = {}
        self._map_info: dict[str, dict] = {}
        """Per role, ``{file name: MapInfo}`` from the folder's index."""

        self.map_box = QComboBox()
        self.map_box.setToolTip("Maps on the EBRAINS data proxy; loads on change")
        self.map_box.currentIndexChanged.connect(self._on_map_chosen)
        self.map_box.activated.connect(self._on_map_activated)
        self._maps_listed = False
        # What to fall back to when a file dialog is cancelled.
        self._previous_index = {"BIGBRAIN": 0, "5M": 0}
        self._canvas_messages: dict = {}
        """One message label per view, made on demand."""

        # One click per plane instead of two, and all four choices
        # readable at once.
        # Short toggles: they share a row with the navigation's own
        # switches, and the tooltips spell the planes out.
        self.plane_buttons: dict[str | None, QToolButton] = {}
        self._plane_group = QButtonGroup(self)
        self._plane_group.setExclusive(True)
        # Axial first and checked, 3D last: the plane one reads a brain in
        # comes first, and the view that is not a plane comes after them.
        for plane in (*PLANES, None):
            button = QToolButton()
            button.setText(PLANE_SHORT.get(plane, "3D"))
            button.setCheckable(True)
            fit_toggle(button)
            button.setToolTip(
                "Main view: the volume in three dimensions"
                if plane is None
                else f"Main view: {plane.lower()} cut"
            )
            self._plane_group.addButton(button)
            self.plane_buttons[plane] = button
        self.plane_buttons["Axial"].setChecked(True)
        self._plane_group.buttonClicked.connect(self._on_plane_chosen)

        # A small layer-stack icon on the main view rather than a row in
        # the panel: it opens napari's docks, at the view's left, and is
        # seldom used. Styled like the other toggles, so it is marked
        # while they are open.
        self.expert_box = QToolButton()
        self.expert_box.setCheckable(True)
        fit_toggle(self.expert_box)
        self.expert_box.setToolTip(
            "Show napari's own layer list, layer controls and slice slider,"
            " for contrast, colormaps and anything this panel does not offer"
        )
        self.expert_box.toggled.connect(self.show_layer_controls)

        # A toggle like the planes it sits with on the main view.
        self.overlay_button = QToolButton()
        self.overlay_button.setText("Overlay")
        self.overlay_button.setCheckable(True)
        fit_toggle(self.overlay_button)
        self.overlay_button.setToolTip(
            "Put both volumes in one view instead of side by side"
        )
        self.overlay_button.toggled.connect(self._on_overlay_toggled)

        self.blend_slider = QSlider(Qt.Horizontal)
        self.blend_slider.setRange(0, BLEND_STEPS)
        self.blend_slider.setValue(BLEND_STEPS // 2)
        self.blend_slider.setToolTip("Fade from the microstructural map to the 5M map")
        self.blend_slider.valueChanged.connect(self.apply_blend)
        # It belongs to the overlay and is dead without it, but it keeps
        # its position: turning the overlay back on restores that fade.
        self.blend_slider.setEnabled(False)

        # Icons in the header rather than a row of the Data group: they
        # are seldom used, and the row cost the height of every other.
        self.save_setup_button = QToolButton()
        self.save_setup_button.setToolTip(
            "Save setup... - write every setting to a JSON file"
        )
        self.save_setup_button.clicked.connect(self.save_setup)
        self.load_setup_button = QToolButton()
        self.load_setup_button.setToolTip(
            "Load setup... - restore every setting from a JSON file"
        )
        self.load_setup_button.clicked.connect(self.load_setup)
        for button in (self.save_setup_button, self.load_setup_button):
            button.setAutoRaise(True)
            button.setIconSize(QSize(ICON_SIZE, ICON_SIZE))
        self.paint_icons()
        theme_events = getattr(getattr(self.viewer, "events", None), "theme", None)
        if theme_events is not None:
            theme_events.connect(self.paint_icons)

        self.regions_widget = RegionsWidget(self.viewer, browser=self)
        self.roi_widget = RoiWidget(self.viewer, browser=self)
        self.ortho_widget = OrthoWidget(self.viewer)
        self.ortho_widget.plane_requested.connect(self.follow_plane)
        self.ortho_widget.box_requested.connect(self.zoom_to_box)

        self.panels = (self.ortho_widget, self.regions_widget, self.roi_widget)
        self.tabs = QTabWidget()
        # Elided rather than scrolled: at the dock's width the second
        # title does not fit, and arrows would hide the tab itself.
        self.tabs.setUsesScrollButtons(False)
        self.tabs.tabBar().setElideMode(Qt.ElideRight)
        # macOS centres the tabs; on the left they line up with the rest.
        # No frame around the pages, just a rule under the tabs: the
        # section heading above already says where the analysis begins.
        # Not Qt's document mode, which macOS draws as a pale grey bar.
        self.tabs.setStyleSheet(
            "QTabWidget::tab-bar { alignment: left; }"
            "QTabWidget::pane { border: none;"
            " border-top: 1px solid palette(mid); }"
        )
        for panel in (self.regions_widget, self.roi_widget):
            index = self.tabs.addTab(panel, panel.title)
            self.tabs.setTabToolTip(index, panel.title)
        self.tabs.currentChanged.connect(self._on_tab_changed)

        # The main view's own switches go onto the main view; only where
        # its canvas cannot be reached do they stay in the panel.
        overlay_row = QHBoxLayout()
        if not self._float_view_controls():
            plane_row = QHBoxLayout()
            plane_row.setSpacing(0)
            for button in self.plane_buttons.values():
                plane_row.addWidget(button)
            self.ortho_widget.add_controls(plane_row)
            overlay_row.addWidget(self.overlay_button)
            overlay_row.addWidget(self.blend_slider, 1)
            overlay_row.addWidget(self.expert_box)

        # Three groups, and inside Data a label per row rather than a
        # frame per source: the frames cost height and said what the
        # labels say.

        # Where the data comes from, and the button that fetches it, as
        # the panel's heading.
        self.ebrains_logo = logo_label(EBRAINS_LOGO, url=EBRAINS_URL)
        self.ebrains_logo.setToolTip(
            f"The maps are published on EBRAINS; click to open {EBRAINS_URL}"
        )
        # While something is loading the button is no use anyway, so the
        # status takes its place rather than opening a row of its own.
        self.task_progress.setFixedWidth(PROGRESS_WIDTH)
        header_row = QHBoxLayout()
        header_row.addWidget(self.ebrains_logo)
        header_row.addWidget(self.task_progress)
        header_row.addWidget(self.login_status, 1)
        header_row.addStretch(0)
        header_row.addWidget(self.save_setup_button)
        header_row.addWidget(self.load_setup_button)

        layout = QVBoxLayout()
        layout.addLayout(header_row)
        # Second lines that are there only while needed: what is loading,
        # too long to share the row with the mark, and a URL to copy.
        layout.addWidget(self.task_status)
        layout.addWidget(self.login_url)
        # Three groups in the order one works: what is loaded, how it is
        # looked at, what is computed from it.
        layout.addWidget(
            Section(
                "Data",
                self._labelled("Histology", self.resolution_box),
                self._labelled("5M", self.map_box),
                # Fetching the maps belongs to the data, not the panel; at
                # the right end, like the help in the other headings. The
                # progress goes to the top, next to the EBRAINS mark.
                after_rule=(self.sign_in_button,),
            )
        )
        # Help at the right end of the heading, for the section as a whole.
        help_button = self.ortho_widget.help_button
        self.ortho_widget._controls_row.removeWidget(help_button)
        layout.addWidget(
            Section(
                "View & Navigation",
                self.ortho_widget,
                overlay_row,
                after_rule=(help_button,),
            )
        )
        # Atlas, hemisphere and area above the tabs: both tabs work on them.
        self.analysis_help_button = QToolButton()
        self.analysis_help_button.setText("?")
        self.analysis_help_button.setToolTip("What the analysis controls do")
        self.analysis_help_button.clicked.connect(self.show_analysis_help)
        analysis = Section(
            "Atlas-guided analysis",
            self.regions_widget.shared_controls,
            self.tabs,
            after_rule=(self.analysis_help_button,),
        )
        layout.addWidget(analysis, 1)

        self.setLayout(layout)
        # Explicitly, or the layout hands the widget its own minimum - the
        # sum of what every control asks for - and the dock opens at that.
        self.setMinimumWidth(PANEL_WIDTH)

        self.follow_slices()
        # Checking a radio button does not fire for the viewer, so the
        # plane it starts on has to be applied by hand.
        self.apply_plane()
        self.show_layer_controls(self.expert_box.isChecked())
        self.refresh_sign_in_button()
        self.use_canonical_orientation()
        self.start_up()

    def start_up(self) -> None:
        """Offer BigBrain at once, and whatever maps are already known.

        A cached listing is used without a token: the bucket is private, but
        a volume already in the cache needs no further permission. Everything
        runs in the background, so opening the plugin stays instant.
        """
        self.list_histology()
        # siibra's names for the atlases; the keys stand in until then,
        # and for good if siibra cannot be reached.
        self.run_task(
            parcellation_names,
            "Naming the atlases...",
            self.regions_widget.name_atlases,
            "Could not name the atlases",
        )
        if ebrains_token():
            self.list_maps()
            return
        known = cached_listing()
        if known:
            self._maps_listed = True
            self._fill_maps(known)
            return
        # Nothing to list without signing in, but an own file still works.
        self._fill_choices(self.map_box, (), "5M")
        if not cached_listing(prefix=HISTOLOGY_PREFIX):
            self.offer_first_download()

    def offer_first_download(self) -> QMessageBox:
        """On a first start, ask whether to sign in and fetch the maps now.

        Without a token and without a cached listing the panel has nothing
        to show, and nothing on screen said why. Opened with ``open``, not
        ``exec``, so it does not block - neither napari's start nor a test.
        """
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Question)
        box.setWindowTitle(f"{DISPLAY_NAME} - first start")
        box.setText(
            "No maps have been downloaded yet. Sign in to EBRAINS now and "
            "retrieve the BigBrain and 5M maps?"
        )
        box.setInformativeText(FIRST_START_HINT)
        retrieve = box.addButton("Retrieve maps", QMessageBox.AcceptRole)
        box.addButton("Later", QMessageBox.RejectRole)
        box.setDefaultButton(retrieve)
        box.finished.connect(
            lambda _result: self.sign_in() if box.clickedButton() is retrieve else None
        )
        box.open()
        self._first_start_box = box
        return box

    def _on_resolution_chosen(self, index: int) -> None:
        """Load the chosen BigBrain variant."""
        if index < 0 or not self._histology_listed:
            return
        self._chose(self.resolution_box, "BIGBRAIN")

    def _on_resolution_activated(self, _index: int) -> None:
        self._open_file_entry(
            self.resolution_box, "BIGBRAIN", "Open a BigBrain volume from disk"
        )

    def _load_choice(self, layer_name: str, entry) -> None:
        """Load a dropdown entry, whether it names a bucket object or a file."""
        if entry is None:
            return
        if entry.startswith(LOCAL_PREFIX):
            path = entry[len(LOCAL_PREFIX) :]
            name = self.display_for(layer_name, path).name
            self.load_volume(
                layer_name, LocalNiftiSource(path), description=name or Path(path).name
            )
            return
        name = self.display_for(layer_name, entry).name
        self.load_volume(
            layer_name,
            DataProxySource(entry),
            description=name or Path(entry).name.split(".")[0],
        )

    def _on_map_chosen(self, index: int) -> None:
        """Load the chosen map as 5M."""
        if index < 0 or not self._maps_listed:
            return
        self._chose(self.map_box, "5M")

    def _on_map_activated(self, _index: int) -> None:
        self._open_file_entry(self.map_box, "5M", "Open a 5M map from disk")

    def _chose(self, box: QComboBox, layer_name: str) -> None:
        """Load the selected entry, unless it is the file entry.

        That one is handled on ``activated`` instead, so remember this
        index as what to return to if its dialog is cancelled.
        """
        if box.currentData() == LOAD_FILE_ENTRY:
            return
        self._previous_index[layer_name] = box.currentIndex()
        self._load_choice(layer_name, box.currentData())

    def _open_file_entry(self, box: QComboBox, layer_name: str, caption: str) -> None:
        """Ask for a file when the user picks the file entry.

        Connected to ``activated``, not ``currentIndexChanged``: the entry
        can already be the current one, and picking it again is then not a
        change. ``activated`` fires on the user's choice either way, and
        never when the index is set from code.
        """
        if box.currentData() != LOAD_FILE_ENTRY:
            return
        if not self.load_from_file(layer_name, caption):
            with _blocked(box):
                box.setCurrentIndex(self._previous_index[layer_name])

    def _on_tab_changed(self, index: int) -> None:
        """Compute the panel the user just switched to.

        Only the selected tab is unhidden, so only it recomputes on layer
        changes. That is what keeps the slow panel out of the way.
        """
        panel = self.tabs.widget(index)
        if isinstance(panel, AnalysisPanel):
            panel.compute()

    @holding_canvas
    def add_image(
        self,
        nimg,
        layer_name: str,
        description: str = "",
        source_name: str = "",
        **kwargs,
    ) -> None:
        """Add a nibabel image to the viewer at its own world position.

        The data is passed through untransposed. Transposing it while handing
        napari the unchanged affine put every voxel at the wrong world
        coordinate, which is what made the overlay miss: the affine maps
        index (i, j, k), so the array must still be indexed that way.

        There is one layer per role. A new volume for a role that already has
        one goes into that layer: it keeps its place in the list and what
        the user set on it, such as opacity or visibility, while data, name,
        colormap and contrast follow the new volume and display.yaml.
        ``source_name`` is the file the rules are matched against; without
        it, ``description`` is.
        """
        existing = find_layer(self.viewer, layer_name)
        data = nimg.get_fdata()

        # Colormap, 3D rendering and contrast come from display.yaml: they
        # are properties of the data, not of the role. BigBrain staining,
        # for one, has a white background and wants gray_r and minip.
        display = self.display_for(layer_name, source_name or description)
        self._display[layer_name] = display
        limits = display.range or display_range(data)
        settings = {
            "name": layer_title(layer_name, description),
            "rendering": display.rendering,
            "colormap": display.colormap,
            "contrast_limits": limits,
        }
        settings.update(kwargs)

        if existing is not None:
            layer = existing
            self.rename_held(layer, settings.pop("name"))
            layer.data = data
            layer.affine = nimg.affine
            low, high = settings.pop("contrast_limits")
            layer.contrast_limits_range = (
                min(low, float(np.nanmin(data))),
                max(high, float(np.nanmax(data))),
            )
            layer.contrast_limits = (low, high)
            for key, value in settings.items():
                setattr(layer, key, value)
        else:
            settings.setdefault("blending", "translucent")
            settings.setdefault("opacity", 1)
            settings["affine"] = nimg.affine
            # Units at creation, not after: a layer in pixels among layers
            # in millimetres, even until the next draw, makes napari call
            # them inconsistent and drop the scale bar.
            settings["units"] = WORLD_UNITS
            layer = self.viewer.add_image(data, **settings)
            self.protect_name(layer)
        if display.contrast == "slice":
            self.rescale_sliced_contrast()
        # Freshly loaded data is what the user is waiting to see, and it
        # need not be where the camera happens to point. Only the camera
        # moves; the zoom this costs is worth less than the look.
        self.frame_the_data()
        self.arrange_grid()
        self.restore_view()
        self.warn_about_mismatched_space(layer_name)
        self.refresh_panel()

    def refresh_panel(self) -> None:
        """Bring the shown panel up to date with what the viewer holds.

        A new volume or mask for a role goes into the existing layer, and
        replacing a layer's data fires no layer-list event, so the panels
        would not notice. The panel itself decides whether anything it
        reads changed.
        """
        tabs = getattr(self, "tabs", None)
        # None while the widget is being built: the mask list empties
        # itself before the tabs exist.
        if tabs is None:
            return
        # The navigation is always in sight, so always up to date.
        for panel in (self.ortho_widget, tabs.currentWidget()):
            if isinstance(panel, AnalysisPanel):
                panel.compute()

    def select_area(self, labels, label: int, affine, description: str) -> None:
        """Make one area of a labelled volume the region of interest."""
        self.show_roi(np.asarray(labels) == label, affine, description)

    @holding_canvas
    def show_roi(self, binary, affine, description: str = "") -> None:
        """Show a region of interest as an area.

        The region is an area, so it is drawn as one: the interior
        translucent, so the tissue underneath stays readable, and the border
        opaque on top of it, so the extent is unambiguous.
        """
        existing = find_layer(self.viewer, "MASK")
        if existing is not None:
            self.viewer.layers.remove(existing)
        binary = np.asarray(binary) > 0
        if not binary.any():
            notifications.show_info(f"{description or 'The region'} is empty.")
            self.arrange_grid()
            return
        layer = self.viewer.add_labels(
            core.outline_labels(binary),
            name=layer_title("MASK", description),
            affine=affine,
            opacity=1.0,
            units=WORLD_UNITS,
        )
        self.protect_name(layer)
        self.paint_mask(layer)
        self.arrange_grid()
        self.restore_view()
        self.warn_about_mismatched_space("MASK")

    @holding_canvas
    def show_roi_file(self, image, description: str) -> None:
        """Make a mask file the region, unless it is a label volume.

        Everything above zero counts, which a label volume answers with
        all of its labels at once: refused, with the reason.
        """
        values = np.unique(np.asarray(image.dataobj))
        if len(values) > MASK_LABEL_LIMIT:
            notifications.show_warning(
                f"{description} holds {len(values)} values, so it is a label "
                "volume rather than a mask. Split it into one mask per label."
            )
            return
        binary = np.asarray(image.dataobj) > 0
        if not binary.any():
            notifications.show_info(f"{description} is empty.")
            return
        existing = find_layer(self.viewer, "ROIFILE")
        if existing is not None:
            self.viewer.layers.remove(existing)
        layer = self.viewer.add_labels(
            core.outline_labels(binary),
            name=layer_title("ROIFILE", description),
            affine=image.affine,
            opacity=1.0,
            units=WORLD_UNITS,
        )
        self.protect_name(layer)
        self.paint_mask(layer)
        self.arrange_grid()
        self.warn_about_mismatched_space("ROIFILE")

    @holding_canvas
    def start_drawing(self):
        """Put a blank region layer on the 5M grid and pick up the brush.

        The 5M grid, as the coarser one: a brush there paints a region
        the size one means, and the layer stays small.

        Returns
        -------
        napari.layers.Labels or None
            None without a volume to draw on.
        """
        layer = find_layer(self.viewer, "DRAWN")
        if layer is None:
            reference = find_layer(self.viewer, "5M") or find_layer(
                self.viewer, "BIGBRAIN"
            )
            if reference is None:
                notifications.show_info(VOLUMES_TEXT)
                return None
            layer = self.viewer.add_labels(
                np.zeros(np.shape(reference.data), dtype=np.uint8),
                name=layer_title("DRAWN"),
                affine=reference.affine.affine_matrix,
                opacity=0.6,
                units=WORLD_UNITS,
            )
            self.protect_name(layer)
            layer.events.paint.connect(self._on_drawn_painted)
            self.arrange_grid()
        layer.selected_label = 1
        layer.mode = "paint"
        self.viewer.layers.selection.active = layer
        return layer

    def clear_drawing(self) -> None:
        """Erase the painted region, keeping the layer to paint on."""
        layer = find_layer(self.viewer, "DRAWN")
        if layer is None:
            return
        layer.data[...] = 0
        self._on_drawn_painted()

    def _on_drawn_painted(self, _event=None) -> None:
        """Show a stroke in both grid cells and have the region analysed."""
        for layer in self.viewer.layers:
            if layer.name in (layer_title("DRAWN"), DRAWN_OVERLAY):
                layer.refresh()
        self.roi_widget.painted()

    @holding_canvas
    def clear_roi(self) -> None:
        """Take the region of interest away."""
        existing = find_layer(self.viewer, "MASK")
        if existing is not None:
            self.viewer.layers.remove(existing)
        self.arrange_grid()

    def rescale_sliced_contrast(self) -> None:
        """Window each volume whose display says so on the shown slice.

        One window over the whole volume is set by the sections with the
        widest range and leaves the rest flat. BigBrain's useful range
        differs from section to section, so for it - and whatever else
        display.yaml marks ``contrast: slice`` - the window follows the
        slice.

        napari has a flag for this, and it is marked a hack in its own
        source: it sets the limits from inside the slice response, while
        the layer still holds the previous slice, and the thumbnail then
        zooms a three-dimensional array with two factors and raises. The
        slice is taken here instead, once napari has finished with it.
        """
        for role, display in self._display.items():
            if display.contrast == "slice":
                self._window_on_slice(find_layer(self.viewer, role))

    def _window_on_slice(self, layer) -> None:
        """Set one layer's contrast from the slice it currently shows."""
        if layer is None or self.viewer.dims.ndisplay != 2:
            return
        data = np.asarray(layer.data)
        order = tuple(self.viewer.dims.order)
        if data.ndim != 3 or not order:
            return
        axis = order[0]
        try:
            inverse = np.linalg.inv(np.asarray(layer.affine.affine_matrix))
        except np.linalg.LinAlgError:
            return
        point = np.asarray(self.viewer.dims.point, dtype=float)[:3]
        index = int(round((inverse @ np.r_[point, 1.0])[axis]))
        if not 0 <= index < data.shape[axis]:
            return
        shown = np.take(data, index, axis=axis)
        # A slice with nothing in it has nothing to window. Rescaling it
        # anyway put the background at the bottom of the range, and
        # gray_r draws the bottom white - so every empty slice came out
        # as a solid white plane at the ends of the stack.
        if float(np.ptp(shown)) <= 0:
            return
        low, high = display_range(shown)
        if high > low:
            layer.contrast_limits = (low, high)

    def _queue_contrast(self, _event=None) -> None:
        """Rescale once the slice napari is switching to has arrived."""
        self._contrast_timer.start()

    def follow_slices(self) -> None:
        """Rescale the histology whenever the shown slice changes."""
        events = getattr(self.viewer.dims, "events", None)
        for name in ("point", "order", "ndisplay"):
            emitter = getattr(events, name, None)
            if emitter is not None:
                emitter.connect(self._queue_contrast)

    def show_layer_names(self) -> None:
        """Write each volume's name into its own view.

        Side by side the two cells are otherwise unlabelled, and the layer
        list that would have said which is which is hidden by default.
        Overlaid there is one view, so both names would land in the same
        corner on top of each other, and the panel says what is loaded
        anyway.

        Only the two volumes are named. The mask shares a cell with each
        of them, and a third name would land on the other two.

        Each also gets a small colour bar, at the bottom right of its cell,
        so the grey or colour values can be read; hidden overlaid, like
        the names.
        """
        for role in ("BIGBRAIN", "5M"):
            layer = find_layer(self.viewer, role)
            if layer is None:
                continue
            overlay = getattr(layer, "_overlays", {}).get("layer_name")
            if overlay is None:
                logger.debug("Layer cannot show its name")
                continue
            overlay.visible = not self.overlaid()
            colorbar = layer._overlays.get("colorbar")
            if colorbar is not None:
                colorbar.position = "bottom_right"
                colorbar.size = COLORBAR_SIZE
                colorbar.font_size = COLORBAR_FONT_SIZE
                colorbar.visible = not self.overlaid()

    def protect_name(self, layer) -> None:
        """Hold a layer to the name it was given.

        The name is the role: :func:`role_of` reads it to decide which
        volume an analysis compares, so a rename in napari's layer list
        detaches the layer from every panel without any sign that it has.
        napari has no read-only name, but the change can be taken back the
        moment it happens, and said out loud so it is not a mystery.

        Parameters
        ----------
        layer : napari.layers.Layer
            The layer to hold. Its current name is the one kept.
        """
        layer.metadata["held_name"] = layer.name

        def restore(_event=None):
            given = layer.metadata.get("held_name", layer.name)
            if layer.name == given:
                return
            # Assigning fires this again; the second pass matches and stops.
            layer.name = given
            notifications.show_warning(
                f"{given} keeps its name: the analyses find it by that name."
            )

        try:
            layer.events.name.connect(restore)
        except AttributeError:
            logger.debug("Layer has no name event to guard")

    def rename_held(self, layer, name: str) -> None:
        """Rename a layer that :meth:`protect_name` holds, on purpose."""
        layer.metadata["held_name"] = name
        layer.name = name

    def paint_mask(self, layer) -> None:
        """Fill the region translucently and draw its border solid."""
        try:
            from napari.utils.colormaps import DirectLabelColormap

            layer.colormap = DirectLabelColormap(
                color_dict={
                    None: (0.0, 0.0, 0.0, 0.0),
                    1: MASK_FILL,
                    2: MASK_EDGE,
                }
            )
        except (ImportError, AttributeError, ValueError):
            logger.debug("Viewer does not support per-label colours")

    def atlas_layer(self):
        """The layer holding the Regions panel's parcellation, or None."""
        for layer in self.viewer.layers:
            if layer.name.startswith(f"{ATLAS_TITLE}:"):
                return layer
        return None

    @holding_canvas
    def show_atlas(self, labels, affine, description: str) -> None:
        """Put the parcellation the Regions panel walks into the viewer.

        It shows nothing until an area is picked in the plot: only the
        selected label is drawn, and label 0 is the background.
        """
        labels = np.asarray(labels).astype(np.int32)
        name = f"{ATLAS_TITLE}: {description}"
        layer = self.atlas_layer()
        if layer is None:
            layer = self.viewer.add_labels(
                labels, name=name, affine=affine, opacity=0.7, units=WORLD_UNITS
            )
            self.paint_highlight(layer)
        else:
            layer.data = labels
            layer.affine = affine
            layer.name = name
        layer.show_selected_label = True
        layer.selected_label = 0
        self.arrange_grid()

    def paint_highlight(self, layer) -> None:
        """Every area in one colour: only one is ever shown at a time."""
        try:
            from napari.utils.colormaps import DirectLabelColormap

            layer.colormap = DirectLabelColormap(
                color_dict={None: HIGHLIGHT_COLOR, 0: (0.0, 0.0, 0.0, 0.0)}
            )
        except (ImportError, AttributeError, ValueError):
            logger.debug("Viewer does not support per-label colours")

    def highlight_area(self, label: int | None) -> None:
        """Show one area of the atlas, or none."""
        for layer in (self.atlas_layer(), self._layer_named(ATLAS_OVERLAY)):
            if layer is not None:
                layer.selected_label = label or 0

    def go_to_area(self, labels, label: int, affine) -> None:
        """Move slice and camera to the area's voxel nearest its centroid.

        The nearest voxel, not the centroid itself: a curved area such as
        V1 has its centroid outside, and the slice through it would miss.
        """
        voxels = np.argwhere(np.asarray(labels) == label)
        if not len(voxels):
            return
        centre = voxels.mean(axis=0)
        inside = voxels[np.argmin(((voxels - centre) ** 2).sum(axis=1))]
        world = (np.asarray(affine) @ np.r_[inside, 1.0])[:3]
        for axis, value in enumerate(world):
            self.viewer.dims.set_point(axis, float(value))
        self.viewer.camera.center = tuple(float(value) for value in world)

    def _layer_named(self, name: str):
        return self.viewer.layers[name] if name in self.viewer.layers else None

    def warn_about_mismatched_space(self, layer_name: str) -> None:
        """Flag a volume that does not sit where the others sit.

        siibra serves BigBrain in its own histological space while the maps
        are in MNI, so they simply do not overlay. Saying so beats leaving
        the user to wonder why the registration looks broken.

        What is compared is where the volumes land in the world, not their
        matrices. A 0.34 mm BigBrain and a 1 mm map have nothing in common
        matrix-wise and overlay perfectly.
        """
        added = find_layer(self.viewer, layer_name)
        if added is None:
            return
        box = core.world_box(np.shape(added.data), added.affine.affine_matrix)
        for role in LAYERS:
            if role == layer_name:
                continue
            other = find_layer(self.viewer, role)
            if other is None:
                continue
            shared = core.boxes_overlap(
                box,
                core.world_box(np.shape(other.data), other.affine.affine_matrix),
            )
            if shared < MIN_SHARED_EXTENT:
                notifications.show_warning(
                    f"{added.name} and {other.name} are not in the same "
                    f"space; they share {shared:.0%} of the smaller one's "
                    "extent, so the overlay and the analyses will not line up."
                )
                return

    @holding_canvas
    def arrange_grid(self) -> None:
        """Overlay the region and the atlas on both volumes, without a cell.

        napari's grid puts each layer in its own square. Grouping them with
        ``stride = 1 + overlays`` and a second copy of each overlay yields
        two views, BIGBRAIN and 5M, each with the overlays on top, rather
        than a view per layer.
        """
        layers = self.viewer.layers
        for copy in (MASK_OVERLAY, ATLAS_OVERLAY, ROIFILE_OVERLAY, DRAWN_OVERLAY):
            if copy in layers:
                layers.remove(copy)
        overlays = [
            layer
            for layer in (
                find_layer(self.viewer, "MASK"),
                self.atlas_layer(),
                find_layer(self.viewer, "ROIFILE"),
                find_layer(self.viewer, "DRAWN"),
            )
            if layer is not None
        ]
        if not overlays:
            self.viewer.grid.stride = 1
            return

        # Only the grid needs second copies, one per cell. Overlaid, the
        # two would sit on top of each other and draw everything twice.
        copies = []
        if self.viewer.grid.enabled and find_layer(self.viewer, "5M") is not None:
            copies = [self._overlay_copy(layer) for layer in overlays]

        # Order decides the grouping: each volume followed by its overlays.
        ordered = [
            find_layer(self.viewer, "BIGBRAIN"),
            *overlays,
            find_layer(self.viewer, "5M"),
            *copies,
        ]
        for position, layer in enumerate(
            [entry for entry in ordered if entry is not None]
        ):
            layers.move(layers.index(layer.name), position)
        self.viewer.grid.stride = 1 + len(overlays)

    def _overlay_copy(self, layer):
        """The second-cell copy of a region or the atlas.

        Units here too: one layer in pixels among layers in millimetres
        makes napari call them inconsistent and give up on the scale bar.
        """
        if layer is self.atlas_layer():
            copy = self.viewer.add_labels(
                layer.data,
                name=ATLAS_OVERLAY,
                affine=layer.affine.affine_matrix,
                opacity=0.7,
                units=WORLD_UNITS,
            )
            self.paint_highlight(copy)
            copy.show_selected_label = True
            copy.selected_label = layer.selected_label
            return copy
        if layer is find_layer(self.viewer, "ROIFILE"):
            copy = self.viewer.add_labels(
                layer.data,
                name=ROIFILE_OVERLAY,
                affine=layer.affine.affine_matrix,
                opacity=1.0,
                units=WORLD_UNITS,
            )
            self.paint_mask(copy)
            return copy
        if layer is find_layer(self.viewer, "DRAWN"):
            # The same array, so a stroke in either cell is one region.
            copy = self.viewer.add_labels(
                layer.data,
                name=DRAWN_OVERLAY,
                affine=layer.affine.affine_matrix,
                opacity=layer.opacity,
                units=WORLD_UNITS,
            )
            copy.events.paint.connect(self._on_drawn_painted)
            return copy
        return self.viewer.add_image(
            layer.data,
            name=MASK_OVERLAY,
            affine=layer.affine.affine_matrix,
            colormap="red",
            opacity=0.4,
            blending="translucent",
            units=WORLD_UNITS,
        )

    def run_task(
        self, work, label: str, on_done, failure: str, role: str | None = None
    ) -> BackgroundTask:
        """Run ``work`` off the GUI thread and hand its result to ``on_done``.

        Everything that touches the network goes through here: a BigBrain
        fetch takes up to two minutes and a bucket download tens of seconds.
        ``role`` is the volume the work is for, if any: its message goes
        over that volume's view.
        """
        # An expired token is renewed and the work tried once more, so a
        # long session does not end in a bare HTTP 401.
        session = self._session
        task = BackgroundTask(lambda: with_fresh_token(work, session), label=label)
        task.role = role
        if not self._tasks:
            # A new burst: the count starts again.
            self._batch_total = self._batch_done = 0
        self._batch_total += 1
        self._tasks.append((task, on_done, failure))
        task.start()
        self._task_timer.start(200)
        self._refresh_task_status()
        return task

    def load_volume(
        self,
        layer_name: str,
        source: VolumeSource,
        resolution_mm: float | None = None,
        description: str = "",
    ) -> BackgroundTask:
        """Fetch ``source`` in the background and add it as ``layer_name``.

        ``description`` names the loaded volume in the viewer; it defaults to
        the source's own name.
        """
        description = description or source.name
        title = LAYER_TITLES[layer_name]
        return self.run_task(
            lambda: source.fetch(resolution_mm=resolution_mm),
            f"Loading {description}...",
            lambda image: self.add_image(
                image,
                layer_name=layer_name,
                description=description,
                source_name=source.name,
            ),
            f"Failed to load {title}",
            role=layer_name,
        )

    def _poll_tasks(self) -> None:
        """Deliver the results of finished tasks and report the failures."""
        done = [entry for entry in self._tasks if not entry[0].running]
        for entry in done:
            self._tasks.remove(entry)
        self._batch_done += len(done)
        for task, on_done, failure in done:
            if task.error:
                logger.error("%s: %s", failure, task.error)
                notifications.show_error(f"{failure}: {task.error}")
                if isinstance(task.failure, NotSignedIn):
                    # The dead token is gone: offer to sign in again.
                    self._session = None
                    self.refresh_sign_in_button()
            elif task.result is not None:
                on_done(task.result)
        if not self._tasks:
            self._task_timer.stop()
        self._refresh_task_status()

    def _refresh_task_status(self) -> None:
        """Show what is running, with a busy indicator while anything is."""
        self.task_text = "\n".join(task.label for task, _, _ in self._tasks)
        self.task_status.setText(self.task_heading())
        self.refresh_status_slot()
        self.cover_while_loading()

    def task_heading(self) -> str:
        """The first running task, numbered in its burst: "1/3: Loading ...".

        Without the number when it is the only one. Empty when idle.
        """
        if not self._tasks:
            return ""
        label = self._tasks[0][0].label or "Loading..."
        if self._batch_total <= 1:
            return label
        current = min(self._batch_done + 1, self._batch_total)
        return f"{current}/{self._batch_total}: {label}"

    def cover_while_loading(self) -> None:
        """Hide the layers behind a message while something is loading.

        Swapping a volume takes several steps - the old layer goes, a new
        one arrives, the grid is rebuilt around it - and the viewer draws
        each one. What it draws in between is a cell holding one layer
        instead of two, framed as if it were the whole picture, which
        looks like somebody zoomed into a handful of pixels.

        There is no way to batch those steps, so the layers are hidden
        for the duration and the canvas says what it is waiting for.
        Nothing moves while it is covered, and the view is the same one
        afterwards as before.
        """
        busy = bool(self._tasks)
        messages: dict[str | None, list[str]] = {}
        for task, _, _ in self._tasks:
            role = getattr(task, "role", None)
            role = role if role in VIEW_ROLES else None
            messages.setdefault(role, []).append(task.label or "Loading...")
        self.show_messages({role: "\n".join(lines) for role, lines in messages.items()})
        covered = [find_layer(self.viewer, role) for role in LAYERS]
        covered += [layer for layer in self.viewer.layers if layer.name == MASK_OVERLAY]
        for layer in covered:
            if layer is not None:
                layer.visible = not busy

    def show_message(self, text: str) -> None:
        """Put one message in the middle of the canvas, or take it away."""
        self.show_messages({None: text} if text else {})

    def show_messages(self, messages: dict) -> None:
        """Say over each view what is loading into it.

        The grid stacks histology above 5M, so a load for one of them is
        named in the middle of its own half; anything not for a volume, and
        everything while the two are overlaid in one view, in the middle.
        napari's own text overlay has six corners and edges to sit at and
        no middle, so labels are placed on the canvas directly. Where that
        cannot be reached - headless, or a napari that keeps its Qt side
        elsewhere - the overlay takes all of it, one line each, at the top
        centre, which is at least not the bottom right where the warnings
        pile up.

        Parameters
        ----------
        messages : dict
            ``{role or None: text}``; a missing or empty entry takes that
            message away.
        """
        order = [*VIEW_ROLES, None]
        canvas = self._message_canvas()
        if canvas is None:
            overlay = getattr(self.viewer, "text_overlay", None)
            if overlay is None:
                return
            text = "\n".join(messages[role] for role in order if messages.get(role))
            overlay.text = text
            overlay.visible = bool(text)
            for name, value in (
                ("position", MESSAGE_POSITION),
                ("font_size", MESSAGE_SIZE),
            ):
                try:
                    setattr(overlay, name, value)
                except (AttributeError, ValueError):
                    logger.debug("Overlay has no %s", name)
            return

        split = bool(getattr(self.viewer.grid, "enabled", False))
        if not split:
            joined = "\n".join(messages[role] for role in order if messages.get(role))
            messages = {None: joined} if joined else {}
        # Where each sits, as a fraction of the canvas height.
        heights = {VIEW_ROLES[0]: 0.25, VIEW_ROLES[1]: 0.75, None: 0.5}
        for role in order:
            label = self._message_label(role, canvas)
            text = messages.get(role, "")
            label.setText(text)
            label.setVisible(bool(text))
            if text:
                label.adjustSize()
                label.move(
                    (canvas.width() - label.width()) // 2,
                    int(canvas.height() * heights[role]) - label.height() // 2,
                )
                label.raise_()

    @contextlib.contextmanager
    def canvas_held(self):
        """Keep the viewer's canvas from drawing until the block ends.

        Nested holds release once, at the outermost. Without a Qt canvas
        (headless, or a stub) there is nothing to hold.
        """
        canvas = self._message_canvas()
        if canvas is None or not canvas.updatesEnabled():
            yield
            return
        canvas.setUpdatesEnabled(False)
        try:
            yield
        finally:
            canvas.setUpdatesEnabled(True)
            canvas.update()

    def _message_canvas(self):
        """The viewer's Qt canvas, or None where there is none to reach."""
        viewer = getattr(getattr(self.viewer, "window", None), "_qt_viewer", None)
        return getattr(getattr(viewer, "canvas", None), "native", None)

    def _message_label(self, role, canvas) -> QLabel:
        """The label for ``role``'s view, made the first time it is needed."""
        if role in self._canvas_messages:
            return self._canvas_messages[role]
        label = QLabel("", canvas)
        label.setAlignment(Qt.AlignCenter)
        label.setStyleSheet(
            f"color: {IMAGE_FOREGROUND}; background: rgba(0, 0, 0, 160);"
            f" padding: 10px; border-radius: 6px; font-size: {MESSAGE_SIZE}pt;"
        )
        label.hide()
        self._canvas_messages[role] = label
        return label

    def refresh_status_slot(self) -> None:
        """Keep one thing at a time in the heading row.

        Asking to sign in, confirming the login, and waiting for data are
        three steps of one errand, and only one of them is ever current.
        Each takes the row in turn: the button while there is nothing to
        wait for, the confirmation while the browser has it, the progress
        while something is loading.

        The URL itself gets the line underneath, which exists only while
        there is a URL on it: it is there to be copied out of, and a
        field narrow enough for the heading row would not serve that.
        """
        waiting = self._login is not None and bool(self.login_url.text())
        busy = bool(self._tasks)
        self.login_url.setVisible(waiting)
        self.login_status.setVisible(bool(self.login_status.text()) and not busy)
        self.task_progress.setVisible(busy)
        self.task_status.setVisible(busy)
        self.sign_in_button.setVisible(not (waiting or busy))

    def setup(self) -> dict:
        """The panel's complete state, as something that can be written out.

        Everything a reader needs to arrive at the same picture: which
        volumes, which mask, which atlas and area, and how it is being
        looked at. Volumes are named by their dropdown entry - a bucket
        object or a local path - rather than by their contents, so a setup
        stays small and refers to data rather than carrying it.

        Returns
        -------
        dict
            JSON-serialisable.
        """
        return {
            "schema": SETUP_SCHEMA,
            "version": SETUP_VERSION,
            "data": {
                "histology": self.resolution_box.currentData(),
                "5m": self.map_box.currentData(),
            },
            "areas": {
                "parcellation": self.regions_widget.atlas_box.currentData(),
                "hemisphere": self.regions_widget.hemisphere(),
                "area": self.regions_widget.selected_name(),
                "colour": self.regions_widget.colour_name(),
                "show": (
                    None
                    if self.regions_widget._shown_categories is None
                    else sorted(self.regions_widget._shown_categories)
                ),
            },
            "view": {
                "plane": self.current_plane(),
                "overlay": self.overlaid(),
                "blend": self.blend_slider.value() / BLEND_STEPS,
                "layer_controls": self.expert_box.isChecked(),
                "navigation": self.ortho_widget.modality(),
            },
            "analysis": {
                "panel": self.tabs.tabText(self.tabs.currentIndex()),
                "roi_source": self.roi_widget.source(),
            },
        }

    def apply_setup(self, setup: dict) -> None:
        """Restore a saved setup.

        The view is set first and the volumes last, so that the loads -
        which run in the background - arrive into the view they were
        saved in.

        Parameters
        ----------
        setup : dict
            As produced by :meth:`setup`.

        Raises
        ------
        ValueError
            If the file is not a setup, or is from a later version.
        """
        if setup.get("schema") != SETUP_SCHEMA:
            raise ValueError("Not a big5-napari setup.")
        version = setup.get("version", 0)
        if version > SETUP_VERSION:
            raise ValueError(
                f"Setup version {version} is newer than this plugin understands."
            )

        view = setup.get("view", {})
        plane = view.get("plane")
        if plane in self.plane_buttons:
            self.plane_buttons[plane].setChecked(True)
            self._on_plane_chosen()
        self.expert_box.setChecked(bool(view.get("layer_controls")))
        self.blend_slider.setValue(
            int(round(BLEND_STEPS * float(view.get("blend", 0.5))))
        )
        self.overlay_button.setChecked(bool(view.get("overlay")))
        self.ortho_widget.set_modality(view.get("navigation") or "Histology")

        self.roi_widget.set_source(setup.get("analysis", {}).get("roi_source", "Area"))
        panel = setup.get("analysis", {}).get("panel")
        panel = RENAMED_TABS.get(panel, panel)
        for index in range(self.tabs.count()):
            if self.tabs.tabText(index) == panel:
                self.tabs.setCurrentIndex(index)
                break

        data = setup.get("data", {})
        for box, entry in (
            (self.resolution_box, data.get("histology")),
            (self.map_box, data.get("5m")),
        ):
            self._select_entry(box, entry)

        if data.get("mask"):
            notifications.show_info(
                f"The setup narrows to the mask {data['mask']}; masks are no"
                " longer offered, so the analysis runs on all voxels."
            )

        # Version 1 kept the atlas with a thresholded region; the region
        # has no place now, the atlas has.
        areas = setup.get("areas") or {
            "parcellation": data.get("roi", {}).get("parcellation")
        }
        panel = self.regions_widget
        panel.pending_area = areas.get("area")
        side = areas.get("hemisphere")
        if side:
            panel.set_hemisphere(side, notify=False)
        self._select_entry(panel.atlas_box, areas.get("parcellation"))
        colour = panel.colour_box.findText(
            (areas.get("colour") or BY_TYPE).removesuffix(DRAFT_SUFFIX) + DRAFT_SUFFIX
        )
        if colour >= 0 and panel.colour_box.isEnabled():
            panel.colour_box.setCurrentIndex(colour)
        panel.set_shown_categories(areas.get("show"))
        panel._on_setting_changed()

    def _select_entry(self, box: QComboBox, entry) -> None:
        """Choose the entry carrying ``entry``, if the box still has it."""
        if entry is None:
            return
        index = box.findData(entry)
        if index < 0:
            notifications.show_warning(f"The setup asks for {entry}, which is gone.")
            return
        box.setCurrentIndex(index)

    def save_setup(self) -> None:
        """Write the current setup to a file the user picks."""
        path, _ = QFileDialog.getSaveFileName(
            self, "Save setup", downloads_path("big5-setup.json"), SETUP_FILTER
        )
        if not path:
            return
        Path(path).write_text(json.dumps(self.setup(), indent=2))
        notifications.show_info(f"Saved {Path(path).name}")

    def load_setup(self) -> None:
        """Read a setup from a file the user picks and apply it."""
        path, _ = QFileDialog.getOpenFileName(self, "Load setup", "", SETUP_FILTER)
        if not path:
            return
        try:
            self.apply_setup(json.loads(Path(path).read_text()))
        except (OSError, ValueError, json.JSONDecodeError) as error:
            notifications.show_error(f"Could not load the setup: {error}")

    def sizeHint(self):
        """Open at a sensible width rather than at the figures' width."""
        hint = super().sizeHint()
        hint.setWidth(PANEL_WIDTH)
        return hint

    def paint_icons(self, *_args) -> None:
        """Draw the header icons in the theme's text colour."""
        try:
            colour = get_theme(self.viewer.theme).text.as_hex()
        except (AttributeError, KeyError, ValueError):
            colour = FALLBACK_COLORS[1]
        self.save_setup_button.setIcon(theme_icon(SAVE_ICON, colour))
        self.load_setup_button.setIcon(theme_icon(LOAD_ICON, colour))
        # Drawn at twice the size, like the SVGs, for a sharp edge.
        self.sign_in_button.setIcon(cloud_icon(QColor(colour), 2 * ICON_SIZE))
        self.expert_box.setIcon(theme_icon(LAYERS_ICON, colour))

    def _labelled(self, text: str, row) -> QHBoxLayout:
        """Put a fixed-width label in front of a control.

        The labels share one fixed width, so every control beside them
        starts at the same place. That is what a frame per source used to
        do, with a lot more height.
        """
        label = QLabel(text)
        label.setFixedWidth(LABEL_WIDTH)
        outer = QHBoxLayout()
        outer.addWidget(label)
        if isinstance(row, QWidget):
            outer.addWidget(row, 1)
        else:
            outer.addLayout(row, 1)
        return outer

    def _file_button(self, layer_name: str, tooltip: str) -> QPushButton:
        """A narrow "..." button, so file loading stays out of the way."""
        button = QPushButton("...")
        button.setToolTip(tooltip)
        button.setFixedWidth(32)
        button.clicked.connect(
            lambda _checked=False, name=layer_name: self.load_from_file(name, tooltip)
        )
        return button

    def show_analysis_help(self) -> None:
        """Say what the main analysis controls do."""
        QMessageBox.information(self, "Atlas-guided analysis", ANALYSIS_HELP)

    def _float_view_controls(self) -> bool:
        """Put the plane, layer and overlay switches on the main view itself.

        They change what the main view shows, so they sit on it: the planes
        top right with the overlay and its fade under them, the layer arrow
        bottom left, each on a translucent grey patch.
        napari's scale bar moves to the bottom centre to make room.

        Returns
        -------
        bool
            False where there is no Qt canvas to put them on (headless, a
            stub viewer); the panel then keeps them in a row.
        """
        canvas = self._message_canvas()
        if canvas is None:
            return False
        planes = QHBoxLayout()
        planes.setSpacing(0)
        for button in self.plane_buttons.values():
            planes.addWidget(button)
        overlay = QHBoxLayout()
        overlay.setSpacing(PATCH_SPACING)
        overlay.addWidget(self.overlay_button)
        # The fade fills what the planes leave: one block, two rows.
        self.blend_slider.setMinimumWidth(OVERLAY_SLIDER_MIN)
        overlay.addWidget(self.blend_slider, 1)
        self._view_controls = (
            self._canvas_patch(canvas, self.expert_box),
            self._canvas_patch(canvas, planes, overlay),
        )
        self._view_canvas = canvas
        canvas.installEventFilter(self)
        self._place_view_controls()
        return True

    @staticmethod
    def _canvas_patch(canvas, *rows) -> QFrame:
        """A translucent grey patch on the canvas, one row per item.

        Parameters
        ----------
        canvas : QWidget
            The main view's Qt canvas.
        *rows : QWidget or QLayout
            Stacked top to bottom.
        """
        patch = QFrame(canvas)
        patch.setObjectName("viewControls")
        patch.setStyleSheet(
            f"#viewControls {{ background: {PATCH_COLOUR}; border-radius: 5px; }}"
        )
        column = QVBoxLayout(patch)
        # The patch follows its content's size, also once styling has
        # made the buttons taller than they were at construction.
        column.setSizeConstraint(QLayout.SetFixedSize)
        column.setContentsMargins(4, 4, 4, 4)
        column.setSpacing(4)
        for row in rows:
            if isinstance(row, QWidget):
                column.addWidget(row)
            else:
                column.addLayout(row)
        patch.adjustSize()
        patch.show()
        return patch

    def _place_view_controls(self) -> None:
        """Keep the patches in their corners as the canvas resizes.

        Planes and overlay sit top right: bottom right is where napari
        stacks its notifications, which would cover them.
        """
        canvas = self._view_canvas
        layers, view = self._view_controls
        layers.move(CANVAS_INSET, canvas.height() - CANVAS_INSET - layers.height())
        view.move(canvas.width() - CANVAS_INSET - view.width(), CANVAS_INSET)
        for patch in self._view_controls:
            patch.raise_()

    def eventFilter(self, watched, event) -> bool:  # noqa: N802 (Qt naming)
        """Follow the main view's size with the switches on it."""
        if (
            watched is getattr(self, "_view_canvas", None)
            and event.type() == QEvent.Resize
        ):
            self._place_view_controls()
        return super().eventFilter(watched, event)

    def show_layer_controls(self, shown: bool) -> None:
        """Show or hide napari's own layer list, layer controls and slider.

        They say the same things this panel says, in other words, and
        invite changes it cannot account for - the layer names carry the
        roles, and renaming one detaches it from every analysis. The slice
        slider below the view is what the navigation cuts do. Hidden by
        default, one toggle away for anyone who wants napari's contrast
        sliders or colormaps back.

        Parameters
        ----------
        shown : bool
            Whether napari's docks are visible.
        """
        viewer = getattr(self.viewer.window, "_qt_viewer", None)
        if viewer is None:
            logger.debug("Viewer has no Qt side to hide")
            return
        for name in ("dockLayerList", "dockLayerControls"):
            # Reading the property builds the dock, so this cannot be put
            # off until someone first ticks the box.
            dock = getattr(viewer, name, None)
            if dock is not None:
                dock.setVisible(shown)
        dims = getattr(viewer, "dims", None)
        if dims is not None:
            dims.setVisible(shown)

    def use_canonical_orientation(self) -> None:
        """Point the camera's vertical axis up, as brain viewers do."""
        try:
            self.viewer.camera.orientation = CANONICAL_ORIENTATION
        except (AttributeError, ValueError):
            logger.debug("Viewer does not support camera orientation")

    def frame_the_data(self) -> None:
        """Point the camera at the layers, without touching coordinates."""
        try:
            self.viewer.reset_view()
        except AttributeError:
            logger.debug("Viewer cannot reset its camera")

    def restore_view(self) -> None:
        """Put the chosen view back after the layer list changed.

        Swapping a map rebuilds the layers, and napari then falls back to
        its own default view. Someone who set the view to coronal to
        compare two maps wants it coronal for the second one too, and a
        fresh layer arrives opaque whatever the fade was set to.
        """
        self.apply_plane()
        self.apply_blend()
        self.show_layer_names()

    def overlaid(self) -> bool:
        """Whether both volumes share one view."""
        return self.overlay_button.isChecked()

    def _on_overlay_toggled(self, overlaid: bool) -> None:
        """Switch between a view per volume and both in the same one."""
        self.blend_slider.setEnabled(overlaid)
        self.viewer.grid.enabled = not overlaid
        self.arrange_grid()
        self.apply_blend()
        self.show_layer_names()

    def apply_blend(self, _value=None) -> None:
        """Fade between the two volumes with one slider.

        Two opacities moving against each other: at either end only one
        volume is left, in between both contribute. Side by side there is
        nothing to fade, so both are drawn solid.
        """
        fraction = self.blend_slider.value() / BLEND_STEPS
        wanted = {"BIGBRAIN": 1.0 - fraction, "5M": fraction}
        for role, opacity in wanted.items():
            layer = find_layer(self.viewer, role)
            if layer is not None:
                layer.opacity = opacity if self.overlaid() else 1.0

    def current_plane(self) -> str | None:
        """The plane the radio buttons are set to, or None for 3D."""
        for plane, button in self.plane_buttons.items():
            if button.isChecked():
                return plane
        return None

    def apply_plane(self) -> None:
        """Set the viewer to the chosen plane, leaving the camera alone."""
        plane = self.current_plane()
        if plane is None:
            self.viewer.dims.ndisplay = 3
            return
        self.viewer.dims.ndisplay = 2
        self.viewer.dims.order = PLANES[plane]
        self.use_canonical_orientation()

    def show_scale_bar(self) -> None:
        """Turn on napari's own scale bar, in millimetres.

        The volumes carry their world coordinates, so napari can size it
        itself; it is off by default and adapts as one zooms.
        """
        bar = getattr(self.viewer, "scale_bar", None)
        if bar is None:
            logger.debug("Viewer has no scale bar")
            return
        bar.visible = True
        bar.unit = "mm"
        try:
            # The corners hold the layer and overlay switches.
            bar.position = "bottom_center"
        except (AttributeError, ValueError):
            logger.debug("Scale bar cannot be moved")

    def follow_plane(self, plane: str) -> None:
        """Switch the main view to the plane a cut was clicked in.

        The radio buttons are moved too, or they would say one thing
        while the viewer shows another. Only the plane is applied, not
        the framing a radio click does: the click is about to put the
        camera somewhere precise, and reframing would undo it.

        Parameters
        ----------
        plane : str
            Capitalised plane name, as :attr:`PLANES` keys them.
        """
        button = self.plane_buttons.get(plane)
        if button is None or button.isChecked():
            return
        button.setChecked(True)
        self.apply_plane()

    def _on_plane_chosen(self, _button=None) -> None:
        """Switch planes and point the camera at the data again.

        Turning the world changes where the data is in view, and the
        camera stays put: switching to coronal otherwise looked at empty
        space. Framing moves the camera only - no coordinate changes.
        """
        self.apply_plane()
        self.frame_the_data()

    def point_camera_at(self, centre) -> None:
        """Move the camera to a world point. See :func:`point_camera_at`."""
        point_camera_at(self.viewer, centre)

    def slice_through(self, centre) -> None:
        """Move the shown slice. See :func:`slice_through`."""
        slice_through(self.viewer, centre)

    def zoom_to_box(self, width: float, height: float) -> None:
        """Zoom to a world rectangle. See :func:`zoom_to_box`."""
        zoom_to_box(self.viewer, width, height)

    def load_from_file(self, layer_name: str, caption: str) -> bool:
        """Ask for a NIfTI file and load it as ``layer_name``.

        Returns
        -------
        bool
            False if the dialog was cancelled, so a caller can put its
            dropdown back where it was.
        """
        file_path, _ = QFileDialog.getOpenFileName(self, caption, "", NIFTI_FILTER)
        if not file_path:
            return False
        name = Path(file_path).name
        self.show_local_choice(layer_name, name, file_path)
        self.load_volume(layer_name, LocalNiftiSource(file_path), description=name)
        return True

    def show_local_choice(self, layer_name: str, name: str, file_path: str) -> None:
        """Put a locally loaded file into its dropdown, selected.

        The box otherwise keeps pointing at a bucket entry that is not what
        is on screen. The entry carries the path, so re-selecting it after
        looking at something else reloads the same file.
        """
        box = {"BIGBRAIN": self.resolution_box, "5M": self.map_box}.get(layer_name)
        if box is None:
            return
        label = f"{name} (local)"
        with _blocked(box):
            existing = box.findText(label)
            if existing < 0:
                # Above the file entry, which stays last.
                existing = box.findData(LOAD_FILE_ENTRY)
                if existing < 0:
                    existing = box.count()
                box.insertItem(existing, label, LOCAL_PREFIX + file_path)
            box.setCurrentIndex(existing)
        self._previous_index[layer_name] = existing

    def read_the_bucket_again(self) -> None:
        """Re-read every folder, now that there is a token to read with.

        All of them, in one place. Each listing refuses to run twice, so
        each needs its guard cleared, and adding a folder without coming
        back here is how a folder went missing after a sign-in once
        already.
        """
        for flag, box, listing in (
            ("_maps_listed", self.map_box, self.list_maps),
            ("_histology_listed", self.resolution_box, self.list_histology),
        ):
            setattr(self, flag, False)
            if box is not None:
                box.clear()
            listing()

    def list_histology(self) -> None:
        """List the warped BigBrain variants, then load the first.

        These are already in ICBM space, unlike siibra's template, so they
        overlay the 5M maps. Falls back to the cached listing when there is
        no token, like the maps do.
        """
        if self._histology_listed:
            return
        self._histology_listed = True
        known = cached_listing(prefix=HISTOLOGY_PREFIX)
        if not self.signed_in():
            if known:
                self._fill_histology(known)
            else:
                # A listing could only fail: the bucket is private. The
                # first-start dialog asks to sign in instead, and an own
                # file can be loaded meanwhile.
                self._fill_choices(self.resolution_box, (), "BIGBRAIN")
            return
        self.run_task(
            lambda: list_catalog(prefix=HISTOLOGY_PREFIX),
            "Listing BigBrain variants...",
            self._fill_histology,
            "Could not list the BigBrain variants",
        )

    def _fill_histology(self, names) -> None:
        """Populate the box; the first entry loads straight away."""
        self._fill_choices(self.resolution_box, names, "BIGBRAIN")
        if self.resolution_box.currentData() is None:
            # An empty box looks the same as a refused listing. Say which.
            notifications.show_info(f"Nothing under {HISTOLOGY_PREFIX} in the bucket")
            return
        self._on_resolution_chosen(self.resolution_box.currentIndex())

    def signed_in(self) -> bool:
        """Whether there is a token to read the private bucket with.

        siibra's, which a login shares when siibra is installed, or the
        panel's own session, which a login sets either way.
        """
        return bool(ebrains_token() or self._session)

    def refresh_sign_in_button(self) -> None:
        """Label the button by what the session still needs EBRAINS for.

        Once the listing and the volumes are cached, signing in buys only a
        refresh, so the button says so rather than demanding a login.
        """
        known = bool(cached_listing())
        self.sign_in_button.setText("Update maps" if known else "Retrieve maps")
        self.sign_in_button.setToolButtonStyle(
            Qt.ToolButtonIconOnly if known else Qt.ToolButtonTextBesideIcon
        )
        if ebrains_token():
            self.sign_in_button.setToolTip("Signed in to EBRAINS")
            self.sign_in_button.setEnabled(False)
        else:
            self.sign_in_button.setToolTip(
                "Update maps - sign in to EBRAINS and read the bucket again"
                if known
                else "Sign in to EBRAINS to read the bucket"
            )
            self.sign_in_button.setEnabled(True)
        self.refresh_status_slot()

    def sign_in(self) -> None:
        """Start the device flow and poll it without blocking the GUI."""
        if ebrains_token():
            self.refresh_sign_in_button()
            return
        self._login = DeviceLogin()
        self._login_url_opened = False
        self.login_url.clear()
        self.login_url.hide()
        self.login_status.setText("Contacting EBRAINS...")
        self._login.start()
        self.sign_in_button.setEnabled(False)
        self.sign_in_button.setText("Waiting for browser login...")
        self.sign_in_button.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
        self._login_timer.start(200)
        # Poll at once: a flow that fails immediately would otherwise look
        # like it is still running until the first tick.
        self._poll_login()

    def show_login_url(self, url: str) -> None:
        """Display the URL so it survives, and try to open a browser.

        A notification disappears and a browser may not open at all, so the
        URL stays in a read-only field the user can copy from.
        """
        self.login_url.setText(url)
        self.login_url.setCursorPosition(0)
        self.refresh_status_slot()
        opened = False
        try:
            opened = webbrowser.open(url)
        except Exception:  # noqa: BLE001 - falls back to the visible URL
            logger.exception("Could not open a browser")
        self.login_status.setText(
            "Confirm the login in your browser."
            if opened
            else "Open this URL to confirm the login:"
        )
        self.refresh_status_slot()

    def _poll_login(self) -> None:
        """Check the running flow: show the URL, then report the outcome."""
        login = self._login
        if login is None:
            self._login_timer.stop()
            return

        url = login.verification_url
        if url and not self._login_url_opened:
            self._login_url_opened = True
            self.show_login_url(url)

        if login.running:
            return

        self._login_timer.stop()
        if login.error:
            self.login_status.setText(f"Sign-in failed: {login.error}")
            notifications.show_error(f"EBRAINS sign-in failed: {login.error}")
        elif login.token:
            self._session = login.session
            self.login_status.setText("")
            notifications.show_info("Signed in to EBRAINS.")
            self.read_the_bucket_again()
        elif not url:
            self.login_status.setText(
                "The flow ended without a verification URL. "
                "Run big5-napari --check-login in a terminal for details."
            )
        self._login = None
        self.refresh_sign_in_button()

    def list_maps(self) -> None:
        """Fetch the bucket listing once, then load the first map."""
        if self._maps_listed:
            return
        self._maps_listed = True
        self.run_task(
            lambda: list_catalog(prefix=DATA_PROXY_PREFIX),
            "Listing EBRAINS maps...",
            self._fill_maps,
            "Could not list the EBRAINS maps",
        )

    def _fill_maps(self, names) -> None:
        """Populate the box; selecting an entry starts the load."""
        self._fill_choices(self.map_box, names, "5M")
        if self.map_box.currentData() is None:
            notifications.show_info(f"Nothing under {DATA_PROXY_PREFIX} in the bucket")
            return
        self._on_map_chosen(self.map_box.currentIndex())

    def display_for(self, layer_name: str, file_name: str) -> Display:
        """How a file is shown in a role.

        What the folder's index says about the file, where it says
        anything; the rules in display.yaml for the rest.
        """
        role = DISPLAY_ROLES.get(layer_name)
        if role is None:
            return Display()
        name = Path(file_name).name
        shown = resolve(self._display_rules, role, name)
        info = self._map_info.get(layer_name, {}).get(name)
        return override(shown, info.display) if info is not None else shown

    def read_map_info(self, layer_name: str) -> None:
        """Take up the index last read for a role's folder, if any."""
        folder = ROLE_FOLDERS.get(layer_name)
        self._map_info[layer_name] = (
            {info.file: info for info in cached_index(folder)} if folder else {}
        )

    def _fill_choices(self, box: QComboBox, names, layer_name: str = "") -> None:
        """List the bucket objects, with the file entry last.

        Entries are labelled as display.yaml names them, the file name where
        it does not, and the list starts on the first entry display.yaml
        marks ``default``, else on the first. Selecting nothing when the
        listing is empty: the file entry would then sit at index 0 and
        open a dialog the moment the plugin starts.
        """
        self.read_map_info(layer_name)
        info = self._map_info.get(layer_name, {})
        start = 0
        with _blocked(box):
            box.clear()
            for index, object_name in enumerate(names):
                display = self.display_for(layer_name, object_name)
                box.addItem(display.name or Path(object_name).name, object_name)
                described = info.get(Path(object_name).name)
                tip = described.tooltip() if described else object_name
                box.setItemData(box.count() - 1, tip, Qt.ToolTipRole)
                if display.default and not start:
                    start = index
            box.addItem(LOAD_FILE_LABEL, LOAD_FILE_ENTRY)
            box.setCurrentIndex(start if names else -1)


NAVIGATION_HELP = """\
<p><b>The three cuts</b> - sagittal, coronal, axial - show where the main
view is.</p>
<ul>
<li><b>Click</b> in a cut: the main view goes there and switches to that
plane.</li>
<li><b>Drag a rectangle</b> in a cut: the main view zooms to it.</li>
<li><b>Scroll</b> over a cut: step through the slices of that plane.</li>
<li>The coloured <b>lines</b> are where the other two planes cut; the
colour bar on top of each cut names its plane. The yellow <b>box</b> is
what the main view shows.</li>
<li><b>5M</b>, bottom left on the cuts: cut through the 5M volume; off,
through the histology.</li>
</ul>
<p><b>The main view</b></p>
<ul>
<li><b>Ax, Cor, Sag, 3D</b>, top right on the main view: the plane it
shows.</li>
<li><b>Overlay</b>, under them: both volumes in one view;
the slider fades between them.</li>
<li><b>Layers</b>, bottom left on the main view: napari's own layer list
and controls.</li>
</ul>
"""
"""What the View & Navigation group does, behind its "?" button."""

ANALYSIS_HELP = """\
<p><b>Which areas</b></p>
<ul>
<li><b>Atlas</b> (left list): the parcellation whose areas are compared.</li>
<li><b>Area</b> (right list): the region of interest. Clicking a point in
Across atlas picks it too.</li>
<li><b>L, R</b>: the hemispheres. Both on averages each area over both
sides; one on takes that side only. One always stays on.</li>
</ul>
<p><b>Across atlas</b>: one point per area, its mean in the histology map
against its mean in the 5M map. r and rho are over the points shown; the
p-value comes from a spatial null model that keeps the maps'
autocorrelation.</p>
<ul>
<li><b>Colour list and funnel</b>: colour the points by cortex type or
network, and filter which categories are plotted.</li>
<li><b>Hover</b> names a point, <b>click</b> makes it the area, <b>drag</b>
zooms; the corners icon shows all again.</li>
</ul>
<p><b>Within region of interest</b>: the voxels of one region, histology
against 5M, from the chosen area, a mask file, or a region drawn in the
viewer.</p>
<p>The <b>arrow</b> icon saves the plot (PNG, PDF, SVG) or the numbers behind
it (CSV, TSV).</p>
"""
"""What the Analysis section does, behind its "?" button."""


class OrthoWidget(AnalysisPanel):
    """Sagittal, coronal and axial cuts through one volume, in a row.

    napari's own view shows one plane at a time, because ``dims.order`` is
    global. The three cuts say where that plane lies, and here the
    orientation can be fixed to the radiological convention: left is
    left, superior is up. A strip in the View group rather than a tab of
    its own, so it stays in sight while an area is analysed; one volume
    at a time, switchable, because the main view already shows both.
    """

    title = "Navigation"
    busy_subject = "views"
    figsize = (9, 3)
    dark_canvas = True
    figure_layout = None
    controls_above = True
    # The cuts are worth looking at before a region has been chosen; the
    # mask only decides where they are taken and what is outlined.
    needs_mask = False
    PLANES = ("sagittal", "coronal", "axial")
    MODALITIES = ("Histology", "5M")
    """What the cuts can show, in the order of the volumes in a result."""

    def __init__(self, viewer) -> None:
        super().__init__(viewer)
        # A strip, not a panel: what it shows needs no caption, and a
        # picture of it is the main view's screenshot.
        self.result_label.hide()
        self.save_button.hide()
        self.canvas.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
        self.canvas.setFixedHeight(self.strip_height(PANEL_WIDTH))

    def strip_height(self, width: int) -> int:
        """The canvas height that keeps the cells as the figure has them.

        Up to :data:`NAV_MAX_HEIGHT`: beyond it a wider dock spreads the
        cuts apart instead of enlarging them. The main view is where the
        brain is looked at; the plot below needs the height more.
        """
        across, down = self.figsize
        return max(1, min(NAV_MAX_HEIGHT, round(width * down / across)))

    def resizeEvent(self, event) -> None:
        """Keep the strip in proportion as the dock is widened."""
        super().resizeEvent(event)
        if self.canvas.width() <= 0:
            return
        height = self.strip_height(self.canvas.width())
        if height != self.canvas.height():
            self.canvas.setFixedHeight(height)

    def extra_controls(self):
        """Which volume the cuts show: a "5M" toggle on the cuts themselves.

        Off is histology. On the canvas, like the switches on the main
        view, so the panel spends no row on it.
        """
        self.modality_button = QToolButton(self.canvas)
        self.modality_button.setText(self.MODALITIES[1])
        self.modality_button.setCheckable(True)
        fit_toggle(self.modality_button)
        self.modality_button.setToolTip(
            "Cut through the 5M volume; off, through the histology"
        )
        self.modality_button.toggled.connect(self._on_modality_chosen)
        self.canvas.installEventFilter(self)
        row = QHBoxLayout()
        row.setSpacing(0)
        row.addStretch(1)
        self._controls_row = row
        self.help_button = QToolButton()
        self.help_button.setText("?")
        self.help_button.setToolTip("How to navigate")
        self.help_button.clicked.connect(self.show_help)
        row.addWidget(self.help_button)
        return row

    def eventFilter(self, watched, event) -> bool:  # noqa: N802 (Qt naming)
        """Keep the 5M toggle in the bottom left corner of the cuts."""
        if watched is self.canvas and event.type() in (QEvent.Resize, QEvent.Show):
            button = self.modality_button
            button.adjustSize()
            button.move(
                NAV_TOGGLE_INSET,
                self.canvas.height() - button.height() - NAV_TOGGLE_INSET,
            )
            button.raise_()
        return super().eventFilter(watched, event)

    def add_controls(self, controls: QHBoxLayout) -> None:
        """Put more controls in the row of switches, before the help."""
        row = self._controls_row
        row.insertLayout(row.indexOf(self.help_button), controls)
        row.insertSpacing(row.indexOf(self.help_button), 6)

    def show_help(self) -> None:
        """Say what clicking, dragging and scrolling do."""
        QMessageBox.information(self, "View & Navigation", NAVIGATION_HELP)

    def modality(self) -> str:
        """The volume the cuts show, one of :attr:`MODALITIES`."""
        return self.MODALITIES[int(self.modality_button.isChecked())]

    def set_modality(self, name: str) -> None:
        """Show another volume; unknown names are ignored."""
        if name in self.MODALITIES:
            self.modality_button.setChecked(name == self.MODALITIES[1])

    def _on_modality_chosen(self, *_args) -> None:
        """Draw the other volume; the cuts of both are already there."""
        if self.result is not None:
            self._replot()

    plane_requested = Signal(str)
    """Emitted with a capitalised plane name when a cut is clicked."""

    box_requested = Signal(float, float)
    """Emitted with a dragged region's width and height in millimetres."""

    # Which voxel axes a cut shows, and in which direction. core.cut
    # transposes each plane, so the horizontal axis comes first.
    AXES_OF = {
        "sagittal": (1, 2, 0),
        "coronal": (0, 2, 1),
        "axial": (0, 1, 2),
    }

    def analyze(self, bigbrain, m5, mask):
        # Kept so a click can re-cut without aligning the volumes again.
        self._aligned = (bigbrain, m5, mask)
        return self.cuts_at(core.mask_centre(mask))

    def cuts_at(self, index) -> tuple:
        """Both volumes cut at one voxel of the analysis grid."""
        bigbrain, m5, mask = self._aligned
        return (
            core.orthogonal_views(bigbrain, mask, index),
            core.orthogonal_views(m5, mask, index),
        )

    def connect_layers(self) -> None:
        """Also listen for pointing at the cuts."""
        super().connect_layers()
        self._aligned = None
        self._selectors: list = []
        self._fov_patches: list = []
        self.canvas.mpl_connect("scroll_event", self._on_scroll)
        self.canvas.mpl_connect("resize_event", self.fit_cuts)
        # Panning and zooming the main view fire in bursts, so the box
        # is redrawn once the burst has passed rather than per event.
        self._fov_timer = QTimer(self)
        self._fov_timer.setSingleShot(True)
        self._fov_timer.setInterval(FOV_DELAY_MS)
        self._fov_timer.timeout.connect(self.update_field_of_view)
        for emitter in self._view_events():
            emitter.connect(self._queue_fov)

    def _view_events(self):
        """Everything that moves what the main view covers."""
        found = []
        for owner, names in (
            (getattr(self.viewer, "camera", None), ("center", "zoom")),
            (getattr(self.viewer, "dims", None), ("point", "order", "ndisplay")),
        ):
            events = getattr(owner, "events", None)
            for name in names:
                emitter = getattr(events, name, None)
                if emitter is not None:
                    found.append(emitter)
        return found

    def _queue_fov(self, _event=None) -> None:
        self._fov_timer.start()

    def current_plane(self) -> str | None:
        """Which of the cuts the main view is currently showing."""
        dims = self.viewer.dims
        if getattr(dims, "ndisplay", 3) != 2:
            return None
        order = tuple(dims.order)
        for name in self.AXES_OF:
            if PLANES.get(name.capitalize()) == order:
                return name
        return None

    def field_of_view(self, plane: str):
        """The main view's extent as a box in a cut, or None.

        Returns
        -------
        tuple of float or None
            Left, bottom, width and height in the cut's own pixels.
        """
        horizontal, vertical, _ = self.AXES_OF[plane]
        grid = np.asarray(self.grid_affine)
        try:
            inverse = np.linalg.inv(grid)
        except np.linalg.LinAlgError:
            return None
        width, height = visible_world_size(self.viewer)
        if width <= 0 or height <= 0:
            return None

        world = list(np.asarray(self.viewer.dims.point, dtype=float)[:3])
        displayed = tuple(self.viewer.dims.displayed)
        centre = tuple(self.viewer.camera.center)[-len(displayed) :]
        for axis, value in zip(displayed, centre, strict=True):
            world[axis] = float(value)
        voxel = (inverse @ np.r_[world, 1.0])[:3]

        steps = [float(np.linalg.norm(grid[:3, axis])) for axis in range(3)]
        if min(steps[horizontal], steps[vertical]) <= 0:
            return None
        across = width / steps[horizontal]
        down = height / steps[vertical]
        return (
            voxel[horizontal] - across / 2,
            voxel[vertical] - down / 2,
            across,
            down,
        )

    def share_scale(self, axes, shapes) -> None:
        """Show the cuts at one scale, each centred in its cell.

        The window is worked out here rather than left to matplotlib's
        equal aspect: that widens each cut's limits by its own data, so a
        field-of-view box reaching past one cut, or a cut of another
        shape, gave that cut its own scale. Redone on every resize.
        """
        self._cut_shapes = list(zip(axes, shapes, strict=True))
        for ax in axes:
            ax.set_autoscale_on(False)
        self.fit_cuts()

    def fit_cuts(self, *_event) -> None:
        """Set each cut's limits for one scale, at the canvas's size now.

        The largest cut fills its cell in the tighter direction; the
        others get as many data units per pixel, and the spare room.
        """
        shapes = getattr(self, "_cut_shapes", None)
        if not shapes:
            return
        figure_width, figure_height = self.fig.get_size_inches() * self.fig.dpi
        cell = shapes[0][0].get_position()
        cell_width = max(cell.width * figure_width, 1.0)
        cell_height = max(cell.height * figure_height, 1.0)
        height = max(rows for _, (rows, _) in shapes)
        width = max(cols for _, (_, cols) in shapes)
        per_pixel = max(width / cell_width, height / cell_height)
        span_x, span_y = cell_width * per_pixel, cell_height * per_pixel
        for ax, (rows, cols) in shapes:
            ax.set_xlim((cols - 1) / 2 - span_x / 2, (cols - 1) / 2 + span_x / 2)
            ax.set_ylim((rows - 1) / 2 - span_y / 2, (rows - 1) / 2 + span_y / 2)

    def draw_field_of_view(self, axes) -> None:
        """Outline what the main view covers, in the cut it is showing."""
        self._fov_patches = []
        plane = self.current_plane()
        if plane is None or self.result is None:
            return
        box = self.field_of_view(plane)
        if box is None:
            return
        patch = Rectangle(
            box[:2],
            box[2],
            box[3],
            fill=False,
            edgecolor=MARKING_COLOR,
            linestyle="solid",
            linewidth=0.9,
            zorder=4,
        )
        axes[self.PLANES.index(plane)].add_patch(patch)
        self._fov_patches.append(patch)

    def update_field_of_view(self) -> None:
        """Move the box after the main view moved, without replotting."""
        plane = self.current_plane()
        if not self._fov_patches or plane is None:
            if self._fov_patches:
                # The box belongs to a plane that is no longer shown.
                self._replot()
            return
        box = self.field_of_view(plane)
        if box is None:
            return
        for patch in self._fov_patches:
            patch.set_bounds(*box)
        self.canvas.draw_idle()

    def arm_selectors(self, axes) -> None:
        """Let each cut be clicked, or have a rectangle dragged out of it.

        One selector per cut, because matplotlib's belongs to an axes.
        They are kept in a list: dropped on the floor they are collected
        and stop responding. ``useblit`` redraws only the rectangle while
        it is being dragged, rather than the whole figure per mouse move.
        """
        self._selectors = [
            RectangleSelector(
                ax,
                self._on_select,
                useblit=True,
                button=[1],
                # Negative minimum spans, so a click reaches onselect at
                # all. At the default of zero, matplotlib calls a span of
                # zero too small and then calls back only if a selection
                # already exists, so the first click did nothing. How
                # small is too small is decided here instead, in voxels.
                minspanx=-1,
                minspany=-1,
                props={
                    "facecolor": "none",
                    "edgecolor": MARKING_COLOR,
                    "linewidth": 0.8,
                },
            )
            for ax in axes
        ]

    def _on_select(self, press, release) -> None:
        """Go where the pointer went, and zoom if a rectangle was drawn.

        The three cuts already say where everything is; pointing at one
        is the shortest way of saying "there". A drag says how much of it
        to look at as well. Only the view moves - no coordinates, no
        data.
        """
        if self.result is None or self._aligned is None:
            return
        plane = self._plane_of(getattr(press, "inaxes", None))
        if plane is None or None in (press.xdata, press.ydata):
            return
        if None in (release.xdata, release.ydata):
            release = press

        width = abs(release.xdata - press.xdata)
        height = abs(release.ydata - press.ydata)
        dragged = max(width, height) >= DRAG_MIN_VOXELS
        middle = (
            ((press.xdata + release.xdata) / 2, (press.ydata + release.ydata) / 2)
            if dragged
            else (press.xdata, press.ydata)
        )
        voxel = self.voxel_of(plane, *middle)
        if voxel is None:
            return

        # The plane first: it decides the order camera.center is read in,
        # so centring before the switch leaves the camera somewhere else.
        # Then the zoom, which frames everything on its way, and only
        # then the centre.
        self.plane_requested.emit(plane.capitalize())
        if dragged:
            self.box_requested.emit(*self.world_box(plane, width, height))
        self.go_to(voxel)

    def _on_scroll(self, event) -> None:
        """Page through the stack of the cut under the pointer.

        One slice per notch, along the axis that cut fixes. The camera
        stays where it is: paging is for looking along, and recentring on
        every notch would pull the picture out from under the pointer.
        """
        if self.result is None or self._aligned is None:
            return
        plane = self._plane_of(getattr(event, "inaxes", None))
        if plane is None:
            return
        step = int(np.sign(getattr(event, "step", 0) or 0))
        if step == 0:
            return
        _, _, fixed = self.AXES_OF[plane]
        voxel = list(self.result[0].index)
        voxel[fixed] += step
        if not 0 <= voxel[fixed] < np.shape(self._aligned[0])[fixed]:
            return
        self.plane_requested.emit(plane.capitalize())
        self.go_to(tuple(voxel), recentre=False)

    def world_box(self, plane: str, width: float, height: float) -> tuple:
        """Turn a rectangle in a cut into millimetres across and down.

        Both, not the larger of the two: the window has its own
        proportions, and a square dragged out of a cut on a wide screen
        is shown as a wide rectangle containing it. Handing on one
        number would have thrown that away.
        """
        horizontal, vertical, _ = self.AXES_OF[plane]
        grid = np.asarray(self.grid_affine)
        return (
            float(width * np.linalg.norm(grid[:3, horizontal])),
            float(height * np.linalg.norm(grid[:3, vertical])),
        )

    def _plane_of(self, axes) -> str | None:
        """Which cut an axes is, by its place in the row."""
        if axes is None or axes not in list(self.fig.axes):
            return None
        column = list(self.fig.axes).index(axes)
        return self.PLANES[column] if column < len(self.PLANES) else None

    def voxel_of(self, plane: str, x: float, y: float) -> tuple | None:
        """Turn a point in a cut into a voxel of the analysis grid.

        Each cut is drawn transposed, so the horizontal axis of the
        picture is the first voxel axis of the pair and the vertical the
        second. The third keeps the value it was cut at.

        Parameters
        ----------
        plane : str
            ``"sagittal"``, ``"coronal"`` or ``"axial"``.
        x, y : float
            Position in the cut, in pixels.

        Returns
        -------
        tuple of int or None
            Voxel index, or None if the point is outside the volume.
        """
        horizontal, vertical, fixed = self.AXES_OF[plane]
        voxel = list(self.result[0].index)
        voxel[horizontal] = int(round(x))
        voxel[vertical] = int(round(y))
        shape = np.shape(self._aligned[0])
        if any(not 0 <= value < size for value, size in zip(voxel, shape, strict=True)):
            return None
        return tuple(voxel)

    def draw_crosshair(self, ax, plane: str, index) -> None:
        """Mark where the other two planes cut through this one.

        A cut shows two axes; each is fixed by one of the other two
        planes, and the line is drawn in that plane's colour. The plane
        the cut itself belongs to has no line here - it is the picture.

        Parameters
        ----------
        ax : matplotlib.axes.Axes
            The cut to draw on.
        plane : str
            Which cut it is.
        index : sequence of int
            Voxel the cuts were taken at.
        """
        horizontal, vertical, _ = self.AXES_OF[plane]
        for axis, draw in ((horizontal, ax.axvline), (vertical, ax.axhline)):
            colour = PLANE_COLORS[self.PLANES[axis]]
            draw(index[axis], color=colour, linewidth=0.8, alpha=0.8)

    def mark_columns(self) -> None:
        """Run a colour bar along the top edge of each cut's cell.

        In figure coordinates, not in a cut's. A cut is drawn to scale,
        so matplotlib shrinks its box to the picture's proportions and
        centres it in the cell; the bars belong to the cells, so they are
        measured against the figure. As thick as the row bars were, in
        pixels: :data:`ROW_MARK_WIDTH` is a fraction of the width.
        """
        columns = len(self.PLANES)
        across, down = self.fig.get_size_inches()
        thickness = ROW_MARK_WIDTH * across / down
        for index, plane in enumerate(self.PLANES):
            self.fig.add_artist(
                Rectangle(
                    (index / columns, 1 - thickness),
                    1 / columns,
                    thickness,
                    transform=self.fig.transFigure,
                    facecolor=PLANE_COLORS[plane],
                    edgecolor="none",
                    zorder=5,
                )
            )

    def draw_scale_bar(self, ax, plane: str) -> None:
        """Put a scale bar in the bottom left corner of a cut.

        Its length is in millimetres of the analysis grid, read off that
        grid's affine rather than assumed, so it stays right whichever
        volume turned out to be the coarsest.

        Parameters
        ----------
        ax : matplotlib.axes.Axes
            The cut to draw on.
        plane : str
            Which cut it is, which decides the axis the bar lies along.
        """
        horizontal, _, _ = self.AXES_OF[plane]
        step = float(np.linalg.norm(np.asarray(self.grid_affine)[:3, horizontal]))
        left, right = ax.get_xlim()
        bottom, top = ax.get_ylim()
        span = abs(right - left) * step
        if step <= 0 or span <= 0:
            return
        try:
            length_mm, label = core.nice_length(span)
        except ValueError:
            return

        length = length_mm / step
        inset_x = 0.06 * (right - left)
        inset_y = 0.06 * (top - bottom)
        # Bottom left: the right is where napari stacks its warnings, and
        # a bar one cannot see measures nothing.
        start = left + inset_x
        base = bottom + inset_y
        ax.plot(
            [start, start + length],
            [base, base],
            color=IMAGE_FOREGROUND,
            linewidth=2,
            solid_capstyle="butt",
        )
        ax.text(
            start + length / 2,
            base + 0.02 * (top - bottom),
            label,
            color=IMAGE_FOREGROUND,
            fontsize=7,
            ha="center",
            va="bottom",
        )

    def go_to(self, voxel, recentre: bool = True) -> None:
        """Move the viewer and the cuts to a voxel of the analysis grid.

        Parameters
        ----------
        voxel : sequence of int
            Where to go, in the analysis grid.
        recentre : bool, optional
            Whether to move the camera too. Paging with the wheel does
            not: the picture would slide out from under the pointer.
        """
        world = (self.grid_affine @ np.r_[voxel, 1.0])[:3]
        slice_through(self.viewer, world)
        if recentre:
            point_camera_at(self.viewer, world)
        self.result = self.cuts_at(voxel)
        self.result_label.setText(self.summarize(self.result))
        self._replot()

    def _replot(self) -> None:
        """Draw the cuts again from a result already computed."""
        self.fig.clear()
        self.plot(self.result)
        self.apply_theme()
        self.canvas.draw_idle()

    def summarize(self, result) -> str:
        i, j, k = result[0].index
        return f"Cut at voxel ({i}, {j}, {k})"

    def plot(self, result) -> None:
        # No margins and no spacing: the three cuts form one black field,
        # and what a slice does not fill shows the same black.
        axes = self.fig.subplots(1, len(self.PLANES))
        self.fig.subplots_adjust(left=0, right=1, bottom=0, top=1, wspace=0, hspace=0)
        self.arm_selectors(axes)
        self.mark_columns()
        self.draw_field_of_view(axes)
        # The cuts use the colormap the layer has, so a thickness map is
        # not drawn as if it were staining.
        shown = self.MODALITIES.index(self.modality())
        views = result[shown]
        cmap = layer_colormap(self.viewer, ("BIGBRAIN", "5M")[shown])
        self.share_scale(axes, [views.planes[plane].shape for plane in self.PLANES])
        for column, plane in enumerate(self.PLANES):
            ax = axes[column]
            data = views.planes[plane]
            low, high = display_range(data)
            # Draw background as nothing: with gray_r a zero would come
            # out white, which reads as a bright band across the slice.
            ax.imshow(
                np.where(data == 0, np.nan, data),
                cmap=cmap,
                origin="lower",
                aspect="auto",
                vmin=low,
                vmax=high,
            )
            outline = views.outlines[plane]
            if outline.any():
                ax.contour(outline > 0, levels=[0.5], colors="white", linewidths=0.6)
            self.draw_crosshair(ax, plane, result[0].index)
            # One bar for the lot, in the last cut: the cuts are all on
            # the same grid, so three bars would say it three times.
            if column == len(self.PLANES) - 1:
                self.draw_scale_bar(ax, plane)
            ax.set_axis_off()
            # Inside the cut; outside there is no room.
            ax.text(
                0.04,
                0.94,
                plane.capitalize(),
                transform=ax.transAxes,
                va="top",
                ha="left",
                fontsize=8,
                color=IMAGE_FOREGROUND,
            )
