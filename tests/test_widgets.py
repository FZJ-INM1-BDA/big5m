"""Widgets instantiate and their analysis panels run on minimal data.

Everything here runs against the lightweight viewer stub from ``conftest``
except the final integration test, which needs a real napari viewer.
"""

import html
import json
import types
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest
from qtpy.QtCore import QPoint, Qt
from qtpy.QtGui import QColor, QIcon
from qtpy.QtWidgets import QLabel

from big5_napari import core, sources, widgets
from big5_napari import spatial as sources_spatial
from big5_napari.sources import LocalNiftiSource
from big5_napari.widgets import (
    InputBrowser,
    OrthoWidget,
    RoiWidget,
    format_p_value,
)

PANELS = [RoiWidget, OrthoWidget]

THEMED_PANELS = [panel for panel in PANELS if not panel.dark_canvas]
"""The slice panels are deliberately black whatever the theme."""


_LIVE_PANELS: list = []


@pytest.fixture(autouse=True)
def panels_outlive_their_test(monkeypatch):
    """Keep every panel this module builds alive until the run ends.

    Constructing a panel renders its placeholder through
    ``canvas.draw_idle()``, which posts the work to the Qt event loop. A
    test that ends before the loop runs leaves that paint queued; freeing
    the panel then deletes the canvas underneath it, and the next test to
    process events paints a deleted C++ object. The process dies with a
    segmentation fault rather than a failed test, several tests away from
    the cause.

    Draining the queue does not help, nor does closing the canvas or
    handing the widget to qtbot: the deletion is what is unsafe, whenever
    it happens. Nor does freeing the figures of panels already kept -
    that brings the crashes straight back. Only holding the whole object
    works, at the cost of roughly 650 MB over a full run.

    In the plugin the panels live as long as the dock widget, so this is a
    property of building one per test and dropping it.
    """
    from big5_napari.widgets import AnalysisPanel

    original = AnalysisPanel.__init__

    def constructed(self, viewer):
        original(self, viewer)
        _LIVE_PANELS.append(self)

    monkeypatch.setattr(AnalysisPanel, "__init__", constructed)


def test_input_browser_instantiates(stub_viewer):
    widget = InputBrowser(stub_viewer)

    assert widget.layout() is not None
    assert stub_viewer.grid.enabled
    assert stub_viewer.window._qt_window.title == widgets.DISPLAY_NAME


def test_input_browser_shows_one_analysis_at_a_time(stub_viewer):
    widget = InputBrowser(stub_viewer)

    assert widget.tabs.count() == 2
    assert widget.tabs.currentWidget() is widget.regions_widget


def test_the_analyses_are_tabs(stub_viewer):
    widget = InputBrowser(stub_viewer)

    titles = [widget.tabs.tabText(i) for i in range(widget.tabs.count())]
    assert titles == ["Across atlas", "Within region of interest"]


def test_only_the_selected_tab_is_live(stub_viewer):
    widget = InputBrowser(stub_viewer)
    widget.show()

    selected = widget.tabs.currentWidget()
    assert not selected.isHidden()
    for index in range(widget.tabs.count()):
        panel = widget.tabs.widget(index)
        if panel is not selected:
            assert panel.isHidden()


def test_the_navigation_is_always_in_sight(stub_viewer):
    """Not a tab: it stays live whichever analysis is shown."""
    widget = InputBrowser(stub_viewer)
    widget.show()

    for index in range(widget.tabs.count()):
        widget.tabs.setCurrentIndex(index)
        assert not widget.ortho_widget.isHidden()


@pytest.mark.parametrize("panel_class", PANELS)
def test_panel_starts_with_a_hint_not_a_blank_canvas(stub_viewer, panel_class):
    panel = panel_class(stub_viewer)

    texts = [t.get_text() for ax in panel.fig.axes for t in ax.texts]
    assert any("Load BIGBRAIN" in text for text in texts)


@pytest.mark.parametrize("panel_class", THEMED_PANELS)
def test_panel_uses_the_viewer_theme(stub_viewer, panel_class):
    panel = panel_class(stub_viewer)

    background, _ = panel.theme_colors()
    assert background == "#23242b"
    assert panel.fig.patch.get_facecolor()[:3] == pytest.approx(
        (35 / 255, 36 / 255, 43 / 255), abs=1e-3
    )


def test_panel_falls_back_when_the_viewer_has_no_theme(stub_viewer):
    del stub_viewer.theme

    assert RoiWidget(stub_viewer).theme_colors() == ("#23242b", "#f0f1f2")


def test_panel_replaces_the_hint_once_it_has_a_result(loaded_viewer):
    panel = RoiWidget(loaded_viewer)

    panel.compute()

    texts = [t.get_text() for ax in panel.fig.axes for t in ax.texts]
    assert not any("Load BIGBRAIN" in text for text in texts)


def test_the_roi_table_has_a_row_per_voxel(loaded_viewer):
    panel = RoiWidget(loaded_viewer)
    panel.compute()

    header, rows = panel.table()

    assert header == ["histology", "5m"]
    assert len(rows) == panel.result["correlation"].a.size


def test_a_panel_without_a_result_offers_no_table(stub_viewer):
    assert RoiWidget(stub_viewer).table() is None


def test_panel_restores_the_hint_after_an_error(loaded_viewer):
    panel = RoiWidget(loaded_viewer)
    panel.compute()
    mask = widgets.find_layer(loaded_viewer, "MASK")
    mask.data = np.zeros_like(np.asarray(mask.data))

    panel.compute()

    texts = [t.get_text() for ax in panel.fig.axes for t in ax.texts]
    assert any("no voxels" in text for text in texts)


@pytest.mark.parametrize("panel_class", PANELS)
def test_panel_reports_missing_layers(stub_viewer, panel_class):
    panel = panel_class(stub_viewer)

    panel.compute()

    assert "Load BIGBRAIN" in panel.result_label.text()


@pytest.mark.parametrize("panel_class", PANELS)
def test_panel_aligns_volumes_of_different_resolution(
    stub_viewer, volumes, affine, panel_class
):
    """A finer BigBrain is allowed on screen; the numbers use one grid."""
    bigbrain, m5, mask = volumes
    fine = np.repeat(np.repeat(np.repeat(bigbrain, 2, 0), 2, 1), 2, 2)
    fine_affine = affine.copy()
    fine_affine[:3, :3] /= 2
    stub_viewer.add_image(
        fine, name=widgets.layer_title("BIGBRAIN", "fine"), affine=fine_affine
    )
    stub_viewer.add_image(m5, name=widgets.layer_title("5M", "x"), affine=affine)
    stub_viewer.add_image(mask, name=widgets.layer_title("MASK", "x"), affine=affine)
    panel = panel_class(stub_viewer)

    panel.compute()

    assert "do not match" not in panel.result_label.text()
    assert panel.result is not None


def test_correlation_recovers_the_planted_relation(loaded_viewer):
    panel = RoiWidget(loaded_viewer)

    panel.compute()

    assert panel.result["correlation"].r > 0.8


def test_correlation_reports_an_empty_mask(loaded_viewer):
    widgets.find_layer(loaded_viewer, "MASK").data = np.zeros_like(
        widgets.find_layer(loaded_viewer, "MASK").data
    )
    panel = RoiWidget(loaded_viewer)

    panel.compute()

    assert "no voxels" in panel.result_label.text()


def test_input_browser_docks_into_a_real_viewer(gl_viewer):
    """End-to-end check that the registered widget works with real napari."""
    widget = InputBrowser(gl_viewer)
    dock = gl_viewer.window.add_dock_widget(widget, name=widgets.DISPLAY_NAME)

    assert dock is not None
    assert gl_viewer.window._qt_window.windowTitle() == widgets.DISPLAY_NAME


def test_the_view_switches_sit_on_the_main_view(gl_viewer):
    """Planes and overlay top right, layers bottom left, not in the panel.

    Not bottom right: napari stacks its notifications there.
    """
    widget = InputBrowser(gl_viewer)
    canvas = widget._message_canvas()

    controls = (widget.expert_box, widget.overlay_button, widget.blend_slider)
    for control in (*controls, *widget.plane_buttons.values()):
        assert canvas.isAncestorOf(control)
    layers, view = widget._view_controls
    assert layers.x() < canvas.width() / 2 < view.x()
    assert view.y() < canvas.height() / 2 < layers.y()
    plane = widget.plane_buttons["Axial"]
    assert plane.y() < widget.overlay_button.y()
    assert plane.x() == widget.overlay_button.x()


def test_without_a_canvas_the_view_switches_stay_in_the_panel(stub_viewer):
    widget = InputBrowser(stub_viewer)

    controls = (widget.expert_box, widget.overlay_button, widget.blend_slider)
    for control in (*controls, *widget.plane_buttons.values()):
        assert widget.isAncestorOf(control)


def test_visible_panel_computes_when_the_last_layer_arrives(
    qtbot, stub_viewer, volumes
):
    """The whole point of dropping the compute button."""
    panel = RoiWidget(stub_viewer)
    # qtbot owns the widget and closes it at teardown. Without that, the
    # panel is collected while Qt still has a paint queued for its canvas,
    # and a later test crashes the process painting the dead object.
    qtbot.addWidget(panel)
    panel.show()
    bigbrain, m5, mask = volumes
    stub_viewer.add_layer("BIGBRAIN", bigbrain)
    stub_viewer.add_layer("5M", m5)

    assert panel.result is None

    stub_viewer.add_layer("MASK", mask)

    assert panel.result is not None
    assert "r = " in panel.result_label.text()


def test_hidden_panel_stays_idle(stub_viewer, volumes):
    panel = RoiWidget(stub_viewer)

    for name, data in zip(("BIGBRAIN", "5M", "MASK"), volumes, strict=True):
        stub_viewer.add_layer(name, data)

    assert panel.result is None


def test_switching_tabs_computes_the_new_panel(loaded_viewer):
    widget = InputBrowser(loaded_viewer)
    panel = widget.roi_widget
    assert panel.result is None

    widget.tabs.setCurrentWidget(panel)

    assert panel.result is not None
    assert "r = " in panel.result_label.text()


def test_panel_recomputes_when_a_layer_is_removed(loaded_viewer):
    panel = RoiWidget(loaded_viewer)
    panel.show()
    panel.compute()
    assert panel.result is not None

    loaded_viewer.layers.remove(widgets.find_layer(loaded_viewer, "MASK"))

    assert panel.result is None
    assert "Load BIGBRAIN" in panel.result_label.text()


def test_unrelated_layer_does_not_retrigger(loaded_viewer):
    """A layer outside the three roles must not restart every panel."""
    panel = RoiWidget(loaded_viewer)
    panel.show()
    panel.compute()
    first = panel.result
    assert first is not None

    loaded_viewer.add_image(np.zeros((4, 4, 4)), name="Scratch")

    assert panel.result is first


def test_reloading_a_volume_replaces_the_layer(stub_viewer, volumes, affine):
    """A second load must not leave napari naming it "BIGBRAIN [1]"."""
    widget = InputBrowser(stub_viewer)
    first, second, _ = volumes

    widget.add_image(
        nib.Nifti1Image(first, affine),
        layer_name="BIGBRAIN",
        description="first.nii.gz",
    )
    widget.add_image(
        nib.Nifti1Image(second, affine),
        layer_name="BIGBRAIN",
        description="second.nii.gz",
    )

    names = [layer.name for layer in stub_viewer.layers]
    assert names == [widgets.layer_title("BIGBRAIN", "second.nii.gz")]
    np.testing.assert_allclose(widgets.find_layer(stub_viewer, "BIGBRAIN").data, second)


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (0.0, "p < 1e-308"),
        (0.05, "p = 0.05"),
        (4.1e-33, "p = 4.1e-33"),
        (1.0, "p = 1"),
    ],
)
def test_format_p_value(value, expected):
    """Underflow to zero must not be reported as an exact zero."""
    assert format_p_value(value) == expected


def _load(widget, affine, **volumes):
    for index, (name, data) in enumerate(volumes.items()):
        if name == "MASK":
            widget.show_roi(data, affine, "abc"[index])
            continue
        widget.add_image(
            nib.Nifti1Image(data, affine),
            layer_name=name,
            description="abc"[index],
        )


def test_mask_overlays_both_volumes_instead_of_taking_a_cell(
    stub_viewer, volumes, affine
):
    """Two 3D views with a mask each, not three separate views."""
    widget = InputBrowser(stub_viewer)
    bigbrain, m5, mask = volumes

    _load(widget, affine, BIGBRAIN=bigbrain, **{"5M": m5}, MASK=mask)
    widget.arrange_grid()

    names = [layer.name for layer in stub_viewer.layers][:4]
    assert names == [
        widgets.layer_title("BIGBRAIN", "a"),
        widgets.layer_title("MASK", "c"),
        widgets.layer_title("5M", "b"),
        widgets.MASK_OVERLAY,
    ]
    assert stub_viewer.grid.stride == 2


def test_mask_alone_does_not_get_an_overlay(stub_viewer, volumes, affine):
    widget = InputBrowser(stub_viewer)
    bigbrain, _, mask = volumes

    _load(widget, affine, BIGBRAIN=bigbrain, MASK=mask)

    assert widgets.MASK_OVERLAY not in stub_viewer.layers


def test_reloading_the_mask_keeps_one_overlay(stub_viewer, volumes, affine):
    widget = InputBrowser(stub_viewer)
    bigbrain, m5, mask = volumes
    _load(widget, affine, BIGBRAIN=bigbrain, **{"5M": m5})

    widget.show_roi(mask, affine)
    widget.show_roi(mask, affine)

    names = [layer.name for layer in stub_viewer.layers]
    assert names.count(widgets.MASK_OVERLAY) == 1


def test_grid_stride_resets_without_a_mask(stub_viewer, volumes, affine):
    widget = InputBrowser(stub_viewer)

    _load(widget, affine, BIGBRAIN=volumes[0])

    assert stub_viewer.grid.stride == 1


class _FailingSource:
    name = "broken"
    extent_mm = (1.0, 1.0, 1.0)
    resolutions_mm = (1.0,)

    def fetch(self, resolution_mm=None):
        raise RuntimeError("store unreachable")


def _load_and_settle(widget, layer_name, source, **kwargs):
    """Run a background load to completion the way the timer would."""
    task = widget.load_volume(layer_name, source, **kwargs)
    task.wait()
    widget._poll_tasks()
    return task


def test_load_volume_reports_a_failing_source(stub_viewer):
    """A source that cannot deliver must not reach napari as None."""
    widget = InputBrowser(stub_viewer)

    task = _load_and_settle(widget, "BIGBRAIN", _FailingSource())

    assert task.error == "store unreachable"
    assert widgets.find_layer(stub_viewer, "BIGBRAIN") is None


def test_load_volume_accepts_any_source(stub_viewer, write_nifti, volumes):
    widget = InputBrowser(stub_viewer)

    _load_and_settle(widget, "BIGBRAIN", LocalNiftiSource(write_nifti(volumes[0])))

    assert widgets.find_layer(stub_viewer, "BIGBRAIN") is not None


def test_load_volume_returns_before_the_fetch_finishes(stub_viewer):
    """The GUI must not wait out a two-minute BigBrain fetch."""
    import threading

    release = threading.Event()

    class _SlowSource:
        name = "slow"
        extent_mm = (1.0, 1.0, 1.0)
        resolutions_mm = (1.0,)

        def fetch(self, resolution_mm=None):
            release.wait(5)
            return None

    widget = InputBrowser(stub_viewer)

    task = widget.load_volume("BIGBRAIN", _SlowSource())

    assert task.running
    assert f"Loading {_SlowSource.name}..." in widget.task_text.splitlines()
    release.set()
    task.wait()


def test_finished_task_clears_the_status(stub_viewer, write_nifti, volumes):
    widget = InputBrowser(stub_viewer)

    _load_and_settle(widget, "BIGBRAIN", LocalNiftiSource(write_nifti(volumes[0])))

    assert widget.task_text == ""
    assert widget._tasks == []


def test_two_loads_run_concurrently(stub_viewer, write_nifti, volumes):
    widget = InputBrowser(stub_viewer)
    bigbrain, m5, _ = volumes

    first = widget.load_volume("BIGBRAIN", LocalNiftiSource(write_nifti(bigbrain)))
    second = widget.load_volume("5M", LocalNiftiSource(write_nifti(m5, "b.nii.gz")))
    first.wait()
    second.wait()
    widget._poll_tasks()

    assert widgets.find_layer(stub_viewer, "BIGBRAIN") is not None
    assert widgets.find_layer(stub_viewer, "5M") is not None


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    """No widget test may reach the network.

    InputBrowser lists BigBrain scales and bucket objects as soon as it is
    built, so without this the whole suite would go online.
    """
    monkeypatch.setattr(
        sources.SiibraTemplateSource,
        "resolutions_mm",
        property(lambda self: ()),
    )
    # The widgets list through the catalog only. Tests stub a plain folder
    # listing under the old name, and the catalog reads it late, so a later
    # stub counts.
    monkeypatch.setattr(widgets, "list_bucket", lambda **kwargs: (), raising=False)
    monkeypatch.setattr(
        widgets,
        "list_catalog",
        lambda prefix=sources.DATA_PROXY_PREFIX, **kw: widgets.list_bucket(
            prefix=prefix, **kw
        ),
    )
    # The Regions panel reaches for a parcellation as soon as it computes.
    monkeypatch.setattr(
        widgets,
        "parcellation_labels",
        lambda name: (_ for _ in ()).throw(RuntimeError("offline")),
    )
    monkeypatch.setattr(widgets, "parcellation_sides", lambda name: None)
    # The atlases' names come from siibra at start-up.
    monkeypatch.setattr(widgets, "parcellation_names", lambda: {})
    # Listing a bucket is not the only way out: picking an entry downloads
    # it. A test that wants a real fetch patches this again itself.
    monkeypatch.setattr(
        sources.DataProxySource,
        "fetch",
        lambda self, resolution_mm=None: nib.Nifti1Image(
            np.zeros((4, 4, 4), dtype=np.float32), np.eye(4)
        ),
    )


def _settle(widget):
    """Let every pending background task finish, as the timer would."""
    for task, _, _ in list(widget._tasks):
        task.wait()
    widget._poll_tasks()


def test_map_box_lists_the_bucket(stub_viewer, monkeypatch):
    monkeypatch.setattr(
        widgets, "list_bucket", lambda **kw: ("5m/FA.nii.gz", "5m/ReHo.nii.gz")
    )
    widget = InputBrowser(stub_viewer)

    widget.list_maps()
    _settle(widget)

    labels = [widget.map_box.itemText(i) for i in range(widget.map_box.count())]
    assert labels == [
        "Fractional anisotropy (FA)",
        "Regional homogeneity (ReHo)",
        widgets.LOAD_FILE_LABEL,
    ]
    assert widget.map_box.itemData(0) == "5m/FA.nii.gz"


def test_map_box_is_filled_only_once(stub_viewer, monkeypatch):
    calls = []
    monkeypatch.setattr(
        widgets,
        "list_bucket",
        lambda **kw: (
            calls.append(kw.get("prefix")) or ("5m/FA.nii.gz",)
            if kw.get("prefix") == sources.DATA_PROXY_PREFIX
            else ()
        ),
    )
    widget = InputBrowser(stub_viewer)

    widget.list_maps()
    _settle(widget)
    widget.list_maps()
    _settle(widget)

    assert len(calls) == 1
    assert widget.map_box.count() == 2  # the map and the file entry


def test_map_box_survives_a_listing_failure(stub_viewer, monkeypatch):
    """An unshared bucket must not break the widget."""

    def boom(**kwargs):
        raise RuntimeError("HTTP 401")

    monkeypatch.setattr(widgets, "list_bucket", boom)
    widget = InputBrowser(stub_viewer)

    widget.list_maps()
    _settle(widget)

    # Only the entry for an own file, which the box offers from the start.
    assert [widget.map_box.itemData(i) for i in range(widget.map_box.count())] == [
        widgets.LOAD_FILE_ENTRY
    ]
    assert widgets.find_layer(stub_viewer, "5M") is None


class _FakeLogin:
    """Stands in for DeviceLogin without touching siibra or a browser."""

    def __init__(self, url=None, error=None, token=None):
        self.verification_url = url
        self.error = error
        self.token = token
        # As DeviceLogin: a granted token always comes with its session.
        self.session = (
            sources.EbrainsSession(token, None, "https://x/token", "client")
            if token
            else None
        )
        self.running = True
        self.started = False

    def start(self):
        self.started = True

    def finish(self):
        self.running = False


def test_sign_in_button_reflects_a_missing_token(stub_viewer, monkeypatch):
    monkeypatch.setattr(widgets, "ebrains_token", lambda: None)

    widget = InputBrowser(stub_viewer)

    assert widget.sign_in_button.text() == "Retrieve maps"
    assert "Sign in" in widget.sign_in_button.toolTip()
    assert widget.sign_in_button.isEnabled()


def test_sign_in_button_reflects_an_existing_token(stub_viewer, monkeypatch):
    monkeypatch.setattr(widgets, "ebrains_token", lambda: "token")

    widget = InputBrowser(stub_viewer)

    assert "Signed in" in widget.sign_in_button.toolTip()
    assert not widget.sign_in_button.isEnabled()


def test_sign_in_starts_the_device_flow(stub_viewer, monkeypatch):
    monkeypatch.setattr(widgets, "ebrains_token", lambda: None)
    login = _FakeLogin()
    monkeypatch.setattr(widgets, "DeviceLogin", lambda: login)
    widget = InputBrowser(stub_viewer)

    widget.sign_in()

    assert login.started
    assert not widget.sign_in_button.isEnabled()
    assert "Waiting" in widget.sign_in_button.text()


def test_poll_opens_the_verification_url_once(stub_viewer, monkeypatch):
    monkeypatch.setattr(widgets, "ebrains_token", lambda: None)
    opened = []
    monkeypatch.setattr(widgets.webbrowser, "open", opened.append)
    login = _FakeLogin(url="https://iam.ebrains.eu/device?code=ABCD")
    monkeypatch.setattr(widgets, "DeviceLogin", lambda: login)
    widget = InputBrowser(stub_viewer)
    widget.sign_in()

    widget._poll_login()
    widget._poll_login()

    assert opened == ["https://iam.ebrains.eu/device?code=ABCD"]


def test_successful_login_lists_the_maps(stub_viewer, monkeypatch):
    monkeypatch.setattr(widgets, "ebrains_token", lambda: None)
    monkeypatch.setattr(widgets.webbrowser, "open", lambda url: None)
    monkeypatch.setattr(widgets, "list_bucket", lambda **kw: ("5m/FA.nii.gz",))
    login = _FakeLogin(url="https://x", token="granted")
    monkeypatch.setattr(widgets, "DeviceLogin", lambda: login)
    widget = InputBrowser(stub_viewer)
    widget.sign_in()
    login.finish()

    widget._poll_login()
    _settle(widget)

    assert widget.map_box.count() == 2  # the map and the file entry
    assert widget._login is None


def test_failed_login_restores_the_button(stub_viewer, monkeypatch):
    monkeypatch.setattr(widgets, "ebrains_token", lambda: None)
    login = _FakeLogin(error="not a tty")
    monkeypatch.setattr(widgets, "DeviceLogin", lambda: login)
    widget = InputBrowser(stub_viewer)
    widget.sign_in()
    login.finish()

    widget._poll_login()

    assert widget.sign_in_button.isEnabled()
    assert "Sign in" in widget.sign_in_button.toolTip()


def test_verification_url_stays_visible(stub_viewer, monkeypatch):
    """A notification vanishes; the URL must remain readable and copyable."""
    monkeypatch.setattr(widgets, "ebrains_token", lambda: None)
    monkeypatch.setattr(widgets.webbrowser, "open", lambda url: True)
    login = _FakeLogin(url="https://iam.ebrains.eu/device?code=ABCD")
    monkeypatch.setattr(widgets, "DeviceLogin", lambda: login)
    widget = InputBrowser(stub_viewer)

    widget.sign_in()

    assert widget.login_url.text() == "https://iam.ebrains.eu/device?code=ABCD"
    assert not widget.login_url.isHidden()
    assert widget.login_url.isReadOnly()


def test_url_is_shown_even_if_no_browser_opens(stub_viewer, monkeypatch):
    monkeypatch.setattr(widgets, "ebrains_token", lambda: None)
    monkeypatch.setattr(widgets.webbrowser, "open", lambda url: False)
    login = _FakeLogin(url="https://iam.ebrains.eu/device?code=ABCD")
    monkeypatch.setattr(widgets, "DeviceLogin", lambda: login)
    widget = InputBrowser(stub_viewer)

    widget.sign_in()

    assert "Open this URL" in widget.login_status.text()
    assert widget.login_url.text().endswith("ABCD")


def test_browser_failure_does_not_lose_the_url(stub_viewer, monkeypatch):
    monkeypatch.setattr(widgets, "ebrains_token", lambda: None)

    def boom(url):
        raise OSError("no browser")

    monkeypatch.setattr(widgets.webbrowser, "open", boom)
    login = _FakeLogin(url="https://iam.ebrains.eu/device?code=ABCD")
    monkeypatch.setattr(widgets, "DeviceLogin", lambda: login)
    widget = InputBrowser(stub_viewer)

    widget.sign_in()

    assert widget.login_url.text().endswith("ABCD")


def test_immediate_failure_is_reported_without_waiting(stub_viewer, monkeypatch):
    """A flow that dies at once must not look like it is still running."""
    monkeypatch.setattr(widgets, "ebrains_token", lambda: None)
    login = _FakeLogin(error="sys.stdout is not tty")
    login.running = False
    monkeypatch.setattr(widgets, "DeviceLogin", lambda: login)
    widget = InputBrowser(stub_viewer)

    widget.sign_in()

    assert "sys.stdout is not tty" in widget.login_status.text()
    assert widget.sign_in_button.isEnabled()


def test_flow_without_a_url_says_so(stub_viewer, monkeypatch):
    monkeypatch.setattr(widgets, "ebrains_token", lambda: None)
    login = _FakeLogin()
    login.running = False
    monkeypatch.setattr(widgets, "DeviceLogin", lambda: login)
    widget = InputBrowser(stub_viewer)

    widget.sign_in()

    assert "without a verification URL" in widget.login_status.text()


class TestAutomaticLoading:
    """No load buttons: picking an entry is the trigger."""

    def test_start_up_lists_histology_variants(self, stub_viewer, monkeypatch):
        # The bucket is private: listing it takes a signed-in session.
        monkeypatch.setattr(widgets, "ebrains_token", lambda: "token")
        monkeypatch.setattr(
            widgets,
            "list_bucket",
            lambda **kw: (
                ("histology/bigbrain_1mm.nii.gz",)
                if kw.get("prefix") == widgets.HISTOLOGY_PREFIX
                else ()
            ),
        )
        monkeypatch.setattr(
            widgets.DataProxySource,
            "fetch",
            lambda self, resolution_mm=None: nib.Nifti1Image(
                np.zeros((4, 4, 4)), np.eye(4)
            ),
        )
        widget = InputBrowser(stub_viewer)

        _settle(widget)
        _settle(widget)

        labels = [
            widget.resolution_box.itemText(i)
            for i in range(widget.resolution_box.count())
        ]
        assert labels == ["bigbrain_1mm.nii.gz", widgets.LOAD_FILE_LABEL]

    def test_the_first_variant_loads_without_a_click(self, stub_viewer, monkeypatch):
        # The bucket is private: listing it takes a signed-in session.
        monkeypatch.setattr(widgets, "ebrains_token", lambda: "token")
        monkeypatch.setattr(
            widgets,
            "list_bucket",
            lambda **kw: (
                ("histology/a.nii.gz", "histology/b.nii.gz")
                if kw.get("prefix") == widgets.HISTOLOGY_PREFIX
                else ()
            ),
        )
        asked = []
        monkeypatch.setattr(
            widgets.DataProxySource,
            "fetch",
            lambda self, resolution_mm=None: (
                asked.append(self.object_name)
                or nib.Nifti1Image(np.zeros((4, 4, 4)), np.eye(4))
            ),
        )
        widget = InputBrowser(stub_viewer)

        _settle(widget)
        _settle(widget)

        assert asked == ["histology/a.nii.gz"]

    def test_choosing_a_map_loads_it(self, stub_viewer, monkeypatch):
        monkeypatch.setattr(
            widgets,
            "list_bucket",
            lambda **kw: (
                ()
                if kw.get("prefix") == widgets.HISTOLOGY_PREFIX
                else ("5m/FA.nii.gz", "5m/ReHo.nii.gz")
            ),
        )
        loaded = []
        monkeypatch.setattr(
            widgets.DataProxySource,
            "fetch",
            lambda self, resolution_mm=None: loaded.append(self.object_name),
        )
        widget = InputBrowser(stub_viewer)
        widget.list_maps()
        _settle(widget)
        _settle(widget)

        widget.map_box.setCurrentIndex(1)
        _settle(widget)

        assert loaded == ["5m/FA.nii.gz", "5m/ReHo.nii.gz"]

    def test_the_controls_are_grouped_by_what_they_do(self, stub_viewer):
        """Unrelated jobs in one panel; each gets a section."""
        widget = InputBrowser(stub_viewer)

        layout = widget.layout()
        titles = [
            layout.itemAt(i).widget().title()
            for i in range(layout.count())
            if isinstance(layout.itemAt(i).widget(), widgets.Section)
        ]
        assert titles == ["Data", "View & Navigation", "Atlas-guided analysis"]
        assert widget.tabs.parent().title() == "Atlas-guided analysis"
        assert widget.ortho_widget.parent().title() == "View & Navigation"

    def test_help_sits_at_the_end_of_its_section_heading(self, stub_viewer):
        widget = InputBrowser(stub_viewer)
        sections = {s.title(): s for s in widget.findChildren(widgets.Section)}

        for title, button in (
            ("View & Navigation", widget.ortho_widget.help_button),
            ("Atlas-guided analysis", widget.analysis_help_button),
        ):
            row = sections[title].header.layout()
            assert row.indexOf(button) == row.count() - 1

    def test_sections_are_headed_by_a_rule_not_framed(self, stub_viewer):
        """Frames made the analysis tabs the strongest shape in the panel."""
        from qtpy.QtWidgets import QGroupBox

        widget = InputBrowser(stub_viewer)

        assert widget.findChildren(QGroupBox) == []

    def test_the_setup_buttons_sit_in_the_header(self, stub_viewer):
        """Seldom used, so not a row of their own in the Data group."""
        widget = InputBrowser(stub_viewer)

        header = widget.layout().itemAt(0).layout()
        buttons = [header.itemAt(i).widget() for i in range(header.count())]
        assert widget.save_setup_button in buttons
        assert widget.load_setup_button in buttons


def test_voxels_land_at_their_world_coordinates(stub_viewer, volumes, affine):
    """Transposing while keeping the affine put every voxel in the wrong place."""
    widget = InputBrowser(stub_viewer)
    data = volumes[0]
    peak = np.unravel_index(np.argmax(data), data.shape)

    widget.add_image(nib.Nifti1Image(data, affine), layer_name="BIGBRAIN")

    layer = widgets.find_layer(stub_viewer, "BIGBRAIN")
    assert layer.data.shape == data.shape
    stored = np.unravel_index(np.argmax(layer.data), layer.data.shape)
    expected = (affine @ np.r_[peak, 1])[:3]
    got = (np.asarray(layer.affine.affine_matrix) @ np.r_[stored, 1])[:3]
    np.testing.assert_allclose(got, expected)


def test_mismatched_spaces_are_flagged(stub_viewer, volumes, affine, monkeypatch):
    """siibra's BigBrain is not in MNI; silently overlaying it misleads."""
    warnings = []
    monkeypatch.setattr(widgets.notifications, "show_warning", warnings.append)
    widget = InputBrowser(stub_viewer)
    other = np.diag([1.0, 1.0, 1.0, 1.0])
    other[:3, 3] = [-70.7, -70.0, -58.8]

    widget.add_image(nib.Nifti1Image(volumes[0], affine), layer_name="5M")
    widget.add_image(nib.Nifti1Image(volumes[1], other), layer_name="BIGBRAIN")

    assert any("not in the same space" in message for message in warnings)


def test_matching_spaces_are_not_flagged(stub_viewer, volumes, affine, monkeypatch):
    warnings = []
    monkeypatch.setattr(widgets.notifications, "show_warning", warnings.append)
    widget = InputBrowser(stub_viewer)

    widget.add_image(nib.Nifti1Image(volumes[0], affine), layer_name="5M")
    widget.add_image(nib.Nifti1Image(volumes[1], affine), layer_name="BIGBRAIN")

    assert warnings == []


def test_progress_indicator_tracks_running_work(stub_viewer, write_nifti, volumes):
    widget = InputBrowser(stub_viewer)

    task = widget.load_volume("BIGBRAIN", LocalNiftiSource(write_nifti(volumes[0])))
    assert widget.task_progress.isVisibleTo(widget)

    task.wait()
    widget._poll_tasks()
    _settle(widget)

    assert not widget.task_progress.isVisibleTo(widget)


class TestLayerNaming:
    """One layer per role, named after what was actually loaded."""

    def test_role_and_description_make_the_name(self):
        assert (
            widgets.layer_title("BIGBRAIN", "BigBrain template @ 1 mm")
            == "Histology: BigBrain template @ 1 mm"
        )
        assert widgets.layer_title("MASK", "lesion1.nii.gz") == (
            "Region of interest: lesion1.nii.gz"
        )

    @pytest.mark.parametrize(
        ("name", "role"),
        [
            ("Histology: BigBrain @ 1 mm", "BIGBRAIN"),
            ("5M: FA", "5M"),
            ("Region of interest: hand-drawn", "MASK"),
            ("Region of interest", "MASK"),
            ("Scratch", None),
            ("Region of interest (overlay)", None),
        ],
    )
    def test_role_is_recovered_from_the_name(self, name, role):
        assert widgets.role_of(name) == role

    def test_reloading_replaces_despite_a_different_description(
        self, stub_viewer, volumes, affine
    ):
        """One layer per role, even when the source changes."""
        widget = InputBrowser(stub_viewer)

        widget.add_image(
            nib.Nifti1Image(volumes[0], affine),
            layer_name="5M",
            description="FA",
        )
        widget.add_image(
            nib.Nifti1Image(volumes[1], affine),
            layer_name="5M",
            description="ReHo",
        )

        names = [layer.name for layer in stub_viewer.layers]
        assert names == ["5M: ReHo"]

    def test_the_variant_name_appears_in_the_layer(self, stub_viewer, monkeypatch):
        # The bucket is private: listing it takes a signed-in session.
        monkeypatch.setattr(widgets, "ebrains_token", lambda: "token")
        monkeypatch.setattr(
            widgets,
            "list_bucket",
            lambda **kw: (
                ("histology/bigbrain_0p68mm_space-ICBM2009asym.nii.gz",)
                if kw.get("prefix") == widgets.HISTOLOGY_PREFIX
                else ()
            ),
        )
        monkeypatch.setattr(
            widgets.DataProxySource,
            "fetch",
            lambda self, resolution_mm=None: nib.Nifti1Image(
                np.zeros((4, 4, 4)), np.eye(4)
            ),
        )
        widget = InputBrowser(stub_viewer)

        _settle(widget)
        _settle(widget)

        layer = widgets.find_layer(stub_viewer, "BIGBRAIN")
        # Named by display.yaml, not by the file.
        assert layer.name == "Histology: BigBrain 0.68 mm"


def test_bigbrain_is_shown_inverted(stub_viewer, volumes, affine):
    """Display only: BigBrain's white background is drawn dark, to match the
    5M maps, which have a black one. The data is untouched."""
    widget = InputBrowser(stub_viewer)

    widget.add_image(nib.Nifti1Image(volumes[0], affine), layer_name="BIGBRAIN")

    layer = widgets.find_layer(stub_viewer, "BIGBRAIN")
    assert layer.colormap.name == "gray_r"
    np.testing.assert_allclose(layer.data, volumes[0])


class TestMaskPresentation:
    """A small ROI has to be findable in a whole brain."""

    @staticmethod
    def _mask(shape=(12, 12, 12), block=(slice(8, 11),) * 3):
        data = np.zeros(shape, dtype=np.float32)
        data[block] = 1.0
        return data

    def test_the_mask_is_shown_filled_and_not_as_an_outline(self, stub_viewer, affine):
        """The ROI is an area, so it is drawn as one."""
        widget = InputBrowser(stub_viewer)

        widget.show_roi(self._mask(), affine, "x")

        layer = widgets.find_layer(stub_viewer, "MASK")
        assert type(layer).__name__ == "Labels"
        assert not layer.contour
        assert set(np.unique(layer.data)) == {0, 1, 2}

    def test_the_border_is_drawn_on_top_of_the_fill(self, stub_viewer, affine):
        """Translucent inside, opaque edge - both from one layer."""
        widget = InputBrowser(stub_viewer)

        widget.show_roi(self._mask(), affine)

        layer = widgets.find_layer(stub_viewer, "MASK")
        fill = tuple(layer.colormap.color_dict[1])
        edge = tuple(layer.colormap.color_dict[2])
        assert fill[:3] == edge[:3]
        assert fill[3] < edge[3] == 1.0

    def test_any_positive_value_counts_as_inside(self, stub_viewer, affine):
        widget = InputBrowser(stub_viewer)
        graded = self._mask().astype(float) * 0.37

        widget.show_roi(graded, affine)

        layer = widgets.find_layer(stub_viewer, "MASK")
        assert set(np.unique(layer.data)) <= {0, 1, 2}

    def test_an_empty_mask_leaves_the_camera_alone(self, stub_viewer, affine):
        widget = InputBrowser(stub_viewer)
        before = stub_viewer.camera.center

        widget.show_roi(np.zeros((12, 12, 12)), affine)

        assert stub_viewer.camera.center == before

    def test_loading_a_second_mask_replaces_the_first(self, stub_viewer, affine):
        widget = InputBrowser(stub_viewer)

        widget.show_roi(self._mask(), affine)
        widget.show_roi(self._mask(block=(slice(1, 4),) * 3), affine)

        roles = [widgets.role_of(layer.name) for layer in stub_viewer.layers]
        assert roles.count("MASK") == 1


class TestViewOrientation:
    """The view is reoriented; the data and its affine are not."""

    def test_camera_points_up_not_down(self, stub_viewer):
        """napari's default turns every brain upside down."""
        InputBrowser(stub_viewer)

        assert stub_viewer.camera.orientation == widgets.CANONICAL_ORIENTATION

    def test_the_box_offers_3d_and_the_three_planes(self, stub_viewer):
        widget = InputBrowser(stub_viewer)

        labels = [button.text() for button in widget.plane_buttons.values()]
        assert labels == ["Ax", "Cor", "Sag", "3D"]

    @pytest.mark.parametrize(
        ("plane", "order"),
        [("Axial", (2, 1, 0)), ("Coronal", (1, 2, 0)), ("Sagittal", (0, 2, 1))],
    )
    def test_each_plane_sets_its_axis_order(self, stub_viewer, plane, order):
        widget = InputBrowser(stub_viewer)

        widget.plane_buttons[plane].setChecked(True)
        widget._on_plane_chosen()

        assert stub_viewer.dims.ndisplay == 2
        assert stub_viewer.dims.order == order

    def test_3d_restores_the_volume_view(self, stub_viewer):
        widget = InputBrowser(stub_viewer)
        widget.plane_buttons["Axial"].setChecked(True)
        widget._on_plane_chosen()

        widget.plane_buttons[None].setChecked(True)
        widget._on_plane_chosen()

        assert stub_viewer.dims.ndisplay == 3

    def test_switching_planes_leaves_the_data_alone(self, stub_viewer, volumes, affine):
        widget = InputBrowser(stub_viewer)
        widget.add_image(nib.Nifti1Image(volumes[0], affine), layer_name="5M")
        layer = widgets.find_layer(stub_viewer, "5M")
        before = np.asarray(layer.data).copy()

        widget.plane_buttons["Coronal"].setChecked(True)
        widget._on_plane_chosen()

        np.testing.assert_array_equal(np.asarray(layer.data), before)
        np.testing.assert_allclose(layer.affine.affine_matrix, affine)


class TestLocalFileChoice:
    """A file loaded by hand must show up where the source is chosen."""

    def test_the_dropdown_names_the_file(self, stub_viewer, write_nifti, volumes):
        widget = InputBrowser(stub_viewer)
        path = write_nifti(volumes[0], "my_scan.nii.gz")

        widget.show_local_choice("5M", "my_scan.nii.gz", path)

        assert widget.map_box.currentText() == "my_scan.nii.gz (local)"

    def test_the_entry_remembers_the_path(self, stub_viewer, write_nifti, volumes):
        widget = InputBrowser(stub_viewer)
        path = write_nifti(volumes[0], "my_scan.nii.gz")

        widget.show_local_choice("BIGBRAIN", "my_scan.nii.gz", path)

        entry = widget.resolution_box.currentData()
        assert entry.startswith(widgets.LOCAL_PREFIX)
        assert entry.endswith("my_scan.nii.gz")

    def test_reselecting_reloads_the_same_file(self, stub_viewer, write_nifti, volumes):
        widget = InputBrowser(stub_viewer)
        path = write_nifti(volumes[0], "my_scan.nii.gz")
        widget.show_local_choice("5M", "my_scan.nii.gz", path)

        widget._load_choice("5M", widget.map_box.currentData())
        _settle(widget)

        layer = widgets.find_layer(stub_viewer, "5M")
        assert layer is not None
        np.testing.assert_allclose(np.asarray(layer.data), volumes[0], rtol=1e-6)

    def test_loading_twice_adds_one_entry(self, stub_viewer, write_nifti, volumes):
        widget = InputBrowser(stub_viewer)
        path = write_nifti(volumes[0], "my_scan.nii.gz")

        widget.show_local_choice("5M", "my_scan.nii.gz", path)
        widget.show_local_choice("5M", "my_scan.nii.gz", path)

        # Offline there is no listing: the file once, then the file entry.
        assert widget.map_box.count() == 2

    def test_choosing_a_file_does_not_load_it_twice(
        self, stub_viewer, write_nifti, volumes
    ):
        """show_local_choice must not fire the box's change signal."""
        widget = InputBrowser(stub_viewer)
        loaded = []
        monkey = widgets.LocalNiftiSource.fetch
        widgets.LocalNiftiSource.fetch = lambda self, resolution_mm=None: (
            loaded.append(self.path) or monkey(self)
        )
        try:
            widget.show_local_choice(
                "5M", "a.nii.gz", write_nifti(volumes[0], "a.nii.gz")
            )
            _settle(widget)
        finally:
            widgets.LocalNiftiSource.fetch = monkey

        assert loaded == []


class TestFigurePresentation:
    """Slices belong on black, and a figure is worth keeping."""

    def test_slice_panels_render_on_black(self, loaded_viewer):
        for panel_class in (widgets.OrthoWidget,):
            panel = panel_class(loaded_viewer)

            panel.compute()

            colour = panel.fig.get_facecolor()[:3]
            assert colour == (0.0, 0.0, 0.0), panel_class.__name__

    def test_plot_panels_follow_the_viewer_theme(self, loaded_viewer):
        panel = RoiWidget(loaded_viewer)

        panel.compute()

        assert panel.fig.get_facecolor()[:3] != (0.0, 0.0, 0.0)

    def test_the_ortho_cuts_leave_no_margin(self, loaded_viewer):
        """Constrained layout discards subplots_adjust without raising."""
        panel = widgets.OrthoWidget(loaded_viewer)

        panel.compute()

        boxes = [ax.get_position() for ax in panel.fig.axes]
        assert min(box.y0 for box in boxes) == pytest.approx(0.0, abs=1e-9)
        assert max(box.y1 for box in boxes) == pytest.approx(1.0, abs=1e-9)

    def test_the_save_button_waits_for_a_result(self, stub_viewer, loaded_viewer):
        empty = RoiWidget(stub_viewer)
        empty.compute()
        assert not empty.save_button.isEnabled()

        ready = RoiWidget(loaded_viewer)
        ready.compute()
        assert ready.save_button.isEnabled()

    def test_saving_writes_the_file(self, loaded_viewer, tmp_path, monkeypatch):
        target = tmp_path / "ortho.png"
        monkeypatch.setattr(
            widgets.QFileDialog, "getSaveFileName", lambda *a, **k: (str(target), "")
        )
        panel = widgets.OrthoWidget(loaded_viewer)
        panel.compute()

        panel.save_figure()

        assert target.stat().st_size > 0

    def test_saving_keeps_the_panel_background(
        self, loaded_viewer, tmp_path, monkeypatch
    ):
        """matplotlib saves on white unless the facecolor is passed on."""
        monkeypatch.setattr(
            widgets.QFileDialog,
            "getSaveFileName",
            lambda *a, **k: (str(tmp_path / "ortho.png"), ""),
        )
        panel = widgets.OrthoWidget(loaded_viewer)
        panel.compute()
        recorded = {}
        monkeypatch.setattr(panel.fig, "savefig", lambda *a, **k: recorded.update(k))

        panel.save_figure()

        assert recorded["facecolor"][:3] == (0.0, 0.0, 0.0)

    def test_a_cancelled_dialog_writes_nothing(self, loaded_viewer, monkeypatch):
        monkeypatch.setattr(
            widgets.QFileDialog, "getSaveFileName", lambda *a, **k: ("", "")
        )
        panel = RoiWidget(loaded_viewer)
        panel.compute()
        calls = []
        monkeypatch.setattr(panel.fig, "savefig", lambda *a, **k: calls.append(a))

        panel.save_figure()

        assert not calls


class TestRoiPanel:
    """Voxel by voxel inside the area, descriptive only."""

    def test_it_reports_size_coefficients_and_information(self, loaded_viewer):
        panel = RoiWidget(loaded_viewer)

        panel.compute()

        text = panel.result_label.text()
        size = panel.result["correlation"].a.size
        assert f"{size} voxels" in text
        assert "r = " in text and "rho = " in text and "NMI = " in text

    def test_it_reports_no_p_value(self, loaded_viewer):
        """Over thousands of dependent voxels a p-value says nothing."""
        panel = RoiWidget(loaded_viewer)

        panel.compute()

        assert "p " not in panel.result_label.text()
        assert "p =" not in panel.result_label.toolTip()

    def test_the_axes_name_the_two_volumes(self, loaded_viewer):
        panel = RoiWidget(loaded_viewer)

        panel.compute()

        labelled = [ax for ax in panel.fig.axes if ax.get_xlabel()]
        assert (
            labelled[0].get_xlabel()
            == widgets.find_layer(loaded_viewer, "BIGBRAIN").name
        )
        assert labelled[0].get_ylabel() == widgets.find_layer(loaded_viewer, "5M").name

    def test_the_axes_follow_a_renamed_volume(self, loaded_viewer):
        """A changed data source shows in the plot's labels."""
        widgets.find_layer(loaded_viewer, "5M").name = "5M: FA"
        panel = RoiWidget(loaded_viewer)

        panel.compute()

        labelled = [ax for ax in panel.fig.axes if ax.get_xlabel()]
        assert labelled[0].get_ylabel() == "5M: FA"

    def test_the_margins_hold_every_voxel(self, loaded_viewer):
        """Each volume's own distribution, along its axis."""
        panel = RoiWidget(loaded_viewer)

        panel.compute()

        histogram = panel.result["joint"].histogram
        assert histogram.sum(axis=1).sum() == panel.result["correlation"].a.size
        assert len(panel.fig.axes) == 3

    def test_it_waits_for_an_area(self, stub_viewer, volumes):
        bigbrain, m5, _ = volumes
        stub_viewer.add_layer("BIGBRAIN", bigbrain)
        stub_viewer.add_layer("5M", m5)
        panel = RoiWidget(stub_viewer)

        panel.compute()

        assert panel.result is None
        assert "pick an area" in panel.result_label.text()


class TestRegionNames:
    """The dropdown holds 414 entries; it has to be scannable."""

    def test_the_area_prefix_is_dropped(self):
        assert widgets.region_label("Area 4a (PreCG) left") == "4a (PreCG) left"

    def test_a_region_without_the_prefix_is_left_alone(self):
        assert widgets.region_label("Astr (Amygdala) left") == "Astr (Amygdala) left"

    def test_a_name_that_is_only_the_prefix_survives(self):
        assert widgets.region_label("Area ") == "Area "


class TestFileEntryInDropdown:
    """The "..." buttons moved into the dropdowns as a last entry."""

    @staticmethod
    def _listed(monkeypatch, names=("5m/FA.nii.gz",)):
        monkeypatch.setattr(widgets, "list_bucket", lambda **kw: names)

    def test_the_file_entry_comes_last(self, stub_viewer, monkeypatch):
        self._listed(monkeypatch, ("5m/FA.nii.gz", "5m/ReHo.nii.gz"))
        widget = InputBrowser(stub_viewer)

        widget.list_maps()
        _settle(widget)

        box = widget.map_box
        assert box.itemText(box.count() - 1) == widgets.LOAD_FILE_LABEL
        assert box.itemData(box.count() - 1) == widgets.LOAD_FILE_ENTRY

    def test_an_empty_listing_selects_nothing(self, stub_viewer, monkeypatch):
        """Otherwise the file entry is current and opens a dialog at startup."""
        self._listed(monkeypatch, ())
        widget = InputBrowser(stub_viewer)

        widget.list_maps()
        _settle(widget)

        assert widget.map_box.currentIndex() == -1

    def test_picking_it_opens_the_dialog(self, stub_viewer, monkeypatch, write_nifti):
        self._listed(monkeypatch)
        path = write_nifti(np.ones((4, 4, 4), dtype=np.float32), "picked.nii.gz")
        monkeypatch.setattr(
            widgets.QFileDialog, "getOpenFileName", lambda *a, **k: (str(path), "")
        )
        widget = InputBrowser(stub_viewer)
        widget.list_maps()
        _settle(widget)

        box = widget.map_box
        box.setCurrentIndex(box.count() - 1)
        widget._on_map_activated(box.count() - 1)
        _settle(widget)

        assert widget.map_box.currentText() == "picked.nii.gz (local)"
        assert widgets.find_layer(stub_viewer, "5M") is not None

    def test_the_local_entry_stays_above_the_file_entry(
        self, stub_viewer, monkeypatch, write_nifti
    ):
        self._listed(monkeypatch)
        widget = InputBrowser(stub_viewer)
        widget.list_maps()
        _settle(widget)

        widget.show_local_choice(
            "5M", "scan.nii.gz", str(write_nifti(np.ones((2, 2, 2))))
        )

        box = widget.map_box
        assert box.itemText(box.count() - 1) == widgets.LOAD_FILE_LABEL
        assert box.currentText() == "scan.nii.gz (local)"

    def test_cancelling_puts_the_box_back(self, stub_viewer, monkeypatch):
        """A cancelled dialog must not leave "Load from file..." showing."""
        self._listed(monkeypatch)
        monkeypatch.setattr(
            widgets.QFileDialog, "getOpenFileName", lambda *a, **k: ("", "")
        )
        widget = InputBrowser(stub_viewer)
        widget.list_maps()
        _settle(widget)

        box = widget.map_box
        box.setCurrentIndex(box.count() - 1)
        widget._on_map_activated(box.count() - 1)

        assert box.currentText() == "Fractional anisotropy (FA)"

    def test_the_file_entry_is_not_loaded_as_an_object(self, stub_viewer, monkeypatch):
        """currentIndexChanged fires for it too, and must ignore it."""
        self._listed(monkeypatch)
        asked = []
        monkeypatch.setattr(
            widgets.InputBrowser,
            "_load_choice",
            lambda self, name, entry: asked.append(entry),
        )
        widget = InputBrowser(stub_viewer)
        widget.list_maps()
        _settle(widget)

        widget.map_box.setCurrentIndex(widget.map_box.count() - 1)

        assert widgets.LOAD_FILE_ENTRY not in asked


class TestViewSurvivesALoad:
    """Swapping a volume must not throw away the chosen plane."""

    @staticmethod
    def _coronal(widget):
        widget.plane_buttons["Coronal"].setChecked(True)
        widget._on_plane_chosen()

    def test_the_plane_outlives_a_second_map(self, stub_viewer, volumes, affine):
        widget = InputBrowser(stub_viewer)
        bigbrain, m5, _ = volumes
        widget.add_image(nib.Nifti1Image(bigbrain, affine), layer_name="BIGBRAIN")
        self._coronal(widget)

        widget.add_image(nib.Nifti1Image(m5, affine), layer_name="5M")

        assert stub_viewer.dims.order == widgets.PLANES["Coronal"]
        assert stub_viewer.dims.ndisplay == 2

    def test_the_plane_outlives_a_replaced_volume(self, stub_viewer, volumes, affine):
        """Reloading the same role rebuilds the layer; the view stays."""
        widget = InputBrowser(stub_viewer)
        first, second, _ = volumes
        widget.add_image(
            nib.Nifti1Image(first, affine), layer_name="5M", description="a"
        )
        self._coronal(widget)

        widget.add_image(
            nib.Nifti1Image(second, affine), layer_name="5M", description="b"
        )

        assert stub_viewer.dims.order == widgets.PLANES["Coronal"]

    def test_the_plane_outlives_a_mask(self, stub_viewer, volumes, affine):
        widget = InputBrowser(stub_viewer)
        bigbrain, _, mask = volumes
        widget.add_image(nib.Nifti1Image(bigbrain, affine), layer_name="BIGBRAIN")
        self._coronal(widget)

        widget.show_roi(mask, affine)

        assert stub_viewer.dims.order == widgets.PLANES["Coronal"]

    def test_every_load_frames_what_arrived(self, stub_viewer, volumes, affine):
        """Freshly loaded data is what the user is waiting to see."""
        widget = InputBrowser(stub_viewer)
        bigbrain, m5, _ = volumes
        widget.add_image(nib.Nifti1Image(bigbrain, affine), layer_name="BIGBRAIN")
        before = stub_viewer.reset_view_calls

        widget.add_image(nib.Nifti1Image(m5, affine), layer_name="5M")

        assert stub_viewer.reset_view_calls > before


def test_successful_login_lists_histology_as_well(stub_viewer, monkeypatch):
    """Both listings were refused before the token existed."""
    monkeypatch.setattr(widgets, "ebrains_token", lambda: None)
    monkeypatch.setattr(widgets.webbrowser, "open", lambda url: None)
    monkeypatch.setattr(
        widgets,
        "list_bucket",
        lambda **kw: (
            ("histology/bb.nii.gz",)
            if kw.get("prefix") == sources.HISTOLOGY_PREFIX
            else ("5m/FA.nii.gz",)
        ),
    )
    login = _FakeLogin(url="https://x", token="granted")
    monkeypatch.setattr(widgets, "DeviceLogin", lambda: login)
    widget = InputBrowser(stub_viewer)
    widget.sign_in()
    login.finish()

    widget._poll_login()
    _settle(widget)

    labels = [
        widget.resolution_box.itemText(i) for i in range(widget.resolution_box.count())
    ]
    assert labels == ["bb.nii.gz", widgets.LOAD_FILE_LABEL]


def test_an_empty_listing_says_so(stub_viewer, monkeypatch):
    """An empty box otherwise looks exactly like a refused listing."""
    said = []
    monkeypatch.setattr(widgets.notifications, "show_info", said.append)
    monkeypatch.setattr(widgets, "list_bucket", lambda **kw: ())
    widget = InputBrowser(stub_viewer)

    widget.list_maps()
    _settle(widget)

    assert any(sources.DATA_PROXY_PREFIX in message for message in said)


class TestPanelWidth:
    """The dock opened as wide as the figures, which is most of a screen."""

    def test_it_opens_at_about_a_side_panel_width(self, stub_viewer):
        widget = InputBrowser(stub_viewer)

        assert widget.sizeHint().width() == widgets.PANEL_WIDTH

    def test_the_figures_do_not_force_it_wider(self, stub_viewer, qtbot):
        """A canvas asks for its figure's size: 9 inches, some 900 pixels."""
        widget = InputBrowser(stub_viewer)
        qtbot.addWidget(widget)

        widget.resize(widgets.PANEL_WIDTH, 900)

        assert widget.width() == widgets.PANEL_WIDTH

    def test_a_panel_still_gets_room_to_plot(self, stub_viewer, qtbot):
        """Ignoring the canvas in both directions squeezed it to a sliver."""
        widget = InputBrowser(stub_viewer)
        qtbot.addWidget(widget)
        widget.show()
        widget.resize(widgets.PANEL_WIDTH, 1100)
        qtbot.wait(1)

        assert widget.regions_widget.canvas.height() > 150


def test_the_two_views_are_stacked_vertically(stub_viewer):
    """Side by side wastes the height a brain slice needs."""
    InputBrowser(stub_viewer)

    assert stub_viewer.grid.shape == (-1, 1)


class TestOverlayAndBlend:
    """One view per volume, or both in the same one with a fade."""

    @staticmethod
    def _loaded(widget, volumes, affine):
        bigbrain, m5, _ = volumes
        widget.add_image(nib.Nifti1Image(bigbrain, affine), layer_name="BIGBRAIN")
        widget.add_image(nib.Nifti1Image(m5, affine), layer_name="5M")

    @staticmethod
    def _overlay(widget, on=True):
        widget.overlay_button.setChecked(on)

    def test_side_by_side_is_the_default(self, stub_viewer):
        widget = InputBrowser(stub_viewer)

        assert not widget.overlaid()
        assert stub_viewer.grid.enabled

    def test_overlay_turns_the_grid_off(self, stub_viewer):
        widget = InputBrowser(stub_viewer)

        self._overlay(widget)

        assert not stub_viewer.grid.enabled

    def test_the_fade_is_dead_without_the_overlay(self, stub_viewer):
        """It stays in place, so the setting survives a trip through grid."""
        widget = InputBrowser(stub_viewer)
        assert not widget.blend_slider.isEnabled()

        self._overlay(widget)

        assert widget.blend_slider.isEnabled()

    def test_the_fade_keeps_its_setting_across_a_switch(
        self, stub_viewer, volumes, affine
    ):
        widget = InputBrowser(stub_viewer)
        self._loaded(widget, volumes, affine)
        self._overlay(widget)
        widget.blend_slider.setValue(widgets.BLEND_STEPS // 4)

        self._overlay(widget, on=False)
        self._overlay(widget, on=True)

        assert widget.blend_slider.value() == widgets.BLEND_STEPS // 4
        assert widgets.find_layer(stub_viewer, "BIGBRAIN").opacity == pytest.approx(
            0.75
        )

    def test_the_two_opacities_move_against_each_other(
        self, stub_viewer, volumes, affine
    ):
        widget = InputBrowser(stub_viewer)
        self._loaded(widget, volumes, affine)
        self._overlay(widget)

        widget.blend_slider.setValue(widgets.BLEND_STEPS // 4)

        bigbrain = widgets.find_layer(stub_viewer, "BIGBRAIN")
        m5 = widgets.find_layer(stub_viewer, "5M")
        assert bigbrain.opacity == pytest.approx(0.75)
        assert m5.opacity == pytest.approx(0.25)

    @pytest.mark.parametrize(
        ("value", "left"), [(0, "BIGBRAIN"), (widgets.BLEND_STEPS, "5M")]
    )
    def test_either_end_leaves_one_volume(
        self, stub_viewer, volumes, affine, value, left
    ):
        widget = InputBrowser(stub_viewer)
        self._loaded(widget, volumes, affine)
        self._overlay(widget)

        widget.blend_slider.setValue(value)

        gone = "5M" if left == "BIGBRAIN" else "BIGBRAIN"
        assert widgets.find_layer(stub_viewer, left).opacity == 1.0
        assert widgets.find_layer(stub_viewer, gone).opacity == 0.0

    def test_side_by_side_draws_both_solid(self, stub_viewer, volumes, affine):
        """Nothing to fade when each volume has its own view."""
        widget = InputBrowser(stub_viewer)
        self._loaded(widget, volumes, affine)
        self._overlay(widget)
        widget.blend_slider.setValue(0)

        self._overlay(widget, on=False)

        for role in ("BIGBRAIN", "5M"):
            assert widgets.find_layer(stub_viewer, role).opacity == 1.0

    def test_a_volume_loaded_later_joins_the_fade(self, stub_viewer, volumes, affine):
        """A fresh layer arrives opaque whatever the slider says."""
        widget = InputBrowser(stub_viewer)
        self._overlay(widget)
        widget.blend_slider.setValue(0)

        self._loaded(widget, volumes, affine)

        assert widgets.find_layer(stub_viewer, "5M").opacity == 0.0

    def test_overlaying_drops_the_duplicate_mask(self, stub_viewer, volumes, affine):
        """The second copy exists to fill the grid's other cell."""
        widget = InputBrowser(stub_viewer)
        bigbrain, m5, mask = volumes
        _load(widget, affine, BIGBRAIN=bigbrain, **{"5M": m5}, MASK=mask)
        assert widgets.MASK_OVERLAY in stub_viewer.layers

        self._overlay(widget)

        assert widgets.MASK_OVERLAY not in stub_viewer.layers


def test_building_the_widget_asks_for_no_file(stub_viewer, monkeypatch):
    """Custom is the entry the box starts on."""
    asked = []
    monkeypatch.setattr(
        widgets.QFileDialog,
        "getOpenFileName",
        lambda *a, **k: asked.append(a) or ("", ""),
    )

    InputBrowser(stub_viewer)

    assert not asked


class TestPlaneButtons:
    """One click per plane, and the camera follows."""

    def test_all_four_choices_are_visible_at_once(self, stub_viewer):
        widget = InputBrowser(stub_viewer)

        assert [b.text() for b in widget.plane_buttons.values()] == [
            "Ax",
            "Cor",
            "Sag",
            "3D",
        ]
        tips = [b.toolTip() for b in widget.plane_buttons.values()]
        planes = [p for p in widget.plane_buttons if p]
        assert all(p.lower() in tip for p, tip in zip(planes, tips[:3], strict=True))

    def test_they_share_the_row_of_the_navigation_switches(self, stub_viewer):
        """One row less in the panel."""
        widget = InputBrowser(stub_viewer)
        row = widget.ortho_widget._controls_row

        def widgets_in(layout):
            for index in range(layout.count()):
                item = layout.itemAt(index)
                if item.widget() is not None:
                    yield item.widget()
                elif item.layout() is not None:
                    yield from widgets_in(item.layout())

        inside = list(widgets_in(row))
        assert all(button in inside for button in widget.plane_buttons.values())

    def test_only_one_can_be_chosen(self, stub_viewer):
        widget = InputBrowser(stub_viewer)

        widget.plane_buttons["Axial"].setChecked(True)

        checked = [p for p, b in widget.plane_buttons.items() if b.isChecked()]
        assert checked == ["Axial"]

    def test_switching_frames_the_data_again(self, stub_viewer):
        """Turning the world leaves the camera looking at empty space."""
        widget = InputBrowser(stub_viewer)
        before = stub_viewer.reset_view_calls

        widget.plane_buttons["Coronal"].setChecked(True)
        widget._on_plane_chosen()

        assert stub_viewer.reset_view_calls == before + 1

    def test_a_load_frames_the_data_too(self, stub_viewer, volumes, affine):
        """A plane switch is not the only thing worth looking at."""
        widget = InputBrowser(stub_viewer)
        widget.add_image(nib.Nifti1Image(volumes[0], affine), layer_name="BIGBRAIN")
        before = stub_viewer.reset_view_calls

        widget.add_image(nib.Nifti1Image(volumes[1], affine), layer_name="5M")

        assert stub_viewer.reset_view_calls == before + 1


class TestBusyMessage:
    """Switching tabs must look like it registered."""

    def test_the_panel_says_what_it_is_computing(self, loaded_viewer, monkeypatch):
        panel = RoiWidget(loaded_viewer)
        seen = []
        real = panel.analyze

        def spy(*args):
            seen.append(panel.result_label.text())
            return real(*args)

        monkeypatch.setattr(panel, "analyze", spy)

        panel.compute()

        assert seen == ["Updating the plot..."]

    def test_the_message_is_on_the_canvas_too(self, loaded_viewer, monkeypatch):
        """The old plot would otherwise sit there looking like the answer."""
        panel = RoiWidget(loaded_viewer)
        drawn = []
        real = panel.analyze

        def record(*args):
            drawn.append(
                [text.get_text() for ax in panel.fig.axes for text in ax.texts]
            )
            return real(*args)

        monkeypatch.setattr(panel, "analyze", record)

        panel.compute()

        assert any("Updating" in text for text in drawn[0])

    def test_the_message_is_replaced_by_the_result(self, loaded_viewer):
        panel = RoiWidget(loaded_viewer)

        panel.compute()

        assert "Computing" not in panel.result_label.text()
        assert panel.result is not None


class TestExpertControls:
    """napari's own layer panel, out of the way but reachable."""

    @staticmethod
    def _docks(stub_viewer):
        qt_viewer = stub_viewer.window._qt_viewer
        return (qt_viewer.dockLayerList, qt_viewer.dockLayerControls, qt_viewer.dims)

    def test_they_start_hidden(self, stub_viewer):
        """They say the same things this panel says, in other words."""
        InputBrowser(stub_viewer)

        assert not any(dock.visible for dock in self._docks(stub_viewer))

    def test_the_checkbox_brings_them_back(self, stub_viewer):
        widget = InputBrowser(stub_viewer)

        widget.expert_box.setChecked(True)

        assert all(dock.visible for dock in self._docks(stub_viewer))

    def test_unticking_hides_them_again(self, stub_viewer):
        widget = InputBrowser(stub_viewer)
        widget.expert_box.setChecked(True)

        widget.expert_box.setChecked(False)

        assert not any(dock.visible for dock in self._docks(stub_viewer))

    def test_a_viewer_without_a_qt_side_is_tolerated(self, stub_viewer):
        """The widget is built headless in tests and scripts."""
        del stub_viewer.window._qt_viewer

        widget = InputBrowser(stub_viewer)

        assert not widget.expert_box.isChecked()


class TestVolumeRendering:
    """What the 3D view projects along each ray."""

    def test_bigbrain_projects_its_darkest_tissue(self, stub_viewer, volumes, affine):
        """Its brightest voxel is background, so mip showed nothing."""
        widget = InputBrowser(stub_viewer)

        widget.add_image(nib.Nifti1Image(volumes[0], affine), layer_name="BIGBRAIN")

        assert widgets.find_layer(stub_viewer, "BIGBRAIN").rendering == "minip"

    def test_a_5m_map_projects_its_brightest(self, stub_viewer, volumes, affine):
        widget = InputBrowser(stub_viewer)

        widget.add_image(nib.Nifti1Image(volumes[1], affine), layer_name="5M")

        assert widgets.find_layer(stub_viewer, "5M").rendering == "mip"


class TestSpaceWarning:
    """Shared geometry is not shared voxels."""

    def test_a_finer_volume_in_the_same_space_is_fine(
        self, stub_viewer, volumes, affine, monkeypatch
    ):
        """0.34 mm BigBrain against a 1 mm map: no matrix in common."""
        warnings_seen = []
        monkeypatch.setattr(widgets.notifications, "show_warning", warnings_seen.append)
        widget = InputBrowser(stub_viewer)
        coarse, _, _ = volumes
        fine = np.repeat(np.repeat(np.repeat(coarse, 3, 0), 3, 1), 3, 2)
        fine_affine = affine.copy()
        fine_affine[:3, :3] /= 3

        widget.add_image(nib.Nifti1Image(coarse, affine), layer_name="5M")
        widget.add_image(nib.Nifti1Image(fine, fine_affine), layer_name="BIGBRAIN")

        assert warnings_seen == []

    def test_a_volume_somewhere_else_is_flagged(
        self, stub_viewer, volumes, affine, monkeypatch
    ):
        warnings_seen = []
        monkeypatch.setattr(widgets.notifications, "show_warning", warnings_seen.append)
        widget = InputBrowser(stub_viewer)
        elsewhere = affine.copy()
        elsewhere[:3, 3] += 500.0

        widget.add_image(nib.Nifti1Image(volumes[0], affine), layer_name="5M")
        widget.add_image(nib.Nifti1Image(volumes[1], elsewhere), layer_name="BIGBRAIN")

        assert len(warnings_seen) == 1
        assert "not in the same space" in warnings_seen[0]


class TestProtectedNames:
    """The name is the role, so the role must survive the layer list."""

    def test_a_rename_is_taken_back(self, stub_viewer, volumes, affine):
        widget = InputBrowser(stub_viewer)
        widget.add_image(nib.Nifti1Image(volumes[0], affine), layer_name="BIGBRAIN")
        layer = widgets.find_layer(stub_viewer, "BIGBRAIN")
        given = layer.name

        layer.name = "something else"

        assert layer.name == given
        assert widgets.find_layer(stub_viewer, "BIGBRAIN") is layer

    def test_the_user_is_told_why(self, stub_viewer, volumes, affine, monkeypatch):
        warned = []
        monkeypatch.setattr(widgets.notifications, "show_warning", warned.append)
        widget = InputBrowser(stub_viewer)
        widget.add_image(nib.Nifti1Image(volumes[0], affine), layer_name="5M")

        widgets.find_layer(stub_viewer, "5M").name = "renamed"

        assert len(warned) == 1
        assert "keeps its name" in warned[0]

    def test_the_mask_is_held_too(self, stub_viewer, volumes, affine):
        widget = InputBrowser(stub_viewer)
        widget.show_roi(volumes[2], affine)
        layer = widgets.find_layer(stub_viewer, "MASK")
        given = layer.name

        layer.name = "my mask"

        assert layer.name == given

    def test_loading_again_still_renames_the_layer(self, stub_viewer, volumes, affine):
        """The guard must not freeze the panel's own naming."""
        widget = InputBrowser(stub_viewer)
        widget.add_image(
            nib.Nifti1Image(volumes[0], affine), layer_name="5M", description="first"
        )

        widget.add_image(
            nib.Nifti1Image(volumes[1], affine), layer_name="5M", description="second"
        )

        assert widgets.find_layer(stub_viewer, "5M").name.endswith("second")


class TestLayerNamesInTheView:
    """Side by side, the cells need to say which is which."""

    @staticmethod
    def _overlay_of(stub_viewer, role):
        return widgets.find_layer(stub_viewer, role)._overlays["layer_name"]

    @staticmethod
    def _loaded(widget, volumes, affine):
        bigbrain, m5, _ = volumes
        widget.add_image(nib.Nifti1Image(bigbrain, affine), layer_name="BIGBRAIN")
        widget.add_image(nib.Nifti1Image(m5, affine), layer_name="5M")

    def test_both_volumes_name_themselves(self, stub_viewer, volumes, affine):
        widget = InputBrowser(stub_viewer)

        self._loaded(widget, volumes, affine)

        for role in ("BIGBRAIN", "5M"):
            assert self._overlay_of(stub_viewer, role).visible

    def test_overlaying_takes_the_names_away(self, stub_viewer, volumes, affine):
        """One view, so both names would land in the same corner."""
        widget = InputBrowser(stub_viewer)
        self._loaded(widget, volumes, affine)

        widget.overlay_button.setChecked(True)

        for role in ("BIGBRAIN", "5M"):
            assert not self._overlay_of(stub_viewer, role).visible

    def test_going_back_brings_them_back(self, stub_viewer, volumes, affine):
        widget = InputBrowser(stub_viewer)
        self._loaded(widget, volumes, affine)
        widget.overlay_button.setChecked(True)

        widget.overlay_button.setChecked(False)

        assert self._overlay_of(stub_viewer, "BIGBRAIN").visible

    def test_each_volume_has_a_colour_bar(self, stub_viewer, volumes, affine):
        """Small, bottom right of its cell; gone when overlaid."""
        widget = InputBrowser(stub_viewer)
        self._loaded(widget, volumes, affine)

        bars = [
            widgets.find_layer(stub_viewer, role)._overlays["colorbar"]
            for role in ("BIGBRAIN", "5M")
        ]
        assert all(bar.visible for bar in bars)
        assert tuple(bars[0].size) == widgets.COLORBAR_SIZE

        widget.overlay_button.setChecked(True)

        assert not any(bar.visible for bar in bars)

    def test_the_mask_stays_unnamed(self, stub_viewer, volumes, affine):
        """It shares a cell with each volume; a third name would collide."""
        widget = InputBrowser(stub_viewer)
        self._loaded(widget, volumes, affine)

        widget.show_roi(volumes[2], affine)

        assert not self._overlay_of(stub_viewer, "MASK").visible


class TestVerticalBudget:
    """Every row of chrome is a row the plots do not get."""

    def test_an_empty_status_line_takes_no_room(self, stub_viewer, qtbot):
        widget = InputBrowser(stub_viewer)
        qtbot.addWidget(widget)
        widget.show()

        assert widget.login_status.isHidden()

    def test_it_appears_when_there_is_something_to_say(self, stub_viewer, qtbot):
        widget = InputBrowser(stub_viewer)
        qtbot.addWidget(widget)
        widget.show()

        widget.login_status.setText("Contacting EBRAINS...")

        assert not widget.login_status.isHidden()

    def test_and_goes_away_again(self, stub_viewer, qtbot):
        widget = InputBrowser(stub_viewer)
        qtbot.addWidget(widget)
        widget.show()
        widget.login_status.setText("something")

        widget.login_status.setText("")

        assert widget.login_status.isHidden()

    def test_the_save_button_ends_the_source_row(self, loaded_viewer):
        """Top right, as in Across atlas; the caption keeps its own row."""
        panel = RoiWidget(loaded_viewer)

        assert panel.result_label.parent() is panel
        assert panel.save_button.parent() is panel
        # The source row, the canvas, then the caption.
        assert panel.layout().count() == 3
        row = panel.source_row
        assert row.indexOf(panel.save_button) == row.count() - 1
        assert panel.caption_row.indexOf(panel.save_button) < 0


class TestContinuousContrast:
    """BigBrain's useful range differs from section to section."""

    @staticmethod
    def _wedge(shape=(12, 12, 12)):
        """Each slice along axis 0 has a different range."""
        data = np.zeros(shape, dtype=np.float32)
        for index in range(shape[0]):
            data[index] = np.linspace(1.0, 1.0 + index, shape[1] * shape[2]).reshape(
                shape[1:]
            )
        return data

    def test_the_window_follows_the_slice(self, stub_viewer, affine):
        widget = InputBrowser(stub_viewer)
        widget.add_image(nib.Nifti1Image(self._wedge(), affine), layer_name="BIGBRAIN")
        stub_viewer.dims.ndisplay = 2
        stub_viewer.dims.order = (0, 1, 2)

        stub_viewer.dims.point = tuple((affine @ np.r_[1.0, 0, 0, 1])[:3])
        widget.rescale_sliced_contrast()
        near = widgets.find_layer(stub_viewer, "BIGBRAIN").contrast_limits

        stub_viewer.dims.point = tuple((affine @ np.r_[10.0, 0, 0, 1])[:3])
        widget.rescale_sliced_contrast()
        far = widgets.find_layer(stub_viewer, "BIGBRAIN").contrast_limits

        assert far[1] > near[1]

    def test_the_3d_view_keeps_one_window(self, stub_viewer, affine):
        """There is no slice to window on."""
        widget = InputBrowser(stub_viewer)
        widget.add_image(nib.Nifti1Image(self._wedge(), affine), layer_name="BIGBRAIN")
        layer = widgets.find_layer(stub_viewer, "BIGBRAIN")
        before = tuple(layer.contrast_limits)

        stub_viewer.dims.ndisplay = 3
        widget.rescale_sliced_contrast()

        assert tuple(layer.contrast_limits) == before

    def test_a_point_outside_the_volume_changes_nothing(self, stub_viewer, affine):
        widget = InputBrowser(stub_viewer)
        widget.add_image(nib.Nifti1Image(self._wedge(), affine), layer_name="BIGBRAIN")
        layer = widgets.find_layer(stub_viewer, "BIGBRAIN")
        stub_viewer.dims.ndisplay = 2
        before = tuple(layer.contrast_limits)

        stub_viewer.dims.point = (9999.0, 0.0, 0.0)
        widget.rescale_sliced_contrast()

        assert tuple(layer.contrast_limits) == before

    def test_a_constant_slice_does_not_break_the_window(self):
        """Pure background would otherwise give a zero-width range."""
        from napari.layers.utils.layer_utils import calc_data_range

        low, high = calc_data_range(np.full((8, 8), 255.0))

        assert low < high


class TestStatusSlot:
    """One element where the sign-in button sits, never three."""

    @staticmethod
    def _visible(widget):
        return [
            name
            for name in ("sign_in_button", "login_url", "task_progress")
            if not getattr(widget, name).isHidden()
        ]

    def test_idle_shows_only_the_button(self, stub_viewer, qtbot):
        widget = InputBrowser(stub_viewer)
        qtbot.addWidget(widget)
        widget.show()
        widget._tasks.clear()
        widget._refresh_task_status()

        assert self._visible(widget) == ["sign_in_button"]

    def test_a_running_load_replaces_the_button(
        self, stub_viewer, qtbot, write_nifti, volumes
    ):
        widget = InputBrowser(stub_viewer)
        qtbot.addWidget(widget)
        widget.show()

        widget.load_volume("BIGBRAIN", LocalNiftiSource(write_nifti(volumes[0])))

        assert "sign_in_button" not in self._visible(widget)
        assert "task_progress" in self._visible(widget)

    def test_the_button_comes_back_when_the_load_ends(
        self, stub_viewer, qtbot, write_nifti, volumes
    ):
        widget = InputBrowser(stub_viewer)
        qtbot.addWidget(widget)
        widget.show()

        _load_and_settle(widget, "BIGBRAIN", LocalNiftiSource(write_nifti(volumes[0])))

        assert self._visible(widget) == ["sign_in_button"]

    @staticmethod
    def _heading(widget):
        header = widget.layout().itemAt(0).layout()
        return [header.itemAt(i).widget() for i in range(header.count())]

    def test_the_three_steps_are_one_at_a_time(
        self, stub_viewer, qtbot, monkeypatch, write_nifti, volumes
    ):
        """Asking, confirming, waiting: only one is ever current."""
        monkeypatch.setattr(widgets, "ebrains_token", lambda: None)
        monkeypatch.setattr(widgets.webbrowser, "open", lambda url: True)
        login = _FakeLogin(url="https://confirm.example")
        monkeypatch.setattr(widgets, "DeviceLogin", lambda: login)
        widget = InputBrowser(stub_viewer)
        qtbot.addWidget(widget)
        widget.show()
        widget._tasks.clear()
        widget._refresh_task_status()
        assert self._visible(widget) == ["sign_in_button"]

        widget.sign_in()
        widget._poll_login()
        assert "sign_in_button" not in self._visible(widget)
        assert not widget.login_status.isHidden()

        widget._login = None
        widget.login_url.setText("")
        widget.login_status.setText("")
        widget.load_volume("BIGBRAIN", LocalNiftiSource(write_nifti(volumes[0])))

        assert widget.login_status.isHidden()
        assert "task_progress" in self._visible(widget)
        assert widget.sign_in_button.isHidden()

    def test_the_confirmation_sits_beside_the_mark(self, stub_viewer):
        widget = InputBrowser(stub_viewer)

        assert widget.login_status in self._heading(widget)

    def test_a_pending_login_replaces_the_button(self, stub_viewer, qtbot, monkeypatch):
        monkeypatch.setattr(widgets, "ebrains_token", lambda: None)
        monkeypatch.setattr(widgets.webbrowser, "open", lambda url: True)
        login = _FakeLogin(url="https://confirm.example")
        monkeypatch.setattr(widgets, "DeviceLogin", lambda: login)
        widget = InputBrowser(stub_viewer)
        qtbot.addWidget(widget)
        widget.show()
        widget._tasks.clear()
        widget._refresh_task_status()

        widget.sign_in()
        widget._poll_login()

        assert "login_url" in self._visible(widget)
        assert "sign_in_button" not in self._visible(widget)


class TestRecomputeOnlyWhenNeeded:
    """Switching tabs must not redo work that is already done."""

    @staticmethod
    def _counting(panel, monkeypatch):
        runs = []
        real = panel.analyze

        def spy(*args):
            runs.append(1)
            return real(*args)

        monkeypatch.setattr(panel, "analyze", spy)
        return runs

    def test_a_second_compute_on_the_same_data_does_nothing(
        self, loaded_viewer, monkeypatch
    ):
        panel = RoiWidget(loaded_viewer)
        panel.compute()
        runs = self._counting(panel, monkeypatch)

        panel.compute()

        assert runs == []

    def test_a_new_volume_invalidates_it(self, loaded_viewer, monkeypatch, affine):
        panel = RoiWidget(loaded_viewer)
        panel.compute()
        runs = self._counting(panel, monkeypatch)
        browser = InputBrowser(loaded_viewer)

        browser.add_image(
            nib.Nifti1Image(np.random.default_rng(1).random((12, 12, 12)), affine),
            layer_name="5M",
            description="other",
        )
        panel.compute()

        assert len(runs) == 1

    def test_data_replaced_in_place_invalidates_it(self, loaded_viewer, monkeypatch):
        """The name stays the same, so the array identity has to carry it."""
        panel = RoiWidget(loaded_viewer)
        panel.compute()
        runs = self._counting(panel, monkeypatch)
        layer = widgets.find_layer(loaded_viewer, "5M")

        layer.data = np.asarray(layer.data) * 2.0
        panel.compute()

        assert len(runs) == 1

    def test_force_recomputes_regardless(self, loaded_viewer, monkeypatch):
        panel = RoiWidget(loaded_viewer)
        panel.compute()
        runs = self._counting(panel, monkeypatch)

        panel.compute(force=True)

        assert len(runs) == 1

    def test_a_failure_is_retried(self, stub_viewer, loaded_viewer, monkeypatch):
        """Nothing was computed, so there is nothing to keep."""
        panel = RoiWidget(stub_viewer)
        panel.compute()
        runs = self._counting(panel, monkeypatch)

        panel.compute()

        assert panel._computed_for is None
        assert runs == []

    def test_switching_tabs_reuses_the_result(self, loaded_viewer, monkeypatch):
        browser = InputBrowser(loaded_viewer)
        for panel in browser.panels:
            panel.compute()
        counters = [self._counting(panel, monkeypatch) for panel in browser.panels]

        for index in range(len(browser.panels)):
            browser.tabs.setCurrentIndex(index)

        assert all(not runs for runs in counters)


class TestSetupFile:
    """Every setting, written out and read back."""

    @staticmethod
    def _ready(stub_viewer, monkeypatch):
        monkeypatch.setattr(widgets, "ebrains_token", lambda: "token")
        monkeypatch.setattr(
            widgets,
            "list_bucket",
            lambda **kw: {
                sources.HISTOLOGY_PREFIX: ("histology/bb.nii.gz",),
            }.get(kw.get("prefix"), ("5m/FA.nii.gz",)),
        )
        widget = InputBrowser(stub_viewer)
        widget.list_histology()
        widget.list_maps()
        _settle(widget)
        return widget

    def test_it_names_itself(self, stub_viewer, monkeypatch):
        """So a stray JSON file is not mistaken for a setup."""
        setup = self._ready(stub_viewer, monkeypatch).setup()

        assert setup["schema"] == widgets.SETUP_SCHEMA
        assert setup["version"] == widgets.SETUP_VERSION

    def test_it_is_json(self, stub_viewer, monkeypatch):
        setup = self._ready(stub_viewer, monkeypatch).setup()

        assert json.loads(json.dumps(setup)) == setup

    def test_it_carries_the_whole_panel(self, stub_viewer, monkeypatch):
        widget = self._ready(stub_viewer, monkeypatch)
        widget.plane_buttons["Coronal"].setChecked(True)
        widget.overlay_button.setChecked(True)
        widget.blend_slider.setValue(int(0.25 * widgets.BLEND_STEPS))

        setup = widget.setup()

        assert setup["data"]["histology"] == "histology/bb.nii.gz"
        assert setup["data"]["5m"] == "5m/FA.nii.gz"
        assert setup["view"] == {
            "plane": "Coronal",
            "overlay": True,
            "blend": 0.25,
            "layer_controls": False,
            "navigation": "Histology",
        }

    def test_a_round_trip_restores_the_view(self, stub_viewer, monkeypatch, tmp_path):
        widget = self._ready(stub_viewer, monkeypatch)
        widget.plane_buttons["Sagittal"].setChecked(True)
        widget.overlay_button.setChecked(True)
        widget.blend_slider.setValue(int(0.75 * widgets.BLEND_STEPS))
        widget.tabs.setCurrentIndex(1)
        widget.ortho_widget.set_modality("5M")
        path = tmp_path / "setup.json"
        monkeypatch.setattr(
            widgets.QFileDialog, "getSaveFileName", lambda *a, **k: (str(path), "")
        )
        widget.save_setup()

        other = self._ready(stub_viewer, monkeypatch)
        other.apply_setup(json.loads(path.read_text()))

        assert other.current_plane() == "Sagittal"
        assert other.overlaid()
        assert other.blend_slider.value() == int(0.75 * widgets.BLEND_STEPS)
        assert other.tabs.currentIndex() == 1
        assert other.ortho_widget.modality() == "5M"

    def test_it_carries_atlas_side_and_area(self, stub_viewer, monkeypatch):
        widget = self._ready(stub_viewer, monkeypatch)
        panel = widget.regions_widget
        panel.atlas_box.setCurrentIndex(1)
        panel.set_hemisphere("Left", notify=False)

        setup = widget.setup()

        assert "mask" not in setup["data"]
        assert setup["areas"] == {
            "parcellation": panel.atlas_box.itemData(1),
            "hemisphere": "Left",
            "area": None,
            "colour": "Cortex type",
            "show": None,
        }

    def test_an_old_setup_with_a_mask_says_it_is_ignored(
        self, stub_viewer, monkeypatch
    ):
        widget = self._ready(stub_viewer, monkeypatch)
        told = []
        monkeypatch.setattr(widgets.notifications, "show_info", told.append)
        setup = widget.setup()
        setup["data"]["mask"] = "tissue_masks/cortex.nii.gz"

        widget.apply_setup(setup)

        assert any("cortex.nii.gz" in message for message in told)

    def test_a_round_trip_restores_the_category_filter(self, stub_viewer, monkeypatch):
        widget = self._ready(stub_viewer, monkeypatch)
        widget.regions_widget.set_shown_categories({"agranular", "dysgranular"})
        setup = widget.setup()

        other = self._ready(stub_viewer, monkeypatch)
        other.apply_setup(setup)

        assert setup["areas"]["show"] == ["agranular", "dysgranular"]
        assert other.regions_widget.shown_categories() == {"agranular", "dysgranular"}

    def test_a_round_trip_restores_atlas_side_and_area(self, stub_viewer, monkeypatch):
        widget = self._ready(stub_viewer, monkeypatch)
        setup = widget.setup()
        setup["areas"] = {
            "parcellation": widget.regions_widget.atlas_box.itemData(1),
            "hemisphere": "Right",
            "area": "Area hOc1 (V1, 17, CalcS)",
            "colour": "Cortex type",
        }

        other = self._ready(stub_viewer, monkeypatch)
        other.apply_setup(setup)

        panel = other.regions_widget
        assert panel.atlas_box.currentIndex() == 1
        assert panel.hemisphere() == "Right"
        # Selected once a result has the area: the volumes are still loading.
        assert panel.pending_area == "Area hOc1 (V1, 17, CalcS)"

    def test_a_round_trip_restores_the_network(self, stub_viewer, monkeypatch):
        widget = self._ready(stub_viewer, monkeypatch)
        setup = widget.setup()
        setup["areas"] = {
            "parcellation": widgets.NETWORKS_PARCELLATION,
            "hemisphere": "Both",
            "area": None,
            "colour": "Default mode",
        }

        other = self._ready(stub_viewer, monkeypatch)
        other.apply_setup(setup)

        assert other.regions_widget.colour_network() == "Default mode"

    def test_a_network_is_not_restored_onto_another_atlas(
        self, stub_viewer, monkeypatch
    ):
        widget = self._ready(stub_viewer, monkeypatch)
        setup = widget.setup()
        setup["areas"] = {
            "parcellation": "julich 3.0.3",
            "hemisphere": "Both",
            "area": None,
            "colour": "Default mode",
        }

        other = self._ready(stub_viewer, monkeypatch)
        other.apply_setup(setup)

        panel = other.regions_widget
        assert panel.colour_network() is None
        assert panel.colour_name() == widgets.BY_TYPE

    def test_a_version_1_file_keeps_its_atlas(self, stub_viewer, monkeypatch):
        """The thresholded region of version 1 has no place now; the atlas has."""
        widget = self._ready(stub_viewer, monkeypatch)
        atlas = widget.regions_widget.atlas_box.itemData(1)

        widget.apply_setup(
            {
                "schema": widgets.SETUP_SCHEMA,
                "version": 1,
                "data": {"roi": {"parcellation": atlas, "threshold": 0.2}},
            }
        )

        assert widget.regions_widget.atlas_box.currentData() == atlas

    def test_a_foreign_file_is_refused(self, stub_viewer, monkeypatch):
        widget = self._ready(stub_viewer, monkeypatch)

        with pytest.raises(ValueError, match="Not a big5-napari setup"):
            widget.apply_setup({"schema": "something/else"})

    def test_a_newer_version_is_refused(self, stub_viewer, monkeypatch):
        """Rather than half-applying settings it does not understand."""
        widget = self._ready(stub_viewer, monkeypatch)

        with pytest.raises(ValueError, match="newer than this plugin"):
            widget.apply_setup(
                {"schema": widgets.SETUP_SCHEMA, "version": widgets.SETUP_VERSION + 1}
            )

    def test_a_missing_volume_is_reported_not_guessed(self, stub_viewer, monkeypatch):
        warned = []
        monkeypatch.setattr(widgets.notifications, "show_warning", warned.append)
        widget = self._ready(stub_viewer, monkeypatch)

        widget.apply_setup(
            {
                "schema": widgets.SETUP_SCHEMA,
                "version": widgets.SETUP_VERSION,
                "data": {"5m": "5m/gone.nii.gz"},
            }
        )

        assert any("which is gone" in message for message in warned)

    def test_a_broken_file_does_not_raise_at_the_user(
        self, stub_viewer, monkeypatch, tmp_path
    ):
        errors = []
        monkeypatch.setattr(widgets.notifications, "show_error", errors.append)
        path = tmp_path / "broken.json"
        path.write_text("{not json")
        monkeypatch.setattr(
            widgets.QFileDialog, "getOpenFileName", lambda *a, **k: (str(path), "")
        )
        widget = self._ready(stub_viewer, monkeypatch)

        widget.load_setup()

        assert any("Could not load the setup" in message for message in errors)


class TestDataButtons:
    """Three things one does to the panel as a whole, in one row."""

    def test_the_setup_buttons_share_a_row(self, stub_viewer):
        widget = InputBrowser(stub_viewer)

        assert widget.save_setup_button.parent() is (widget.load_setup_button.parent())

    def test_updating_is_an_icon_like_save_and_load(self, stub_viewer, monkeypatch):
        """Once maps are cached, the button needs no words."""
        monkeypatch.setattr(widgets, "cached_listing", lambda *a, **kw: ("5m/a",))
        widget = InputBrowser(stub_viewer)
        button = widget.sign_in_button

        assert button.toolButtonStyle() == Qt.ToolButtonIconOnly
        assert "Update maps" in button.toolTip()
        assert button.iconSize() == widget.save_setup_button.iconSize()

    def test_retrieving_spells_itself_out(self, stub_viewer, monkeypatch):
        """Nothing cached: fetching the maps is the first step, say so."""
        monkeypatch.setattr(widgets, "cached_listing", lambda *a, **kw: ())
        widget = InputBrowser(stub_viewer)

        assert widget.sign_in_button.toolButtonStyle() == Qt.ToolButtonTextBesideIcon

    def test_retrieving_carries_a_cloud(self, stub_viewer):
        widget = InputBrowser(stub_viewer)

        assert widget.sign_in_button.text() == "Retrieve maps"
        assert not widget.sign_in_button.icon().isNull()

    def test_the_cloud_is_drawn_not_shipped(self):
        """No asset in the package, and it follows the theme colour."""
        from qtpy.QtGui import QColor

        image = widgets.cloud_icon(QColor("white")).pixmap(18, 18).toImage()

        painted = sum(
            1
            for y in range(18)
            for x in range(18)
            if image.pixelColor(x, y).alpha() > 0
        )
        assert painted > 20


def test_the_tool_calls_itself_big5m(stub_viewer):
    """On screen only: the package and the command keep their names."""
    InputBrowser(stub_viewer)

    assert widgets.DISPLAY_NAME == "BIG5M"
    assert stub_viewer.window._qt_window.title == "BIG5M"


class TestEbrainsMark:
    """The maps come from EBRAINS, and the panel says so."""

    def test_the_mark_is_drawn_from_the_shipped_file(self, stub_viewer):
        widget = InputBrowser(stub_viewer)

        pixmap = widget.ebrains_logo.pixmap()
        assert pixmap is not None and not pixmap.isNull()
        assert pixmap.height() == widgets.LOGO_HEIGHT == 32

    def test_it_keeps_the_artwork_proportions(self, stub_viewer):
        """Stretching a mark is the one thing its guidance forbids."""
        widget = InputBrowser(stub_viewer)

        pixmap = widget.ebrains_logo.pixmap()
        assert pixmap.width() / pixmap.height() == pytest.approx(800 / 201.1, abs=0.1)

    def test_the_file_ships_with_the_package(self):
        assert widgets.EBRAINS_LOGO.exists()
        assert (widgets.RESOURCES / "PROVENANCE.md").exists()

    def test_a_missing_file_does_not_stop_the_panel(self, tmp_path):
        """A mark is not worth failing to open over."""
        label = widgets.logo_label(tmp_path / "absent.svg")

        assert label.pixmap() is None or label.pixmap().isNull()


class TestPanelHeading:
    """Where the data comes from, and the button that fetches it."""

    def test_the_mark_is_the_first_thing_in_the_panel(self, stub_viewer):
        widget = InputBrowser(stub_viewer)

        first = widget.layout().itemAt(0).layout()
        assert first is not None
        assert first.itemAt(0).widget() is widget.ebrains_logo

    def test_the_mark_is_left_and_the_button_right(self, stub_viewer):
        from qtpy.QtCore import Qt

        widget = InputBrowser(stub_viewer)

        header = widget.layout().itemAt(0).layout()
        assert bool(widget.ebrains_logo.alignment() & Qt.AlignLeft)
        assert header.itemAt(header.count() - 1).widget() is widget.load_setup_button

    def test_fetching_the_maps_sits_in_the_data_heading(self, stub_viewer):
        widget = InputBrowser(stub_viewer)
        data = next(
            box for box in widget.findChildren(widgets.Section) if box.title() == "Data"
        )

        assert data.header.isAncestorOf(widget.sign_in_button)

    def test_it_is_drawn_large_enough_to_read(self, stub_viewer):
        widget = InputBrowser(stub_viewer)

        assert widget.ebrains_logo.pixmap().height() == 32


class TestStatusBesideTheMark:
    """While something loads, the button that starts it is no use."""

    def test_the_busy_indicator_sits_beside_the_mark(self, stub_viewer):
        """At the top next to the EBRAINS logo; the fetch button in Data."""
        widget = InputBrowser(stub_viewer)

        data = next(
            box for box in widget.findChildren(widgets.Section) if box.title() == "Data"
        )
        assert not data.isAncestorOf(widget.task_progress)
        assert widget.task_progress.parent() is widget.ebrains_logo.parent()
        assert data.header.isAncestorOf(widget.sign_in_button)

    def test_loading_replaces_the_button(
        self, stub_viewer, qtbot, write_nifti, volumes
    ):
        widget = InputBrowser(stub_viewer)
        qtbot.addWidget(widget)
        widget.show()

        widget.load_volume("BIGBRAIN", LocalNiftiSource(write_nifti(volumes[0])))

        assert widget.sign_in_button.isHidden()
        assert not widget.task_progress.isHidden()

    def test_a_long_message_does_not_widen_the_panel(self, stub_viewer, qtbot):
        """It is not in the panel at all any more."""
        widget = InputBrowser(stub_viewer)
        qtbot.addWidget(widget)
        widget.show()
        widget.resize(widgets.PANEL_WIDTH, 700)

        widget.show_message("Loading " + "a very long volume name " * 10)
        qtbot.wait(1)

        assert widget.width() == widgets.PANEL_WIDTH


class TestOrthoLayout:
    """Three cuts of one volume, in a row across the View group."""

    def test_one_row_of_three(self, loaded_viewer):
        panel = widgets.OrthoWidget(loaded_viewer)

        panel.compute()

        boxes = [ax.get_position() for ax in panel.fig.axes]
        assert len(boxes) == 3
        assert len({round(box.x0, 6) for box in boxes}) == 3
        assert len({round(box.y0, 6) for box in boxes}) == 1

    def test_the_cells_are_about_square(self, loaded_viewer):
        panel = widgets.OrthoWidget(loaded_viewer)

        panel.compute()

        box = panel.fig.axes[0].get_position()
        width, height = panel.fig.get_size_inches()
        assert box.width * width / (box.height * height) == pytest.approx(1.0, abs=0.2)

    def test_the_strip_keeps_its_proportions(self, loaded_viewer, qtbot):
        panel = widgets.OrthoWidget(loaded_viewer)
        qtbot.addWidget(panel)
        panel.show()
        panel.resize(450, 400)
        qtbot.wait(1)

        assert panel.canvas.height() == panel.strip_height(panel.canvas.width())

    def test_the_planes_label_the_cuts(self, loaded_viewer):
        panel = widgets.OrthoWidget(loaded_viewer)

        panel.compute()

        labels = [ax.texts[-1].get_text() for ax in panel.fig.axes]
        assert labels == ["Sagittal", "Coronal", "Axial"]

    def test_the_help_says_what_the_mouse_does(self, loaded_viewer, monkeypatch):
        shown = []
        monkeypatch.setattr(
            widgets.QMessageBox,
            "information",
            lambda parent, title, text: shown.append((title, text)),
        )
        panel = widgets.OrthoWidget(loaded_viewer)

        panel.help_button.click()

        ((title, text),) = shown
        assert title == "View & Navigation"
        for gesture in ("Click", "Drag a rectangle", "Scroll", "Overlay"):
            assert gesture in text

    def test_it_has_no_caption_and_no_save_button(self, loaded_viewer):
        """A strip for finding one's way; a picture of it is a screenshot."""
        panel = widgets.OrthoWidget(loaded_viewer)

        assert panel.result_label.isHidden()
        assert panel.save_button.isHidden()


class TestOrthoModality:
    """One volume at a time, switchable."""

    @staticmethod
    def _shown(panel):
        return [np.asarray(ax.images[0].get_array()) for ax in panel.fig.axes]

    def test_it_starts_on_the_histology(self, loaded_viewer):
        panel = widgets.OrthoWidget(loaded_viewer)

        assert panel.modality() == "Histology"

    def test_switching_shows_the_other_volume(self, loaded_viewer):
        panel = widgets.OrthoWidget(loaded_viewer)
        panel.compute()

        panel.set_modality("5M")

        for shown, plane in zip(self._shown(panel), panel.PLANES, strict=True):
            data = panel.result[1].planes[plane]
            np.testing.assert_array_equal(shown, np.where(data == 0, np.nan, data))

    def test_switching_does_not_cut_again(self, loaded_viewer):
        panel = widgets.OrthoWidget(loaded_viewer)
        panel.compute()
        before = panel.result

        panel.set_modality("5M")
        panel.set_modality("Histology")

        assert panel.result is before

    def test_the_cuts_share_one_scale(self, loaded_viewer):
        """Data units per pixel are the same in all three cuts."""
        panel = widgets.OrthoWidget(loaded_viewer)
        panel.compute()
        panel.canvas.draw()

        scales = []
        for ax in panel.fig.axes:
            ax.apply_aspect()
            low, high = ax.get_xlim()
            scales.append((high - low) / ax.get_position().width)
        np.testing.assert_allclose(scales, scales[0])

    def test_the_scale_holds_at_another_size(self, loaded_viewer):
        """Narrowed, with a box far past one cut: still one scale."""
        panel = widgets.OrthoWidget(loaded_viewer)
        panel.compute()
        panel.fig.axes[2].add_patch(
            widgets.Rectangle((-500, -500), 2000, 2000, fill=False)
        )
        panel.fig.set_size_inches(3, 2)
        panel.fit_cuts()
        panel.canvas.draw()

        scales = []
        for ax in panel.fig.axes:
            low, high = ax.get_xlim()
            scales.append((high - low) / ax.get_position().width)
        np.testing.assert_allclose(scales, scales[0])

    def test_the_5m_toggle_sits_on_the_cuts(self, loaded_viewer):
        """No row in the panel: the switch lies on the canvas."""
        panel = widgets.OrthoWidget(loaded_viewer)

        panel.modality_button.click()

        assert panel.modality_button.parent() is panel.canvas
        assert panel.modality() == "5M"

    def test_an_unknown_modality_is_ignored(self, loaded_viewer):
        panel = widgets.OrthoWidget(loaded_viewer)

        panel.set_modality("PET")

        assert panel.modality() == "Histology"


def test_the_login_url_is_the_second_line(stub_viewer, qtbot):
    """Present only while there is a URL on it."""
    widget = InputBrowser(stub_viewer)
    qtbot.addWidget(widget)
    widget.show()

    lines = [widget.layout().itemAt(i).widget() for i in (1, 2)]
    assert lines == [widget.task_status, widget.login_url]
    assert widget.login_url.isHidden()


class TestDefaultView:
    """A brain is read in a plane, not as a block."""

    def test_axial_is_checked_at_startup(self, stub_viewer):
        widget = InputBrowser(stub_viewer)

        assert widget.current_plane() == "Axial"

    def test_the_viewer_starts_in_that_plane(self, stub_viewer):
        """Checking a radio button does not fire for the viewer."""
        InputBrowser(stub_viewer)

        assert stub_viewer.dims.ndisplay == 2
        assert stub_viewer.dims.order == widgets.PLANES["Axial"]

    def test_3d_comes_last(self, stub_viewer):
        widget = InputBrowser(stub_viewer)

        assert list(widget.plane_buttons)[-1] is None


class TestOrthoNavigation:
    """The cuts say where everything is; clicking one says 'there'."""

    class _At:
        """One end of what matplotlib hands a RectangleSelector."""

        def __init__(self, inaxes, xdata, ydata):
            self.inaxes = inaxes
            self.xdata = xdata
            self.ydata = ydata

    def _point(self, panel, axes, x, y):
        """A click: press and release in the same place."""
        at = self._At(axes, x, y)
        panel._on_select(at, at)

    def _drag(self, panel, axes, corner, other):
        """A rectangle: press in one corner, release in the other."""
        panel._on_select(self._At(axes, *corner), self._At(axes, *other))

    @staticmethod
    def _panel(loaded_viewer):
        panel = widgets.OrthoWidget(loaded_viewer)
        panel.compute()
        return panel

    @pytest.mark.parametrize(
        ("plane", "axes"),
        [("sagittal", (1, 2, 0)), ("coronal", (0, 2, 1)), ("axial", (0, 1, 2))],
    )
    def test_a_point_in_a_cut_is_the_voxel_it_shows(self, loaded_viewer, plane, axes):
        """Checked against the cuts themselves, not against the drawing."""
        panel = self._panel(loaded_viewer)
        horizontal, vertical, fixed = axes

        voxel = panel.voxel_of(plane, 2, 3)

        assert voxel[horizontal] == 2
        assert voxel[vertical] == 3
        assert voxel[fixed] == panel.result[0].index[fixed]

    def test_a_point_outside_the_volume_is_refused(self, loaded_viewer):
        panel = self._panel(loaded_viewer)

        assert panel.voxel_of("axial", 9999, 0) is None

    def test_each_row_belongs_to_its_plane(self, loaded_viewer):
        panel = self._panel(loaded_viewer)

        found = [panel._plane_of(ax) for ax in panel.fig.axes]

        assert found == ["sagittal", "coronal", "axial"]

    def test_a_click_moves_the_slice_and_the_camera(self, loaded_viewer):
        panel = self._panel(loaded_viewer)
        loaded_viewer.dims.point = (0.0, 0.0, 0.0)
        target = panel.voxel_of("axial", 1, 2)

        self._point(panel, panel.fig.axes[2], 1, 2)

        world = (panel.grid_affine @ np.r_[target, 1.0])[:3]
        np.testing.assert_allclose(loaded_viewer.dims.point, world, atol=1e-6)
        assert loaded_viewer.camera.center != (0.0, 0.0, 0.0)

    def test_a_click_re_cuts_the_panel_itself(self, loaded_viewer):
        panel = self._panel(loaded_viewer)
        before = panel.result[0].index

        self._point(panel, panel.fig.axes[0], 1, 1)

        assert panel.result[0].index != before
        assert str(panel.result[0].index[0]) in panel.result_label.text()

    def test_a_click_outside_the_cuts_does_nothing(self, loaded_viewer):
        panel = self._panel(loaded_viewer)
        before = panel.result[0].index

        self._point(panel, None, 1, 1)
        self._point(panel, panel.fig.axes[0], None, None)

        assert panel.result[0].index == before

    def test_re_cutting_does_not_align_the_volumes_again(
        self, loaded_viewer, monkeypatch
    ):
        """A click is navigation, not a new analysis."""
        panel = self._panel(loaded_viewer)
        calls = []
        monkeypatch.setattr(
            widgets.core, "align_volumes", lambda *a, **k: calls.append(1)
        )

        self._point(panel, panel.fig.axes[1], 2, 2)

        assert calls == []


class TestOrthoCrosshair:
    """Each cut shows where the other two pass through it."""

    @staticmethod
    def _cells(panel):
        return [
            (panel._plane_of(ax), ax) for ax in panel.fig.axes if panel._plane_of(ax)
        ]

    @staticmethod
    def _marks(holder):
        """The row bars, as opposed to the selector's own invisible patch."""
        artists = list(getattr(holder, "artists", [])) + list(
            getattr(holder, "patches", [])
        )
        return [
            artist
            for artist in artists
            if hasattr(artist, "get_facecolor") and artist.get_facecolor()[3] > 0
        ]

    @staticmethod
    def _crosshair(ax):
        """The plane lines, as opposed to the scale bar."""
        return [
            line
            for line in ax.lines
            if line.get_color() in widgets.PLANE_COLORS.values()
        ]

    def test_every_cut_carries_the_other_two_planes(self, loaded_viewer):
        panel = widgets.OrthoWidget(loaded_viewer)

        panel.compute()

        for plane, ax in self._cells(panel):
            lines = self._crosshair(ax)
            colours = {line.get_color() for line in lines}
            assert len(lines) == 2
            assert widgets.PLANE_COLORS[plane] not in colours
            assert colours == {
                widgets.PLANE_COLORS[other] for other in panel.PLANES if other != plane
            }

    def test_the_lines_sit_where_the_cuts_were_taken(self, loaded_viewer):
        panel = widgets.OrthoWidget(loaded_viewer)

        panel.compute()

        index = panel.result[0].index
        for plane, ax in self._cells(panel):
            horizontal, vertical, _ = panel.AXES_OF[plane]
            positions = sorted(
                line.get_xdata()[0]
                if line.get_xdata()[0] == line.get_xdata()[1]
                else line.get_ydata()[0]
                for line in self._crosshair(ax)
            )
            assert positions == sorted([index[horizontal], index[vertical]])

    def test_one_bar_per_cut_and_none_inside_it(self, loaded_viewer):
        """A bar along the top edge, not a frame around every picture."""
        panel = widgets.OrthoWidget(loaded_viewer)

        panel.compute()

        assert len(self._marks(panel.fig)) == 3
        assert not any(self._marks(ax) for ax in panel.fig.axes)

    def test_the_bars_are_flush_with_the_figure(self, loaded_viewer):
        """A cut is drawn to scale, so its box is not the cell's top edge."""
        panel = widgets.OrthoWidget(loaded_viewer)

        panel.compute()

        marks = self._marks(panel.fig)
        assert {round(mark.get_y() + mark.get_height(), 6) for mark in marks} == {1.0}
        assert sorted(round(mark.get_x(), 6) for mark in marks) == [
            0.0,
            round(1 / 3, 6),
            round(2 / 3, 6),
        ]
        assert {round(mark.get_width(), 6) for mark in marks} == {round(1 / 3, 6)}

    def test_each_bar_carries_its_plane_colour(self, loaded_viewer):
        """So a crosshair line's colour says which row it points at."""
        panel = widgets.OrthoWidget(loaded_viewer)

        panel.compute()

        marks = sorted(self._marks(panel.fig), key=lambda mark: mark.get_x())
        for mark, plane in zip(marks, panel.PLANES, strict=True):
            assert mark.get_facecolor()[:3] == pytest.approx(
                tuple(
                    int(widgets.PLANE_COLORS[plane][index : index + 2], 16) / 255
                    for index in (1, 3, 5)
                ),
                abs=0.01,
            )


class TestClickFollowsThePlane:
    """Clicking a coronal cut means you want to look coronally."""

    class _At:
        def __init__(self, inaxes, xdata, ydata):
            self.inaxes, self.xdata, self.ydata = inaxes, xdata, ydata

    def _point(self, panel, axes, x, y):
        """A click: press and release in the same place."""
        at = self._At(axes, x, y)
        panel._on_select(at, at)

    def _drag(self, panel, axes, corner, other):
        """A rectangle: press in one corner, release in the other."""
        panel._on_select(self._At(axes, *corner), self._At(axes, *other))

    @staticmethod
    def _browser(loaded_viewer):
        browser = InputBrowser(loaded_viewer)
        browser.ortho_widget.compute()
        return browser

    @pytest.mark.parametrize(
        ("row", "plane"), [(0, "Sagittal"), (1, "Coronal"), (2, "Axial")]
    )
    def test_the_main_view_switches_to_that_plane(self, loaded_viewer, row, plane):
        browser = self._browser(loaded_viewer)
        panel = browser.ortho_widget

        self._point(panel, panel.fig.axes[row], 2, 2)

        assert browser.current_plane() == plane
        assert loaded_viewer.dims.order == widgets.PLANES[plane]

    def test_the_camera_lands_right_despite_the_switch(self, loaded_viewer):
        """The plane decides the order camera.center is read in."""
        browser = self._browser(loaded_viewer)
        panel = browser.ortho_widget

        self._point(panel, panel.fig.axes[1], 2, 3)

        voxel = panel.result[0].index
        world = (panel.grid_affine @ np.r_[voxel, 1.0])[:3]
        expected = [world[axis] for axis in loaded_viewer.dims.displayed]
        while len(expected) < 3:
            expected.insert(0, 0.0)
        np.testing.assert_allclose(loaded_viewer.camera.center, expected, atol=1e-6)

    def test_clicking_the_plane_already_shown_does_not_reframe(self, loaded_viewer):
        browser = self._browser(loaded_viewer)
        panel = browser.ortho_widget
        browser.plane_buttons["Axial"].setChecked(True)
        browser.apply_plane()
        before = loaded_viewer.reset_view_calls

        self._point(panel, panel.fig.axes[2], 2, 2)

        assert loaded_viewer.reset_view_calls == before


class TestScaleBar:
    """One bar, bottom right, sized from the grid's own geometry."""

    @staticmethod
    def _bars(panel):
        return [
            line
            for ax in panel.fig.axes
            for line in ax.lines
            if line.get_color() == widgets.IMAGE_FOREGROUND
        ]

    def test_there_is_exactly_one(self, loaded_viewer):
        """Six cuts on one grid would otherwise say it six times."""
        panel = widgets.OrthoWidget(loaded_viewer)

        panel.compute()

        assert len(self._bars(panel)) == 1

    def test_it_sits_at_the_bottom_left(self, loaded_viewer):
        """The right is where napari stacks its warnings."""
        panel = widgets.OrthoWidget(loaded_viewer)

        panel.compute()

        bar = self._bars(panel)[0]
        left, right = bar.axes.get_xlim()
        assert bar.get_xdata()[0] - left < (right - left) / 2

    def test_the_viewer_bar_moves_too(self, stub_viewer):
        InputBrowser(stub_viewer)

        assert stub_viewer.scale_bar.position == "bottom_center"

    def test_it_sits_in_the_last_cut(self, loaded_viewer):
        panel = widgets.OrthoWidget(loaded_viewer)

        panel.compute()

        assert self._bars(panel)[0].axes is panel.fig.axes[-1]

    def test_its_length_matches_its_label(self, loaded_viewer):
        """Drawn in voxels, labelled in millimetres: they have to agree."""
        panel = widgets.OrthoWidget(loaded_viewer)
        panel.compute()
        bar = self._bars(panel)[0]

        drawn = abs(bar.get_xdata()[1] - bar.get_xdata()[0])
        step = np.linalg.norm(np.asarray(panel.grid_affine)[:3, 0])
        label = [t.get_text() for t in bar.axes.texts if "m" in t.get_text()][-1]

        assert core.format_length(drawn * step) == label

    def test_the_viewer_gets_napari_s_own_bar(self, stub_viewer):
        InputBrowser(stub_viewer)

        assert stub_viewer.scale_bar.visible
        assert stub_viewer.scale_bar.unit == "mm"


class TestOrthoRectangle:
    """A drag says where to look and how much of it to see."""

    class _At:
        def __init__(self, inaxes, xdata, ydata):
            self.inaxes, self.xdata, self.ydata = inaxes, xdata, ydata

    def _browser(self, loaded_viewer):
        browser = InputBrowser(loaded_viewer)
        browser.ortho_widget.compute()
        return browser

    def _drag(self, panel, axes, corner, other):
        panel._on_select(self._At(axes, *corner), self._At(axes, *other))

    def test_a_rectangle_centres_on_its_middle(self, loaded_viewer):
        browser = self._browser(loaded_viewer)
        panel = browser.ortho_widget

        self._drag(panel, panel.fig.axes[2], (1, 1), (7, 7))

        assert panel.result[0].index == panel.voxel_of("axial", 4, 4)

    def test_a_rectangle_zooms_and_a_click_does_not(self, loaded_viewer):
        browser = self._browser(loaded_viewer)
        panel = browser.ortho_widget
        at = self._At(panel.fig.axes[2], 3, 3)

        panel._on_select(at, at)
        after_click = loaded_viewer.camera.zoom
        self._drag(panel, panel.fig.axes[2], (1, 1), (7, 7))

        assert loaded_viewer.camera.zoom != after_click

    def test_a_small_drag_counts_as_a_click(self, loaded_viewer):
        """Two voxels across is a slipped hand, not a region of interest."""
        browser = self._browser(loaded_viewer)
        panel = browser.ortho_widget
        spans = []
        panel.box_requested.connect(lambda w, h: spans.append(max(w, h)))

        self._drag(panel, panel.fig.axes[2], (3, 3), (4, 4))

        assert spans == []

    def test_the_span_is_the_rectangle_in_millimetres(self, loaded_viewer):
        browser = self._browser(loaded_viewer)
        panel = browser.ortho_widget
        spans = []
        panel.box_requested.connect(lambda w, h: spans.append(max(w, h)))

        self._drag(panel, panel.fig.axes[2], (1, 2), (9, 6))

        step = np.linalg.norm(np.asarray(panel.grid_affine)[:3, 0])
        assert spans == [pytest.approx(8 * step)]

    def test_every_cut_can_be_dragged_in(self, loaded_viewer):
        panel = self._browser(loaded_viewer).ortho_widget

        assert len(panel._selectors) == 3

    def test_the_selectors_survive_a_redraw(self, loaded_viewer):
        """Dropped on the floor they are collected and stop responding."""
        panel = self._browser(loaded_viewer).ortho_widget

        panel.compute(force=True)

        assert len(panel._selectors) == 3
        assert all(selector.ax in list(panel.fig.axes) for selector in panel._selectors)


class TestDataColumn:
    """One label column, so the controls line up under each other."""

    @staticmethod
    def _rows(widget):
        group = next(
            box for box in widget.findChildren(widgets.Section) if box.title() == "Data"
        )
        layout = group.layout()
        rows = []
        for index in range(layout.count()):
            row = layout.itemAt(index).layout()
            if row is not None:
                rows.append((row.itemAt(0).widget().text(), row))
        return rows

    def test_every_row_starts_with_a_label(self, stub_viewer, qtbot):
        widget = InputBrowser(stub_viewer)
        qtbot.addWidget(widget)
        widget.show()

        labels = [row.itemAt(0).widget() for _, row in self._rows(widget)]

        assert len({label.x() for label in labels}) == 1
        assert len({label.width() for label in labels}) == 1

    def test_every_control_starts_at_the_same_place(self, stub_viewer, qtbot):
        """Which is the whole thing a label column is for."""
        widget = InputBrowser(stub_viewer)
        qtbot.addWidget(widget)
        widget.show()

        starts = {
            control.x()
            for control in (
                widget.resolution_box,
                widget.map_box,
            )
        }
        assert len(starts) == 1

    def test_the_rows_are_in_this_order(self, stub_viewer):
        widget = InputBrowser(stub_viewer)

        assert [text for text, _ in self._rows(widget)] == [
            "Histology",
            "5M",
        ]

    def test_the_setup_buttons_are_icons_that_say_what_they_do(self, stub_viewer):
        widget = InputBrowser(stub_viewer)

        for button, verb in (
            (widget.save_setup_button, "Save setup"),
            (widget.load_setup_button, "Load setup"),
        ):
            assert button.text() == ""
            assert not button.icon().isNull()
            assert button.toolTip().startswith(verb)

    def test_an_icon_takes_the_colour_it_is_given(self, qtbot):
        """One file for a light and a dark theme."""
        icon = widgets.theme_icon(widgets.SAVE_ICON, "#ff0000")

        image = icon.pixmap(widgets.ICON_SIZE * 2).toImage()
        colours = {
            image.pixelColor(x, y).name()
            for x in range(image.width())
            for y in range(image.height())
            if image.pixelColor(x, y).alpha() == 255
        }
        assert colours == {"#ff0000"}

    def test_a_missing_icon_is_empty_not_an_error(self, tmp_path):
        assert widgets.theme_icon(tmp_path / "none.svg", "#ff0000").isNull()


class TestOrthoWheel:
    """One slice per notch, along the axis the cut under the pointer fixes."""

    class _Scroll:
        def __init__(self, inaxes, step):
            self.inaxes, self.step = inaxes, step

    @staticmethod
    def _browser(loaded_viewer):
        browser = InputBrowser(loaded_viewer)
        browser.ortho_widget.compute()
        return browser

    @pytest.mark.parametrize(("row", "fixed"), [(0, 0), (1, 1), (2, 2)])
    def test_it_steps_along_the_axis_that_cut_fixes(self, loaded_viewer, row, fixed):
        panel = self._browser(loaded_viewer).ortho_widget
        before = panel.result[0].index

        panel._on_scroll(self._Scroll(panel.fig.axes[row], 1))

        after = panel.result[0].index
        assert after[fixed] == before[fixed] + 1
        assert [after[i] for i in range(3) if i != fixed] == [
            before[i] for i in range(3) if i != fixed
        ]

    def test_scrolling_back_goes_the_other_way(self, loaded_viewer):
        panel = self._browser(loaded_viewer).ortho_widget
        before = panel.result[0].index

        panel._on_scroll(self._Scroll(panel.fig.axes[1], 1))
        panel._on_scroll(self._Scroll(panel.fig.axes[1], -1))

        assert panel.result[0].index == before

    def test_the_viewer_follows_the_slice(self, loaded_viewer):
        browser = self._browser(loaded_viewer)
        panel = browser.ortho_widget

        panel._on_scroll(self._Scroll(panel.fig.axes[1], 1))

        world = (panel.grid_affine @ np.r_[panel.result[0].index, 1.0])[:3]
        assert loaded_viewer.dims.point[1] == pytest.approx(world[1])
        assert browser.current_plane() == "Coronal"

    def test_the_camera_stays_put(self, loaded_viewer):
        """Recentring on every notch pulls the picture out from under you."""
        browser = self._browser(loaded_viewer)
        panel = browser.ortho_widget
        loaded_viewer.camera.center = (1.0, 2.0, 3.0)

        panel._on_scroll(self._Scroll(panel.fig.axes[1], 1))

        assert loaded_viewer.camera.center == (1.0, 2.0, 3.0)

    def test_it_stops_at_the_end_of_the_stack(self, loaded_viewer):
        panel = self._browser(loaded_viewer).ortho_widget
        depth = np.shape(panel._aligned[0])[1]

        for _ in range(depth + 5):
            panel._on_scroll(self._Scroll(panel.fig.axes[1], 1))

        assert panel.result[0].index[1] == depth - 1

    def test_scrolling_outside_a_cut_does_nothing(self, loaded_viewer):
        panel = self._browser(loaded_viewer).ortho_widget
        before = panel.result[0].index

        panel._on_scroll(self._Scroll(None, 1))
        panel._on_scroll(self._Scroll(panel.fig.axes[0], 0))

        assert panel.result[0].index == before


class TestLoadingCover:
    """What the viewer shows while a volume is being swapped."""

    def test_the_layers_are_hidden_and_a_message_shown(
        self, stub_viewer, write_nifti, volumes
    ):
        widget = InputBrowser(stub_viewer)
        widget.add_image(nib.Nifti1Image(volumes[0], np.eye(4)), layer_name="BIGBRAIN")

        widget.load_volume("5M", LocalNiftiSource(write_nifti(volumes[1])))

        assert not widgets.find_layer(stub_viewer, "BIGBRAIN").visible
        assert stub_viewer.text_overlay.visible
        assert stub_viewer.text_overlay.text

    def test_they_come_back_when_it_is_done(self, stub_viewer, write_nifti, volumes):
        widget = InputBrowser(stub_viewer)

        _load_and_settle(widget, "BIGBRAIN", LocalNiftiSource(write_nifti(volumes[0])))

        assert widgets.find_layer(stub_viewer, "BIGBRAIN").visible
        assert not stub_viewer.text_overlay.visible

    def test_a_viewer_without_an_overlay_is_tolerated(self, stub_viewer):
        del stub_viewer.text_overlay
        widget = InputBrowser(stub_viewer)

        widget.cover_while_loading()

        assert widget is not None


def test_a_click_in_a_cut_reaches_the_handler(loaded_viewer):
    """matplotlib drops a zero-span release unless the minimum is negative."""
    panel = widgets.OrthoWidget(loaded_viewer)
    panel.compute()

    assert all(selector.minspanx < 0 for selector in panel._selectors)
    assert all(selector.minspany < 0 for selector in panel._selectors)


class TestWorldUnits:
    """One layer in pixels among layers in millimetres loses the scale bar."""

    def test_every_layer_the_panel_adds_says_millimetres(
        self, stub_viewer, volumes, affine
    ):
        widget = InputBrowser(stub_viewer)
        bigbrain, m5, mask = volumes

        widget.add_image(nib.Nifti1Image(bigbrain, affine), layer_name="BIGBRAIN")
        widget.add_image(nib.Nifti1Image(m5, affine), layer_name="5M")
        widget.show_roi(mask, affine)

        units = {
            tuple(str(unit) for unit in layer.units) for layer in stub_viewer.layers
        }
        assert units == {("millimeter",) * 3}

    def test_a_layer_says_millimetres_the_moment_it_arrives(
        self, stub_viewer, volumes, affine
    ):
        """napari checks units on the next draw; there must be no window
        in which a fresh layer is still in pixels."""
        seen = []
        stub_viewer.layers.events.inserted.connect(
            lambda event: seen.append(tuple(str(u) for u in event.value.units))
        )
        widget = InputBrowser(stub_viewer)
        bigbrain, m5, mask = volumes

        _load(widget, affine, BIGBRAIN=bigbrain, **{"5M": m5}, MASK=mask)
        widget.show_roi(mask, affine, "test")

        assert seen
        assert set(seen) == {("millimeter",) * 3}

    def test_the_duplicate_mask_is_not_forgotten(self, stub_viewer, volumes, affine):
        """It is added by arrange_grid, not by add_image."""
        widget = InputBrowser(stub_viewer)
        bigbrain, m5, mask = volumes
        _load(widget, affine, BIGBRAIN=bigbrain, **{"5M": m5}, MASK=mask)

        overlay = next(
            layer for layer in stub_viewer.layers if layer.name == widgets.MASK_OVERLAY
        )
        assert tuple(str(unit) for unit in overlay.units) == ("millimeter",) * 3


class TestMessagePlacement:
    """A message nobody sees is not a message."""

    def test_it_is_not_in_the_corner_the_warnings_use(
        self, stub_viewer, write_nifti, volumes
    ):
        widget = InputBrowser(stub_viewer)

        widget.load_volume("BIGBRAIN", LocalNiftiSource(write_nifti(volumes[0])))

        assert stub_viewer.text_overlay.position == "top_center"
        assert stub_viewer.text_overlay.font_size > 10


class TestRetrieveButtonWording:
    """Fetching for the first time is not the same as fetching again."""

    def test_without_a_cache_it_offers_to_retrieve(self, stub_viewer, monkeypatch):
        monkeypatch.setattr(widgets, "cached_listing", lambda **kw: ())

        widget = InputBrowser(stub_viewer)

        assert widget.sign_in_button.text() == "Retrieve maps"

    def test_with_one_it_offers_to_update(self, stub_viewer, monkeypatch):
        monkeypatch.setattr(widgets, "cached_listing", lambda **kw: ("5m/FA.nii.gz",))

        widget = InputBrowser(stub_viewer)

        assert widget.sign_in_button.text() == "Update maps"


class TestOrthoWithoutAMask:
    """The cuts are worth looking at before a region has been chosen."""

    @staticmethod
    def _two_volumes(stub_viewer, volumes, affine):
        widget = InputBrowser(stub_viewer)
        bigbrain, m5, _ = volumes
        widget.add_image(nib.Nifti1Image(bigbrain, affine), layer_name="BIGBRAIN")
        widget.add_image(nib.Nifti1Image(m5, affine), layer_name="5M")
        return widget

    def test_it_draws_the_cuts_anyway(self, stub_viewer, volumes, affine):
        self._two_volumes(stub_viewer, volumes, affine)
        panel = widgets.OrthoWidget(stub_viewer)

        panel.compute()

        assert panel.result is not None
        assert len(panel.fig.axes) == 3

    def test_the_cuts_go_through_the_middle(self, stub_viewer, volumes, affine):
        """Nothing marked, so there is no region to centre on."""
        self._two_volumes(stub_viewer, volumes, affine)
        panel = widgets.OrthoWidget(stub_viewer)

        panel.compute()

        shape = np.shape(panel._aligned[0])
        assert panel.result[0].index == tuple(size // 2 for size in shape)

    def test_nothing_is_outlined(self, stub_viewer, volumes, affine):
        self._two_volumes(stub_viewer, volumes, affine)
        panel = widgets.OrthoWidget(stub_viewer)

        panel.compute()

        assert not any(ax.collections for ax in panel.fig.axes)

    def test_it_still_asks_for_the_two_volumes(self, stub_viewer):
        panel = widgets.OrthoWidget(stub_viewer)

        panel.compute()

        assert panel.result_label.text() == widgets.VOLUMES_TEXT

    def test_the_roi_panel_still_needs_a_region(self, stub_viewer, volumes, affine):
        """Comparing two volumes over nothing is not a comparison."""
        self._two_volumes(stub_viewer, volumes, affine)
        panel = RoiWidget(stub_viewer)

        panel.compute()

        assert panel.result is None
        assert "pick an area" in panel.result_label.text()


class TestCanvasMessage:
    """A loading message belongs where one is looking: the middle."""

    def test_it_falls_back_to_the_overlay_without_a_canvas(self, stub_viewer):
        """Headless, and in any napari that keeps its Qt side elsewhere."""
        widget = InputBrowser(stub_viewer)

        widget.show_message("Loading something...")

        assert stub_viewer.text_overlay.visible
        assert stub_viewer.text_overlay.text == "Loading something..."
        assert stub_viewer.text_overlay.position == "top_center"

    def test_an_empty_message_takes_it_away(self, stub_viewer):
        widget = InputBrowser(stub_viewer)
        widget.show_message("Loading...")

        widget.show_message("")

        assert not stub_viewer.text_overlay.visible

    def test_a_load_says_what_it_is_loading(self, stub_viewer, write_nifti, volumes):
        widget = InputBrowser(stub_viewer)

        widget.load_volume(
            "MASK", LocalNiftiSource(write_nifti(volumes[2])), description="lesion"
        )

        assert "Loading lesion..." in stub_viewer.text_overlay.text.splitlines()

    @staticmethod
    def _canvas(viewer, qtbot):
        from qtpy.QtWidgets import QWidget

        canvas = QWidget()
        canvas.resize(400, 400)
        qtbot.addWidget(canvas)
        viewer.window._qt_viewer.canvas = types.SimpleNamespace(native=canvas)
        return canvas

    def test_each_view_gets_its_own_message(self, stub_viewer, qtbot):
        """Histology above, 5M below, as the grid stacks them."""
        self._canvas(stub_viewer, qtbot)
        widget = InputBrowser(stub_viewer)
        stub_viewer.grid.enabled = True

        widget.show_messages({"BIGBRAIN": "Loading BigBrain...", "5M": "Loading FA..."})

        top = widget._canvas_messages["BIGBRAIN"]
        bottom = widget._canvas_messages["5M"]
        assert top.text() == "Loading BigBrain..."
        assert bottom.text() == "Loading FA..."
        assert top.y() + top.height() / 2 == pytest.approx(100, abs=1)
        assert bottom.y() + bottom.height() / 2 == pytest.approx(300, abs=1)
        assert widget._canvas_messages[None].isHidden()

    def test_one_view_takes_them_line_by_line(self, stub_viewer, qtbot):
        self._canvas(stub_viewer, qtbot)
        widget = InputBrowser(stub_viewer)
        stub_viewer.grid.enabled = False

        widget.show_messages({"BIGBRAIN": "Loading BigBrain...", "5M": "Loading FA..."})

        middle = widget._canvas_messages[None]
        assert middle.text() == "Loading BigBrain...\nLoading FA..."
        assert widget._canvas_messages["BIGBRAIN"].isHidden()

    def test_a_volume_load_is_named_over_its_view(self, stub_viewer, qtbot):
        import threading

        self._canvas(stub_viewer, qtbot)
        widget = InputBrowser(stub_viewer)
        stub_viewer.grid.enabled = True
        release = threading.Event()

        class Slow:
            name = "FA"

            def fetch(self, resolution_mm=None):
                release.wait(5)

        task = widget.load_volume("5M", Slow())

        assert widget._canvas_messages["5M"].text() == "Loading FA..."
        release.set()
        task.wait()

    def test_the_label_is_centred_on_the_canvas(self, qtbot):
        """With a canvas to put it on, it goes in the middle of it."""
        from qtpy.QtWidgets import QWidget

        canvas = QWidget()
        canvas.resize(400, 300)
        qtbot.addWidget(canvas)
        label = QLabel("", canvas)
        label.setText("Loading...")
        label.adjustSize()
        label.move(
            (canvas.width() - label.width()) // 2,
            (canvas.height() - label.height()) // 2,
        )

        assert abs(label.x() + label.width() / 2 - 200) < 1
        assert abs(label.y() + label.height() / 2 - 150) < 1


class TestFieldOfView:
    """A box saying what the main view is looking at."""

    @staticmethod
    def _panel(stub_viewer, volumes, affine):
        widget = InputBrowser(stub_viewer)
        bigbrain, m5, _ = volumes
        widget.add_image(nib.Nifti1Image(bigbrain, affine), layer_name="BIGBRAIN")
        widget.add_image(nib.Nifti1Image(m5, affine), layer_name="5M")
        widget.ortho_widget.compute()
        return widget

    def test_it_is_drawn_in_the_cut_being_shown(self, stub_viewer, volumes, affine):
        widget = self._panel(stub_viewer, volumes, affine)
        panel = widget.ortho_widget

        assert panel.current_plane() == "axial"
        assert [patch.axes for patch in panel._fov_patches] == [panel.fig.axes[2]]

    def test_it_follows_the_plane(self, stub_viewer, volumes, affine):
        widget = self._panel(stub_viewer, volumes, affine)
        widget.plane_buttons["Coronal"].setChecked(True)
        widget._on_plane_chosen()

        widget.ortho_widget.compute(force=True)

        panel = widget.ortho_widget
        assert panel.current_plane() == "coronal"
        assert [patch.axes for patch in panel._fov_patches] == [panel.fig.axes[1]]

    def test_zooming_in_shrinks_it(self, stub_viewer, volumes, affine):
        widget = self._panel(stub_viewer, volumes, affine)
        panel = widget.ortho_widget
        before = panel._fov_patches[0].get_bbox().width

        stub_viewer.camera.zoom *= 2
        panel.update_field_of_view()

        assert panel._fov_patches[0].get_bbox().width == pytest.approx(before / 2)

    def test_panning_moves_it(self, stub_viewer, volumes, affine):
        widget = self._panel(stub_viewer, volumes, affine)
        panel = widget.ortho_widget
        before = panel._fov_patches[0].get_bbox().x0

        stub_viewer.camera.center = (0.0, 0.0, 20.0)
        panel.update_field_of_view()

        assert panel._fov_patches[0].get_bbox().x0 != before

    def test_the_3d_view_has_no_box(self, stub_viewer, volumes, affine):
        """There is no plane for it to be the extent of."""
        widget = self._panel(stub_viewer, volumes, affine)
        widget.plane_buttons[None].setChecked(True)
        widget._on_plane_chosen()

        widget.ortho_widget.compute(force=True)

        assert widget.ortho_widget.current_plane() is None
        assert widget.ortho_widget._fov_patches == []

    def test_it_is_solid_and_yellow(self, stub_viewer, volumes, affine):
        panel = self._panel(stub_viewer, volumes, affine).ortho_widget

        patch = panel._fov_patches[0]
        assert patch.get_linestyle() == "solid"
        expected = tuple(
            int(widgets.MARKING_COLOR[index : index + 2], 16) / 255
            for index in (1, 3, 5)
        )
        assert patch.get_edgecolor()[:3] == pytest.approx(expected, abs=0.01)
        assert not patch.get_fill()


class TestVisibleWorldSize:
    """What one viewbox covers, in world units."""

    def test_it_is_the_viewbox_divided_by_the_zoom(self, stub_viewer):
        stub_viewer.grid.enabled = False
        stub_viewer.camera.zoom = 2.0

        width, height = widgets.visible_world_size(stub_viewer)

        assert (width, height) == (800 / 2, 600 / 2)

    def test_a_grid_cell_is_smaller_than_the_canvas(self, stub_viewer, volumes):
        stub_viewer.camera.zoom = 1.0
        for index, data in enumerate(volumes):
            stub_viewer.add_image(data, name=f"layer {index}")
        stub_viewer.grid.enabled = True
        stub_viewer.grid.shape = (-1, 1)
        stub_viewer.grid.stride = 2

        width, height = widgets.visible_world_size(stub_viewer)

        assert height < 600
        assert width == 800

    def test_a_viewer_at_zero_zoom_has_no_extent(self, stub_viewer):
        stub_viewer.camera.zoom = 0.0

        assert widgets.visible_world_size(stub_viewer) == (0.0, 0.0)


class TestWindowProportions:
    """A square dragged on a wide screen is shown as a wide rectangle."""

    def test_both_sides_of_a_rectangle_are_passed_on(self, loaded_viewer):
        browser = InputBrowser(loaded_viewer)
        panel = browser.ortho_widget
        panel.compute()
        boxes = []
        panel.box_requested.connect(lambda width, height: boxes.append((width, height)))

        at = lambda x, y: type(  # noqa: E731
            "At", (), {"inaxes": panel.fig.axes[2], "xdata": x, "ydata": y}
        )()
        panel._on_select(at(1, 2), at(9, 6))

        step = np.linalg.norm(np.asarray(panel.grid_affine)[:3, 0])
        assert boxes == [(pytest.approx(8 * step), pytest.approx(4 * step))]

    def test_the_zoom_fits_the_taller_of_the_two(self, stub_viewer):
        """Fitting only the wider one would crop the other."""
        stub_viewer.camera.zoom = 1.0

        widgets.zoom_to_box(stub_viewer, 100.0, 50.0)
        wide = stub_viewer.camera.zoom
        widgets.zoom_to_box(stub_viewer, 100.0, 400.0)
        tall = stub_viewer.camera.zoom

        assert tall < wide

    def test_a_square_region_uses_the_smaller_side_of_the_window(self, stub_viewer):
        down, across = widgets.viewbox_size(stub_viewer)

        widgets.zoom_to_box(stub_viewer, 10.0, 10.0)

        assert stub_viewer.camera.zoom == pytest.approx(
            widgets.ZOOM_MARGIN * min(across, down) / 10.0
        )

    def test_an_empty_rectangle_is_ignored(self, stub_viewer):
        before = stub_viewer.camera.zoom

        widgets.zoom_to_box(stub_viewer, 0.0, 10.0)

        assert stub_viewer.camera.zoom == before


class TestBucketRefresh:
    """Signing in has to re-read every folder, not the ones I remembered."""

    @staticmethod
    def _offline_then(monkeypatch, listing):
        monkeypatch.setattr(widgets, "ebrains_token", lambda: None)
        monkeypatch.setattr(widgets, "cached_listing", lambda **kw: ())
        monkeypatch.setattr(widgets, "list_bucket", listing)

    def test_a_refresh_reaches_every_folder(self, stub_viewer, monkeypatch):
        asked = []

        def listing(**kwargs):
            asked.append(kwargs.get("prefix"))
            return ()

        self._offline_then(monkeypatch, listing)
        widget = InputBrowser(stub_viewer)
        _settle(widget)
        asked.clear()
        # What a sign-in leaves behind before it calls for the refresh.
        monkeypatch.setattr(widgets, "ebrains_token", lambda: "token")

        widget.read_the_bucket_again()
        _settle(widget)

        assert set(asked) == {
            sources.DATA_PROXY_PREFIX,
            sources.HISTOLOGY_PREFIX,
        }

    def test_signing_in_triggers_that_refresh(self, stub_viewer, monkeypatch):
        """The one path a user takes to get the folders read."""
        self._offline_then(monkeypatch, lambda **kw: ())
        monkeypatch.setattr(widgets.webbrowser, "open", lambda url: True)
        login = _FakeLogin(url="https://x", token="granted")
        monkeypatch.setattr(widgets, "DeviceLogin", lambda: login)
        widget = InputBrowser(stub_viewer)
        refreshed = []
        monkeypatch.setattr(
            widget, "read_the_bucket_again", lambda: refreshed.append(1)
        )
        widget.sign_in()
        login.finish()

        widget._poll_login()

        assert refreshed == [1]


class TestShownPanelFollowsTheData:
    """A new volume or mask goes into its layer, which fires no layer event."""

    def _areas(self, stub_viewer, monkeypatch, affine):
        widget = TestRegionsPanel()._ready(stub_viewer, monkeypatch, affine)
        widget.tabs.setCurrentWidget(widget.regions_widget)
        return widget, widget.regions_widget

    def test_a_new_5m_map_recomputes_the_areas(self, stub_viewer, monkeypatch, affine):
        widget, panel = self._areas(stub_viewer, monkeypatch, affine)
        before = panel.result

        widget.add_image(
            nib.Nifti1Image(np.random.default_rng(1).random((12, 12, 12)), affine),
            layer_name="5M",
        )

        assert panel.result is not before

    @pytest.mark.parametrize(
        ("saved", "panel"),
        [
            ("Regions", "regions_widget"),
            ("Areas", "regions_widget"),
            ("Ortho", "regions_widget"),
            ("Navigation", "regions_widget"),
            ("ROI", "roi_widget"),
            ("Area analysis", "regions_widget"),
            ("Region of interest", "roi_widget"),
        ],
    )
    def test_an_old_setup_finds_the_renamed_tabs(self, stub_viewer, saved, panel):
        """Navigation is no longer a tab; its setups open on the analysis."""
        widget = InputBrowser(stub_viewer)
        widget.tabs.setCurrentIndex(1 - widget.tabs.indexOf(getattr(widget, panel)))

        widget.apply_setup(
            {
                "schema": widgets.SETUP_SCHEMA,
                "version": 1,
                "analysis": {"panel": saved},
            }
        )

        assert widget.tabs.currentWidget() is getattr(widget, panel)


class TestListingOffersVolumesOnly:
    """A folder holds its notes beside its data."""

    @pytest.mark.parametrize(
        ("name", "offered"),
        [
            ("tissue_masks/icbm152_gm.nii.gz", True),
            ("5m/FA.nii", True),
            ("c/MAP.NII.GZ", True),
            ("tissue_masks/PROVENANCE.md", False),
            ("a/COPYING", False),
            ("tissue_masks/", False),
        ],
    )
    def test_only_volumes_are_offered(self, name, offered):
        assert sources.is_volume(name) is offered


class TestEmptySlicesStayDark:
    """An empty slice has nothing to window."""

    @staticmethod
    def _stack(widget, affine):
        """A volume whose first and last slices are pure background."""
        data = np.full((12, 12, 12), 255.0, dtype=np.float32)
        data[3:9, 3:9, 3:9] = np.linspace(20, 200, 216).reshape(6, 6, 6)
        widget.add_image(
            nib.Nifti1Image(data, affine), layer_name="BIGBRAIN", description="t"
        )
        return data

    def test_a_background_slice_keeps_the_window(self, stub_viewer, affine):
        """Rescaling it put 255 at the bottom, and gray_r draws that white."""
        widget = InputBrowser(stub_viewer)
        self._stack(widget, affine)
        layer = widgets.find_layer(stub_viewer, "BIGBRAIN")
        stub_viewer.dims.ndisplay = 2
        stub_viewer.dims.order = (0, 1, 2)
        stub_viewer.dims.point = tuple((affine @ np.r_[5.0, 0, 0, 1])[:3])
        widget.rescale_sliced_contrast()
        on_tissue = tuple(layer.contrast_limits)

        stub_viewer.dims.point = tuple((affine @ np.r_[0.0, 0, 0, 1])[:3])
        widget.rescale_sliced_contrast()

        assert tuple(layer.contrast_limits) == on_tissue

    def test_the_background_never_sits_at_the_bottom(self, stub_viewer, affine):
        widget = InputBrowser(stub_viewer)
        data = self._stack(widget, affine)
        layer = widgets.find_layer(stub_viewer, "BIGBRAIN")
        stub_viewer.dims.ndisplay = 2
        stub_viewer.dims.order = (0, 1, 2)

        for index in range(data.shape[0]):
            stub_viewer.dims.point = tuple((affine @ np.r_[float(index), 0, 0, 1])[:3])
            widget.rescale_sliced_contrast()
            assert layer.contrast_limits[1] >= 255.0


class TestRegionsPanel:
    """A couple of hundred points, each an area."""

    @staticmethod
    def _parcellation(affine, shape=(12, 12, 12), areas=5):
        labels = np.zeros(shape, dtype=np.int32)
        for index in range(1, areas + 1):
            labels[index * 2 : index * 2 + 2] = index
        names = {index: f"Area {index} (X)" for index in range(1, areas + 1)}
        return nib.Nifti1Image(labels, affine), names

    def _ready(self, stub_viewer, monkeypatch, affine, areas=5):
        parcellation = self._parcellation(affine, areas=areas)
        monkeypatch.setattr(widgets, "parcellation_labels", lambda name: parcellation)
        widget = InputBrowser(stub_viewer)
        widget.tabs.setCurrentWidget(widget.regions_widget)
        rng = np.random.default_rng(0)
        bigbrain = rng.random((12, 12, 12)) * 100
        m5 = bigbrain / 50 + rng.random((12, 12, 12)) * 0.05
        widget.add_image(nib.Nifti1Image(bigbrain, affine), layer_name="BIGBRAIN")
        widget.add_image(nib.Nifti1Image(m5, affine), layer_name="5M")
        # Areas is the first tab, so loading computed it already; a test
        # patching the fetches afterwards has to find nothing cached.
        widget.regions_widget._parcellations.clear()
        widget.regions_widget._sides.clear()
        return widget

    def test_it_needs_no_region_of_interest(self, stub_viewer, monkeypatch, affine):
        """The parcellation takes its place."""
        widget = self._ready(stub_viewer, monkeypatch, affine)
        panel = widget.regions_widget

        panel.compute(force=True)

        assert widgets.find_layer(stub_viewer, "MASK") is None
        assert panel.result is not None

    def test_one_point_per_area(self, stub_viewer, monkeypatch, affine):
        widget = self._ready(stub_viewer, monkeypatch, affine)
        panel = widget.regions_widget

        panel.compute(force=True)

        assert len(panel.result["a"]) == 5
        assert panel.result["names"][0] == "Area 1 (X)"

    def test_the_label_counts_areas_not_voxels(self, stub_viewer, monkeypatch, affine):
        widget = self._ready(stub_viewer, monkeypatch, affine)
        panel = widget.regions_widget

        panel.compute(force=True)

        assert "over 5 areas" in panel.result_label.text()
        assert "p =" not in panel.result_label.text()

    def test_the_atlas_selector_decides_the_parcellation(
        self, stub_viewer, monkeypatch, affine
    ):
        asked = []
        parcellation = self._parcellation(affine)
        monkeypatch.setattr(
            widgets,
            "parcellation_labels",
            lambda name: (asked.append(name), parcellation)[1],
        )
        widget = self._ready(stub_viewer, monkeypatch, affine)
        monkeypatch.setattr(
            widgets,
            "parcellation_labels",
            lambda name: (asked.append(name), parcellation)[1],
        )

        widget.regions_widget.compute(force=True)

        assert asked[-1] == widget.regions_widget.atlas_box.currentData()

    def test_it_is_fetched_once(self, stub_viewer, monkeypatch, affine):
        """A parcellation is a download, not a slice."""
        fetches = []
        parcellation = self._parcellation(affine)
        widget = self._ready(stub_viewer, monkeypatch, affine)
        monkeypatch.setattr(
            widgets,
            "parcellation_labels",
            lambda name: (fetches.append(name), parcellation)[1],
        )

        widget.regions_widget.compute(force=True)
        widget.regions_widget.compute(force=True)

        assert len(fetches) == 1

    def test_the_plot_names_no_area_until_one_is_chosen(
        self, stub_viewer, monkeypatch, affine
    ):
        """Two hundred labels is the cloud this panel replaces; hover names any."""
        widget = self._ready(stub_viewer, monkeypatch, affine, areas=5)
        panel = widget.regions_widget

        panel.compute(force=True)
        assert len(panel.fig.axes[0].texts) == 0

        panel.select(int(panel.result["found"][0]))
        panel._mark_selection()

        texts = [t.get_text() for t in panel.fig.axes[0].texts]
        assert texts == [widgets.region_label(panel.result["names"][0])]

    def test_each_area_carries_its_type(self, stub_viewer, monkeypatch, affine):
        monkeypatch.setattr(
            widgets,
            "cortex_types",
            lambda: {
                "Area 1 (X)": sources.CortexType(1, "agranular"),
                "Area 2 (X)": sources.CortexType(5, "koniocortex"),
            },
        )
        widget = self._ready(stub_viewer, monkeypatch, affine)
        panel = widget.regions_widget

        panel.compute(force=True)

        assert panel.result["laminar"][:3] == ["agranular", "koniocortex", ""]

    def test_the_legend_counts_each_class(self, stub_viewer, monkeypatch, affine):
        monkeypatch.setattr(
            widgets,
            "cortex_types",
            lambda: {"Area 1 (X)": sources.CortexType(1, "agranular")},
        )
        widget = self._ready(stub_viewer, monkeypatch, affine)
        panel = widget.regions_widget

        panel.compute(force=True)

        entries = [label for label, _, _ in panel.legend_entries()]
        assert "agranular (1)" in entries
        assert "not isocortex / untyped (4)" in entries

    def test_an_unreadable_table_leaves_the_points_grey(
        self, stub_viewer, monkeypatch, affine
    ):
        def broken():
            raise OSError("gone")

        monkeypatch.setattr(widgets, "cortex_types", broken)
        widget = self._ready(stub_viewer, monkeypatch, affine)
        panel = widget.regions_widget

        panel.compute(force=True)

        assert panel.result["laminar"] == [""] * 5

    @staticmethod
    def _split_along_z(affine, shape=(12, 12, 12)):
        """Left in the lower half of the last axis: every area on both sides."""
        sides = np.full(shape, sources_spatial.RIGHT, dtype=np.uint8)
        sides[:, :, : shape[2] // 2] = sources_spatial.LEFT
        return nib.Nifti1Image(sides, affine)

    def test_one_hemisphere_halves_each_area(self, stub_viewer, monkeypatch, affine):
        widget = self._ready(stub_viewer, monkeypatch, affine)
        monkeypatch.setattr(
            widgets, "parcellation_sides", lambda name: self._split_along_z(affine)
        )
        panel = widget.regions_widget
        panel.compute(force=True)
        both = panel.result["counts"].sum()

        panel.hemisphere_buttons["Right"].click()

        assert panel.result["hemisphere"] == "Left"
        assert len(panel.result["names"]) == 5
        assert panel.result["counts"].sum() == both // 2
        assert panel.result_label.text().endswith("areas, left")

    def test_the_hemisphere_maps_are_fetched_once(
        self, stub_viewer, monkeypatch, affine
    ):
        fetches = []
        widget = self._ready(stub_viewer, monkeypatch, affine)
        monkeypatch.setattr(
            widgets,
            "parcellation_sides",
            lambda name: (fetches.append(name), self._split_along_z(affine))[1],
        )
        panel = widget.regions_widget

        panel.compute(force=True)
        panel.hemisphere_buttons["Right"].click()

        assert len(fetches) == 1

    def test_without_hemisphere_maps_the_midline_decides(
        self, stub_viewer, monkeypatch, affine
    ):
        """The offline fixture offers no hemisphere maps; x >= 0 is right."""
        widget = self._ready(stub_viewer, monkeypatch, affine)
        panel = widget.regions_widget
        panel.compute(force=True)

        panel.hemisphere_buttons["Right"].click()

        assert panel.result is None
        assert "Fewer than two regions" in panel.result_label.text()

    def test_the_tooltip_gives_the_spatial_p_values(
        self, stub_viewer, monkeypatch, affine
    ):
        widget = self._ready(stub_viewer, monkeypatch, affine)
        panel = widget.regions_widget

        panel.compute(force=True)

        tip = panel.result_label.toolTip()
        assert "spatial null (1000 surrogates)" in tip
        assert "Dutilleul" in tip
        assert "effective n" in tip
        assert "p =" not in panel.result_label.text()

    def test_the_names_take_the_theme_colour(self, stub_viewer, monkeypatch, affine):
        """Black names on a dark canvas could not be read."""
        stub_viewer.theme = "dark"
        widget = self._ready(stub_viewer, monkeypatch, affine)
        panel = widget.regions_widget

        panel.compute(force=True)
        panel._on_click(self._at(panel, 3))

        _, text = panel.theme_colors()
        names = panel.fig.axes[0].texts
        assert names
        assert all(t.get_color() == text for t in names)

    @staticmethod
    def _at(panel, index):
        """A mouse event over point ``index`` of the plot."""
        from types import SimpleNamespace

        ax = panel.fig.axes[0]
        x, y = ax.transData.transform(
            (panel.result["a"][index], panel.result["b"][index])
        )
        return SimpleNamespace(inaxes=ax, x=x, y=y)

    def test_the_atlas_joins_the_viewer_showing_nothing(
        self, stub_viewer, monkeypatch, affine
    ):
        widget = self._ready(stub_viewer, monkeypatch, affine)

        widget.regions_widget.compute(force=True)

        atlas = widget.atlas_layer()
        assert atlas is not None
        assert atlas.name.startswith("Atlas: ")
        assert atlas.show_selected_label
        assert atlas.selected_label == 0

    def test_hovering_a_point_lights_its_area(self, stub_viewer, monkeypatch, affine):
        widget = self._ready(stub_viewer, monkeypatch, affine)
        panel = widget.regions_widget
        panel.compute(force=True)

        panel._on_hover(self._at(panel, 2))

        expected = int(panel.result["found"][2])
        assert widget.atlas_layer().selected_label == expected
        assert len(panel._hover_artists) == 2

    def test_leaving_the_plot_lights_nothing(self, stub_viewer, monkeypatch, affine):
        widget = self._ready(stub_viewer, monkeypatch, affine)
        panel = widget.regions_widget
        panel.compute(force=True)
        panel._on_hover(self._at(panel, 2))

        panel._on_leave()

        assert widget.atlas_layer().selected_label == 0
        assert panel._hover_artists == ()

    def test_far_from_every_point_nothing_is_picked(
        self, stub_viewer, monkeypatch, affine
    ):
        from types import SimpleNamespace

        widget = self._ready(stub_viewer, monkeypatch, affine)
        panel = widget.regions_widget
        panel.compute(force=True)

        panel._on_hover(SimpleNamespace(inaxes=panel.fig.axes[0], x=-500, y=-500))

        assert widget.atlas_layer().selected_label == 0

    def test_clicking_a_point_goes_to_its_area(self, stub_viewer, monkeypatch, affine):
        widget = self._ready(stub_viewer, monkeypatch, affine)
        panel = widget.regions_widget
        panel.compute(force=True)

        panel._on_click(self._at(panel, 3))

        label = int(panel.result["found"][3])
        voxel = np.linalg.inv(panel.grid_affine) @ np.r_[stub_viewer.dims.point, 1.0]
        index = tuple(int(round(v)) for v in voxel[:3])
        assert panel.result["labels"][index] == label
        assert tuple(stub_viewer.camera.center) == tuple(stub_viewer.dims.point)

    def test_clicking_a_point_makes_its_area_the_roi(
        self, stub_viewer, monkeypatch, affine
    ):
        widget = self._ready(stub_viewer, monkeypatch, affine)
        panel = widget.regions_widget
        panel.compute(force=True)

        panel._on_click(self._at(panel, 3))

        label = int(panel.result["found"][3])
        roi = widgets.find_layer(stub_viewer, "MASK")
        assert roi.name == widgets.layer_title("MASK", "4 (X)")
        inside = np.asarray(roi.data) > 0
        np.testing.assert_array_equal(inside, panel.result["labels"] == label)
        assert panel.selected == label

    def test_clicking_it_again_lets_it_go(self, stub_viewer, monkeypatch, affine):
        widget = self._ready(stub_viewer, monkeypatch, affine)
        panel = widget.regions_widget
        panel.compute(force=True)
        panel._on_click(self._at(panel, 3))

        panel._on_click(self._at(panel, 3))

        assert widgets.find_layer(stub_viewer, "MASK") is None
        assert panel.selected is None

    def test_clicking_another_point_moves_the_roi(
        self, stub_viewer, monkeypatch, affine
    ):
        widget = self._ready(stub_viewer, monkeypatch, affine)
        panel = widget.regions_widget
        panel.compute(force=True)
        panel._on_click(self._at(panel, 3))

        panel._on_click(self._at(panel, 1))

        roles = [widgets.role_of(layer.name) for layer in stub_viewer.layers]
        assert roles.count("MASK") == 1
        assert widgets.find_layer(stub_viewer, "MASK").name.endswith("2 (X)")

    def test_a_selection_does_not_recompute_the_areas(
        self, stub_viewer, monkeypatch, affine
    ):
        """The surrogates take a while; a click must not set them off."""
        widget = self._ready(stub_viewer, monkeypatch, affine)
        panel = widget.regions_widget
        panel.compute(force=True)
        first = panel.result

        panel._on_click(self._at(panel, 3))
        panel.compute()

        assert panel.result is first

    def test_the_roi_panel_reads_the_selected_area(
        self, stub_viewer, monkeypatch, affine
    ):
        widget = self._ready(stub_viewer, monkeypatch, affine)
        panel = widget.regions_widget
        panel.compute(force=True)
        panel._on_click(self._at(panel, 3))

        widget.roi_widget.compute()

        size = int((panel.result["labels"] == panel.selected).sum())
        assert widget.roi_widget.result["correlation"].a.size == size
        assert widget.roi_widget.result_label.text().startswith("4 (X): ")

    def test_the_selection_follows_a_change_of_side(
        self, stub_viewer, monkeypatch, affine
    ):
        widget = self._ready(stub_viewer, monkeypatch, affine)
        monkeypatch.setattr(
            widgets, "parcellation_sides", lambda name: self._split_along_z(affine)
        )
        panel = widget.regions_widget
        panel.compute(force=True)
        panel._on_click(self._at(panel, 3))
        both = int((np.asarray(widgets.find_layer(stub_viewer, "MASK").data) > 0).sum())

        panel.hemisphere_buttons["Right"].click()

        roi = widgets.find_layer(stub_viewer, "MASK")
        assert roi.name.endswith("4 (X), left")
        assert int((np.asarray(roi.data) > 0).sum()) == both // 2

    def test_a_setup_selects_its_area_once_it_is_there(
        self, stub_viewer, monkeypatch, affine
    ):
        widget = self._ready(stub_viewer, monkeypatch, affine)
        panel = widget.regions_widget
        panel.pending_area = "Area 2 (X)"

        panel.compute(force=True)

        assert panel.selected_name() == "Area 2 (X)"
        assert panel.pending_area is None
        assert widgets.find_layer(stub_viewer, "MASK") is not None

    def test_the_atlas_is_chosen_in_this_panel(self, stub_viewer, monkeypatch, affine):
        widget = self._ready(stub_viewer, monkeypatch, affine)
        panel = widget.regions_widget

        assert panel.shared_controls.isAncestorOf(panel.atlas_box)
        assert not hasattr(widget, "atlas_box")

    def test_the_plot_has_no_title(self, stub_viewer, monkeypatch, affine):
        widget = self._ready(stub_viewer, monkeypatch, affine)
        panel = widget.regions_widget

        panel.compute(force=True)

        assert panel.fig.axes[0].get_title() == ""

    @staticmethod
    def _networks(monkeypatch):
        monkeypatch.setattr(
            widgets,
            "area_networks",
            lambda: {
                "Area 1 (X)": "Default mode",
                "Area 2 (X)": "Default mode",
                "Area 3 (X)": "Visual",
                "Area 4 (X)": "mixed",
            },
        )

    def test_each_area_carries_its_network(self, stub_viewer, monkeypatch, affine):
        self._networks(monkeypatch)
        widget = self._ready(stub_viewer, monkeypatch, affine)
        panel = widget.regions_widget

        panel.compute(force=True)

        assert panel.result["network"] == [
            "Default mode",
            "Default mode",
            "Visual",
            "mixed",
            "",
        ]

    def test_one_network_is_picked_out(self, stub_viewer, monkeypatch, affine):
        self._networks(monkeypatch)
        widget = self._ready(stub_viewer, monkeypatch, affine)
        panel = widget.regions_widget
        panel.compute(force=True)

        panel.colour_box.setCurrentIndex(panel.colour_box.findData("Default mode"))

        entries = [label for label, _, _ in panel.legend_entries()]
        assert "Default mode (2)" in entries
        assert "other networks (1)" in entries
        assert "mixed / no network (2)" in entries

    def test_recolouring_does_not_recompute(self, stub_viewer, monkeypatch, affine):
        """The surrogates take a while; a colour is only a colour."""
        self._networks(monkeypatch)
        widget = self._ready(stub_viewer, monkeypatch, affine)
        panel = widget.regions_widget
        panel.compute(force=True)
        first = panel.result

        panel.colour_box.setCurrentIndex(panel.colour_box.findData("Visual"))
        panel.colour_box.setCurrentIndex(0)

        assert panel.result is first
        entries = [label for label, _, _ in panel.legend_entries()]
        assert any("untyped" in entry for entry in entries)

    @staticmethod
    def _scroll(panel, step, at=(0.5, 0.5)):
        """A wheel event at a fraction of the shown limits."""
        from types import SimpleNamespace

        (x0, x1), (y0, y1) = panel.view()
        return SimpleNamespace(
            inaxes=panel.fig.axes[0],
            xdata=x0 + at[0] * (x1 - x0),
            ydata=y0 + at[1] * (y1 - y0),
            step=step,
        )

    def test_scrolling_up_zooms_in_about_the_pointer(
        self, stub_viewer, monkeypatch, affine
    ):
        widget = self._ready(stub_viewer, monkeypatch, affine)
        panel = widget.regions_widget
        panel.compute(force=True)
        (x0, x1), (y0, y1) = panel.view()
        event = self._scroll(panel, 1, at=(0.25, 0.75))

        panel._on_scroll(event)

        (u0, u1), (v0, v1) = panel.view()
        assert u1 - u0 == pytest.approx((x1 - x0) / panel.ZOOM_STEP)
        assert v1 - v0 == pytest.approx((y1 - y0) / panel.ZOOM_STEP)
        # The pointer keeps its place in the view.
        assert (event.xdata - u0) / (u1 - u0) == pytest.approx(0.25)
        assert (event.ydata - v0) / (v1 - v0) == pytest.approx(0.75)

    def test_zooming_out_stops_at_the_full_plot(self, stub_viewer, monkeypatch, affine):
        widget = self._ready(stub_viewer, monkeypatch, affine)
        panel = widget.regions_widget
        panel.compute(force=True)
        full = panel.view()

        panel._on_scroll(self._scroll(panel, 3, at=(0.9, 0.1)))
        panel._on_scroll(self._scroll(panel, -10, at=(0.1, 0.9)))

        assert np.ravel(panel.view()) == pytest.approx(np.ravel(full))

    def test_a_zoomed_view_stays_inside_the_full_plot(
        self, stub_viewer, monkeypatch, affine
    ):
        widget = self._ready(stub_viewer, monkeypatch, affine)
        panel = widget.regions_widget
        panel.compute(force=True)
        (x0, x1), (y0, y1) = panel.view()

        panel._on_scroll(self._scroll(panel, 3, at=(0.5, 0.5)))
        panel._on_scroll(self._scroll(panel, -1, at=(0.0, 1.0)))

        (u0, u1), (v0, v1) = panel.view()
        assert x0 <= u0 < u1 <= x1
        assert y0 <= v0 < v1 <= y1

    def test_a_scroll_outside_the_plot_does_nothing(
        self, stub_viewer, monkeypatch, affine
    ):
        widget = self._ready(stub_viewer, monkeypatch, affine)
        panel = widget.regions_widget
        panel.compute(force=True)
        before = panel.view()
        event = self._scroll(panel, 2)
        event.inaxes = None

        panel._on_scroll(event)

        assert panel.view() == before

    def test_a_wheel_notch_is_one_step_whatever_the_pixels(self):
        """On macOS matplotlib reports pixels, dozens per swipe."""
        from types import SimpleNamespace

        gui = SimpleNamespace(angleDelta=lambda: SimpleNamespace(y=lambda: 60))
        assert widgets.wheel_notches(SimpleNamespace(step=24, guiEvent=gui)) == 0.5
        assert widgets.wheel_notches(SimpleNamespace(step=2, guiEvent=None)) == 2

    @staticmethod
    def _drag(panel, start, end):
        """Press and release events at two fractions of the shown limits."""
        from types import SimpleNamespace

        ax = panel.fig.axes[0]
        (x0, x1), (y0, y1) = panel.view()
        events = []
        for fx, fy in (start, end):
            xdata, ydata = x0 + fx * (x1 - x0), y0 + fy * (y1 - y0)
            x, y = ax.transData.transform((xdata, ydata))
            events.append(
                SimpleNamespace(inaxes=ax, x=x, y=y, xdata=xdata, ydata=ydata)
            )
        return events

    def test_a_dragged_rectangle_is_zoomed_to(self, stub_viewer, monkeypatch, affine):
        widget = self._ready(stub_viewer, monkeypatch, affine)
        panel = widget.regions_widget
        panel.compute(force=True)
        press, release = self._drag(panel, (0.2, 0.3), (0.6, 0.9))

        panel._on_select(press, release)

        (u0, u1), (v0, v1) = panel.view()
        assert (u0, u1) == pytest.approx((press.xdata, release.xdata))
        assert (v0, v1) == pytest.approx((press.ydata, release.ydata))
        assert panel.selected is None

    def test_a_click_still_picks_an_area(self, stub_viewer, monkeypatch, affine):
        widget = self._ready(stub_viewer, monkeypatch, affine)
        panel = widget.regions_widget
        panel.compute(force=True)
        full = panel.view()
        click = self._at(panel, 3)

        panel._on_select(click, click)

        assert panel.selected == int(panel.result["found"][3])
        assert np.ravel(panel.view()) == pytest.approx(np.ravel(full))

    def test_reset_returns_to_the_whole_plot(self, stub_viewer, monkeypatch, affine):
        widget = self._ready(stub_viewer, monkeypatch, affine)
        panel = widget.regions_widget
        panel.compute(force=True)
        full = panel.view()
        assert not panel.reset_zoom_button.isEnabled()

        panel._on_scroll(self._scroll(panel, 3, at=(0.2, 0.8)))
        assert panel.reset_zoom_button.isEnabled()
        panel.reset_zoom_button.click()

        assert np.ravel(panel.view()) == pytest.approx(np.ravel(full))
        assert not panel.reset_zoom_button.isEnabled()

    def test_a_rectangle_can_be_reset_too(self, stub_viewer, monkeypatch, affine):
        widget = self._ready(stub_viewer, monkeypatch, affine)
        panel = widget.regions_widget
        panel.compute(force=True)

        panel._on_select(*self._drag(panel, (0.2, 0.3), (0.6, 0.9)))

        assert panel.reset_zoom_button.isEnabled()

    def test_reset_and_save_sit_beside_the_filter(self, stub_viewer):
        """Icons in the categorization row; the caption keeps its own."""
        widget = InputBrowser(stub_viewer)
        panel = widget.regions_widget
        row = panel.category_row

        show = row.indexOf(panel.show_button)
        assert row.indexOf(panel.reset_zoom_button) == show + 1
        assert row.indexOf(panel.save_button) == show + 2
        assert panel.caption_row.indexOf(panel.save_button) < 0

    def test_the_legend_sits_under_the_plot_not_in_it(
        self, stub_viewer, monkeypatch, affine
    ):
        widget = self._ready(stub_viewer, monkeypatch, affine)
        panel = widget.regions_widget
        panel.compute(force=True)

        assert panel._ax.get_legend() is None
        assert not panel.legend_label.isHidden()
        for label, _, _ in panel.legend_entries():
            assert label in html.unescape(panel.legend_label.text()).replace(
                "\xa0", " "
            )

    def test_the_filter_menu_shows_each_category_marker(
        self, stub_viewer, monkeypatch, affine
    ):
        """The menu doubles as the legend."""
        widget = self._ready(stub_viewer, monkeypatch, affine)
        panel = widget.regions_widget
        panel.compute(force=True)

        plotted = {label.rpartition(" (")[0] for label, _, _ in panel.legend_entries()}
        for category in plotted:
            assert not panel._category_boxes[category].icon().isNull()

    def test_both_sides_on_is_both_hemispheres(self, stub_viewer):
        panel = InputBrowser(stub_viewer).regions_widget

        assert panel.hemisphere() == "Both"
        panel.hemisphere_buttons["Right"].click()
        assert panel.hemisphere() == "Left"

    def test_the_last_side_cannot_be_turned_off(self, stub_viewer):
        panel = InputBrowser(stub_viewer).regions_widget
        panel.hemisphere_buttons["Right"].click()

        panel.hemisphere_buttons["Left"].click()

        assert panel.hemisphere() == "Left"
        assert panel.hemisphere_buttons["Left"].isChecked()

    def test_the_sides_share_the_row_of_atlas_and_area(self, stub_viewer, qtbot):
        widget = InputBrowser(stub_viewer)
        qtbot.addWidget(widget)
        widget.show()
        panel = widget.regions_widget

        def top(control):
            return control.mapTo(widget, QPoint(0, 0)).y()

        left = panel.hemisphere_buttons["Left"]
        assert top(left) == pytest.approx(top(panel.area_box), abs=6)

    def test_the_filter_icon_is_drawn_in_the_theme_text_colour(
        self, stub_viewer, monkeypatch
    ):
        """Not the palette's: napari themes by stylesheet, and that stays black."""
        drawn = []
        monkeypatch.setattr(
            widgets,
            "filter_icon",
            lambda colour, filled, size: (
                drawn.append((colour.name(), filled)) or QIcon()
            ),
        )
        panel = InputBrowser(stub_viewer).regions_widget

        panel._label_show_button()
        assert drawn[-1] == (QColor(panel.theme_colors()[1]).name(), False)
        panel.set_shown_categories(panel.categories()[:1])
        assert drawn[-1] == (QColor(widgets.ACCENT).name(), True)

    def test_the_table_has_a_row_per_area(self, stub_viewer, monkeypatch, affine):
        widget = self._ready(stub_viewer, monkeypatch, affine)
        panel = widget.regions_widget
        panel.compute(force=True)

        header, rows = panel.table()

        assert header[:7] == [
            "area",
            "hemisphere",
            "cortex_type",
            "network",
            "histology_mean",
            "5m_mean",
            "voxels",
        ]
        assert [row[0] for row in rows] == panel.result["names"]
        assert all(row[header.index("shown")] for row in rows)

    @pytest.mark.parametrize(("chosen", "delimiter"), [("CSV", ","), ("TSV", "\t")])
    def test_the_save_dialog_writes_a_table_for_a_table_type(
        self, stub_viewer, monkeypatch, affine, tmp_path, chosen, delimiter
    ):
        """The file type chosen decides; a bare name gets its extension."""
        widget = self._ready(stub_viewer, monkeypatch, affine)
        panel = widget.regions_widget
        panel.compute(force=True)
        offered = []

        def dialog(parent, title, name, filters):
            offered.append(filters)
            suffix = chosen.lower()
            return str(tmp_path / "areas"), f"{chosen} table (*.{suffix})"

        monkeypatch.setattr(widgets.QFileDialog, "getSaveFileName", dialog)
        monkeypatch.setattr(widgets.notifications, "show_info", lambda *a: None)

        panel.save_figure()

        assert "CSV table" in offered[0]
        written = (tmp_path / f"areas.{chosen.lower()}").read_text().splitlines()
        assert written[0].split(delimiter)[0] == "area"
        assert len(written) == len(panel.result["names"]) + 1

    def test_a_saved_figure_carries_the_legend(
        self, stub_viewer, monkeypatch, affine, tmp_path
    ):
        """A file has no panel around it to hold the legend."""
        widget = self._ready(stub_viewer, monkeypatch, affine)
        panel = widget.regions_widget
        panel.compute(force=True)
        seen = []
        monkeypatch.setattr(
            panel.fig,
            "savefig",
            lambda *a, **k: seen.append(panel._ax.get_legend() is not None),
        )

        panel.write_figure(tmp_path / "plot.png")

        assert seen == [True]
        assert panel._ax.get_legend() is None

    def test_atlas_side_and_area_sit_above_the_tabs(self, stub_viewer, qtbot):
        """They decide what both tabs show, so neither tab owns them."""
        widget = InputBrowser(stub_viewer)
        qtbot.addWidget(widget)
        widget.show()
        panel = widget.regions_widget

        def top(control):
            return control.mapTo(widget, QPoint(0, 0)).y()

        assert not widget.tabs.isAncestorOf(panel.shared_controls)
        assert top(panel.atlas_box) == pytest.approx(top(panel.area_box), abs=2)
        assert top(panel.area_box) < top(widget.tabs)
        assert panel.shared_controls.isAncestorOf(panel.hemisphere_controls)

    def test_categorization_and_filter_share_a_row(self, stub_viewer, qtbot):
        widget = InputBrowser(stub_viewer)
        qtbot.addWidget(widget)
        widget.show()
        panel = widget.regions_widget

        assert widget.tabs.isAncestorOf(panel.colour_box)
        assert panel.show_button.y() == pytest.approx(panel.colour_box.y(), abs=4)

    def test_long_names_do_not_narrow_the_plot(self, stub_viewer, monkeypatch, affine):
        """A name at the right edge must not have the layout shrink the axes."""
        widget = self._ready(stub_viewer, monkeypatch, affine)
        panel = widget.regions_widget
        panel.compute(force=True)
        panel.canvas.draw()
        width = panel._ax.get_position().width
        monkeypatch.setattr(
            widgets, "region_label", lambda name: f"{name} " + "very long name " * 6
        )
        # The right-most area chosen: its name is the one that is drawn.
        right = int(np.argmax(panel.result["a"]))
        panel.select(int(panel.result["found"][right]))

        panel.fig.clear()
        panel.plot(panel.result)
        panel.apply_theme()
        panel.canvas.draw()

        assert panel._ax.get_position().width == pytest.approx(width, rel=0.02)

    def test_zooming_keeps_the_frame(self, stub_viewer, monkeypatch, affine):
        """Tick labels change with the zoom; the axes must not move."""
        widget = self._ready(stub_viewer, monkeypatch, affine)
        panel = widget.regions_widget
        panel.compute(force=True)
        panel.canvas.draw()
        frame = panel._ax.get_position().bounds

        for _ in range(6):
            panel._on_scroll(self._scroll(panel, 3, at=(0.3, 0.6)))
        panel.canvas.draw()

        assert panel._ax.get_position().bounds == pytest.approx(frame)

    def test_a_new_plot_is_laid_out_afresh(self, stub_viewer, monkeypatch, affine):
        widget = self._ready(stub_viewer, monkeypatch, affine)
        panel = widget.regions_widget
        panel.compute(force=True)
        panel.canvas.draw()

        panel.fig.clear()
        panel.plot(panel.result)

        assert panel.fig.get_layout_engine() is not None
        assert type(panel.fig.get_layout_engine()).__name__ == "ConstrainedLayoutEngine"

    def test_recolouring_keeps_the_zoom(self, stub_viewer, monkeypatch, affine):
        self._networks(monkeypatch)
        widget = self._ready(stub_viewer, monkeypatch, affine)
        panel = widget.regions_widget
        panel.compute(force=True)
        panel._on_scroll(self._scroll(panel, 2, at=(0.3, 0.6)))
        zoomed = panel.view()

        panel.colour_box.setCurrentIndex(panel.colour_box.findData("Visual"))

        assert np.ravel(panel.view()) == pytest.approx(np.ravel(zoomed))

    @staticmethod
    def _typed(monkeypatch):
        monkeypatch.setattr(
            widgets,
            "cortex_types",
            lambda: {
                "Area 1 (X)": sources.CortexType(1, "agranular"),
                "Area 2 (X)": sources.CortexType(5, "koniocortex"),
            },
        )

    def test_the_filter_offers_the_categories(self, stub_viewer):
        panel = InputBrowser(stub_viewer).regions_widget

        assert list(panel._category_boxes) == [
            *widgets.LAMINAR_ORDER,
            widgets.UNTYPED_CATEGORY,
        ]
        assert panel.show_button.text() == "Show all"

    def test_filtered_out_areas_leave_the_plot(self, stub_viewer, monkeypatch, affine):
        self._typed(monkeypatch)
        widget = self._ready(stub_viewer, monkeypatch, affine)
        panel = widget.regions_widget
        panel.compute(force=True)

        panel.set_shown_categories({widgets.UNTYPED_CATEGORY})

        assert sorted(panel.shown["names"]) == [
            "Area 3 (X)",
            "Area 4 (X)",
            "Area 5 (X)",
        ]
        assert len(panel.fig.axes[0].collections[0].get_offsets()) <= 3
        assert panel.show_button.text() == f"Show 1 of {len(panel.categories())}"
        assert "3 of 5 areas" in panel.result_label.text()

    def test_r_is_over_the_areas_shown(self, stub_viewer, monkeypatch, affine):
        from scipy import stats

        self._typed(monkeypatch)
        widget = self._ready(stub_viewer, monkeypatch, affine)
        panel = widget.regions_widget
        panel.compute(force=True)

        panel.set_shown_categories({widgets.UNTYPED_CATEGORY})

        shown = panel.shown
        assert shown["r"] == pytest.approx(stats.pearsonr(shown["a"], shown["b"])[0])
        assert shown["r"] != pytest.approx(panel.result["r"])
        assert shown["test"] is None

    def test_too_few_areas_give_no_r(self, stub_viewer, monkeypatch, affine):
        self._typed(monkeypatch)
        widget = self._ready(stub_viewer, monkeypatch, affine)
        panel = widget.regions_widget
        panel.compute(force=True)

        panel.set_shown_categories({"agranular"})

        assert "too few" in panel.result_label.text()

    def test_nothing_shown_still_draws(self, stub_viewer, monkeypatch, affine):
        widget = self._ready(stub_viewer, monkeypatch, affine)
        panel = widget.regions_widget
        panel.compute(force=True)

        panel.set_shown_categories(set())

        assert len(panel.shown["names"]) == 0
        event = types.SimpleNamespace(inaxes=panel._ax, x=0.0, y=0.0)
        assert panel._point_under(event) is None

    def test_enough_areas_are_tested_on_their_own(self, stub_viewer):
        """The surrogates are drawn for the subset, from its distances."""
        panel = InputBrowser(stub_viewer).regions_widget
        n = 14
        rng = np.random.default_rng(1)
        points = rng.random((n, 3)) * 50
        a = rng.random(n)
        result = {
            "names": [f"Area {i}" for i in range(n)],
            "laminar": ["agranular"] * 11 + ["koniocortex"] * 3,
            "a": a,
            "b": a + rng.random(n) * 0.1,
            "counts": np.ones(n),
            "found": np.arange(1, n + 1),
            "distances": np.linalg.norm(points[:, None] - points[None], axis=-1),
        }

        panel.set_shown_categories({"agranular"})
        subset = panel.filtered(result)

        assert len(subset["names"]) == 11
        assert subset["test"] is not None
        assert subset["r"] == pytest.approx(subset["test"].r)
        assert panel.filtered(result) is subset

    def test_another_categorization_shows_everything_again(
        self, stub_viewer, monkeypatch, affine
    ):
        self._networks(monkeypatch)
        widget = self._ready(stub_viewer, monkeypatch, affine)
        panel = widget.regions_widget
        panel.compute(force=True)
        panel.set_shown_categories({widgets.UNTYPED_CATEGORY})

        panel.colour_box.setCurrentIndex(panel.colour_box.findData("Visual"))

        assert panel.show_button.text() == "Show all"
        assert len(panel.shown["names"]) == len(panel.result["names"])
        assert list(panel._category_boxes)[-1] == widgets.UNASSIGNED_CATEGORY

    def test_the_area_list_holds_the_areas(self, stub_viewer, monkeypatch, affine):
        widget = self._ready(stub_viewer, monkeypatch, affine)
        panel = widget.regions_widget
        panel.compute(force=True)

        entries = [panel.area_box.itemData(i) for i in range(panel.area_box.count())]

        assert entries[0] is None
        assert sorted(entries[1:]) == sorted(panel.result["names"])

    def test_the_area_list_picks_the_area(self, stub_viewer, monkeypatch, affine):
        widget = self._ready(stub_viewer, monkeypatch, affine)
        panel = widget.regions_widget
        panel.compute(force=True)

        panel.area_box.setCurrentIndex(panel.area_box.findData("Area 3 (X)"))
        panel._on_area_chosen()

        assert panel.selected_name() == "Area 3 (X)"
        assert widgets.find_layer(stub_viewer, "MASK") is not None

        panel.area_box.setCurrentIndex(0)
        panel._on_area_chosen()

        assert panel.selected is None

    def test_a_selection_shows_in_the_area_list(self, stub_viewer, monkeypatch, affine):
        widget = self._ready(stub_viewer, monkeypatch, affine)
        panel = widget.regions_widget
        panel.compute(force=True)

        panel.select_named("Area 2 (X)")

        assert panel.area_box.currentData() == "Area 2 (X)"

    def test_the_atlas_recomputes_behind_the_other_tab(
        self, stub_viewer, monkeypatch, affine
    ):
        """Atlas and side sit above the tabs, so they act from either."""
        widget = self._ready(stub_viewer, monkeypatch, affine)
        panel = widget.regions_widget
        widget.tabs.setCurrentWidget(widget.roi_widget)
        computed = []
        monkeypatch.setattr(panel, "compute", lambda **kw: computed.append(kw))

        panel.hemisphere_buttons["Right"].click()

        assert computed

    def test_networks_are_offered_for_their_atlas_only(
        self, stub_viewer, monkeypatch, affine
    ):
        """The table assigns Julich 3.1 areas; same names elsewhere are
        not the same areas."""
        widget = self._ready(stub_viewer, monkeypatch, affine)
        panel = widget.regions_widget
        julich = panel.atlas_box.findData(widgets.NETWORKS_PARCELLATION)
        other = panel.atlas_box.findData("julich 3.0.3")
        panel.atlas_box.setCurrentIndex(julich)
        panel.colour_box.setCurrentIndex(panel.colour_box.findData("Visual"))
        assert panel.colour_box.isEnabled()

        panel.atlas_box.setCurrentIndex(other)

        assert not panel.colour_box.isEnabled()
        assert panel.colour_network() is None
        assert panel.colour_name() == widgets.BY_TYPE

        panel.atlas_box.setCurrentIndex(julich)

        assert panel.colour_box.isEnabled()

    def test_the_selection_survives_a_recolouring(
        self, stub_viewer, monkeypatch, affine
    ):
        self._networks(monkeypatch)
        widget = self._ready(stub_viewer, monkeypatch, affine)
        panel = widget.regions_widget
        panel.compute(force=True)
        panel._on_click(self._at(panel, 3))

        panel.colour_box.setCurrentIndex(panel.colour_box.findData("Default mode"))

        assert panel._selection_artists

    def test_the_grid_gives_the_atlas_no_cell_of_its_own(
        self, stub_viewer, monkeypatch, affine
    ):
        stub_viewer.grid.enabled = True
        widget = self._ready(stub_viewer, monkeypatch, affine)

        widget.regions_widget.compute(force=True)

        names = [layer.name for layer in stub_viewer.layers]
        assert widgets.ATLAS_OVERLAY in names
        assert stub_viewer.grid.stride == 2
        # Each volume followed by its atlas.
        assert names[1].startswith("Atlas: ")
        assert names[3] == widgets.ATLAS_OVERLAY

    def test_hovering_lights_both_cells(self, stub_viewer, monkeypatch, affine):
        stub_viewer.grid.enabled = True
        widget = self._ready(stub_viewer, monkeypatch, affine)
        panel = widget.regions_widget
        panel.compute(force=True)

        panel._on_hover(self._at(panel, 1))

        expected = int(panel.result["found"][1])
        assert stub_viewer.layers[widgets.ATLAS_OVERLAY].selected_label == expected

    def test_the_ramp_follows_the_theme(self):
        assert widgets.is_dark("#23242b")
        assert not widgets.is_dark("#ebe7e6")

    def test_without_the_volumes_it_says_so(self, stub_viewer, monkeypatch, affine):
        monkeypatch.setattr(
            widgets, "parcellation_labels", lambda name: self._parcellation(affine)
        )
        panel = InputBrowser(stub_viewer).regions_widget

        panel.compute()

        assert panel.result_label.text() == widgets.VOLUMES_TEXT

    def test_an_unreachable_parcellation_is_reported(
        self, stub_viewer, monkeypatch, affine
    ):
        widget = self._ready(stub_viewer, monkeypatch, affine)
        monkeypatch.setattr(
            widgets,
            "parcellation_labels",
            lambda name: (_ for _ in ()).throw(RuntimeError("no network")),
        )
        widget.regions_widget._parcellations.clear()

        widget.regions_widget.compute(force=True)

        assert "Could not read" in widget.regions_widget.result_label.text()


class TestOneLayerPerRole:
    """A new volume goes into the role's layer, configured by display.yaml."""

    STAINING = "histology/bigbrain_0p5mm_space-ICBM2009asym.nii.gz"
    FRACTION = "histology/bigbrain-layers_layer4-fraction_1mm_space-ICBM2009asym.nii.gz"

    def _add(self, widget, data, affine, object_name):
        widget.add_image(
            nib.Nifti1Image(data, affine),
            layer_name="BIGBRAIN",
            description=widget.display_for("BIGBRAIN", object_name).name,
            source_name=Path(object_name).name,
        )

    def test_the_layer_stays_and_keeps_its_settings(self, stub_viewer, volumes, affine):
        widget = InputBrowser(stub_viewer)
        self._add(widget, volumes[0] * 100, affine, self.STAINING)
        layer = widgets.find_layer(stub_viewer, "BIGBRAIN")
        # Opacity belongs to the blend slider; gamma is the user's alone.
        layer.gamma = 0.7
        position = stub_viewer.layers.index(layer)

        self._add(widget, volumes[1], affine, self.FRACTION)

        again = widgets.find_layer(stub_viewer, "BIGBRAIN")
        assert again is layer
        assert stub_viewer.layers.index(again) == position
        assert again.gamma == 0.7
        np.testing.assert_array_equal(again.data, volumes[1])

    def test_it_takes_the_new_volumes_display(self, stub_viewer, volumes, affine):
        widget = InputBrowser(stub_viewer)
        self._add(widget, volumes[0] * 100, affine, self.STAINING)
        layer = widgets.find_layer(stub_viewer, "BIGBRAIN")
        assert layer.colormap.name == "gray_r"
        assert layer.rendering == "minip"

        self._add(widget, volumes[1], affine, self.FRACTION)

        assert layer.colormap.name == "magma"
        assert layer.rendering == "mip"
        assert layer.name == "Histology: Layer IV fraction"
        assert widget._display["BIGBRAIN"].contrast == "volume"

    def test_the_new_name_is_held_like_the_old(self, stub_viewer, volumes, affine):
        widget = InputBrowser(stub_viewer)
        self._add(widget, volumes[0], affine, self.STAINING)
        self._add(widget, volumes[1], affine, self.FRACTION)
        layer = widgets.find_layer(stub_viewer, "BIGBRAIN")

        layer.name = "something else"

        assert layer.name == "Histology: Layer IV fraction"

    def test_the_contrast_covers_the_new_data(self, stub_viewer, volumes, affine):
        widget = InputBrowser(stub_viewer)
        self._add(widget, volumes[0] * 1000, affine, self.STAINING)

        self._add(widget, volumes[1] * 0.01, affine, self.FRACTION)

        layer = widgets.find_layer(stub_viewer, "BIGBRAIN")
        top = float(np.max(volumes[1] * 0.01))
        assert layer.contrast_limits[1] <= top + 1e-9
        assert layer.contrast_limits_range[1] == pytest.approx(top)

    def test_only_sliced_roles_follow_the_slice(self, stub_viewer, volumes, affine):
        widget = InputBrowser(stub_viewer)
        self._add(widget, volumes[1], affine, self.FRACTION)
        layer = widgets.find_layer(stub_viewer, "BIGBRAIN")
        before = tuple(layer.contrast_limits)

        widget.rescale_sliced_contrast()

        assert tuple(layer.contrast_limits) == before

    def test_the_dropdown_shows_the_configured_names(self, stub_viewer):
        widget = InputBrowser(stub_viewer)

        widget._fill_choices(
            widget.resolution_box, (self.STAINING, self.FRACTION), "BIGBRAIN"
        )

        labels = [widget.resolution_box.itemText(i) for i in range(2)]
        assert labels == ["BigBrain 0.5 mm", "Layer IV fraction"]
        assert widget.resolution_box.itemData(1) == self.FRACTION

    def test_the_index_wins_over_the_rules(self, stub_viewer, monkeypatch):
        from big5_napari.catalog import parse_index

        index = parse_index(
            "version: 1\nmaps:\n"
            "  - file: bigbrain-layers_layer4-fraction_1mm_space-ICBM2009asym.nii.gz\n"
            "    name: Granular layer share\n"
            "    colormap: viridis\n"
            "    description: How much of the cortex layer IV takes.\n"
        )
        monkeypatch.setattr(widgets, "cached_index", lambda folder: index)
        widget = InputBrowser(stub_viewer)

        widget._fill_choices(
            widget.resolution_box, (self.STAINING, self.FRACTION), "BIGBRAIN"
        )

        shown = widget.display_for("BIGBRAIN", self.FRACTION)
        assert (shown.name, shown.colormap) == ("Granular layer share", "viridis")
        # What the index leaves open, the rules fill in.
        assert shown.contrast == "volume"
        assert widget.resolution_box.itemText(1) == "Granular layer share"
        tip = widget.resolution_box.itemData(1, widgets.Qt.ToolTipRole)
        assert tip.startswith("How much of the cortex layer IV takes.")

    def test_a_map_the_index_does_not_list_follows_the_rules(
        self, stub_viewer, monkeypatch
    ):
        monkeypatch.setattr(widgets, "cached_index", lambda folder: ())
        widget = InputBrowser(stub_viewer)
        widget._fill_choices(widget.resolution_box, (self.STAINING,), "BIGBRAIN")

        assert widget.display_for("BIGBRAIN", self.STAINING).colormap == "gray_r"

    def test_the_list_starts_on_the_default(self, stub_viewer):
        """Not on whatever sorts first: '-' sorts before '_'."""
        widget = InputBrowser(stub_viewer)

        widget._fill_choices(
            widget.resolution_box, (self.FRACTION, self.STAINING), "BIGBRAIN"
        )

        assert widget.resolution_box.currentData() == self.STAINING

    def test_the_5m_list_starts_on_t1w_t2w(self, stub_viewer):
        widget = InputBrowser(stub_viewer)
        names = (
            "5m/5M_Atlas_space-ICBM2009asym_res-1_FA_DTI.nii.gz",
            "5m/5M_Atlas_space-ICBM2009asym_res-1_T1wT2wRatio.nii.gz",
        )

        widget._fill_choices(widget.map_box, names, "5M")

        assert widget.map_box.currentData() == names[1]

    def test_without_a_default_the_list_starts_at_the_top(self, stub_viewer):
        widget = InputBrowser(stub_viewer)
        names = ("5m/a.nii.gz", "5m/b.nii.gz")

        widget._fill_choices(widget.map_box, names, "5M")

        assert widget.map_box.currentData() == names[0]

    def test_the_ortho_cuts_use_the_layers_colormaps(
        self, stub_viewer, volumes, affine
    ):
        widget = InputBrowser(stub_viewer)
        self._add(widget, volumes[1], affine, self.FRACTION)

        assert widgets.layer_colormap(stub_viewer, "BIGBRAIN") == "magma"
        assert widgets.layer_colormap(stub_viewer, "5M", "x") == "x"


class TestGridWithMaskAndAtlas:
    def test_three_layers_per_cell(self, stub_viewer, volumes, affine):
        stub_viewer.grid.enabled = True
        widget = InputBrowser(stub_viewer)
        bigbrain, m5, mask = volumes
        _load(widget, affine, BIGBRAIN=bigbrain, **{"5M": m5}, MASK=mask)

        widget.show_atlas(np.ones_like(mask, dtype=np.int32), affine, "test")

        names = [layer.name for layer in stub_viewer.layers]
        assert stub_viewer.grid.stride == 3
        assert names[4] == widgets.MASK_OVERLAY
        assert names[5] == widgets.ATLAS_OVERLAY


class TestRoiSources:
    """The region of interest comes from an area, a file or a drawing."""

    @staticmethod
    def _ready(viewer):
        widget = InputBrowser(viewer)
        widget.tabs.setCurrentWidget(widget.roi_widget)
        return widget, widget.roi_widget

    def test_the_area_is_the_default(self, loaded_viewer):
        _, panel = self._ready(loaded_viewer)

        assert panel.source() == "Area"
        assert panel.roles()[2] == "MASK"
        assert panel.open_button.isHidden()
        assert panel.draw_button.isHidden()

    def test_the_chosen_source_is_filled_blue(self, loaded_viewer):
        _, panel = self._ready(loaded_viewer)

        for button in panel.source_buttons.values():
            assert button.styleSheet() == widgets.TOGGLE_STYLE
        assert ":checked" in widgets.TOGGLE_STYLE

    def test_each_source_shows_its_own_buttons(self, loaded_viewer):
        _, panel = self._ready(loaded_viewer)

        panel.set_source("File")
        assert not panel.open_button.isHidden()
        assert panel.draw_button.isHidden()

        panel.set_source("Drawn")
        assert panel.open_button.isHidden()
        assert not panel.draw_button.isHidden()
        assert not panel.clear_button.isHidden()

    def test_a_file_becomes_the_region(self, loaded_viewer, monkeypatch, write_nifti):
        region = np.zeros((12, 12, 12), dtype=np.uint8)
        region[1:4, 1:4, 1:4] = 1
        path = write_nifti(region, "lesion.nii.gz")
        monkeypatch.setattr(
            widgets.QFileDialog, "getOpenFileName", lambda *a, **k: (str(path), "")
        )
        widget, panel = self._ready(loaded_viewer)
        panel.set_source("File")

        panel.open_file()
        _settle(widget)
        panel.compute(force=True)

        layer = widgets.find_layer(loaded_viewer, "ROIFILE")
        assert layer.name == "ROI from file: lesion.nii.gz"
        assert panel.result is not None
        assert panel.result["name"] == "lesion.nii.gz"

    def test_a_label_volume_is_refused(self, loaded_viewer, monkeypatch, affine):
        warned = []
        monkeypatch.setattr(widgets.notifications, "show_warning", warned.append)
        widget, _ = self._ready(loaded_viewer)
        labels = np.arange(27, dtype=np.uint8).reshape(3, 3, 3)

        widget.show_roi_file(nib.Nifti1Image(labels, affine), "atlas.nii.gz")

        assert widgets.find_layer(loaded_viewer, "ROIFILE") is None
        assert "label volume" in warned[0]

    def test_drawing_starts_on_the_5m_grid_with_the_brush(self, loaded_viewer):
        widget, panel = self._ready(loaded_viewer)
        panel.set_source("Drawn")

        panel.start_drawing()

        layer = widgets.find_layer(loaded_viewer, "DRAWN")
        m5 = widgets.find_layer(loaded_viewer, "5M")
        assert layer.data.shape == np.shape(m5.data)
        assert layer.mode == "paint"
        assert layer.selected_label == 1
        assert loaded_viewer.layers.selection.active is layer

    def test_an_empty_drawing_says_what_to_do(self, loaded_viewer):
        _, panel = self._ready(loaded_viewer)
        panel.set_source("Drawn")
        panel.start_drawing()

        panel.compute(force=True)

        assert panel.result is None
        assert "Draw" in panel.result_label.text()

    def test_a_stroke_is_analysed(self, loaded_viewer):
        widget, panel = self._ready(loaded_viewer)
        panel.set_source("Drawn")
        layer = widget.start_drawing()
        panel.compute(force=True)

        layer.data[3:8, 3:8, 3:8] = 1
        widget._on_drawn_painted()
        panel._on_painted()

        assert panel.result is not None
        assert panel.result["correlation"].a.size == 125

    def test_clear_erases_the_drawing(self, loaded_viewer):
        widget, panel = self._ready(loaded_viewer)
        panel.set_source("Drawn")
        layer = widget.start_drawing()
        layer.data[3:8, 3:8, 3:8] = 1

        panel.clear_drawing()

        assert not layer.data.any()
        assert widgets.find_layer(loaded_viewer, "DRAWN") is layer

    def test_the_grid_copy_shares_the_drawing(self, loaded_viewer):
        """A stroke in either cell is one region."""
        widget, _ = self._ready(loaded_viewer)
        loaded_viewer.grid.enabled = True
        layer = widget.start_drawing()

        copy = loaded_viewer.layers[widgets.DRAWN_OVERLAY]

        assert copy.data is layer.data

    def test_the_source_is_saved_with_the_setup(self, loaded_viewer):
        widget, panel = self._ready(loaded_viewer)
        panel.set_source("Drawn")
        setup = widget.setup()
        panel.set_source("Area")

        widget.apply_setup(setup)

        assert setup["analysis"]["roi_source"] == "Drawn"
        assert panel.source() == "Drawn"


class TestCanvasHeld:
    """A layer swap is drawn once, finished, not step by step."""

    @staticmethod
    def _with_canvas(viewer):
        from qtpy.QtWidgets import QWidget

        canvas = QWidget()
        viewer.window._qt_viewer.canvas = types.SimpleNamespace(native=canvas)
        return canvas

    def test_the_canvas_does_not_draw_inside(self, stub_viewer):
        canvas = self._with_canvas(stub_viewer)
        widget = InputBrowser(stub_viewer)

        with widget.canvas_held():
            held = canvas.updatesEnabled()
            with widget.canvas_held():
                nested = canvas.updatesEnabled()
            still = canvas.updatesEnabled()

        assert (held, nested, still) == (False, False, False)
        assert canvas.updatesEnabled()

    @pytest.mark.parametrize(
        "method",
        [
            "add_image",
            "show_roi",
            "show_roi_file",
            "clear_roi",
            "show_atlas",
            "arrange_grid",
            "start_drawing",
        ],
    )
    def test_every_layer_swap_holds_it(self, method):
        assert hasattr(getattr(InputBrowser, method), "__wrapped__")

    def test_a_region_is_swapped_in_unseen(self, loaded_viewer):
        canvas = self._with_canvas(loaded_viewer)
        widget = InputBrowser(loaded_viewer)
        seen = []
        loaded_viewer.layers.events.inserted.connect(
            lambda event: seen.append(canvas.updatesEnabled())
        )
        labels = np.zeros((12, 12, 12), dtype=np.int32)
        labels[2:6, 2:6, 2:6] = 1

        widget.select_area(labels, 1, np.eye(4), "Area A")

        assert seen
        assert not any(seen)
        assert canvas.updatesEnabled()


class TestAtlasNames:
    """The atlas list shows siibra's names, not its lookup keys."""

    NAMES = {
        "julich 3.1": (
            "Julich-Brain v3.1",
            "Julich-Brain Cytoarchitectonic Atlas (v3.1)",
        )
    }

    def test_the_short_name_is_shown_the_full_one_explained(self, stub_viewer):
        panel = InputBrowser(stub_viewer).regions_widget
        index = panel.atlas_box.findData("julich 3.1")

        panel.name_atlases(self.NAMES)

        assert panel.atlas_box.itemText(index) == "Julich-Brain v3.1"
        assert panel.atlas_box.itemData(index, Qt.ToolTipRole) == (
            "Julich-Brain Cytoarchitectonic Atlas (v3.1)"
        )

    def test_the_key_stays_what_is_fetched_and_saved(self, stub_viewer):
        widget = InputBrowser(stub_viewer)
        panel = widget.regions_widget
        panel.atlas_box.setCurrentIndex(panel.atlas_box.findData("julich 3.1"))

        panel.name_atlases(self.NAMES)

        assert panel.parcellation() == "julich 3.1"
        assert widget.setup()["areas"]["parcellation"] == "julich 3.1"

    def test_an_unnamed_atlas_keeps_its_key(self, stub_viewer):
        panel = InputBrowser(stub_viewer).regions_widget
        index = panel.atlas_box.findData("difumo 64")

        panel.name_atlases(self.NAMES)

        assert panel.atlas_box.itemText(index) == "difumo 64"

    def test_start_up_asks_siibra_for_them(self, stub_viewer, monkeypatch):
        monkeypatch.setattr(widgets, "parcellation_names", lambda: self.NAMES)
        widget = InputBrowser(stub_viewer)
        _settle(widget)

        assert "Julich-Brain v3.1" in [
            widget.regions_widget.atlas_box.itemText(i)
            for i in range(widget.regions_widget.atlas_box.count())
        ]


def test_saving_starts_in_the_downloads(monkeypatch, tmp_path):
    """Not the working directory, which for an installed program is anywhere."""
    from qtpy.QtCore import QStandardPaths

    monkeypatch.setattr(
        QStandardPaths, "writableLocation", staticmethod(lambda _kind: str(tmp_path))
    )

    assert widgets.downloads_path("plot.png") == str(tmp_path / "plot.png")


def test_clicking_the_ebrains_mark_opens_the_site(stub_viewer, qtbot, monkeypatch):
    """In the system's browser, through Qt, so on every platform."""
    opened = []
    monkeypatch.setattr(
        widgets.QDesktopServices, "openUrl", lambda url: opened.append(url.toString())
    )
    widget = InputBrowser(stub_viewer)
    qtbot.addWidget(widget)

    qtbot.mouseClick(widget.ebrains_logo, Qt.LeftButton)

    assert opened == [widgets.EBRAINS_URL]


def test_a_long_label_is_broken_to_fit():
    label = "Histology: BigBrain cell bodies (0.5 mm)"

    lines = widgets.wrap_to(label, length=2.5, size=10 / 72).split("\n")

    assert len(lines) > 1
    assert " ".join(lines) == label


def test_a_short_label_stays_whole():
    assert widgets.wrap_to("5M: FA", length=4, size=10 / 72) == "5M: FA"


class TestExpiredSignIn:
    """A dead token ends in an offer to sign in, not a bare HTTP 401."""

    def test_the_button_comes_back(self, stub_viewer, qtbot, monkeypatch):
        token = {"value": "stale"}
        monkeypatch.setattr(widgets, "ebrains_token", lambda: token["value"])
        widget = InputBrowser(stub_viewer)
        qtbot.addWidget(widget)
        widget.refresh_sign_in_button()
        assert not widget.sign_in_button.isEnabled()

        def expired():
            token["value"] = None  # what with_fresh_token does to siibra's
            raise widgets.NotSignedIn("The EBRAINS sign-in has expired")

        task = widget.run_task(expired, "Loading...", lambda _: None, "Failed")
        task.wait()
        widget._poll_tasks()

        assert widget.sign_in_button.isEnabled()


class TestTaskHeading:
    """At the top: which of how many loads is running."""

    @staticmethod
    def _start(widget, release, label):
        return widget.run_task(lambda: release.wait(5), label, lambda _: None, "Failed")

    def test_a_burst_is_counted(self, stub_viewer):
        import threading

        widget = InputBrowser(stub_viewer)
        for task, _, _ in list(widget._tasks):
            task.wait()
        widget._poll_tasks()
        first, rest = threading.Event(), threading.Event()
        tasks = [
            self._start(widget, first, "Loading FA..."),
            self._start(widget, rest, "Loading MD..."),
            self._start(widget, rest, "Loading AD..."),
        ]
        assert widget.task_status.text() == "1/3: Loading FA..."

        first.set()
        tasks[0].wait()
        widget._poll_tasks()

        assert widget.task_status.text() == "2/3: Loading MD..."
        rest.set()
        for task in tasks:
            task.wait()
        widget._poll_tasks()
        assert widget.task_status.text() == ""

    def test_a_single_load_is_not_numbered(self, stub_viewer):
        import threading

        widget = InputBrowser(stub_viewer)
        for task, _, _ in list(widget._tasks):
            task.wait()
        widget._poll_tasks()
        release = threading.Event()
        task = self._start(widget, release, "Loading FA...")

        assert widget.task_status.text() == "Loading FA..."
        release.set()
        task.wait()


class TestFirstStart:
    """No token, no cached listing: the panel says why it is empty."""

    @staticmethod
    def _first_start(monkeypatch, listing=lambda **kw: ()):
        monkeypatch.setattr(widgets, "ebrains_token", lambda: None)
        monkeypatch.setattr(widgets, "list_bucket", listing)

    @staticmethod
    def _button(box, text):
        return next(b for b in box.buttons() if b.text() == text)

    def test_it_asks_to_retrieve_the_maps(self, stub_viewer, monkeypatch):
        self._first_start(monkeypatch)

        widget = InputBrowser(stub_viewer)

        box = widget._first_start_box
        assert box.isVisible()
        assert "No maps have been downloaded yet" in box.text()
        assert "cloud icon" in box.informativeText()

    def test_it_does_not_try_the_private_bucket_anonymously(
        self, stub_viewer, monkeypatch
    ):
        asked = []
        self._first_start(monkeypatch, lambda **kw: asked.append(kw) or ())

        widget = InputBrowser(stub_viewer)
        _settle(widget)

        assert asked == []

    def test_own_files_can_be_loaded_meanwhile(self, stub_viewer, monkeypatch):
        """Both lists offer the file entry, with nothing selected."""
        self._first_start(monkeypatch)

        widget = InputBrowser(stub_viewer)

        for box in (widget.resolution_box, widget.map_box):
            assert [box.itemText(i) for i in range(box.count())] == [
                widgets.LOAD_FILE_LABEL
            ]
            assert box.currentIndex() == -1

    def test_retrieve_signs_in(self, stub_viewer, monkeypatch):
        self._first_start(monkeypatch)
        widget = InputBrowser(stub_viewer)
        signed = []
        monkeypatch.setattr(widget, "sign_in", lambda: signed.append(1))

        self._button(widget._first_start_box, "Retrieve maps").click()

        assert signed == [1]

    def test_later_leaves_it(self, stub_viewer, monkeypatch):
        self._first_start(monkeypatch)
        widget = InputBrowser(stub_viewer)
        signed = []
        monkeypatch.setattr(widget, "sign_in", lambda: signed.append(1))

        self._button(widget._first_start_box, "Later").click()

        assert signed == []

    def test_not_once_maps_are_cached(self, stub_viewer, monkeypatch):
        self._first_start(monkeypatch)
        monkeypatch.setattr(widgets, "cached_listing", lambda **kw: ("5m/FA.nii.gz",))

        widget = InputBrowser(stub_viewer)

        assert widget._first_start_box is None

    def test_not_when_signed_in(self, stub_viewer, monkeypatch):
        monkeypatch.setattr(widgets, "ebrains_token", lambda: "token")
        monkeypatch.setattr(widgets, "list_bucket", lambda **kw: ())

        widget = InputBrowser(stub_viewer)

        assert widget._first_start_box is None


class TestDraftCategories:
    """Cortex types and networks are unreviewed drafts, and say so."""

    def test_every_categorization_is_marked_draft(self, stub_viewer):
        box = InputBrowser(stub_viewer).regions_widget.colour_box

        for index in range(box.count()):
            assert box.itemText(index).endswith(widgets.DRAFT_SUFFIX)
            assert box.itemData(index, Qt.ToolTipRole) == widgets.DRAFT_NOTE

    def test_a_setup_keeps_the_plain_name(self, stub_viewer, monkeypatch):
        monkeypatch.setattr(widgets, "list_bucket", lambda **kw: ())
        setup = InputBrowser(stub_viewer).setup()

        assert setup["areas"]["colour"] == widgets.BY_TYPE
