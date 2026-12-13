"""Entry point that opens napari with the plugin already docked.

Installed as the ``big5-napari`` command, so starting the tool is one word
instead of ``napari --with big5-napari``. Also what a desktop launcher or
bundled application calls.

``big5-napari --check-login [--scope=a,b]`` runs the EBRAINS login
diagnosis in :mod:`big5_napari.login_check` instead of opening a viewer.
"""

import sys


def main(argv: list[str] | None = None) -> int:
    """Open a viewer with the InputBrowser docked.

    Parameters
    ----------
    argv : list of str, optional
        Paths to open as layers, by default :data:`sys.argv`. With
        ``--check-login`` (and optionally ``--scope=a,b``) the login
        diagnosis runs instead.

    Returns
    -------
    int
        Process exit status.
    """
    args = sys.argv[1:] if argv is None else argv
    if "--check-login" in args:
        from .login_check import check_login

        scope = None
        for arg in args:
            if arg.startswith("--scope="):
                scope = arg.split("=", 1)[1].split(",")
        return check_login(scope)

    import napari

    from .widgets import DISPLAY_NAME, InputBrowser

    viewer = napari.Viewer()
    viewer.window.add_dock_widget(InputBrowser(viewer), name=DISPLAY_NAME)
    for path in args:
        viewer.open(path)
    napari.run()
    return 0


if __name__ == "__main__":
    sys.exit(main())
