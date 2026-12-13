"""What the maps in a bucket folder are, read from the folder's ``index.yaml``.

A folder of the bucket (``histology/``, ``5m/``) may carry an
``index.yaml`` that lists its maps: which files to offer, in which order,
under which name, with a description, the units, the source, and how to
show them. The plugin then offers exactly those maps instead of whatever a
directory listing turns up. Display properties given here win over the
rules in ``resources/display.yaml``; those fill in whatever an entry
leaves out, and cover folders without an index and files from disk.

::

    version: 1
    maps:
      - file: 5M_Atlas_space-ICBM2009asym_res-1_T1wT2wRatio.nii.gz
        name: T1w/T2w ratio
        description: Ratio of T1- and T2-weighted MRI; a myelin proxy.
        modality: structural MRI
        units: ratio
        source: ...
        colormap: magma
        contrast: volume
        default: true

No Qt, no napari, no network: :func:`parse_index` takes the file's text.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .display import PROPERTIES, check_properties

__all__ = ["INDEX_NAME", "INDEX_VERSION", "MapInfo", "parse_index"]

INDEX_NAME = "index.yaml"
"""The file a bucket folder lists its maps in."""

INDEX_VERSION = 1
"""The newest index layout this plugin reads."""

TEXT_FIELDS = ("description", "modality", "units", "source")
"""Free text about a map, shown in its tooltip."""


@dataclass(frozen=True)
class MapInfo:
    """One map of a folder, as its index describes it.

    Attributes
    ----------
    file : str
        File name within the folder.
    display : dict
        Display properties the entry sets, as
        :func:`~big5_napari.display.check_properties` returns them.
    description, modality, units, source : str
        Free text; empty where the entry gives none.
    """

    file: str
    display: dict = field(default_factory=dict)
    description: str = ""
    modality: str = ""
    units: str = ""
    source: str = ""

    def tooltip(self) -> str:
        """The text fields, one line each, for a dropdown entry."""
        lines = [self.description] if self.description else []
        for label, value in (
            ("Modality", self.modality),
            ("Units", self.units),
            ("Source", self.source),
        ):
            if value:
                lines.append(f"{label}: {value}")
        lines.append(self.file)
        return "\n".join(lines)


def parse_index(text: str, where: str = INDEX_NAME) -> tuple[MapInfo, ...]:
    """Read and check an index.

    Parameters
    ----------
    text : str
        The YAML document.
    where : str, optional
        Names the file in error messages, such as ``"5m/index.yaml"``.

    Returns
    -------
    tuple of MapInfo
        In the order the index lists them.

    Raises
    ------
    ValueError
        If the document is not an index this plugin can read, naming the
        entry and the problem.
    """
    import yaml

    try:
        raw = yaml.safe_load(text) or {}
    except yaml.YAMLError as error:
        raise ValueError(f"{where}: not YAML: {error}") from error
    if not isinstance(raw, dict):
        raise ValueError(f"{where}: expected a mapping with 'version' and 'maps'")
    version = raw.get("version")
    if not isinstance(version, int) or version < 1:
        raise ValueError(f"{where}: 'version' must be a positive whole number")
    if version > INDEX_VERSION:
        raise ValueError(
            f"{where}: version {version} is newer than this plugin understands"
        )
    entries = raw.get("maps")
    if not isinstance(entries, list):
        raise ValueError(f"{where}: 'maps' must be a list")

    known = {"file", *TEXT_FIELDS, *PROPERTIES}
    seen: set[str] = set()
    maps = []
    for number, entry in enumerate(entries, start=1):
        place = f"{where}, map {number}"
        if not isinstance(entry, dict):
            raise ValueError(f"{place}: expected a mapping")
        unknown = set(entry) - known
        if unknown:
            raise ValueError(f"{place}: unknown {', '.join(sorted(unknown))}")
        file = entry.get("file")
        if not isinstance(file, str) or not file.strip() or "/" in file:
            raise ValueError(f"{place}: 'file' must be a file name in the folder")
        if file in seen:
            raise ValueError(f"{place}: {file} is listed twice")
        seen.add(file)
        maps.append(
            MapInfo(
                file=file,
                display=check_properties(entry, place),
                **{key: str(entry.get(key) or "") for key in TEXT_FIELDS},
            )
        )
    return tuple(maps)
