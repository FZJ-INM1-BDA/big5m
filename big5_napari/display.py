"""How a volume is shown, read from a rule file rather than from the code.

Which colormap suits a map, whether its contrast follows the shown section,
and what to call it in the dropdown are properties of the data. They live
in ``resources/display.yaml``: per role, a list of rules read top to bottom,
each with a regular expression ``match`` searched in the file name. Every
property comes from the first matching rule that sets it, so general rules
can sit at the end and fill in what the specific ones leave open.

No Qt, no napari: the result is a plain :class:`Display`.
"""

from __future__ import annotations

import re
import string
from dataclasses import dataclass, replace
from pathlib import Path

__all__ = [
    "DISPLAY_PATH",
    "Display",
    "check_properties",
    "load_rules",
    "override",
    "resolve",
    "roman",
]

DISPLAY_PATH = Path(__file__).parent / "resources" / "display.yaml"

PROPERTIES = ("name", "colormap", "contrast", "rendering", "range", "default")
CONTRAST_MODES = ("volume", "slice")


@dataclass(frozen=True)
class Display:
    """Display settings for one volume.

    Attributes
    ----------
    name : str or None
        Label for the dropdown and the layer title; None keeps the file's.
    colormap : str
        A napari colormap name.
    contrast : str
        ``volume``: one window for the whole volume; ``slice``: the window
        follows the shown section.
    rendering : str
        napari 3D rendering mode.
    range : tuple of float or None
        Fixed contrast limits; None takes the robust range of the data.
    default : bool
        Whether the volume is the one a role's list starts on; the first
        such entry wins, the first entry of all where none is marked.
    """

    name: str | None = None
    colormap: str = "gray"
    contrast: str = "volume"
    rendering: str = "mip"
    range: tuple[float, float] | None = None
    default: bool = False


def roman(number: int) -> str:
    """Roman numeral for a positive integer."""
    numerals = (
        (1000, "M"), (900, "CM"), (500, "D"), (400, "CD"), (100, "C"),
        (90, "XC"), (50, "L"), (40, "XL"), (10, "X"), (9, "IX"),
        (5, "V"), (4, "IV"), (1, "I"),
    )  # fmt: skip
    out = []
    for value, letters in numerals:
        count, number = divmod(number, value)
        out.append(letters * count)
    return "".join(out)


class _Formatter(string.Formatter):
    """``{group:roman}`` writes a matched number as a Roman numeral."""

    def format_field(self, value, format_spec):
        if format_spec == "roman":
            return roman(int(value))
        return super().format_field(value, format_spec)


def check_properties(entry: dict, where: str) -> dict:
    """Check the display properties of a rule or a map entry.

    Shared by ``display.yaml`` and the bucket's ``index.yaml``, so a value
    one accepts the other does too.

    Parameters
    ----------
    entry : dict
        Any mapping; only the keys in :data:`PROPERTIES` are looked at.
    where : str
        Names the entry in an error message, such as ``"display.yaml,
        histology rule 2"``.

    Returns
    -------
    dict
        The display properties present in ``entry``, ``range`` as a tuple
        of floats.

    Raises
    ------
    ValueError
        If a value is not one the plugin can use.
    """
    found = {key: entry[key] for key in PROPERTIES if key in entry}
    if found.get("contrast", "volume") not in CONTRAST_MODES:
        raise ValueError(f"{where}: contrast must be one of {CONTRAST_MODES}")
    if not isinstance(found.get("default", False), bool):
        raise ValueError(f"{where}: default must be true or false")
    if "range" in found:
        low, high = (float(v) for v in found["range"])
        if not high > low:
            raise ValueError(f"{where}: range must rise")
        found["range"] = (low, high)
    return found


def override(display: Display, properties: dict) -> Display:
    """``display`` with the given properties put over it.

    Parameters
    ----------
    display : Display
        What the rules say.
    properties : dict
        As returned by :func:`check_properties`; each one present wins.

    Returns
    -------
    Display
    """
    return replace(display, **{k: v for k, v in properties.items() if k in PROPERTIES})


def load_rules(path: Path | str = DISPLAY_PATH) -> dict[str, list[dict]]:
    """Read and check the rule file.

    Parameters
    ----------
    path : Path or str, optional
        YAML mapping role -> list of rules.

    Returns
    -------
    dict
        ``{role: [rule, ...]}`` with each ``match`` compiled.

    Raises
    ------
    ValueError
        If a rule has an unknown property, a bad pattern or a bad value.
    """
    import yaml

    with open(path, encoding="utf-8") as handle:
        raw = yaml.safe_load(handle) or {}
    rules = {}
    for role, entries in raw.items():
        checked = []
        for index, entry in enumerate(entries or ()):
            where = f"{Path(path).name}, {role} rule {index + 1}"
            unknown = set(entry) - {"match", *PROPERTIES}
            if unknown:
                raise ValueError(f"{where}: unknown {', '.join(sorted(unknown))}")
            try:
                pattern = re.compile(str(entry.get("match", "")))
            except re.error as error:
                raise ValueError(f"{where}: bad pattern: {error}") from error
            checked.append({**check_properties(entry, where), "match": pattern})
        rules[str(role)] = checked
    return rules


def resolve(rules: dict[str, list[dict]], role: str, file_name: str) -> Display:
    """Display settings for a file in a role.

    Parameters
    ----------
    rules : dict
        As returned by :func:`load_rules`.
    role : str
        The role's key in the rule file, such as ``histology`` or ``5m``.
    file_name : str
        The volume's file or object name.

    Returns
    -------
    Display
        Each property from the first matching rule that sets it, the
        dataclass default where none does.
    """
    found: dict = {}
    formatter = _Formatter()
    for rule in rules.get(role, ()):
        match = rule["match"].search(file_name)
        if match is None:
            continue
        for key in PROPERTIES:
            if key in found or key not in rule:
                continue
            value = rule[key]
            if key == "name":
                value = formatter.format(str(value), **match.groupdict())
            found[key] = value
    return Display(**found)
