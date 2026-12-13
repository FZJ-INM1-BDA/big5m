"""The index a bucket folder lists its maps in."""

import pytest

from big5_napari import catalog

INDEX = """\
version: 1
maps:
  - file: b_T1wT2wRatio.nii.gz
    name: T1w/T2w ratio
    description: A myelin proxy.
    modality: structural MRI
    units: ratio
    source: Somebody et al. (2025)
    colormap: magma
    contrast: volume
    range: [0.5, 2.5]
    default: true
  - file: a_FA_DTI.nii.gz
"""


def test_the_maps_come_in_the_order_listed():
    maps = catalog.parse_index(INDEX)

    assert [info.file for info in maps] == ["b_T1wT2wRatio.nii.gz", "a_FA_DTI.nii.gz"]


def test_display_properties_are_checked_and_kept():
    first = catalog.parse_index(INDEX)[0]

    assert first.display == {
        "name": "T1w/T2w ratio",
        "colormap": "magma",
        "contrast": "volume",
        "range": (0.5, 2.5),
        "default": True,
    }


def test_an_entry_may_say_nothing_but_its_file():
    second = catalog.parse_index(INDEX)[1]

    assert second.display == {}
    assert second.description == ""


def test_the_tooltip_says_what_the_map_is():
    tip = catalog.parse_index(INDEX)[0].tooltip()

    assert tip.splitlines() == [
        "A myelin proxy.",
        "Modality: structural MRI",
        "Units: ratio",
        "Source: Somebody et al. (2025)",
        "b_T1wT2wRatio.nii.gz",
    ]


def test_without_text_the_tooltip_is_the_file_name():
    assert catalog.parse_index(INDEX)[1].tooltip() == "a_FA_DTI.nii.gz"


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("- a\n", "expected a mapping"),
        ("maps: []\n", "'version' must be"),
        ("version: 2\nmaps: []\n", "newer than this plugin"),
        ("version: 1\nmaps: x\n", "'maps' must be a list"),
        ("version: 1\nmaps:\n  - name: x\n", "map 1: 'file' must be"),
        ("version: 1\nmaps:\n  - file: d/x.nii\n", "map 1: 'file' must be"),
        ("version: 1\nmaps:\n  - file: x.nii\n    colour: red\n", "unknown colour"),
        ("version: 1\nmaps:\n  - file: x.nii\n    contrast: maybe\n", "contrast"),
        ("version: 1\nmaps:\n  - file: x.nii\n  - file: x.nii\n", "listed twice"),
        ("version: 1\nmaps: [\n", "not YAML"),
    ],
)
def test_a_bad_index_is_refused_with_its_place(text, message):
    with pytest.raises(ValueError, match=message) as raised:
        catalog.parse_index(text, "5m/index.yaml")

    assert str(raised.value).startswith("5m/index.yaml")
