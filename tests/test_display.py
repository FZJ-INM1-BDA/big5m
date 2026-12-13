"""Display rules: matching, cascading, names."""

import pytest

from big5_napari import display


def _write(tmp_path, text):
    path = tmp_path / "display.yaml"
    path.write_text(text)
    return path


def test_roman_numerals():
    assert [display.roman(n) for n in (1, 4, 6, 9, 14, 40)] == [
        "I",
        "IV",
        "VI",
        "IX",
        "XIV",
        "XL",
    ]


def test_each_property_comes_from_the_first_rule_that_sets_it(tmp_path):
    rules = display.load_rules(
        _write(
            tmp_path,
            """
role:
  - match: 'special'
    name: Special
  - match: 'spec'
    name: Never
    colormap: viridis
  - match: ''
    colormap: gray
    contrast: slice
""",
        )
    )

    shown = display.resolve(rules, "role", "a_special_file.nii.gz")

    assert shown == display.Display(
        name="Special", colormap="viridis", contrast="slice"
    )


def test_named_groups_fill_the_name(tmp_path):
    rules = display.load_rules(
        _write(
            tmp_path,
            """
role:
  - match: 'layer(?P<layer>\\d)-(?P<what>[a-z]+)_'
    name: Layer {layer:roman} {what}
""",
        )
    )

    assert display.resolve(rules, "role", "x_layer4-fraction_1mm").name == (
        "Layer IV fraction"
    )


def test_nothing_matching_keeps_the_defaults(tmp_path):
    rules = display.load_rules(_write(tmp_path, "role:\n  - match: 'x'\n    name: X\n"))

    assert display.resolve(rules, "role", "y") == display.Display()
    assert display.resolve(rules, "other", "x") == display.Display()


def test_a_range_is_read_as_numbers(tmp_path):
    rules = display.load_rules(
        _write(tmp_path, "role:\n  - match: ''\n    range: [0, 0.25]\n")
    )

    assert display.resolve(rules, "role", "x").range == (0.0, 0.25)


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("role:\n  - match: ''\n    colour: red\n", "unknown colour"),
        ("role:\n  - match: '('\n", "bad pattern"),
        ("role:\n  - match: ''\n    contrast: maybe\n", "contrast must be"),
        ("role:\n  - match: ''\n    range: [1, 0]\n", "range must rise"),
        ("role:\n  - match: ''\n    default: yes please\n", "default must be"),
    ],
)
def test_a_bad_rule_is_refused_with_its_place(tmp_path, text, message):
    with pytest.raises(ValueError, match=message) as raised:
        display.load_rules(_write(tmp_path, text))

    assert "role rule 1" in str(raised.value)


class TestShippedRules:
    """The names and looks the plugin actually uses."""

    @pytest.fixture(scope="class")
    def rules(self):
        return display.load_rules()

    @pytest.mark.parametrize(
        ("file_name", "name", "colormap", "contrast"),
        [
            ("bigbrain_0p34mm", "BigBrain 0.34 mm", "gray_r", "slice"),
            (
                "bigbrain-layers_thickness-total_1mm",
                "Cortical thickness (mm)",
                "magma",
                "volume",
            ),
            (
                "bigbrain-layers_layer3-thickness_1mm",
                "Layer III thickness (mm)",
                "magma",
                "volume",
            ),
            (
                "bigbrain-layers_layer6-fraction_1mm",
                "Layer VI fraction",
                "magma",
                "volume",
            ),
            ("something", None, "gray_r", "slice"),
        ],
    )
    def test_histology(self, rules, file_name, name, colormap, contrast):
        full = f"{file_name}_space-ICBM2009asym.nii.gz"
        shown = display.resolve(rules, "histology", full)

        assert (shown.name, shown.colormap, shown.contrast) == (
            name,
            colormap,
            contrast,
        )

    @pytest.mark.parametrize(
        ("file_name", "name"),
        [
            ("5M_Atlas_space-ICBM2009asym_res-1_FA_DTI.nii.gz", "FA (DTI)"),
            ("5M_Atlas_space-ICBM2009asym_res-1_NDI_NODDI.nii.gz", "NDI (NODDI)"),
            ("5M_Atlas_space-ICBM2009asym_res-1_T1wT2wRatio.nii.gz", "T1w/T2w ratio"),
            ("5M_Atlas_space-ICBM2009asym_res-1_CBF.nii.gz", "CBF"),
            ("FA.nii.gz", "Fractional anisotropy (FA)"),
            ("T1w_T2w_ratio.nii.gz", "T1w/T2w ratio (myelin)"),
            ("fALFF.nii.gz", "Low-frequency fluctuations (fALFF)"),
            ("Ki_MNI.nii.gz", "PET Ki, net influx"),
            ("K1_MNI.nii.gz", "PET K1, tracer delivery"),
            ("other.nii.gz", None),
        ],
    )
    def test_5m(self, rules, file_name, name):
        shown = display.resolve(rules, "5m", file_name)

        assert shown.name == name
        assert shown.colormap == "magma"


@pytest.mark.parametrize(
    ("role", "file_name", "default"),
    [
        ("histology", "bigbrain_0p68mm_space-ICBM2009asym.nii.gz", True),
        ("histology", "bigbrain-layers_layer1-fraction_1mm.nii.gz", False),
        ("5m", "5M_Atlas_space-ICBM2009asym_res-1_T1wT2wRatio.nii.gz", True),
        ("5m", "5M_Atlas_space-ICBM2009asym_res-1_FA_DTI.nii.gz", False),
        ("5m", "T1w_T2w_ratio.nii.gz", True),
        ("5m", "FA.nii.gz", False),
    ],
)
def test_the_shipped_defaults(role, file_name, default):
    """BigBrain staining and T1w/T2w are what a session starts on, under
    the names in the bucket now and those the warp tool writes."""
    shown = display.resolve(display.load_rules(), role, file_name)

    assert shown.default is default
