# BIG5M

BIG5M relates group-average in vivo imaging maps from MRI and PET (the
pentamodal, or 5M, maps) to cortical histology from BigBrain. It compares the
two modalities area by area across the Julich-Brain atlas and tests the
relationship against a spatial null model.

BIG5M runs as a plugin of the [napari](https://napari.org) image viewer. The
package and the command are called `big5-napari`.

## What it provides

- A panel that loads a BigBrain histology map, a 5M map and a tissue mask from
  the EBRAINS Data Proxy, after signing in with an EBRAINS account.
- **View & Navigation**: orthogonal cuts through a volume, overlays, and
  navigation.
- **Atlas-guided analysis**
  - *Across atlas*: one point per area of a parcellation, with correlations
    whose p-values come from spatially autocorrelated surrogate maps.
  - *Within region of interest*: the voxel-by-voxel joint distribution of the
    two maps inside a region of interest.
- A NIfTI reader for `*.nii` and `*.nii.gz`.

## Installation

Step by step, including the security warnings of the unsigned installers,
the first start and access to the maps: see the
[installation guide](docs/installation_guide.md).

**Windows and macOS (Apple Silicon):** download the installer from the
[latest release](https://github.com/FZJ-INM1-BDA/big5m/releases/latest) and
run it. It brings its own Python; nothing else needs to be installed. The
installers are not signed yet, so Windows and macOS warn before opening them.

**Linux**, or any system with [uv](https://docs.astral.sh/uv/):

```bash
uv tool install --python 3.11 "big5-napari[siibra] @ git+https://github.com/FZJ-INM1-BDA/big5m@v0.1.0"
big5-napari
```

**For development:**

```bash
git clone https://github.com/FZJ-INM1-BDA/big5m.git
cd big5m
python3.11 -m venv .venv
source .venv/bin/activate
pip install -e ".[siibra,testing]"
```

## Run

```bash
big5-napari            # opens napari with the BIG5M panel docked
big5-napari scan.nii   # ... and loads files as layers
```

Equivalent without the entry point: `napari --with big5-napari`.

The maps are downloaded on first use and kept in `~/.cache/big5-napari`
(override with `$BIG5_CACHE_DIR`).

## Test

```bash
QT_QPA_PLATFORM=offscreen pytest -q
```

One viewer integration test needs a real OpenGL context and skips itself when
headless; run it with `QT_QPA_PLATFORM=cocoa`. Tests that reach a remote
service are marked `network` and deselected by default.

## Licence

Apache License 2.0, see [LICENSE](LICENSE) and [NOTICE](NOTICE). Third-party
assets are listed in
[big5_napari/resources/PROVENANCE.md](big5_napari/resources/PROVENANCE.md).
