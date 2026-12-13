"""napari readers for NIfTI volumes."""

from collections.abc import Callable, Sequence
from os.path import basename

import nibabel as nib
import numpy as np
from napari.types import LayerData

PathLike = str
PathOrPaths = PathLike | Sequence[PathLike]
ReaderFunction = Callable[[PathOrPaths], list[LayerData]]


def get_nifti_reader(path: PathOrPaths) -> ReaderFunction | None:
    """Return the NIfTI reader if ``path`` looks like a NIfTI file."""
    if isinstance(path, str) and path.endswith((".nii", ".nii.gz")):
        return nifti_file_reader
    return None


def nifti_file_reader(path: PathOrPaths) -> list[LayerData]:
    """Read a NIfTI volume into a single napari image layer.

    A 4D volume is transposed so that its volume axis comes first, which is
    the axis napari steps through.
    """
    nimg = nib.load(path)
    properties = {
        "name": basename(path),
        "affine": nimg.affine,
        "colormap": "turbo",
    }
    data = nimg.get_fdata()
    # NIfTI affines are in millimetres. Saying so keeps a file opened from
    # the menu consistent with the plugin's own layers, which would
    # otherwise lose the scale bar to "inconsistent units".
    if data.ndim == 4:
        properties["units"] = ("pixel", "mm", "mm", "mm")
        return [(np.transpose(data, (3, 0, 1, 2)), properties)]
    properties["units"] = ("mm", "mm", "mm")
    return [(data, properties)]
