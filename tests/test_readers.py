"""Reader behaviour on synthetic volumes."""

from os.path import basename

import nibabel as nib
import numpy as np
import pytest

from big5_napari import readers


@pytest.mark.parametrize("name", ["volume.nii", "volume.nii.gz"])
def test_nifti_reader_accepts_both_suffixes(write_nifti, volumes, name):
    path = write_nifti(volumes[0], name)
    assert readers.get_nifti_reader(path) is readers.nifti_file_reader


@pytest.mark.parametrize("path", ["mesh.ply", "volume.mgz", "notes.txt"])
def test_nifti_reader_rejects_other_suffixes(path):
    assert readers.get_nifti_reader(path) is None


def test_nifti_reader_returns_data_and_affine(write_nifti, volumes, affine):
    path = write_nifti(volumes[0], "volume.nii.gz")
    ((data, properties),) = readers.nifti_file_reader(path)

    assert data.shape == volumes[0].shape
    np.testing.assert_allclose(data, volumes[0], rtol=1e-6)
    np.testing.assert_allclose(properties["affine"], affine)
    assert properties["name"] == basename(path)
    assert properties["colormap"] == "turbo"


def test_nifti_reader_moves_4d_volume_axis_first(tmp_path, affine, rng):
    data = rng.normal(size=(4, 5, 6, 3)).astype(np.float32)
    path = tmp_path / "timeseries.nii.gz"
    nib.save(nib.Nifti1Image(data, affine), path)

    ((out, _),) = readers.nifti_file_reader(str(path))

    assert out.shape == (3, 4, 5, 6)
    np.testing.assert_allclose(out, np.transpose(data, (3, 0, 1, 2)), rtol=1e-6)


def test_nifti_reader_says_millimetres(write_nifti, volumes):
    path = write_nifti(volumes[0])

    ((_, properties),) = readers.nifti_file_reader(path)

    assert properties["units"] == ("mm", "mm", "mm")
