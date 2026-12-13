"""Volume comparison statistics.

Pure numpy/scipy: no Qt, no napari, no plotting. Every entry point takes the
two intensity volumes plus a mask and returns a result object carrying both
the scalar figure of merit and the arrays a caller needs to plot it.
"""

from dataclasses import dataclass

import numpy as np
from scipy import stats

__all__ = [
    "CorrelationResult",
    "JointResult",
    "joint_histogram",
    "align_volumes",
    "reference_image",
    "OrthogonalViews",
    "correlation",
    "display_range",
    "mask_centre",
    "nice_length",
    "format_length",
    "outline_labels",
    "same_grid",
    "world_box",
    "region_table",
    "boxes_overlap",
    "voxel_volume",
    "masked_values",
    "orthogonal_views",
]


@dataclass(frozen=True)
class CorrelationResult:
    """Pearson correlation of the masked voxels.

    Attributes
    ----------
    r, p : float
        Pearson coefficient and its two-sided p-value.
    rho, rho_p : float
        Spearman coefficient and its p-value. It ranks the values instead
        of taking them at face value, so it survives a monotone but
        non-linear relation, which is what histology and an MR parameter
        are likely to have. A large gap between ``r`` and ``rho`` is itself
        the finding.
    a, b : numpy.ndarray
        The masked voxel values the coefficients were computed from.
    """

    r: float
    p: float
    rho: float
    rho_p: float
    a: np.ndarray
    b: np.ndarray


@dataclass(frozen=True)
class JointResult:
    """Joint distribution of the two volumes over the masked voxels.

    Attributes
    ----------
    histogram : numpy.ndarray
        Voxel counts, first axis ``a``, second axis ``b``.
    edges_a, edges_b : numpy.ndarray
        Bin edges of the two axes.
    mutual_information : float
        Shared information in bits. Zero when the volumes are independent.
    normalized : float
        Symmetric uncertainty ``2 I / (H_a + H_b)`` in ``[0, 1]``. Unlike
        the raw figure it does not grow with the volumes' own entropy, so
        it can be compared between regions.
    bins : int
        Bins per axis. Mutual information grows with this number, so a
        value is only meaningful alongside it.
    """

    histogram: np.ndarray
    edges_a: np.ndarray
    edges_b: np.ndarray
    mutual_information: float
    normalized: float
    bins: int


NICE_STEPS = (1.0, 2.0, 5.0)
"""Lengths a scale bar is allowed to take, within each decade.

The 1-2-5 sequence is what axis ticks, map scale bars and napari's own
overlay all use: three steps per decade, each a round number in any unit
anyone reads.
"""


def nice_length(span: float, fraction: float = 0.25) -> tuple[float, str]:
    """A round length for a scale bar across a view this wide.

    Aims for a fraction of the view and then takes the nearest 1-2-5
    value on a logarithmic scale, rather than the largest one that fits.
    Rounding down alone can leave a bar two and a half times shorter than
    intended - a hair's width on screen - which is the usual complaint
    about scale bars that shrink to nothing.

    Parameters
    ----------
    span : float
        Width of the view in millimetres.
    fraction : float, optional
        How much of it the bar should aim to cover.

    Returns
    -------
    tuple of (float, str)
        Length in millimetres, and how to write it.

    Raises
    ------
    ValueError
        If the view has no width.
    """
    if span <= 0:
        raise ValueError("A scale bar needs a view with a width.")
    desired = span * fraction
    decade = 10.0 ** np.floor(np.log10(desired))
    candidates = [
        step * decade * scale
        for scale in (0.01, 0.1, 1.0, 10.0, 100.0)
        for step in NICE_STEPS
    ]
    # Never wider than the view: a bar that runs off the picture tells
    # nobody anything.
    usable = [value for value in candidates if value <= span] or [min(candidates)]
    best = min(usable, key=lambda value: abs(np.log10(value) - np.log10(desired)))
    return best, format_length(best)


def format_length(millimetres: float) -> str:
    """Write a length the way someone would say it."""
    if millimetres >= 10:
        return f"{millimetres / 10:g} cm"
    if millimetres >= 1:
        return f"{millimetres:g} mm"
    return f"{millimetres * 1000:g} um"


def display_range(
    data: np.ndarray, lower: float = 1.0, upper: float = 99.5
) -> tuple[float, float]:
    """Contrast limits from percentiles of the non-zero voxels.

    napari's default spans the full range, which washes out a volume whose
    values sit near zero: an FA map peaks at 0.86 with a median of 0.2, so
    the interesting contrast lives in a fraction of the scale.

    Parameters
    ----------
    data : numpy.ndarray
        Voxel data.
    lower, upper : float, optional
        Percentiles bounding the displayed range.

    Returns
    -------
    tuple of float
        Strictly increasing limits, falling back to the full range when the
        percentiles coincide.
    """
    values = data[np.isfinite(data) & (data != 0)]
    if values.size == 0:
        return (0.0, 1.0)
    low, high = np.percentile(values, [lower, upper])
    if not high > low:
        low, high = float(values.min()), float(values.max())
    if not high > low:
        return (float(low), float(low) + 1.0)
    return (float(low), float(high))


def _validate(a: np.ndarray, b: np.ndarray, mask: np.ndarray) -> None:
    """Raise if the three volumes are not voxel-aligned.

    Only the shapes are compared here, because by this point the arrays have
    lost their geometry. :func:`align_volumes` is what guarantees that equal
    shapes also mean equal world positions.

    Raises
    ------
    ValueError
        If the shapes differ.
    """
    if a.shape != b.shape or a.shape != mask.shape:
        raise ValueError("Layer shapes do not match.")


def voxel_volume(image) -> float:
    """Volume of one voxel in mm³."""
    return float(abs(np.linalg.det(image.affine[:3, :3])))


def same_grid(first, second, tolerance: float = 1e-3) -> bool:
    """Whether two images share shape and world placement."""
    return first.shape == second.shape and bool(
        np.allclose(first.affine, second.affine, atol=tolerance)
    )


def world_box(shape, affine) -> tuple[np.ndarray, np.ndarray]:
    """Corner-to-corner extent of a volume in world coordinates.

    All eight corners are mapped, not two: an affine with off-diagonal
    terms turns the box, and the first and last voxel are then not its
    extremes.

    Parameters
    ----------
    shape : sequence of int
        Volume shape; only the first three axes are used.
    affine : numpy.ndarray
        4x4 voxel-to-world matrix.

    Returns
    -------
    tuple of numpy.ndarray
        Lowest and highest world coordinate along each axis.
    """
    extent = np.asarray(shape[:3]) - 1
    corners = np.array(
        [
            [i, j, k, 1]
            for i in (0, extent[0])
            for j in (0, extent[1])
            for k in (0, extent[2])
        ],
        dtype=float,
    )
    world = (np.asarray(affine) @ corners.T).T[:, :3]
    return world.min(axis=0), world.max(axis=0)


def boxes_overlap(first, second) -> float:
    """How much of the smaller box lies inside the larger one.

    Shared geometry is not shared voxels. Two volumes of the same brain
    differ in resolution and field of view and still line up perfectly,
    so comparing their matrices answers the wrong question. Comparing
    where they sit in the world answers the right one.

    Parameters
    ----------
    first, second : tuple of numpy.ndarray
        Boxes as returned by :func:`world_box`.

    Returns
    -------
    float
        ``1.0`` when the smaller box is contained in the larger, ``0.0``
        when they are disjoint. Zero as well if either box is flat, which
        a single-slice volume would be.
    """
    low = np.maximum(first[0], second[0])
    high = np.minimum(first[1], second[1])
    shared = float(np.prod(np.clip(high - low, 0.0, None)))
    volumes = [float(np.prod(box[1] - box[0])) for box in (first, second)]
    smaller = min(volumes)
    return shared / smaller if smaller > 0 else 0.0


def reference_image(images):
    """The grid the others are put on: the coarsest of them.

    Named rather than inlined because a caller that wants to map a voxel
    of the aligned arrays back to the world needs this image's affine,
    and guessing it a second time is how the two drift apart.

    Parameters
    ----------
    images : sequence of nibabel.Nifti1Image
        Volumes about to be aligned.

    Returns
    -------
    nibabel.Nifti1Image
        The one with the largest voxels.
    """
    return max(images, key=voxel_volume)


def region_table(
    labels: np.ndarray,
    first: np.ndarray,
    second: np.ndarray,
    minimum: int = 100,
) -> tuple:
    """Average two volumes within each labelled region.

    One point per region rather than per voxel. Voxels inside a region
    are not independent of each other - they are the same tissue seen
    several times - while regions are, near enough, so a coefficient
    over regions is a coefficient over something like a sample.

    Parameters
    ----------
    labels : numpy.ndarray
        Integer labels; zero is nothing.
    first, second : numpy.ndarray
        Volumes of the same shape. NaN marks a voxel without a value;
        it counts in neither average nor in the voxel count.
    minimum : int, optional
        Regions with fewer voxels than this are left out: an average
        over a handful of voxels is noise wearing a region's name.

    Returns
    -------
    tuple of numpy.ndarray
        Labels kept, mean of ``first``, mean of ``second``, voxel count.

    Raises
    ------
    ValueError
        If the shapes differ, or nothing is left.
    """
    _validate(first, second, labels)
    flat = np.asarray(labels).ravel().astype(np.int64)
    values = (np.asarray(first).ravel(), np.asarray(second).ravel())
    # NaN is "no value here": such a voxel counts for neither volume.
    valid = np.isfinite(values[0]) & np.isfinite(values[1])
    flat = np.where(valid, flat, 0)
    values = tuple(np.where(valid, value, 0.0) for value in values)

    size = int(flat.max()) + 1
    counts = np.bincount(flat, minlength=size)
    sums = [np.bincount(flat, weights=value, minlength=size) for value in values]

    found = np.flatnonzero(counts >= minimum)
    found = found[found > 0]
    if found.size < 2:
        raise ValueError(
            f"Fewer than two regions have {minimum} voxels to average over."
        )
    return (
        found,
        sums[0][found] / counts[found],
        sums[1][found] / counts[found],
        counts[found],
    )


def align_volumes(images, nearest=()) -> tuple:
    """Put every volume on the coarsest grid among them.

    The analyses compare voxel by voxel, which only means anything if the
    same index refers to the same place in all volumes. Comparing shapes
    does not establish that: two volumes can share a shape and sit 50 mm
    apart.

    The coarsest grid is chosen deliberately. Resampling a 1 mm map onto a
    0.5 mm grid yields eight times the voxels and no further information,
    which would inflate every sample size and shrink every p-value without
    anything having been measured.

    Parameters
    ----------
    images : sequence of nibabel.Nifti1Image
        Volumes to align.
    nearest : sequence of int, optional
        Indices to resample nearest-neighbour instead of linearly. Masks
        belong here; interpolating them smears their edges.

    Returns
    -------
    tuple of numpy.ndarray
        The aligned data, all on the same grid.
    """
    from nilearn.image import resample_to_img

    reference = reference_image(images)
    out = []
    for index, image in enumerate(images):
        if same_grid(image, reference):
            out.append(np.asarray(image.dataobj))
            continue
        interpolation = "nearest" if index in nearest else "continuous"
        resampled = resample_to_img(
            image, reference, interpolation=interpolation, force_resample=True
        )
        out.append(np.asarray(resampled.dataobj))
    return tuple(out)


def masked_values(
    a: np.ndarray, b: np.ndarray, mask: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Return the voxels of ``a`` and ``b`` selected by ``mask``.

    A voxel that is NaN in either volume has no value there and is left
    out, so a map defined only on the cortical ribbon can be compared.

    Parameters
    ----------
    a, b : numpy.ndarray
        Intensity volumes of identical shape.
    mask : numpy.ndarray
        Volume of the same shape; non-zero marks the voxels to keep.

    Returns
    -------
    tuple of numpy.ndarray
        The selected values of ``a`` and ``b``, flattened.

    Raises
    ------
    ValueError
        If the shapes differ, or the mask selects nothing.
    """
    _validate(a, b, mask)
    a, b = np.asarray(a).flatten(), np.asarray(b).flatten()
    # NaN is "no value here": a voxel needs a value in both to be compared.
    selection = np.asarray(mask).flatten().astype(bool)
    selection &= np.isfinite(a) & np.isfinite(b)
    if not selection.any():
        raise ValueError("Mask has no voxels with a value in both volumes.")
    return a[selection], b[selection]


def correlation(a: np.ndarray, b: np.ndarray, mask: np.ndarray) -> CorrelationResult:
    """Correlate ``a`` and ``b`` over the masked voxels.

    Parameters
    ----------
    a, b : numpy.ndarray
        Intensity volumes of identical shape.
    mask : numpy.ndarray
        Volume of the same shape; non-zero marks the voxels to keep.

    Returns
    -------
    CorrelationResult

    Raises
    ------
    ValueError
        If the shapes differ, or the mask selects nothing.
    """
    masked_a, masked_b = masked_values(a, b, mask)
    r, p = stats.pearsonr(masked_a, masked_b)
    rho, rho_p = stats.spearmanr(masked_a, masked_b)
    return CorrelationResult(
        r=float(r),
        p=float(p),
        rho=float(rho),
        rho_p=float(rho_p),
        a=masked_a,
        b=masked_b,
    )


def joint_histogram(
    a: np.ndarray, b: np.ndarray, mask: np.ndarray, bins: int = 64
) -> JointResult:
    """Bin the masked voxels of ``a`` and ``b`` jointly and score the result.

    Mutual information asks how much knowing one volume says about the
    other. It does not assume the relation is linear, or even that it has a
    direction, which is what a correlation coefficient assumes and what
    histology and an MR parameter have no reason to obey.

    Parameters
    ----------
    a, b : numpy.ndarray
        Intensity volumes of identical shape.
    mask : numpy.ndarray
        Volume of the same shape; non-zero marks the voxels to keep.
    bins : int, optional
        Bins per axis. Too few hide structure, too many spread the voxels
        so thin that noise alone looks informative.

    Returns
    -------
    JointResult

    Raises
    ------
    ValueError
        If the shapes differ, or the mask selects nothing.
    """
    masked_a, masked_b = masked_values(a, b, mask)
    counts, edges_a, edges_b = np.histogram2d(masked_a, masked_b, bins=bins)

    joint = counts / counts.sum()
    marginal_a = joint.sum(axis=1)
    marginal_b = joint.sum(axis=0)

    # Only the occupied cells contribute; empty ones would be 0 * log 0.
    occupied = joint > 0
    outer = marginal_a[:, None] * marginal_b[None, :]
    information = float(
        np.sum(joint[occupied] * np.log2(joint[occupied] / outer[occupied]))
    )
    total = _entropy(marginal_a) + _entropy(marginal_b)
    normalized = float(2 * information / total) if total > 0 else 0.0

    return JointResult(
        histogram=counts,
        edges_a=edges_a,
        edges_b=edges_b,
        mutual_information=information,
        normalized=normalized,
        bins=bins,
    )


def _entropy(probabilities: np.ndarray) -> float:
    """Shannon entropy of a discrete distribution, in bits."""
    occupied = probabilities > 0
    return float(-np.sum(probabilities[occupied] * np.log2(probabilities[occupied])))


@dataclass(frozen=True)
class OrthogonalViews:
    """Three canonical slices through a volume, plus the mask's outline.

    Attributes
    ----------
    planes : dict
        Maps "axial", "coronal" and "sagittal" to 2D arrays, already
        oriented for display: rows run bottom-to-top, columns left-to-right.
    outlines : dict
        The mask on the same planes, same orientation.
    index : tuple of int
        Voxel the slices pass through.
    """

    planes: dict
    outlines: dict
    index: tuple


def outline_labels(mask: np.ndarray) -> np.ndarray:
    """Label a mask as 1 inside and 2 on its boundary.

    Lets a single labels layer show the region as what it is - a filled
    area - while still marking its border, by giving the two labels
    different opacities. Drawing only the border loses the region; drawing
    only the fill loses the edge against the stain underneath.

    Parameters
    ----------
    mask : numpy.ndarray
        Non-zero marks the region.

    Returns
    -------
    numpy.ndarray
        uint8 array: 0 outside, 1 inside, 2 on the boundary.
    """
    from scipy.ndimage import binary_erosion

    inside = np.asarray(mask) > 0
    if not inside.any():
        return np.zeros(inside.shape, dtype=np.uint8)
    eroded = binary_erosion(inside, iterations=1, border_value=0)
    labels = inside.astype(np.uint8)
    labels[inside & ~eroded] = 2
    return labels


def mask_centre(mask: np.ndarray) -> tuple:
    """A voxel inside the mask, near the middle of it.

    The per-axis median, snapped to the nearest voxel that is actually
    marked. Neither the centre of mass nor the middle of the bounding box
    need lie in the region at all: a curved structure like CA2 wraps
    around its own centre, and a view aimed there shows the tissue beside
    it. The median is already more robust than the mean, and snapping
    makes the answer a point of the region by construction.

    Parameters
    ----------
    mask : numpy.ndarray
        Non-zero marks the region.

    Returns
    -------
    tuple of int
        Voxel index, the middle of the volume if nothing is marked.
    """
    selection = np.asarray(mask) > 0
    if not selection.any():
        return tuple(size // 2 for size in selection.shape)
    coordinates = np.argwhere(selection)
    median = np.median(coordinates, axis=0)
    nearest = int(np.argmin(np.square(coordinates - median).sum(axis=1)))
    return tuple(int(value) for value in coordinates[nearest])


def orthogonal_views(
    volume: np.ndarray, mask: np.ndarray, index: tuple | None = None
) -> OrthogonalViews:
    """Cut axial, coronal and sagittal planes in radiological convention.

    The data is assumed canonical (RAS), as every source returns it: axis 0
    runs left to right, axis 1 posterior to anterior, axis 2 inferior to
    superior. Each plane is transposed so that rows map to the vertical axis
    of the display, to be drawn with ``origin="lower"``.

    Parameters
    ----------
    volume : numpy.ndarray
        The volume to slice.
    mask : numpy.ndarray
        Mask of the same shape, used to place the cut and drawn as outline.
    index : tuple of int, optional
        Voxel to cut through; by default the mask's centre of mass.

    Returns
    -------
    OrthogonalViews

    Raises
    ------
    ValueError
        If the shapes differ.
    """
    _validate(volume, mask, mask)
    if index is None:
        index = mask_centre(mask)
    i, j, k = (
        int(np.clip(v, 0, s - 1)) for v, s in zip(index, volume.shape, strict=True)
    )

    def cut(data):
        return {
            "sagittal": data[i, :, :].T,
            "coronal": data[:, j, :].T,
            "axial": data[:, :, k].T,
        }

    return OrthogonalViews(planes=cut(volume), outlines=cut(mask), index=(i, j, k))
