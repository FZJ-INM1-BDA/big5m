"""Spatial null models for correlations across brain areas.

A coefficient over areas treats them as exchangeable, which they are not:
neighbouring areas resemble each other in most maps, so two smooth maps
correlate by chance more often than a textbook p-value admits. The tests
here keep that spatial structure in the null hypothesis.

Two independent routes, so that each checks the other:

- :func:`surrogates` - maps with the same values and the same spatial
  autocorrelation (variogram) as the original, after Burt et al. (2020),
  NeuroImage 220:117038. The p-value is the share of surrogates that
  correlate at least as strongly.
- :func:`effective_sample_size` - Dutilleul's (1993, Biometrics 49:305)
  modified t-test, which shrinks the sample size by the autocorrelation the
  two maps share and keeps the textbook F-test otherwise.

Pure numpy/scipy, no Qt, no napari. Areas enter as one value each plus a
matrix of distances between them.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats
from scipy.spatial.distance import cdist

__all__ = [
    "LEFT",
    "RIGHT",
    "SpatialTest",
    "area_centroids",
    "centroid_distances",
    "effective_sample_size",
    "sides_from_midline",
    "spatial_test",
    "surrogates",
]

LEFT, RIGHT = 1, 2
"""Values of a hemisphere volume: which side a voxel belongs to."""

DELTAS = np.linspace(0.1, 0.9, 9)
"""Neighbourhood sizes tried for smoothing, as a fraction of all areas."""
VARIOGRAM_PERCENTILE = 25
"""Variograms are fitted up to this percentile of pairwise distances, where
spatial structure lives; beyond it the estimate is dominated by few pairs."""
VARIOGRAM_BINS = 25
DISTANCE_CLASSES = 10
"""Equal-count distance classes for Dutilleul's covariance estimate."""


@dataclass(frozen=True)
class SpatialTest:
    """A correlation over areas with spatially aware p-values.

    Attributes
    ----------
    r, rho : float
        Pearson and Spearman coefficient.
    p_naive : float
        Spearman p-value treating areas as independent.
    p_surrogate : float
        Share of variogram-matched surrogates with ``|rho|`` at least as
        large, counting the observed map as one of them.
    p_dutilleul : float
        Spearman p-value with Dutilleul's effective sample size.
    effective_n : float
        That effective sample size; the number of areas if there were no
        shared autocorrelation.
    n : int
        Number of areas.
    n_surrogates : int
        Number of surrogate maps drawn.
    """

    r: float
    rho: float
    p_naive: float
    p_surrogate: float
    p_dutilleul: float
    effective_n: float
    n: int
    n_surrogates: int


def sides_from_midline(shape: tuple, affine: np.ndarray) -> np.ndarray:
    """Hemisphere of every voxel by the sign of its world x coordinate.

    A fallback for parcellations without separate hemisphere maps. For
    Julich-Brain it misplaces about 0.2 % of the voxels, mostly where the
    occipital pole crosses the midline.

    Parameters
    ----------
    shape : tuple
        Volume shape.
    affine : numpy.ndarray
        Voxel-to-world matrix.

    Returns
    -------
    numpy.ndarray
        :data:`LEFT` where x < 0, :data:`RIGHT` elsewhere.
    """
    i = np.arange(shape[0])
    x = affine[0, 0] * i[:, None, None] + affine[0, 3]
    if affine[0, 1] or affine[0, 2]:
        j, k = np.arange(shape[1]), np.arange(shape[2])
        x = x + affine[0, 1] * j[None, :, None] + affine[0, 2] * k[None, None, :]
    x = np.broadcast_to(x, shape)
    return np.where(x < 0, LEFT, RIGHT).astype(np.uint8)


def area_centroids(
    labels: np.ndarray, affine: np.ndarray, found: np.ndarray
) -> np.ndarray:
    """World coordinates of the centre of mass of each area.

    Parameters
    ----------
    labels : numpy.ndarray
        Integer label volume, zero for nothing.
    affine : numpy.ndarray
        Voxel-to-world matrix.
    found : numpy.ndarray
        The labels to report, in this order.

    Returns
    -------
    numpy.ndarray
        ``(len(found), 3)`` in mm; NaN for a label with no voxel.
    """
    flat = np.asarray(labels).ravel().astype(np.int64)
    size = max(int(flat.max()), int(np.max(found))) + 1
    counts = np.bincount(flat, minlength=size).astype(float)
    grid = np.indices(np.shape(labels)).reshape(3, -1)
    sums = np.stack([np.bincount(flat, weights=g, minlength=size) for g in grid])
    with np.errstate(invalid="ignore", divide="ignore"):
        voxel = (sums / counts)[:, found].T
    return voxel @ affine[:3, :3].T + affine[:3, 3]


def centroid_distances(*centroid_sets: np.ndarray) -> np.ndarray:
    """Distances between areas, averaged over hemispheres.

    Each argument holds the centroids of the same areas in one hemisphere,
    NaN where an area is missing there. Distances are taken within a
    hemisphere - between hemispheres they would say nothing about how alike
    two areas are - and averaged where a pair exists on more than one side.
    A pair that never shares a side is measured after folding both onto
    one hemisphere (x -> |x|).

    Returns
    -------
    numpy.ndarray
        Symmetric ``(n, n)`` matrix in mm.
    """
    stacked = np.stack([cdist(c, c) for c in centroid_sets])
    present = ~np.isnan(stacked)
    count = present.sum(axis=0)
    within = np.where(present, stacked, 0).sum(axis=0) / np.maximum(count, 1)
    if count.all():
        return within

    folded = np.stack(centroid_sets).copy()
    folded[..., 0] = np.abs(folded[..., 0])
    exists = ~np.isnan(folded[..., 0])
    centre = (
        np.where(exists[..., None], folded, 0).sum(axis=0)
        / exists.sum(axis=0).clip(min=1)[:, None]
    )
    return np.where(count > 0, within, cdist(centre, centre))


def _variogram_weights(distances: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Pairs within reach and the kernel that bins their half-squared
    differences into a smoothed variogram."""
    upper = np.triu_indices(len(distances), k=1)
    pair_distance = distances[upper]
    reach = np.percentile(pair_distance, VARIOGRAM_PERCENTILE)
    keep = pair_distance <= reach
    pairs = (upper[0][keep], upper[1][keep])
    centres = np.linspace(pair_distance[keep].min(), reach, VARIOGRAM_BINS)
    # All pairs at one distance (a toy layout): any width gives a flat kernel.
    bandwidth = 3 * (centres[1] - centres[0]) or 1.0
    kernel = np.exp(
        -0.5
        * (2.68 * (pair_distance[keep][None, :] - centres[:, None]) / bandwidth) ** 2
    )
    return pairs, kernel / kernel.sum(axis=1, keepdims=True)


def _variogram(values: np.ndarray, pairs, kernel: np.ndarray) -> np.ndarray:
    """Smoothed variogram of each row of ``values``."""
    half_squared = 0.5 * (values[..., pairs[0]] - values[..., pairs[1]]) ** 2
    return half_squared @ kernel.T


def surrogates(
    values: np.ndarray,
    distances: np.ndarray,
    n_surrogates: int = 1000,
    seed: int = 0,
) -> np.ndarray:
    """Random maps with the spatial autocorrelation of ``values``.

    Burt et al. (2020): permute the values, smooth them over the
    ``delta``-nearest areas with an exponential kernel, and rescale so that
    the variogram matches the original's; keep the ``delta`` that matches
    best. The result is then rank-matched to the original values, so every
    surrogate has exactly the original distribution.

    Parameters
    ----------
    values : numpy.ndarray
        One value per area.
    distances : numpy.ndarray
        ``(n, n)`` distances between areas.
    n_surrogates : int, optional
        How many maps to draw.
    seed : int, optional
        Random seed; fixed by default so that a panel shows the same
        p-value every time it is drawn.

    Returns
    -------
    numpy.ndarray
        ``(n_surrogates, n)``.
    """
    values = np.asarray(values, dtype=float)
    n = len(values)
    rng = np.random.default_rng(seed)
    pairs, kernel = _variogram_weights(distances)
    target = _variogram(values, pairs, kernel)

    order = np.argsort(distances, axis=1)
    permuted = np.stack([rng.permutation(values) for _ in range(n_surrogates)])

    best_error = np.full(n_surrogates, np.inf)
    best = np.zeros_like(permuted)
    for delta in DELTAS:
        k = max(2, int(round(delta * n)))
        neighbours = order[:, :k]
        near = np.take_along_axis(distances, neighbours, axis=1)
        weights = np.exp(-near / near[:, -1:].clip(min=1e-12))
        weights /= weights.sum(axis=1, keepdims=True)
        smoothed = (permuted[:, neighbours] * weights).sum(axis=2)

        observed = _variogram(smoothed, pairs, kernel)
        mean_o = observed.mean(axis=1, keepdims=True)
        slope = ((observed - mean_o) * (target - target.mean())).sum(axis=1) / (
            ((observed - mean_o) ** 2).sum(axis=1).clip(min=1e-30)
        )
        intercept = target.mean() - slope * mean_o[:, 0]
        error = ((target - (intercept[:, None] + slope[:, None] * observed)) ** 2).sum(
            axis=1
        )

        noise = rng.standard_normal(permuted.shape)
        candidate = (
            np.sqrt(np.abs(slope))[:, None] * smoothed
            + np.sqrt(np.abs(intercept))[:, None] * noise
        )
        better = error < best_error
        best[better] = candidate[better]
        best_error[better] = error[better]

    ranks = np.argsort(np.argsort(best, axis=1), axis=1)
    return np.sort(values)[ranks]


def effective_sample_size(x: np.ndarray, y: np.ndarray, distances: np.ndarray) -> float:
    """Dutilleul's effective number of independent areas.

    The covariance of each map is estimated per distance class, as the
    mean cross-product of centred values over the pairs in that class, and

        n_eff = 1 + tr(B Sx) tr(B Sy) / tr(B Sx B Sy),   B = I - 11'/n,

    which is ``n`` when neither map is autocorrelated.

    Returns
    -------
    float
        Clipped to ``[3, n]``.
    """
    n = len(x)
    upper = np.triu_indices(n, k=1)
    edges = np.quantile(distances[upper], np.linspace(0, 1, DISTANCE_CLASSES + 1))
    classes = np.clip(np.searchsorted(edges, distances, side="right") - 1, 0, None)
    classes = np.minimum(classes, DISTANCE_CLASSES - 1)

    centring = np.eye(n) - 1.0 / n
    traces = []
    for values in (x, y):
        centred = np.asarray(values, dtype=float) - np.mean(values)
        product = np.outer(centred, centred)
        per_class = np.bincount(
            classes[upper], weights=product[upper], minlength=DISTANCE_CLASSES
        ) / np.bincount(classes[upper], minlength=DISTANCE_CLASSES).clip(min=1)
        covariance = per_class[classes]
        np.fill_diagonal(covariance, centred.var())
        traces.append(centring @ covariance @ centring)
    bx, by = traces
    denominator = np.trace(bx @ by)
    if denominator <= 0:
        return float(n)
    return float(np.clip(1 + np.trace(bx) * np.trace(by) / denominator, 3, n))


def spatial_test(
    x: np.ndarray,
    y: np.ndarray,
    distances: np.ndarray,
    n_surrogates: int = 1000,
    seed: int = 0,
) -> SpatialTest:
    """Correlate two maps over areas, with spatially aware p-values.

    Surrogates are drawn for ``x``; ``y`` stays as observed.

    Parameters
    ----------
    x, y : numpy.ndarray
        One value per area each.
    distances : numpy.ndarray
        ``(n, n)`` distances between the areas.
    n_surrogates : int, optional
        Surrogate maps to draw.
    seed : int, optional
        Random seed.

    Returns
    -------
    SpatialTest
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    n = len(x)
    r = float(stats.pearsonr(x, y)[0])
    rho, p_naive = stats.spearmanr(x, y)

    null = surrogates(x, distances, n_surrogates, seed)
    rank_y = stats.rankdata(y)
    rank_null = np.argsort(np.argsort(null, axis=1), axis=1) + 1.0
    centred_y = rank_y - rank_y.mean()
    centred_null = rank_null - rank_null.mean(axis=1, keepdims=True)
    rho_null = (centred_null @ centred_y) / (
        np.linalg.norm(centred_null, axis=1) * np.linalg.norm(centred_y)
    )
    p_surrogate = (1 + np.sum(np.abs(rho_null) >= abs(rho))) / (1 + n_surrogates)

    effective = effective_sample_size(stats.rankdata(x), rank_y, distances)
    f_value = (effective - 2) * rho**2 / max(1 - rho**2, 1e-12)
    p_dutilleul = float(stats.f.sf(f_value, 1, effective - 2))

    return SpatialTest(
        r=r,
        rho=float(rho),
        p_naive=float(p_naive),
        p_surrogate=float(p_surrogate),
        p_dutilleul=p_dutilleul,
        effective_n=effective,
        n=n,
        n_surrogates=n_surrogates,
    )
