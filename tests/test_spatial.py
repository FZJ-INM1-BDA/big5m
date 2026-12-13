"""Spatial null models: centroids, distances, surrogates, Dutilleul."""

import numpy as np
import pytest
from scipy.spatial.distance import cdist

from big5_napari import spatial


def _smooth_field(distances, length, rng):
    covariance = np.exp(-distances / length) + 1e-8 * np.eye(len(distances))
    return np.linalg.cholesky(covariance) @ rng.standard_normal(len(distances))


@pytest.fixture
def layout(rng):
    points = rng.uniform(0, 100, (120, 3))
    return cdist(points, points)


class TestSides:
    def test_negative_x_is_left(self):
        affine = np.diag([2.0, 2.0, 2.0, 1.0])
        affine[0, 3] = -5.0

        sides = spatial.sides_from_midline((6, 2, 2), affine)

        # x = -5, -3, -1, 1, 3, 5
        assert list(sides[:, 0, 0]) == [spatial.LEFT] * 3 + [spatial.RIGHT] * 3

    def test_a_flipped_axis_is_respected(self):
        affine = np.diag([-1.0, 1.0, 1.0, 1.0])

        sides = spatial.sides_from_midline((3, 1, 1), affine)

        # x = 0, -1, -2
        assert list(sides[:, 0, 0]) == [spatial.RIGHT, spatial.LEFT, spatial.LEFT]


class TestCentroids:
    def test_the_centre_of_mass_in_world_coordinates(self):
        labels = np.zeros((10, 10, 10), dtype=int)
        labels[0:2, 0:2, 0:2] = 1
        labels[8:10, 4:6, 0:1] = 2
        affine = np.diag([2.0, 2.0, 2.0, 1.0])
        affine[:3, 3] = 10.0

        centres = spatial.area_centroids(labels, affine, np.array([2, 1]))

        np.testing.assert_allclose(centres, [[27.0, 19.0, 10.0], [11.0, 11.0, 11.0]])

    def test_a_missing_label_is_nan(self):
        labels = np.ones((2, 2, 2), dtype=int)

        centres = spatial.area_centroids(labels, np.eye(4), np.array([1, 3]))

        assert np.isnan(centres[1]).all()


class TestDistances:
    def test_within_hemisphere_distances_are_averaged(self):
        left = np.array([[-10.0, 0, 0], [-10.0, 4, 0]])
        right = np.array([[10.0, 0, 0], [10.0, 0, 6]])

        distances = spatial.centroid_distances(left, right)

        assert distances[0, 1] == pytest.approx(5.0)
        assert distances[0, 0] == 0

    def test_an_area_on_one_side_only_counts_once(self):
        left = np.array([[-10.0, 0, 0], [np.nan] * 3, [-10.0, 3, 0]])
        right = np.array([[10.0, 0, 0], [10.0, 8, 0], [10.0, 5, 0]])

        distances = spatial.centroid_distances(left, right)

        assert distances[0, 1] == pytest.approx(8.0)
        assert distances[0, 2] == pytest.approx(4.0)

    def test_areas_on_opposite_sides_are_folded_together(self):
        left = np.array([[-10.0, 0, 0], [np.nan] * 3])
        right = np.array([[np.nan] * 3, [12.0, 0, 0]])

        distances = spatial.centroid_distances(left, right)

        assert distances[0, 1] == pytest.approx(2.0)


class TestSurrogates:
    def test_each_keeps_the_original_values(self, layout, rng):
        values = rng.normal(size=len(layout))

        null = spatial.surrogates(values, layout, n_surrogates=20)

        assert null.shape == (20, len(values))
        for row in null:
            np.testing.assert_allclose(np.sort(row), np.sort(values))

    def test_the_seed_makes_them_reproducible(self, layout, rng):
        values = rng.normal(size=len(layout))

        first = spatial.surrogates(values, layout, n_surrogates=5, seed=3)
        second = spatial.surrogates(values, layout, n_surrogates=5, seed=3)

        np.testing.assert_array_equal(first, second)

    def test_they_are_smoother_than_a_permutation(self, layout, rng):
        """Neighbours stay alike, which a shuffle would destroy."""
        values = _smooth_field(layout, 30, rng)
        near = (layout > 0) & (layout < np.percentile(layout, 10))

        def neighbour_similarity(x):
            i, j = np.nonzero(near)
            return np.corrcoef(x[i], x[j])[0, 1]

        null = spatial.surrogates(values, layout, n_surrogates=50)
        shuffled = [rng.permutation(values) for _ in range(50)]

        assert np.mean([neighbour_similarity(x) for x in null]) > 0.3
        assert abs(np.mean([neighbour_similarity(x) for x in shuffled])) < 0.1


class TestEffectiveSampleSize:
    def test_independent_values_keep_the_sample(self, layout, rng):
        x, y = rng.normal(size=(2, len(layout)))

        n_eff = spatial.effective_sample_size(x, y, layout)

        assert n_eff > 0.7 * len(layout)

    def test_shared_smoothness_shrinks_it(self, layout, rng):
        x = _smooth_field(layout, 40, rng)
        y = _smooth_field(layout, 40, rng)

        n_eff = spatial.effective_sample_size(x, y, layout)

        assert n_eff < 0.6 * len(layout)


class TestSpatialTest:
    def test_a_real_relation_survives(self, layout, rng):
        x = _smooth_field(layout, 20, rng)
        y = 0.8 * x + 0.6 * _smooth_field(layout, 20, rng)

        result = spatial.spatial_test(x, y, layout, n_surrogates=200)

        assert result.rho > 0.5
        assert result.p_surrogate < 0.05
        assert result.p_dutilleul < 0.05

    def test_smooth_maps_correlate_less_often_by_chance(self, layout, rng):
        """Over unrelated smooth maps the naive test rejects far too often."""
        naive, surrogate = 0, 0
        for _ in range(40):
            x = _smooth_field(layout, 40, rng)
            y = _smooth_field(layout, 40, rng)
            result = spatial.spatial_test(x, y, layout, n_surrogates=100)
            naive += result.p_naive < 0.05
            surrogate += result.p_surrogate < 0.05

        assert surrogate < naive
        assert surrogate <= 6

    def test_its_numbers_are_consistent(self, layout, rng):
        x, y = rng.normal(size=(2, len(layout)))

        result = spatial.spatial_test(x, y, layout, n_surrogates=50)

        assert result.n == len(layout)
        assert result.n_surrogates == 50
        assert 1 / 51 <= result.p_surrogate <= 1
        assert 3 <= result.effective_n <= len(layout)
