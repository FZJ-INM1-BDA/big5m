"""Analysis logic, exercised without Qt or napari."""

import nibabel as nib
import numpy as np
import pytest

from big5_napari import core

ENTRY_POINTS = [
    core.correlation,
    core.joint_histogram,
]


@pytest.mark.parametrize("func", ENTRY_POINTS)
def test_mismatched_shapes_raise(func, volumes):
    bigbrain, _, mask = volumes

    with pytest.raises(ValueError, match="shapes do not match"):
        func(bigbrain, np.ones((4, 4, 4)), mask)


@pytest.mark.parametrize("func", ENTRY_POINTS[1:])
def test_empty_mask_raises(func, volumes):
    bigbrain, m5, mask = volumes

    with pytest.raises(ValueError, match="no voxels"):
        func(bigbrain, m5, np.zeros_like(mask))


def test_masked_values_selects_the_mask(volumes):
    bigbrain, m5, mask = volumes

    a, b = core.masked_values(bigbrain, m5, mask)

    selection = mask.flatten().astype(bool)
    assert a.shape == (selection.sum(),)
    np.testing.assert_allclose(a, bigbrain.flatten()[selection])
    np.testing.assert_allclose(b, m5.flatten()[selection])


def test_correlation_recovers_the_planted_relation(volumes):
    result = core.correlation(*volumes)

    assert result.r > 0.8
    assert 0.0 <= result.p <= 1.0
    assert result.a.shape == result.b.shape


class TestDisplayRange:
    """An FA map peaks at 0.86; the full range renders it nearly black."""

    def test_percentiles_bound_the_range(self, rng):
        data = rng.uniform(0, 1, size=(20, 20, 20))

        low, high = core.display_range(data)

        assert 0.0 < low < high < 1.0

    def test_zeros_are_ignored(self):
        data = np.zeros((10, 10, 10))
        data[0, 0, :5] = [0.2, 0.3, 0.4, 0.5, 0.6]

        low, high = core.display_range(data)

        assert low >= 0.2

    def test_an_empty_volume_gets_a_usable_range(self):
        low, high = core.display_range(np.zeros((4, 4, 4)))

        assert low < high

    def test_a_constant_volume_gets_a_usable_range(self):
        low, high = core.display_range(np.full((4, 4, 4), 7.0))

        assert low < high

    def test_outliers_do_not_set_the_ceiling(self, rng):
        data = rng.uniform(0.1, 0.9, size=(30, 30, 30))
        data[0, 0, 0] = 1000.0

        _, high = core.display_range(data)

        assert high < 10.0


class TestOrthogonalViews:
    """Three canonical cuts, oriented for radiological display."""

    def test_planes_come_from_the_right_axes(self, volumes):
        bigbrain, _, mask = volumes

        views = core.orthogonal_views(bigbrain, mask, index=(3, 4, 5))

        np.testing.assert_allclose(views.planes["sagittal"], bigbrain[3, :, :].T)
        np.testing.assert_allclose(views.planes["coronal"], bigbrain[:, 4, :].T)
        np.testing.assert_allclose(views.planes["axial"], bigbrain[:, :, 5].T)

    def test_the_cut_follows_the_mask(self, volumes):
        """An odd extent gives an unambiguous centre of mass."""
        bigbrain, _, _ = volumes
        mask = np.zeros_like(bigbrain)
        mask[2:5, 6:9, 8:11] = 1

        views = core.orthogonal_views(bigbrain, mask)

        assert views.index == (3, 7, 9)

    def test_an_empty_mask_cuts_through_the_middle(self, volumes):
        bigbrain, _, _ = volumes

        views = core.orthogonal_views(bigbrain, np.zeros_like(bigbrain))

        assert views.index == tuple(size // 2 for size in bigbrain.shape)

    def test_an_index_outside_the_volume_is_clipped(self, volumes):
        bigbrain, _, mask = volumes

        views = core.orthogonal_views(bigbrain, mask, index=(999, -5, 4))

        assert views.index == (bigbrain.shape[0] - 1, 0, 4)

    def test_the_outline_uses_the_same_planes(self, volumes):
        bigbrain, _, mask = volumes

        views = core.orthogonal_views(bigbrain, mask, index=(3, 4, 5))

        assert views.outlines["axial"].shape == views.planes["axial"].shape
        np.testing.assert_allclose(views.outlines["axial"], mask[:, :, 5].T)

    def test_mismatched_shapes_raise(self, volumes):
        with pytest.raises(ValueError, match="shapes do not match"):
            core.orthogonal_views(volumes[0], np.ones((3, 3, 3)))


class TestAlignVolumes:
    """Equal shapes must also mean equal world positions."""

    @staticmethod
    def _image(shape, voxel, origin=(0.0, 0.0, 0.0), fill=None):
        data = np.random.default_rng(0).random(shape) if fill is None else fill
        affine = np.diag([voxel, voxel, voxel, 1.0])
        affine[:3, 3] = origin
        return nib.Nifti1Image(data, affine)

    def test_the_coarsest_grid_wins(self):
        fine = self._image((20, 20, 20), 0.5)
        coarse = self._image((10, 10, 10), 1.0)

        out = core.align_volumes([fine, coarse])

        assert all(array.shape == (10, 10, 10) for array in out)

    def test_upsampling_is_refused_even_when_listed_first(self):
        """A 1 mm map must not be inflated onto a 0.5 mm grid."""
        coarse = self._image((10, 10, 10), 1.0)
        fine = self._image((20, 20, 20), 0.5)

        out = core.align_volumes([coarse, fine])

        assert all(array.shape == (10, 10, 10) for array in out)

    def test_matching_grids_are_passed_through_untouched(self, volumes, affine):
        images = [nib.Nifti1Image(v, affine) for v in volumes]

        out = core.align_volumes(images)

        for array, original in zip(out, volumes, strict=True):
            np.testing.assert_allclose(array, original)

    def test_a_mask_stays_binary(self):
        mask = self._image(
            (20, 20, 20), 0.5, fill=(np.indices((20, 20, 20))[0] > 9).astype(float)
        )
        coarse = self._image((10, 10, 10), 1.0)

        _, aligned = core.align_volumes([coarse, mask], nearest=(1,))

        assert set(np.unique(aligned)) <= {0.0, 1.0}

    def test_a_shifted_volume_is_moved_into_place(self):
        """Same shape, 5 mm apart: the shift must be corrected, not ignored."""
        marker = np.zeros((10, 10, 10))
        marker[5, 5, 5] = 1.0
        here = self._image((10, 10, 10), 1.0, fill=marker)
        there = self._image((10, 10, 10), 1.0, origin=(5.0, 0.0, 0.0), fill=marker)

        aligned_here, aligned_there = core.align_volumes([here, there])

        assert np.argmax(aligned_here) != np.argmax(aligned_there)

    def test_voxel_volume_reads_the_affine(self):
        assert core.voxel_volume(self._image((4, 4, 4), 2.0)) == pytest.approx(8.0)

    def test_same_grid_compares_shape_and_placement(self):
        a = self._image((10, 10, 10), 1.0)
        b = self._image((10, 10, 10), 1.0)
        shifted = self._image((10, 10, 10), 1.0, origin=(5.0, 0.0, 0.0))

        assert core.same_grid(a, b)
        assert not core.same_grid(a, shifted)


class TestOutlineLabels:
    """A mask is one region, drawn as area plus border."""

    def test_the_interior_and_the_border_get_different_labels(self):
        mask = np.zeros((7, 7, 7), dtype=bool)
        mask[2:5, 2:5, 2:5] = True

        labels = core.outline_labels(mask)

        assert labels[3, 3, 3] == 1
        assert labels[2, 3, 3] == 2
        assert labels[0, 0, 0] == 0

    def test_a_thin_region_is_all_border(self):
        """Erosion empties it, so nothing is lost - it stays visible."""
        mask = np.zeros((7, 7, 7), dtype=bool)
        mask[3, 2:5, 2:5] = True

        labels = core.outline_labels(mask)

        assert set(np.unique(labels)) == {0, 2}

    def test_the_labels_cover_exactly_the_mask(self):
        rng = np.random.default_rng(0)
        mask = rng.random((9, 9, 9)) > 0.4

        labels = core.outline_labels(mask)

        np.testing.assert_array_equal(labels > 0, mask)

    def test_an_empty_mask_stays_empty(self):
        labels = core.outline_labels(np.zeros((4, 4, 4)))

        assert labels.dtype == np.uint8
        assert not labels.any()


class TestJointHistogram:
    """Mutual information, and what it does and does not notice."""

    @staticmethod
    def _mask(shape):
        return np.ones(shape, dtype=np.uint8)

    def test_a_volume_tells_everything_about_itself(self):
        rng = np.random.default_rng(0)
        a = rng.random((20, 20, 20))

        result = core.joint_histogram(a, a.copy(), self._mask(a.shape))

        assert result.normalized == pytest.approx(1.0, abs=1e-6)

    def test_independent_volumes_share_almost_nothing(self):
        rng = np.random.default_rng(1)
        shape = (30, 30, 30)
        a, b = rng.random(shape), rng.random(shape)

        result = core.joint_histogram(a, b, self._mask(shape))

        assert result.normalized < 0.1

    def test_a_monotone_remapping_is_still_recognised(self):
        rng = np.random.default_rng(2)
        a = rng.random((30, 30, 30))

        result = core.joint_histogram(a, np.exp(5 * a), self._mask(a.shape))

        # Not 1.0: exp squeezes the low values into few bins, so the
        # discretisation loses some of a deterministic relation.
        assert result.normalized > 0.7

    def test_it_sees_a_relation_that_pearson_misses(self):
        """The point of the panel. b depends entirely on a, but not linearly."""
        rng = np.random.default_rng(2)
        a = rng.random((30, 30, 30))
        folded = (a - 0.5) ** 2

        joint = core.joint_histogram(a, folded, self._mask(a.shape))
        pearson = core.correlation(a, folded, self._mask(a.shape))

        assert abs(pearson.r) < 0.1
        assert joint.normalized > 0.7

    def test_more_bins_report_more_information(self):
        """Why the bin count belongs next to the number."""
        rng = np.random.default_rng(5)
        a = rng.random((30, 30, 30))
        mask = self._mask(a.shape)

        coarse = core.joint_histogram(a, np.exp(5 * a), mask, bins=16)
        fine = core.joint_histogram(a, np.exp(5 * a), mask, bins=128)

        assert fine.mutual_information > coarse.mutual_information

    def test_the_histogram_holds_every_masked_voxel(self):
        rng = np.random.default_rng(3)
        shape = (10, 10, 10)
        a, b = rng.random(shape), rng.random(shape)
        mask = np.zeros(shape, dtype=np.uint8)
        mask[2:7, 2:7, 2:7] = 1

        result = core.joint_histogram(a, b, mask)

        assert result.histogram.sum() == mask.sum()
        assert result.histogram.shape == (result.bins, result.bins)

    def test_a_constant_volume_carries_no_information(self):
        shape = (8, 8, 8)
        rng = np.random.default_rng(4)

        result = core.joint_histogram(
            np.ones(shape), rng.random(shape), self._mask(shape)
        )

        assert result.mutual_information == pytest.approx(0.0, abs=1e-9)
        assert result.normalized == 0.0

    def test_an_empty_mask_raises(self):
        shape = (8, 8, 8)

        with pytest.raises(ValueError, match="no voxels"):
            core.joint_histogram(
                np.ones(shape), np.ones(shape), np.zeros(shape, dtype=np.uint8)
            )


def test_correlation_reports_spearman_too(volumes):
    """Rank correlation survives a monotone but non-linear relation."""
    bigbrain, _, mask = volumes
    warped = np.exp(bigbrain / bigbrain.max())

    result = core.correlation(bigbrain, warped, mask)

    assert result.rho == pytest.approx(1.0, abs=1e-6)
    assert result.r < result.rho


class TestWorldExtent:
    """Where a volume sits, as opposed to how it is sampled."""

    def test_a_diagonal_affine_gives_the_obvious_box(self):
        low, high = core.world_box((4, 4, 4), np.diag([2.0, 2.0, 2.0, 1.0]))

        np.testing.assert_allclose(low, 0.0)
        np.testing.assert_allclose(high, 6.0)

    def test_all_eight_corners_are_mapped(self):
        """A rotated box has its extremes between the first and last voxel."""
        affine = np.eye(4)
        affine[:3, :3] = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])

        low, high = core.world_box((3, 5, 2), affine)

        np.testing.assert_allclose(low, [-4.0, 0.0, 0.0])
        np.testing.assert_allclose(high, [0.0, 2.0, 1.0])

    def test_a_contained_volume_shares_all_of_itself(self):
        """Different resolution and field of view, same space."""
        big = core.world_box((256, 256, 256), np.diag([1.0, 1.0, 1.0, 1.0]))
        small = core.world_box((64, 64, 64), np.diag([2.0, 2.0, 2.0, 1.0]))

        assert core.boxes_overlap(big, small) == pytest.approx(1.0)

    def test_disjoint_volumes_share_nothing(self):
        here = core.world_box((10, 10, 10), np.eye(4))
        far = np.eye(4)
        far[:3, 3] = 500.0

        assert core.boxes_overlap(here, core.world_box((10, 10, 10), far)) == 0.0

    def test_a_half_overlap_is_reported_as_such(self):
        first = core.world_box((11, 11, 11), np.eye(4))
        shifted = np.eye(4)
        shifted[0, 3] = 5.0

        shared = core.boxes_overlap(first, core.world_box((11, 11, 11), shifted))

        assert shared == pytest.approx(0.5)

    def test_a_flat_volume_does_not_divide_by_zero(self):
        flat = core.world_box((10, 10, 1), np.eye(4))

        assert core.boxes_overlap(flat, flat) == 0.0


class TestMaskCentre:
    """A view aimed at a region has to land in it."""

    def test_it_is_a_voxel_of_the_mask(self):
        """Not the middle of the box around it."""
        mask = np.zeros((20, 20, 20), dtype=np.uint8)
        mask[2:6, 2:6, 2:6] = 1

        assert mask[core.mask_centre(mask)] == 1

    def test_a_curved_region_does_not_send_it_outside(self):
        """CA2 wraps around its own centre; the mean lands in the gap."""
        mask = np.zeros((21, 21, 21), dtype=np.uint8)
        radius, centre = 8, 10
        for angle in np.linspace(0.3 * np.pi, 1.7 * np.pi, 200):
            row = int(centre + radius * np.cos(angle))
            column = int(centre + radius * np.sin(angle))
            mask[row, column, 8:13] = 1

        middle = core.mask_centre(mask)
        mean = tuple(int(round(v)) for v in np.argwhere(mask > 0).mean(axis=0))

        assert mask[middle] == 1
        assert mask[mean] == 0

    def test_an_empty_mask_falls_back_to_the_volume(self):
        assert core.mask_centre(np.zeros((10, 20, 30))) == (5, 10, 15)


class TestNiceLength:
    """A scale bar has to be a round number and still be visible."""

    @pytest.mark.parametrize(
        ("span", "expected"),
        [(0.4, "100 um"), (5, "1 mm"), (40, "1 cm"), (190, "5 cm"), (1000, "20 cm")],
    )
    def test_it_lands_on_a_round_number(self, span, expected):
        assert core.nice_length(span)[1] == expected

    def test_the_bar_never_collapses(self):
        """Rounding down alone can leave it two and a half times too short."""
        for span in np.geomspace(0.1, 2000, 200):
            length, _ = core.nice_length(span)
            assert 0.1 < length / span < 0.5

    def test_it_never_runs_off_the_picture(self):
        for span in np.geomspace(0.1, 2000, 200):
            assert core.nice_length(span)[0] <= span

    def test_only_one_two_and_five_appear(self):
        seen = set()
        for span in np.geomspace(0.1, 2000, 300):
            length = core.nice_length(span)[0]
            seen.add(round(length / 10 ** np.floor(np.log10(length)), 6))
        assert seen <= {1.0, 2.0, 5.0}

    def test_a_view_without_width_is_refused(self):
        with pytest.raises(ValueError, match="width"):
            core.nice_length(0)

    @pytest.mark.parametrize(
        ("millimetres", "written"), [(0.5, "500 um"), (2, "2 mm"), (50, "5 cm")]
    )
    def test_lengths_are_written_the_way_one_says_them(self, millimetres, written):
        assert core.format_length(millimetres) == written


class TestNoValue:
    """NaN is "no value here", in every analysis."""

    def test_masked_values_leave_out_nan_in_either_volume(self):
        a = np.array([1.0, np.nan, 3.0, 4.0]).reshape(1, 1, 4)
        b = np.array([1.0, 2.0, np.nan, 4.0]).reshape(1, 1, 4)

        kept_a, kept_b = core.masked_values(a, b, np.ones_like(a))

        np.testing.assert_array_equal(kept_a, [1.0, 4.0])
        np.testing.assert_array_equal(kept_b, [1.0, 4.0])

    def test_only_nan_counts_as_nothing(self):
        a = np.full((1, 1, 3), np.nan)

        with pytest.raises(ValueError, match="no voxels"):
            core.masked_values(a, np.ones_like(a), np.ones_like(a))

    def test_zero_is_a_value(self):
        """The old rule kept only positive histology; zero is data now."""
        a = np.array([0.0, 1.0, 2.0, 3.0]).reshape(1, 1, 4)

        result = core.correlation(a, 2 * a, np.ones_like(a))

        assert result.a.size == 4

    def test_area_means_ignore_nan(self):
        labels = np.array([1, 1, 1, 2, 2, 2]).reshape(1, 1, 6)
        a = np.array([2.0, np.nan, 4.0, 1.0, 1.0, 1.0]).reshape(1, 1, 6)

        found, mean_a, mean_b, counts = core.region_table(
            labels, a, np.ones_like(a), minimum=1
        )

        np.testing.assert_array_equal(found, [1, 2])
        np.testing.assert_allclose(mean_a, [3.0, 1.0])
        np.testing.assert_array_equal(counts, [2, 3])

    def test_an_area_without_values_drops_out(self):
        labels = np.array([1, 1, 2, 2, 3, 3]).reshape(1, 1, 6)
        a = np.array([1.0, 2.0, np.nan, np.nan, 5.0, 6.0]).reshape(1, 1, 6)

        found, *_ = core.region_table(labels, a, np.ones_like(a), minimum=1)

        np.testing.assert_array_equal(found, [1, 3])


class TestRegionTable:
    """One point per area, because voxels inside one are not a sample."""

    @staticmethod
    def _striped(shape=(20, 20, 20), areas=5):
        labels = np.zeros(shape, dtype=np.int64)
        for index in range(1, areas + 1):
            labels[index * 3 : index * 3 + 3] = index
        return labels

    def test_it_averages_within_each_area(self):
        labels = self._striped()
        rng = np.random.default_rng(0)
        first = rng.random(labels.shape)

        found, mean_a, mean_b, counts = core.region_table(
            labels, first, 2 * first + 1, minimum=100
        )

        assert list(found) == [1, 2, 3, 4, 5]
        np.testing.assert_allclose(mean_b, 2 * mean_a + 1)
        assert set(counts) == {1200}

    def test_small_areas_are_left_out(self):
        """An average over a handful of voxels is noise with a name."""
        labels = self._striped()
        labels[0, 0, :4] = 9
        values = np.ones(labels.shape)

        found, *_ = core.region_table(labels, values, values, minimum=100)

        assert 9 not in found

    def test_label_zero_is_nothing(self):
        labels = self._striped()
        values = np.ones(labels.shape)

        found, *_ = core.region_table(labels, values, values, minimum=1)

        assert 0 not in found

    def test_too_few_areas_is_refused(self):
        labels = np.zeros((10, 10, 10), dtype=np.int64)
        labels[:5] = 1
        values = np.ones(labels.shape)

        with pytest.raises(ValueError, match="Fewer than two regions"):
            core.region_table(labels, values, values, minimum=100)

    def test_mismatched_shapes_raise(self):
        labels = self._striped()

        with pytest.raises(ValueError, match="shapes do not match"):
            core.region_table(labels, np.ones((4, 4, 4)), np.ones((4, 4, 4)))
