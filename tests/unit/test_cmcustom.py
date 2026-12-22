"""
Tests for cmcode.cmcustom: customized versions of CaImAn functions for centers of mass, contours,
ROI matching metrics, structural-channel seeding, gamma-distribution SNR, mask distances and merging.

Footprint matrices are pixels x components with each component's image flattened in F order
(make_footprints in conftest.py). For multi-plane footprints, planes are stacked along the pixel axis,
which is the same as F-order flattening of a (Y, X, Z) array.
"""
from multiprocessing.pool import ThreadPool
from typing import Any
import warnings

from caiman.base.rois import com as caiman_com
from caiman.source_extraction.cnmf.estimates import Estimates
from caiman.source_extraction.cnmf.params import CNMFParams
import matplotlib.pyplot as plt
import numpy as np
import optype.numpy as onp
import pytest
from scipy import sparse

from cmcode import cmcustom
from tests.conftest import FootprintBuilder
from tests.helpers import col_image

DIMS = (10, 12)


def rect(ys: slice, xs: slice, val: float = 1., shape: tuple[int, ...] = DIMS) -> np.ndarray:
    """Image of the given shape that is `val` inside a rectangle and 0 elsewhere"""
    img = np.zeros(shape)
    img[ys, xs] = val
    return img


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close('all')


# ---------------------------------------------------------------------------------------------- my_com

class TestMyCom:
    def test_centroid_of_rectangle(self, make_footprints: FootprintBuilder):
        A = make_footprints(rect(slice(2, 5), slice(3, 7)))  # rows 2-4, cols 3-6
        np.testing.assert_allclose(cmcustom.my_com(A, *DIMS), [[3., 4.5]])

    def test_pixels_weighted_by_value(self, make_footprints: FootprintBuilder):
        img = np.zeros(DIMS)
        img[1, 0] = 1.
        img[1, 4] = 3.
        np.testing.assert_allclose(cmcustom.my_com(make_footprints(img), *DIMS), [[1., 3.]])

    def test_one_row_per_component(self, make_footprints: FootprintBuilder):
        A = make_footprints(rect(slice(0, 1), slice(0, 1)), rect(slice(9, 10), slice(11, 12)), rect(slice(4, 6), slice(2, 4)))
        np.testing.assert_allclose(cmcustom.my_com(A, *DIMS), [[0., 0.], [9., 11.], [4.5, 2.5]])

    def test_multiplane_footprint_gives_plane_coordinate(self, make_footprints: FootprintBuilder):
        cell = np.zeros((3,) + DIMS)
        cell[1] = rect(slice(2, 5), slice(3, 7))
        cell[2] = rect(slice(2, 5), slice(3, 7))
        A = make_footprints(cell)
        np.testing.assert_allclose(cmcustom.my_com(A, *DIMS, 3), [[3., 4.5, 1.5]])

    def test_positions_from_sequences_and_slices(self, make_footprints: FootprintBuilder):
        """Sequence/array dims give pixel positions (e.g. in microns); a slice gives a uniformly spaced range"""
        A = make_footprints(rect(slice(2, 5), slice(3, 7)))
        y_pos = slice(0, 20, 2)  # pixel row r is at 2r
        x_pos = np.arange(12) * 0.5
        np.testing.assert_allclose(cmcustom.my_com(A, y_pos, x_pos), [[6., 2.25]])
        np.testing.assert_allclose(cmcustom.my_com(A, list(range(0, 20, 2)), tuple(x_pos)), [[6., 2.25]])

    def test_c_order(self):
        img = rect(slice(2, 5), slice(3, 7))
        A = sparse.csc_matrix(img.ravel(order='C')[:, np.newaxis])
        np.testing.assert_allclose(cmcustom.my_com(A, *DIMS, order='C'), [[3., 4.5]])

    def test_dense_1d_input_is_single_component(self):
        img = rect(slice(2, 5), slice(3, 7))
        np.testing.assert_allclose(cmcustom.my_com(img.ravel(order='F'), *DIMS), [[3., 4.5]])

    def test_empty_component_gives_nan_without_warning(self, make_footprints: FootprintBuilder):
        A = make_footprints(rect(slice(2, 5), slice(3, 7)), np.zeros(DIMS))
        with warnings.catch_warnings():
            warnings.simplefilter('error')
            cm = cmcustom.my_com(A, *DIMS)
        np.testing.assert_allclose(cm[0], [3., 4.5])
        assert np.all(np.isnan(cm[1]))

    @pytest.mark.parametrize('n_planes', [None, 2])
    def test_matches_caiman_com_for_integer_dims(self, make_footprints: FootprintBuilder, n_planes):
        rng = np.random.default_rng(0)
        shape = DIMS if n_planes is None else (n_planes,) + DIMS
        A = make_footprints(*(rng.random(shape) * (rng.random(shape) > 0.5) for _ in range(4)))
        dims = DIMS if n_planes is None else DIMS + (n_planes,)
        np.testing.assert_allclose(cmcustom.my_com(A, *dims), caiman_com(A, *dims))


# ------------------------------------------------------------------------------------- my_get_contours

class TestMyGetContours:
    def test_bool_mask_gets_contour_around_true_pixels(self, make_footprints: FootprintBuilder):
        """Defaults for a boolean A are thr_method='max', thr=0.5, i.e. halfway between in and out pixels"""
        A = make_footprints(rect(slice(2, 5), slice(3, 7)), dtype=bool)  # rows 2-4, cols 3-6
        [c] = cmcustom.my_get_contours(A, DIMS)
        xy = c['coordinates']
        assert xy.shape[1] == 2
        # coordinates are (x, y) columns, ready for plt.plot(*xy.T)
        np.testing.assert_allclose([np.nanmin(xy[:, 0]), np.nanmax(xy[:, 0])], [2.5, 6.5])
        np.testing.assert_allclose([np.nanmin(xy[:, 1]), np.nanmax(xy[:, 1])], [1.5, 4.5])
        np.testing.assert_allclose(c['CoM'], [3., 4.5])  # (y, x)
        assert c['bbox'] == [1., 5., 2., 7.]  # [y_min, y_max, x_min, x_max], rounded outwards

    def test_max_threshold_keeps_bright_core(self, make_footprints: FootprintBuilder):
        img = rect(slice(1, 8), slice(1, 10), val=0.2)
        img[3:6, 4:7] = 1.  # bright core rows 3-5, cols 4-6
        [c] = cmcustom.my_get_contours(make_footprints(img), DIMS, thr=0.5, thr_method='max')
        xy = c['coordinates']
        assert np.nanmin(xy[:, 0]) > 3 and np.nanmax(xy[:, 0]) < 7
        assert np.nanmin(xy[:, 1]) > 2 and np.nanmax(xy[:, 1]) < 6

    def test_one_entry_per_component(self, make_footprints: FootprintBuilder):
        A = make_footprints(rect(slice(0, 3), slice(0, 3)), rect(slice(6, 9), slice(8, 11)), dtype=bool)
        contours = cmcustom.my_get_contours(A, DIMS)
        assert len(contours) == 2
        np.testing.assert_allclose([c['CoM'] for c in contours], [[1., 1.], [7., 9.]])

    def test_empty_component(self, make_footprints: FootprintBuilder):
        A = make_footprints(rect(slice(2, 5), slice(3, 7)), np.zeros(DIMS))
        empty = cmcustom.my_get_contours(A, DIMS, thr_method='max', thr=0.5)[1]
        assert empty['coordinates'].size == 0
        assert np.all(np.isnan(empty['CoM']))
        assert np.all(np.isnan(empty['bbox']))

    def test_multiplane_contour_flattened_along_x(self, make_footprints: FootprintBuilder):
        cell = np.zeros((2,) + DIMS)
        cell[1] = rect(slice(2, 5), slice(3, 7))
        [c] = cmcustom.my_get_contours(make_footprints(cell, dtype=bool), DIMS + (2,))
        assert len(c['coordinates_3d']) == 2
        # plane 1 is drawn to the right of plane 0, so x is offset by one plane width
        np.testing.assert_allclose(c['CoM'], [3., 4.5 + DIMS[1]])
        xy = c['coordinates']
        np.testing.assert_allclose([np.nanmin(xy[:, 0]), np.nanmax(xy[:, 0])], [2.5 + DIMS[1], 6.5 + DIMS[1]])
        assert c['bbox'] == [1., 5., 2. + DIMS[1], 7. + DIMS[1]]

    def test_multiplane_empty_component(self, make_footprints: FootprintBuilder):
        A = make_footprints(np.zeros((2,) + DIMS), dtype=bool)
        [empty] = cmcustom.my_get_contours(A, DIMS + (2,))
        assert empty['coordinates'].size == 0
        assert np.all(np.isnan(empty['CoM']))
        assert len(empty['coordinates_3d']) == 2


# ------------------------------------------------------------------------------ compute_matching_performance

class TestMatchingPerformance:
    def test_hand_counted(self):
        # 10 cells in session 1, 8 in session 2, 6 matched: 4 + 2 unmatched, 12 distinct cells in total
        perf = cmcustom.compute_matching_performance(10, 8, 6)
        assert perf['recall'] == pytest.approx(6 / 10)
        assert perf['precision'] == pytest.approx(6 / 8)
        assert perf['accuracy'] == pytest.approx(6 / 12)
        assert perf['f1_score'] == pytest.approx(2 * 6 / (10 + 8))

    def test_all_matched(self):
        perf = cmcustom.compute_matching_performance(5, 5, 5)
        assert perf == pytest.approx({'recall': 1., 'precision': 1., 'accuracy': 1., 'f1_score': 1.})

    def test_no_cells_gives_nan_without_warnings(self):
        with warnings.catch_warnings():
            warnings.simplefilter('error')
            perf = cmcustom.compute_matching_performance(0, 0, 0)
        assert set(perf) == {'recall', 'precision', 'accuracy', 'f1_score'}
        assert all(np.isnan(v) for v in perf.values())


# ---------------------------------------------------------------- my_extract_binary_masks_from_structural_channel

BLOB_CENTERS = [(10, 10), (28, 26)]


@pytest.fixture
def two_blob_image() -> onp.Array2D[np.float64]:
    """40x40 image with two Gaussian 'cells' (sigma 4) on a dim background"""
    yy, xx = np.mgrid[:40, :40]
    img = np.full((40, 40), 0.01)
    for cy, cx in BLOB_CENTERS:
        img += np.exp(-((yy - cy)**2 + (xx - cx)**2) / (2 * 4.**2))
    return img


def extract_masks(Y: np.ndarray, gSig: int | tuple[int, ...] = 7, **kwargs: Any):
    """Settings that suit the ~4-pixel-radius blobs"""
    return cmcustom.my_extract_binary_masks_from_structural_channel(Y, gSig=gSig, min_area_size=10, min_hole_size=5, **kwargs)


class TestExtractBinaryMasks:
    def test_one_mask_per_cell(self, two_blob_image):
        A, mR = extract_masks(two_blob_image)
        assert A.shape == (40 * 40, 2)
        assert A.dtype == bool
        assert sparse.issparse(A)
        np.testing.assert_array_equal(mR, two_blob_image)

        # each mask contains one cell center, and is centered near it
        for k, (cy, cx) in enumerate(BLOB_CENTERS):
            mask = col_image(A, k, (40, 40))
            assert mask[cy, cx]
            ys, xs = np.nonzero(mask)
            assert np.hypot(ys.mean() - cy, xs.mean() - cx) < 1.5

    def test_masks_do_not_overlap(self, two_blob_image):
        A, _ = extract_masks(two_blob_image)
        assert A.sum(axis=1).max() == 1

    def test_repeated_gsig_does_not_duplicate_masks(self, two_blob_image):
        """Later gSigs only add features that don't overlap any existing mask"""
        A_once, _ = extract_masks(two_blob_image, gSig=7)
        A_twice, _ = extract_masks(two_blob_image, gSig=(7, 7))
        assert A_twice.shape == A_once.shape
        assert (A_twice != A_once).nnz == 0

    def test_movie_uses_mean_image(self, two_blob_image):
        movie = np.stack([0.5 * two_blob_image, 1.5 * two_blob_image])
        A_movie, mR = extract_masks(movie)
        np.testing.assert_allclose(mR, two_blob_image)
        A_img, _ = extract_masks(two_blob_image)
        assert (A_movie != A_img).nnz == 0

    @pytest.mark.parametrize('blur_args', [
        {'blur_type': 'box'},
        {'blur_type': 'gaussian', 'blur_gSig_multiple': 0.5},
        {'blur_gSig_multiple': 0},  # no blurring
    ])
    def test_blur_options_find_both_cells(self, two_blob_image, blur_args):
        A, _ = extract_masks(two_blob_image, **blur_args)
        assert A.shape[1] == 2


# ---------------------------------------------------------------------------------------- gamma SNR

@pytest.fixture
def snr_traces() -> tuple[onp.Array2D[np.float64], onp.Array2D[np.float64]]:
    """
    C and YrA for 3 components, 200 frames, gamma-distributed residuals:
    0: no activity, 1: one 5-frame event in the middle, 2: one 5-frame event at the very start
    """
    rng = np.random.default_rng(0)
    T = 200
    YrA = rng.gamma(2., 1., size=(3, T)) - 2.
    C = np.zeros((3, T))
    C[1, 50:55] = 20.
    C[2, 0:5] = 20.
    return C, YrA


class FakeIpyparallelView:
    """Stand-in for an ipyparallel view (uses map_sync)"""
    def map_sync(self, fn, args):
        return list(map(fn, args))


class TestComputeSNRGamma:
    def test_n_zero_raises(self, snr_traces):
        C, YrA = snr_traces
        with pytest.raises(ValueError):
            cmcustom.compute_snr_gamma(C, YrA, N=0)

    @pytest.mark.parametrize('use_loggamma', [True, False])
    @pytest.mark.parametrize('remove_baseline', [True, False])
    def test_event_gives_higher_snr_than_noise(self, snr_traces, use_loggamma, remove_baseline):
        C, YrA = snr_traces
        snr = cmcustom.compute_snr_gamma(C, YrA, N=5, use_loggamma=use_loggamma, remove_baseline=remove_baseline)
        assert snr.shape == (3,)
        assert np.all(np.isfinite(snr))
        assert snr[1] > snr[0] + 1

    def test_higher_sigma_factor_lowers_snr(self, snr_traces):
        C, YrA = snr_traces
        snr_1 = cmcustom.compute_snr_gamma(C, YrA, N=5, sigma_factor=1.)
        snr_3 = cmcustom.compute_snr_gamma(C, YrA, N=5, sigma_factor=3.)
        assert snr_3[1] < snr_1[1]

    @pytest.mark.parametrize('make_pool', [FakeIpyparallelView, lambda: ThreadPool(2)],
                             ids=['map_sync', 'multiprocessing_map'])
    def test_parallel_matches_serial(self, snr_traces, make_pool):
        C, YrA = snr_traces
        serial = cmcustom.compute_snr_gamma(C, YrA, N=5)
        pool = make_pool()
        try:
            parallel = cmcustom.compute_snr_gamma(C, YrA, N=5, dview=pool)
        finally:
            if isinstance(pool, ThreadPool):
                pool.terminate()
        np.testing.assert_allclose(parallel, serial)

    def test_time_reversal_does_not_change_snr(self, snr_traces):
        """SNR is the most improbable run of N frames, so it shouldn't matter whether the event is first or last"""
        C, YrA = snr_traces
        forward = cmcustom.compute_snr_gamma(C, YrA, N=5, remove_baseline=False)
        reverse = cmcustom.compute_snr_gamma(C[:, ::-1].copy(), YrA[:, ::-1].copy(), N=5, remove_baseline=False)
        np.testing.assert_allclose(forward, reverse)


@pytest.mark.parametrize('logsf_fn', [cmcustom.get_gamma_logsfs, cmcustom.get_loggamma_logsfs])
class TestGammaLogSF:
    @pytest.fixture
    def residuals(self) -> onp.Array1D[np.float64]:
        return np.random.default_rng(1).gamma(2., 1., size=2000) - 2.

    def test_residuals_alone_have_uniform_survival(self, logsf_fn, residuals):
        """The distribution is fit to YrA, so with C = 0 and no extra spread, sf(YrA) should be ~ Uniform(0, 1)"""
        logsf = logsf_fn((np.zeros_like(residuals), residuals, 1.))
        assert logsf.shape == residuals.shape
        assert np.all(logsf <= 0)
        assert np.mean(np.exp(logsf)) == pytest.approx(0.5, abs=0.05)

    def test_adding_activity_lowers_survival(self, logsf_fn, residuals):
        logsf_noise = logsf_fn((np.zeros_like(residuals), residuals, 1.))
        logsf_event = logsf_fn((np.full_like(residuals, 5.), residuals, 1.))
        assert np.all(logsf_event <= logsf_noise)
        assert np.mean(np.exp(logsf_event)) < 0.05

    def test_sigma_factor_makes_events_less_exceptional(self, logsf_fn, residuals):
        event = np.full_like(residuals, 5.)
        logsf_1 = logsf_fn((event, residuals, 1.))
        logsf_3 = logsf_fn((event, residuals, 3.))
        assert np.mean(logsf_3) > np.mean(logsf_1)


# ---------------------------------------------------------------------------------- distance_masks_per_plane

SMALL = (8, 10)


@pytest.fixture
def two_sessions(make_footprints: FootprintBuilder) -> tuple[sparse.csc_matrix, sparse.csc_matrix]:
    """
    Session 1: [0] rows 0-1 cols 0-1, [1] rows 5-7 cols 6-9
    Session 2: [0] rows 0-1 cols 1-2 (IoU 1/3 with 1[0]), [1] same as 1[1], [2] same as 1[0]
    """
    def r(ys, xs):
        return rect(ys, xs, shape=SMALL)
    M1 = make_footprints(r(slice(0, 2), slice(0, 2)), r(slice(5, 8), slice(6, 10)))
    M2 = make_footprints(r(slice(0, 2), slice(1, 3)), r(slice(5, 8), slice(6, 10)), r(slice(0, 2), slice(0, 2)))
    return M1, M2


def coms(*Ms: sparse.csc_matrix, dims: tuple[int, ...] = SMALL) -> list[np.ndarray]:
    return [cmcustom.my_com(M, *dims) for M in Ms]


class TestDistanceMasksPerPlane:
    def test_jaccard_distance_hand_counted(self, two_sessions):
        M1, M2 = two_sessions
        [D] = cmcustom.distance_masks_per_plane([M1 > 0, M2 > 0], coms(M1, M2), max_dist=5)
        np.testing.assert_allclose(D, [[2 / 3, 1., 0.], [1., 0., 1.]])

    def test_weighted_jaccard_for_nonbinary_masks(self, make_footprints: FootprintBuilder):
        """Intersection and union are sums of the elementwise min and max"""
        M1 = make_footprints(rect(slice(0, 2), slice(0, 2), val=2., shape=SMALL))
        M2 = make_footprints(rect(slice(0, 2), slice(0, 2), val=1., shape=SMALL))
        [D] = cmcustom.distance_masks_per_plane([M1, M2], coms(M1, M2), max_dist=5)
        np.testing.assert_allclose(D, [[0.5]])

    def test_pairs_beyond_max_dist_cost_one(self, two_sessions):
        M1, M2 = two_sessions
        # 1[0] and 2[0] overlap, but their centroids are 1 pixel apart
        [D] = cmcustom.distance_masks_per_plane([M1, M2], coms(M1, M2), max_dist=0.5)
        np.testing.assert_allclose(D, [[1., 1., 0.], [1., 0., 1.]])

    def test_include_distance_in_cost(self, two_sessions):
        M1, M2 = two_sessions
        cm1, cm2 = coms(M1, M2)
        [D] = cmcustom.distance_masks_per_plane([M1, M2], [cm1, cm2], max_dist=5, include_distance_in_cost=True)
        # far pairs cost distance / max_dist instead of 1; near pairs are unchanged
        for i, j in [(0, 1), (1, 0), (1, 2)]:
            assert D[i, j] == pytest.approx(np.linalg.norm(cm1[i] - cm2[j]) / 5)
            assert D[i, j] > 1
        np.testing.assert_allclose([D[0, 0], D[0, 2], D[1, 1]], [2 / 3, 0., 0.])

    def test_compares_consecutive_sessions(self, two_sessions):
        M1, M2 = two_sessions
        Ds = cmcustom.distance_masks_per_plane([M1, M2, M1], coms(M1, M2, M1), max_dist=5)
        assert [D.shape for D in Ds] == [(2, 3), (3, 2)]
        np.testing.assert_allclose(Ds[1], Ds[0].T)

    def test_use_comp_per_plane_ignores_other_planes(self, make_footprints: FootprintBuilder):
        """Pixels of the test component in planes where the reference component is not used are ignored"""
        ref = np.zeros((2, 4, 4))
        ref[0, 1:3, 1:3] = 1  # 4 pixels in plane 0
        test = ref.copy()
        test[1] = 1  # plus all 16 pixels of plane 1
        M_ref, M_test = make_footprints(ref), make_footprints(test)
        cms = coms(M_ref, M_test, dims=(4, 4, 2))
        M_test_before = M_test.copy()

        [D_all] = cmcustom.distance_masks_per_plane([M_ref, M_test], cms, max_dist=5)
        np.testing.assert_allclose(D_all, [[1 - 4 / 20]])

        use_planes = np.array([[True], [False]])  # planes x components of the reference
        [D_plane0] = cmcustom.distance_masks_per_plane([M_ref, M_test], cms, max_dist=5, use_comp_per_plane=[use_planes])
        np.testing.assert_allclose(D_plane0, [[0.]])
        np.testing.assert_array_equal(M_test.toarray(), M_test_before.toarray())


# ------------------------------------------------------------------------------- get_ROIs_to_merge_w_dilation

MERGE_DIMS = (6, 12)


def roi(col: int) -> np.ndarray:
    """3x3 square ROI at rows 1-3 starting at the given column"""
    return rect(slice(1, 4), slice(col, col + 3), shape=MERGE_DIMS)


@pytest.fixture
def noise() -> onp.Array2D[np.float64]:
    """4 independent standard normal traces of 300 frames"""
    return np.random.default_rng(1).normal(size=(4, 300))


class TestGetROIsToMergeWDilation:
    def test_touching_correlated_rois_merge_only_with_dilation(self, make_footprints: FootprintBuilder, noise):
        """ROIs 0 and 1 touch without overlapping; ROI 2 is also correlated but far away"""
        a, b, c, _ = noise
        A = make_footprints(roi(0), roi(3), roi(9))
        C = np.stack([a, a + 0.1 * b, a + 0.1 * c])

        merged, corrs = cmcustom.get_ROIs_to_merge_w_dilation(A, C, MERGE_DIMS, thr=0.8, dilation=1)
        assert [m.tolist() for m in merged] == [[0, 1]]
        np.testing.assert_allclose(corrs, [np.corrcoef(C[0], C[1])[0, 1]])

        merged, corrs = cmcustom.get_ROIs_to_merge_w_dilation(A, C, MERGE_DIMS, thr=0.8, dilation=0)
        assert merged == []
        assert corrs.size == 0

    def test_uncorrelated_rois_not_merged(self, make_footprints: FootprintBuilder, noise):
        a, b, _, _ = noise
        A = make_footprints(roi(0), roi(2))  # overlapping
        merged, _ = cmcustom.get_ROIs_to_merge_w_dilation(A, np.stack([a, b]), MERGE_DIMS, thr=0.8)
        assert merged == []

    def test_groups_sorted_by_total_correlation(self, make_footprints: FootprintBuilder, noise):
        a, b, c, d = noise
        A = make_footprints(roi(0), roi(3), roi(6), roi(9))
        # pair (0, 1) is less correlated than pair (2, 3); 1 and 2 touch but are uncorrelated
        C = np.stack([a, a + 0.5 * b, c, c + 0.1 * d])
        merged, corrs = cmcustom.get_ROIs_to_merge_w_dilation(A, C, MERGE_DIMS, thr=0.8)
        assert [m.tolist() for m in merged] == [[2, 3], [0, 1]]
        assert corrs[0] > corrs[1]

    def test_fully_correlated_chain_merged_together(self, make_footprints: FootprintBuilder, noise):
        a, b, c, _ = noise
        A = make_footprints(roi(0), roi(3), roi(6))  # 0 and 2 don't touch
        C = np.stack([a, a + 0.2 * b, a + 0.2 * c])
        merged, corrs = cmcustom.get_ROIs_to_merge_w_dilation(A, C, MERGE_DIMS, thr=0.8)
        assert [m.tolist() for m in merged] == [[0, 1, 2]]
        R = np.corrcoef(C)
        assert corrs[0] == pytest.approx(R[0, 1] + R[0, 2] + R[1, 2])

    @pytest.fixture
    def chain(self, make_footprints: FootprintBuilder, noise):
        """0-1 and 1-2 are correlated above 0.6 (0-1 more so), but 0 and 2 are not"""
        a, b, _, _ = noise
        A = make_footprints(roi(0), roi(3), roi(6))
        C = np.stack([a, a + 0.9 * b, b])
        R = np.corrcoef(C)
        assert R[0, 1] > R[1, 2] > 0.6 > R[0, 2]
        return A, C

    def test_chain_split_when_all_pairs_must_correlate(self, chain):
        A, C = chain
        merged, corrs = cmcustom.get_ROIs_to_merge_w_dilation(A, C, MERGE_DIMS, thr=0.6, ensure_all_pairwise_corr=True)
        assert [m.tolist() for m in merged] == [[0, 1]]
        np.testing.assert_allclose(corrs, [np.corrcoef(C[0], C[1])[0, 1]])

    def test_chain_kept_whole_otherwise(self, chain):
        A, C = chain
        merged, _ = cmcustom.get_ROIs_to_merge_w_dilation(A, C, MERGE_DIMS, thr=0.6, ensure_all_pairwise_corr=False)
        assert [m.tolist() for m in merged] == [[0, 1, 2]]

    def test_smoothing_reveals_slow_correlation(self, make_footprints: FootprintBuilder):
        """Two traces share a slow signal but have independent fast noise"""
        rng = np.random.default_rng(2)
        T = 300
        slow = np.convolve(rng.normal(size=T), np.ones(20) / 20, mode='same') * 5
        C = np.stack([slow + rng.normal(size=T), slow + rng.normal(size=T)])
        A = make_footprints(roi(0), roi(3))
        merged, _ = cmcustom.get_ROIs_to_merge_w_dilation(A, C, MERGE_DIMS, thr=0.8)
        assert merged == []
        merged, _ = cmcustom.get_ROIs_to_merge_w_dilation(A, C, MERGE_DIMS, thr=0.8, smooth_sigma=5.)
        assert [m.tolist() for m in merged] == [[0, 1]]


# -------------------------------------------------------------------------------- contour plots (smoke tests)

@pytest.fixture
def three_rois(make_footprints: FootprintBuilder) -> sparse.csc_matrix:
    return make_footprints(rect(slice(1, 4), slice(1, 4)), rect(slice(5, 8), slice(1, 4)), rect(slice(5, 8), slice(7, 10)))


class TestMyVisPlotContours:
    def test_draws_each_contour_with_number_at_center(self, three_rois):
        _, ax = plt.subplots()
        coords = cmcustom.my_vis_plot_contours(three_rois, np.random.default_rng(0).random(DIMS))
        assert len(coords) == 3
        assert len(ax.lines) == 3
        assert [t.get_text() for t in ax.texts] == ['0', '1', '2']
        # numbers are drawn at (x, y) = (CoM[1], CoM[0])
        np.testing.assert_allclose([t.get_position() for t in ax.texts], [(2., 2.), (2., 6.), (8., 6.)])

    def test_custom_numbers_and_color(self, three_rois):
        _, ax = plt.subplots()
        cmcustom.my_vis_plot_contours(three_rois, np.ones(DIMS), vmin=0, vmax=2, c='r', inds_for_numbers=[5, 6, 7])
        assert [t.get_text() for t in ax.texts] == ['5', '6', '7']
        assert all(line.get_color() == 'r' for line in ax.lines)

    def test_no_numbers(self, three_rois):
        _, ax = plt.subplots()
        cmcustom.my_vis_plot_contours(three_rois, np.ones(DIMS), vmin=0, vmax=2, display_numbers=False)
        assert len(ax.lines) == 3
        assert len(ax.texts) == 0

    def test_max_number_limits_only_numbers(self, three_rois):
        _, ax = plt.subplots()
        cmcustom.my_vis_plot_contours(three_rois, np.ones(DIMS), vmin=0, vmax=2, max_number=1)
        assert [t.get_text() for t in ax.texts] == ['0']
        assert len(ax.lines) == 3

    def test_3d_background_planes_side_by_side(self, three_rois):
        _, ax = plt.subplots()
        coords = [{'coordinates': np.array([[0., 0.], [1., 1.]]), 'CoM': np.array([1., 1.])}]
        cmcustom.my_vis_plot_contours(three_rois, np.random.default_rng(0).random(DIMS + (2,)), coordinates=coords)
        image = ax.get_images()[0].get_array()
        assert image is not None and image.shape == (DIMS[0], 2 * DIMS[1])


class TestMyPlotContours:
    @pytest.fixture
    def est(self, three_rois) -> Estimates:
        return Estimates(A=three_rois, C=np.zeros((3, 5)), dims=DIMS)

    def test_plots_all_and_caches_coordinates(self, est: Estimates):
        fig = cmcustom.my_plot_contours(est, thr_method='max')
        ax = fig.axes[0]
        assert len(ax.lines) == 3
        assert len(ax.get_images()) == 1
        assert est.coordinates is not None and len(est.coordinates) == 3

    def test_accepted_and_rejected_colors(self, est: Estimates):
        fig = cmcustom.my_plot_contours(est, idx=np.array([0, 2]), thr_method='max', accept_color='m', reject_color='r')
        ax = fig.axes[0]
        assert sorted((t.get_text(), t.get_color()) for t in ax.texts) == [('0', 'm'), ('1', 'r'), ('2', 'm')]
        assert len(ax.get_images()) == 1  # only one background image, so rejected contours don't hide accepted ones

    def test_on_given_axes(self, est: Estimates):
        fig, ax = plt.subplots()
        assert cmcustom.my_plot_contours(est, ax=ax, thr_method='max') is fig
        assert len(ax.lines) == 3

    def test_on_given_axes_with_params_title(self, est: Estimates):
        fig, ax = plt.subplots()
        cmcustom.my_plot_contours(est, ax=ax, params=CNMFParams(), thr_method='max')
        suptitle = fig.get_suptitle()
        assert 'min_SNR' in suptitle
