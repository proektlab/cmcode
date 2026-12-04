"""
Tests for the sparse footprint (A matrix) operations in cmcode.util.footprints.
See also test_footprints_per_plane.py and test_footprints_interp.py.

Footprint matrices are pixels x components, with each component's image flattened in F order.
"""
import matplotlib.pyplot as plt
import numpy as np
import optype.numpy as onp
import pytest
from scipy import sparse
from scipy.ndimage import gaussian_filter

from cmcode import caiman_params as cmp
from cmcode.util import footprints as fpu
from cmcode.util.image import BorderSpec
from cmcode.util.types import MaybeSparse, ST
from tests.conftest import FootprintBuilder


def col_image(A: MaybeSparse[ST], c: int, dims: tuple[int, int], plane: int = 0) -> onp.Array2D[ST]:
    """Get component c of A (optionally on a given plane) back as a 2D image"""
    pix_per_plane = dims[0] * dims[1]
    col = A[:, c] if isinstance(A, np.ndarray) else A[:, [c]].toarray().ravel()
    return col[plane * pix_per_plane:(plane + 1) * pix_per_plane].reshape(dims, order='F')


def flat(img: np.ndarray) -> onp.Array1D:
    """Ensure we always use F order to flatten"""
    return np.asarray(img).ravel(order='F')


@pytest.fixture
def graded_image() -> onp.Array2D[np.float64]:
    """6x6 image with 4 nonzero pixels of values 1, 2, 4, 8 (energies 1, 4, 16, 64)"""
    img = np.zeros((6, 6))
    img[2, 2] = 8.
    img[2, 3] = 4.
    img[4, 4] = 2.
    img[5, 5] = 1.
    return img


class TestNormalize:
    def test_unit_norm_columns(self, make_footprints: FootprintBuilder, graded_image: onp.Array2D[np.float64]):
        A = make_footprints(graded_image, 3 * np.ones((6, 6)), np.zeros((6, 6)))
        An = fpu.normalize_footprints(A)
        assert isinstance(An, sparse.csc_matrix)
        # sum over a sparse matrix gives a 1 x N np.matrix; numpy >= 2.5 won't compare it to a 1-D array
        np.testing.assert_allclose(np.sqrt(np.asarray(An.power(2).sum(axis=0)).ravel()), [1., 1., 0.])
        # direction unchanged
        np.testing.assert_allclose(An[:, 0].toarray().ravel(), flat(graded_image) / np.linalg.norm(graded_image))

    def test_input_not_modified(self, make_footprints: FootprintBuilder, graded_image: onp.Array2D[np.float64]):
        A = make_footprints(graded_image)
        before = A.toarray().copy()
        fpu.normalize_footprints(A)
        np.testing.assert_array_equal(A.toarray(), before)

    def test_dense_input(self, make_footprints: FootprintBuilder, graded_image: onp.Array2D[np.float64]):
        A = make_footprints(graded_image)
        np.testing.assert_allclose(fpu.normalize_footprints(A.toarray()).toarray(), fpu.normalize_footprints(A).toarray())


class TestThresholdMasks:
    @pytest.mark.parametrize('method, thr, expected', [
        ('max', 0.5, 1),    # strictly greater than 4
        ('max', 0.2, 3),    # > 1.6
        ('max', 0., 4),
        ('nrg', 0.9, 1),    # cumulative energies 64, 80, 84, 85; keep while < 76.5
        ('nrg', 0.95, 2),   # keep while < 80.75
        ('nrg', 1.0, 3),    # the last pixel never satisfies cum < total
    ])
    def test_count_pixels(self, make_footprints: FootprintBuilder, graded_image: onp.Array2D[np.float64], method, thr, expected):
        A = make_footprints(graded_image)
        assert fpu.count_pixels(A, method=method, thr=thr).tolist() == [expected]

    def test_masks_among_nonzero_vs_full(self, make_footprints: FootprintBuilder, graded_image: onp.Array2D[np.float64]):
        A = make_footprints(graded_image)
        (mask_nz,) = fpu.get_threshold_mask_per_comp(A, 'max', 0.3, among_nonzero=True)
        (mask_full,) = fpu.get_threshold_mask_per_comp(A, 'max', 0.3, among_nonzero=False)
        assert mask_nz.shape == (4,)
        np.testing.assert_array_equal(A.data[mask_nz], A.data[A.data > 2.4])
        np.testing.assert_array_equal(mask_full, flat(graded_image) > 2.4)

    def test_nrg_full_mask_positions(self, make_footprints: FootprintBuilder, graded_image: onp.Array2D[np.float64]):
        A = make_footprints(graded_image)
        (mask,) = fpu.get_threshold_mask_per_comp(A, 'nrg', 0.95, among_nonzero=False)
        np.testing.assert_array_equal(mask, flat(graded_image >= 4))

    @pytest.mark.parametrize('method', ['max', 'nrg'])
    def test_empty_component(self, make_footprints: FootprintBuilder, method):
        A = make_footprints(np.zeros((3, 3)))
        (mask_nz,) = fpu.get_threshold_mask_per_comp(A, method, 0.5, among_nonzero=True)
        (mask_full,) = fpu.get_threshold_mask_per_comp(A, method, 0.5, among_nonzero=False)
        assert mask_nz.size == 0
        np.testing.assert_array_equal(mask_full, np.zeros(9, dtype=bool))

    def test_invalid_method(self, make_footprints: FootprintBuilder, graded_image: onp.Array2D[np.float64]):
        with pytest.raises(ValueError):
            list(fpu.get_threshold_mask_per_comp(make_footprints(graded_image), 'mean', 0.5))  # type: ignore

    def test_nrg_ties_kept_together(self, make_footprints: FootprintBuilder):
        img = np.zeros((5, 5))
        img[1:3, 0:4] = 1.  # 8 equal pixels with energy 8
        img[0, :2] = 2.  # 2 pixels with energy 8
        # total energy is 16; without handling ties, with threshold of 0.9 we would exclude 1.6 (1 or 2) 1-valued pixels
        assert fpu.count_pixels(make_footprints(img), method='nrg', thr=0.9).tolist() == [2]


class TestBinarize:
    def test_matches_threshold(self, make_footprints: FootprintBuilder, graded_image: onp.Array2D[np.float64]):
        A = make_footprints(graded_image, graded_image.T)
        B = fpu.binarize_footprints(A, method='max', thr=0.3)
        assert isinstance(B, sparse.csc_matrix) and B.dtype == np.bool_
        assert B.shape == A.shape
        np.testing.assert_array_equal(col_image(B, 0, (6, 6)), graded_image > 2.4)
        np.testing.assert_array_equal(col_image(B, 1, (6, 6)), graded_image.T > 2.4)

    def test_dense_input(self, make_footprints: FootprintBuilder, graded_image: onp.Array2D[np.float64]):
        A = make_footprints(graded_image)
        np.testing.assert_array_equal(fpu.binarize_footprints(A.toarray()).toarray(), fpu.binarize_footprints(A).toarray())

    def test_bool_input_unchanged(self, make_footprints: FootprintBuilder, graded_image: onp.Array2D[np.float64]):
        A = make_footprints(graded_image > 0, dtype=bool)
        B = fpu.binarize_footprints(A, method='max', thr=0.99)  # would remove pixels if re-binarized
        np.testing.assert_array_equal(B.toarray(), A.toarray())

    @pytest.mark.parametrize('nonempty_filter', [np.array([0, 2]), np.array([True, False, True])])
    def test_nonempty_filter(self, make_footprints: FootprintBuilder, graded_image: onp.Array2D[np.float64], nonempty_filter):
        A = make_footprints(graded_image, graded_image, graded_image)
        B = fpu.binarize_footprints(A, method='max', thr=0.3, nonempty_filter=nonempty_filter)
        assert B[:, 0].nnz == 2 and B[:, 1].nnz == 0 and B[:, 2].nnz == 2

    def test_bad_filters(self, make_footprints: FootprintBuilder, graded_image: onp.Array2D[np.float64]):
        A = make_footprints(graded_image, graded_image)
        with pytest.raises(ValueError):
            fpu.binarize_footprints(A, nonempty_filter=np.array([True]))
        with pytest.raises(TypeError):
            fpu.binarize_footprints(A, nonempty_filter=np.array([0.5]))


class TestThresholdInplace:
    def test_values(self, make_footprints: FootprintBuilder, graded_image: onp.Array2D[np.float64]):
        A = make_footprints(graded_image, graded_image.T)
        fpu.threshold_sparse_footprints_inplace(A, method='max', thr=0.3)
        expected = np.where(graded_image > 2.4, graded_image, 0)
        np.testing.assert_array_equal(col_image(A, 0, (6, 6)), expected)
        np.testing.assert_array_equal(col_image(A, 1, (6, 6)), expected.T)

    def test_bboxes_reflect_threshold(self, make_footprints: FootprintBuilder, graded_image: onp.Array2D[np.float64]):
        A = make_footprints(graded_image)
        fpu.threshold_sparse_footprints_inplace(A, method='max', thr=0.3)
        # only (2, 2) and (2, 3) remain
        assert fpu.get_bboxes(A, (6, 6))[0] == BorderSpec(left=2, right=2, top=2, bottom=3)


class TestSplitAndShift:
    dims = (4, 5)

    @pytest.fixture
    def two_plane_A(self, make_footprints: FootprintBuilder):
        rng = np.random.default_rng(0)
        return make_footprints(rng.random((2, *self.dims)), rng.random((2, *self.dims)))

    def test_split(self, two_plane_A):
        planes = fpu.split_footprints(two_plane_A, 2)
        assert len(planes) == 2
        assert all(isinstance(p, sparse.csc_matrix) and p.shape == (20, 2) for p in planes)
        np.testing.assert_array_equal(planes[1].toarray(), two_plane_A.toarray()[20:])

    def test_split_uneven(self, two_plane_A):
        with pytest.raises(ValueError):
            fpu.split_footprints(two_plane_A, 3)

    def test_split_and_shift(self, two_plane_A):
        planes = fpu.split_and_shift_footprints(two_plane_A, self.dims, x_shifts=np.array([0., 1.]),
                                                y_shifts=np.array([0., -1.]), subpixel_shift=False)
        np.testing.assert_array_equal(planes[0].toarray(), two_plane_A.toarray()[:20])
        expected = fpu.shift_footprints_rounded(two_plane_A[20:, :], x_shift=1, y_shift=-1, dims=self.dims)
        np.testing.assert_array_equal(planes[1].toarray(), expected.toarray())

    def test_split_and_shift_errors(self, two_plane_A):
        with pytest.raises(TypeError):
            fpu.split_and_shift_footprints(two_plane_A, self.dims, np.zeros((2, 1)), np.zeros(2))  # type: ignore
        with pytest.raises(TypeError):
            fpu.split_and_shift_footprints(two_plane_A, self.dims, np.zeros(2), np.zeros(3))
        with pytest.raises(ValueError):
            fpu.split_and_shift_footprints(two_plane_A, (5, 5), np.zeros(2), np.zeros(2))


class TestCollapse:
    dims = (4, 5)

    @pytest.fixture
    def planes(self):
        rng = np.random.default_rng(1)
        return rng.random((2, *self.dims))

    def test_sum(self, make_footprints: FootprintBuilder, planes):
        xy = fpu.collapse_footprints_to_xy(make_footprints(planes), self.dims, n_planes=2, method='sum')
        assert xy.shape == (20, 1)
        np.testing.assert_allclose(col_image(xy, 0, self.dims), planes[0] + planes[1])

    def test_nrg(self, make_footprints: FootprintBuilder, planes):
        xy = fpu.collapse_footprints_to_xy(make_footprints(planes), self.dims, n_planes=2, method='nrg')
        np.testing.assert_allclose(col_image(xy, 0, self.dims), np.hypot(planes[0], planes[1]))

    def test_invalid_method(self, make_footprints: FootprintBuilder, planes):
        with pytest.raises(ValueError):
            fpu.collapse_footprints_to_xy(make_footprints(planes), self.dims, n_planes=2, method='max')  # type: ignore

    def test_with_shift(self, make_footprints: FootprintBuilder, planes):
        xy = fpu.collapse_footprints_to_xy(make_footprints(planes), self.dims, n_planes=2,
                                           x_shifts=np.array([0., 1.]), subpixel_shift=False)
        shifted = np.zeros(self.dims)
        shifted[:, 1:] = planes[1][:, :-1]
        np.testing.assert_allclose(col_image(xy, 0, self.dims), planes[0] + shifted)


class TestBinarizeAndCollapse:
    def test_union_of_planes(self, make_footprints: FootprintBuilder):
        """
        Note: the docstring says the planes are combined by taking the *intersection*, but that would
        make any cell present on only one plane empty. The code takes the union, which is what this
        test expects.
        """
        dims = (5, 5)
        cell0 = np.zeros((2, *dims))
        cell0[0, 1:3, 1:3] = 1.      # plane 0 only
        cell1 = np.zeros((2, *dims))
        cell1[0, 2:4, 2:4] = 1.
        cell1[1, 3:5, 3:5] = 1.      # overlaps plane 0 at (3, 3)

        xy = fpu.binarize_and_collapse_to_xy(make_footprints(cell0, cell1), dims, n_planes=2, method='max', thr=0.)
        assert xy.dtype == np.bool_
        np.testing.assert_array_equal(col_image(xy, 0, dims), cell0[0] > 0)
        np.testing.assert_array_equal(col_image(xy, 1, dims), (cell1[0] > 0) | (cell1[1] > 0))


class TestBboxes:
    dims = (8, 10)

    @pytest.fixture
    def img(self):
        img = np.zeros(self.dims)
        img[2:5, 3:7] = 1.   # rows 2..4, cols 3..6
        return img

    def test_sparse_and_dense(self, make_footprints: FootprintBuilder, img):
        A = make_footprints(img, np.zeros(self.dims))
        expected = [BorderSpec(top=2, bottom=3, left=3, right=3), BorderSpec.maximal(self.dims)]
        assert fpu.get_bboxes(A, self.dims) == expected
        assert fpu.get_bboxes(A.toarray(), self.dims) == expected

    @pytest.mark.parametrize('nonempty_filter', [np.array([False, True]), np.array([1])])
    def test_filter(self, make_footprints: FootprintBuilder, img, nonempty_filter):
        A = make_footprints(img, img)
        bboxes = fpu.get_bboxes(A, self.dims, nonempty_filter=nonempty_filter)
        assert bboxes[0] == BorderSpec.maximal(self.dims)
        assert bboxes[1] == BorderSpec(top=2, bottom=3, left=3, right=3)

    def test_expand_radius(self, make_footprints: FootprintBuilder, img):
        (bbox,) = fpu.get_bboxes(make_footprints(img), self.dims, expand_radius=3)
        assert bbox == BorderSpec(top=0, bottom=0, left=0, right=0)
        (bbox,) = fpu.get_bboxes(make_footprints(img), self.dims, expand_radius=1)
        assert bbox == BorderSpec(top=1, bottom=2, left=2, right=2)

    def test_negative_radius(self, make_footprints: FootprintBuilder, img):
        with pytest.raises(ValueError):
            fpu.get_bboxes(make_footprints(img), self.dims, expand_radius=-1)

    def test_explicit_zeros_ignored(self, make_footprints: FootprintBuilder, img):
        A = make_footprints(img)
        A[0, 0] = 1.
        A[0, 0] = 0.  # now an explicitly stored zero at (0, 0)
        assert A.nnz == 13
        assert fpu.get_bboxes(A, self.dims)[0] == BorderSpec(top=2, bottom=3, left=3, right=3)


class TestComs3d:
    plane_shape = (4, 5)

    @pytest.fixture
    def A(self, make_footprints: FootprintBuilder) -> sparse.csc_matrix:
        """Two planes. cell 0: pixel (1, 2) on both planes, equal weight; cell 1: pixel (3, 4) on plane 1 only."""
        cell0 = np.zeros((2, *self.plane_shape))
        cell0[:, 1, 2] = 1.
        cell1 = np.zeros((2, *self.plane_shape))
        cell1[1, 3, 4] = 2.
        return make_footprints(cell0, cell1)

    def test_um_uniform_spacing(self, A: sparse.csc_matrix):
        coms = fpu.get_coms_3d(A, self.plane_shape, um_per_pixel_x=2., um_per_pixel_y=3., depths=np.array([0., -10.]), unit='um')
        assert list(coms.columns) == ['y', 'x', 'plane']
        np.testing.assert_allclose(coms.to_numpy(), [[3., 4., -5.], [9., 8., -10.]])
        assert coms.um_per_pixel == {'y': 3., 'x': 2., 'plane': -10.}
        assert all(dt.unit == 'um' for dt in coms.dtypes)

    def test_pixels_uniform_spacing(self, A: sparse.csc_matrix):
        coms = fpu.get_coms_3d(A, self.plane_shape, um_per_pixel_x=2., um_per_pixel_y=3., depths=np.array([0., -10.]))
        np.testing.assert_allclose(coms.to_numpy(), [[1., 2., 0.5], [3., 4., 1.]])
        assert all(dt.unit == 'pixels' for dt in coms.dtypes)

    @pytest.fixture
    def A3(self, make_footprints: FootprintBuilder) -> sparse.csc_matrix:
        """Three planes. cell 0: plane 0; cell 1: planes 1 and 2 with equal weight"""
        cell0 = np.zeros((3, *self.plane_shape))
        cell0[0, 0, 0] = 1.
        cell1 = np.zeros((3, *self.plane_shape))
        cell1[1:, 2, 2] = 1.
        return make_footprints(cell0, cell1)

    def test_pixels_nonuniform_spacing_interpolates_plane_index(self, A3: sparse.csc_matrix):
        coms = fpu.get_coms_3d(A3, self.plane_shape, 1., 1., depths=np.array([0., -10., -30.]))
        np.testing.assert_allclose(coms['plane'].to_numpy(), [0., 1.5])  # z = -20 um is halfway between planes 1 and 2
        np.testing.assert_allclose(coms[['y', 'x']].to_numpy(), [[0., 0.], [2., 2.]])
        assert all(dt.unit == 'pixels' for dt in coms.dtypes)

    def test_um_nonuniform_spacing(self, A3: sparse.csc_matrix):
        coms = fpu.get_coms_3d(A3, self.plane_shape, 1., 1., depths=np.array([0., -10., -30.]), unit='um')
        np.testing.assert_allclose(coms['plane'].to_numpy(), [0., -20.])
        assert coms.um_per_pixel['plane'] is None

    def test_single_plane(self, make_footprints: FootprintBuilder):
        img = np.zeros(self.plane_shape)
        img[1, 1] = 1.
        coms = fpu.get_coms_3d(make_footprints(img), self.plane_shape, 1., 1., depths=np.array([0.]))
        np.testing.assert_allclose(coms.to_numpy(), [[1., 1., 0.]])

    def test_pixels_plane_is_index_for_nonzero_start(self, A: sparse.csc_matrix):
        """Ensure that when pixels are requested, the plane COM values are (fractional) plane indices, even when plane spacing is uniform"""
        coms = fpu.get_coms_3d(A, self.plane_shape, 2., 3., depths=np.array([10., 20.]), unit='pixels')
        np.testing.assert_allclose(coms['plane'].to_numpy(), [0.5, 1.])


class TestSmooth:
    dims = (20, 20)

    @pytest.fixture
    def imgs(self):
        center = np.zeros(self.dims)
        center[10, 10] = 1.
        center[11, 10] = 0.5
        corner = np.zeros(self.dims)
        corner[0, 1] = 1.
        return [center, corner]

    @pytest.mark.parametrize('dense', [False, True])
    def test_matches_full_image_filter(self, make_footprints: FootprintBuilder, imgs, dense):
        """Filtering only within the expanded bounding box should equal filtering the whole image"""
        A = make_footprints(*imgs)
        sigma, truncate = 1.5, 4.
        radius = round(sigma * truncate)
        res, _ = fpu.smooth_footprints(A.toarray() if dense else A, self.dims, sigma, truncate_sigmas=truncate)
        assert res.shape == A.shape
        for c, img in enumerate(imgs):
            expected = gaussian_filter(img, sigma, mode='nearest', radius=radius)
            np.testing.assert_allclose(col_image(res, c, self.dims), expected, atol=1e-12)

    def test_updated_bboxes(self, make_footprints: FootprintBuilder, imgs):
        A = make_footprints(*imgs)
        bboxes = fpu.get_bboxes(A, self.dims)
        _, bboxes_new = fpu.smooth_footprints(A, self.dims, sigma=1., truncate_sigmas=2., bboxes=bboxes)
        assert bboxes_new == [b.decreased(2) for b in bboxes]

    def test_unprocessed_and_empty_columns_are_zero(self, make_footprints: FootprintBuilder, imgs):
        A = make_footprints(imgs[0], np.zeros(self.dims), imgs[1])
        res, _ = fpu.smooth_footprints(A, self.dims, sigma=1., nonempty_filter=np.array([True, True, False]))
        assert res[:, 0].nnz > 0
        assert res[:, 1].nnz == 0
        assert res[:, 2].nnz == 0

    def test_mass_preserved_away_from_edges(self, make_footprints: FootprintBuilder, imgs):
        res, _ = fpu.smooth_footprints(make_footprints(imgs[0]), self.dims, sigma=1.)
        assert res.sum() == pytest.approx(1.5)


class TestShift:
    dims = (5, 6)

    @pytest.fixture
    def img(self):
        return np.random.default_rng(3).random(self.dims) + 0.1

    def test_integer_shift(self, make_footprints: FootprintBuilder, img):
        res = fpu.shift_footprints(make_footprints(img), x_shift=2, y_shift=1, dims=self.dims)
        expected = np.zeros(self.dims)
        expected[1:, 2:] = img[:-1, :-2]
        np.testing.assert_allclose(col_image(res, 0, self.dims), expected, atol=1e-12)

    def test_zero_shift_copies(self, make_footprints: FootprintBuilder, img):
        A = make_footprints(img)
        res = fpu.shift_footprints(A, 0, 0, self.dims)
        assert res is not A
        res.data[:] = 0
        assert A.sum() > 0

    def test_half_pixel(self, make_footprints: FootprintBuilder):
        img = np.zeros(self.dims)
        img[2, 2] = 1.
        res = col_image(fpu.shift_footprints(make_footprints(img), x_shift=0.5, y_shift=0, dims=self.dims), 0, self.dims)
        assert res[2, 2] == pytest.approx(0.5)
        assert res[2, 3] == pytest.approx(0.5)
        assert res.sum() == pytest.approx(1.)

    def test_dtype_preserved(self, make_footprints: FootprintBuilder, img):
        res = fpu.shift_footprints(make_footprints(img, dtype=np.float32), 1, 0, self.dims)
        assert res.dtype == np.float32


class TestShiftRounded:
    dims = (5, 6)

    @pytest.fixture
    def A(self, make_footprints: FootprintBuilder):
        """4 components, including empty ones in the middle and at the end, to exercise indptr handling"""
        rng = np.random.default_rng(4)
        a = rng.random(self.dims) + 0.1
        b = np.zeros(self.dims)
        b[0, 0] = 1.
        b[4, 5] = 2.
        return make_footprints(a, np.zeros(self.dims), b, np.zeros(self.dims))

    @pytest.mark.parametrize('x_shift, y_shift', [(1, 0), (0, 1), (-2, 1), (3, -4), (-1, -1), (6, 0), (0, -5)])
    def test_matches_interpolating_shift(self, A, x_shift, y_shift):
        res = fpu.shift_footprints_rounded(A, x_shift, y_shift, self.dims)
        expected = fpu.shift_footprints(A, x_shift, y_shift, self.dims)
        assert isinstance(res, sparse.csc_matrix)
        np.testing.assert_allclose(res.toarray(), expected.toarray(), atol=1e-12)

    def test_rounds_shifts(self, A):
        np.testing.assert_array_equal(fpu.shift_footprints_rounded(A, 1.4, -0.6, self.dims).toarray(),
                                      fpu.shift_footprints_rounded(A, 1, -1, self.dims).toarray())

    def test_rounds_to_zero_copies(self, A):
        res = fpu.shift_footprints_rounded(A, 0.3, -0.2, self.dims)
        assert res is not A
        np.testing.assert_array_equal(res.toarray(), A.toarray())

    def test_dense_input(self, A):
        np.testing.assert_array_equal(fpu.shift_footprints_rounded(A.toarray(), 1, 1, self.dims).toarray(),
                                      fpu.shift_footprints_rounded(A, 1, 1, self.dims).toarray())


class TestMapFootprints:
    dims = (5, 6)

    @staticmethod
    def maps(dims, dx=0.):
        y, x = np.indices(dims, dtype=np.float32)
        return x + np.float32(dx), y

    def test_identity(self, make_footprints: FootprintBuilder):
        img = np.random.default_rng(5).random(self.dims)
        res = fpu.map_footprints(make_footprints(img), self.maps(self.dims))
        assert res.dtype == np.float32
        np.testing.assert_allclose(col_image(res, 0, self.dims), img, atol=1e-6)

    def test_translation(self, make_footprints: FootprintBuilder):
        img = np.random.default_rng(5).random(self.dims)
        res = fpu.map_footprints(make_footprints(img), self.maps(self.dims, dx=1))
        # output(y, x) = input(y, x + 1): content moves left by 1 and the last column is empty
        np.testing.assert_allclose(col_image(res, 0, self.dims)[:, :-1], img[:, 1:], atol=1e-6)
        np.testing.assert_array_equal(col_image(res, 0, self.dims)[:, -1], 0)

    def test_none(self, make_footprints: FootprintBuilder):
        A = make_footprints(np.ones(self.dims))
        res = fpu.map_footprints(A, (None, None))
        assert res is not A
        np.testing.assert_array_equal(res.toarray(), A.toarray())

    def test_partial_none(self, make_footprints: FootprintBuilder):
        with pytest.raises(ValueError):
            fpu.map_footprints(make_footprints(np.ones(self.dims)), (self.maps(self.dims)[0], None))


class TestSeeds:
    def test_from_masks(self):
        masks = np.array([[0, 1, 1],
                          [2, 0, 1],
                          [2, 2, 0]])
        seed = fpu.make_spatial_seed_from_masks(masks)
        assert seed.shape == (9, 2) and seed.dtype == np.bool_
        np.testing.assert_array_equal(seed.toarray()[:, 0], flat(masks == 1))
        np.testing.assert_array_equal(seed.toarray()[:, 1], flat(masks == 2))

    def test_from_empty_masks(self):
        assert fpu.make_spatial_seed_from_masks(np.zeros((3, 3), dtype=int)).shape == (9, 0)

    @pytest.fixture
    def fake_extract(self, monkeypatch: pytest.MonkeyPatch) -> list[tuple[np.ndarray, dict]]:
        """
        Replace the CaImAn-based mask extraction with one component made of all pixels > 0.5
        Returns a list that is populated with the arguments to my_extract_binary_masks_from_structural_channel
        """
        calls = []
        def fake(Y, **kwargs):
            calls.append((Y.copy(), kwargs))
            mask = flat(Y > 0.5)
            return sparse.csc_array(mask[:, np.newaxis]), None
        monkeypatch.setattr(fpu.cmcustom, 'my_extract_binary_masks_from_structural_channel', fake)
        return calls

    def test_caiman_seed_accounts_for_border(self, fake_extract: list[tuple[np.ndarray, dict]]):
        proj = np.zeros((6, 8))
        proj[2, 3] = 1.
        mask_extract_args = cmp.CaimanMaskExtractArgs(gSig=3)
        seed = fpu.make_spatial_seed_caiman(proj, [BorderSpec(left=2, top=1)], mask_extract_args)
        assert seed.shape == (48, 1)
        np.testing.assert_array_equal(seed.toarray()[:, 0], flat(proj > 0.5))
        # extraction only saw the center of the plane, and got the other parameters
        assert len(fake_extract) == 1
        Y, kwargs = fake_extract[0]
        assert Y.shape == (5, 6)
        assert kwargs.get('gSig') == 3

    def test_caiman_seed_multiple_planes(self, fake_extract: list[tuple[np.ndarray, dict]]):
        proj = np.zeros((6, 16))   # 2 planes of (6, 8) concatenated along axis 1
        proj[2, 3] = 1.
        proj[4, 13] = 1.
        seed = fpu.make_spatial_seed_caiman(proj, [BorderSpec(), BorderSpec(left=1)])
        assert seed.shape == (96, 2)
        dense = seed.toarray()
        np.testing.assert_array_equal(np.flatnonzero(dense[:, 0]), [2 + 6 * 3])
        np.testing.assert_array_equal(np.flatnonzero(dense[:, 1]), [48 + 4 + 6 * 5])

    def _seed_params(self, **overrides) -> cmp.SeedParams:
        params = cmp.SeedParams(
            use_cellpose=False, gSig=None, blur_type='gaussian', blur_gSig_multiple=None,
            min_area_size=10, min_hole_size=5, expand_method='closing', selem=np.ones((3, 3))
        )

        if overrides:
            params = params.replace(**overrides)
        return params

    def test_make_spatial_seed_fills_params(self, fake_extract: list[tuple[np.ndarray, dict]]):
        proj = np.zeros((6, 8))
        proj[1, 1] = 1.
        seed = fpu.make_spatial_seed(proj, self._seed_params(), borders=[BorderSpec()], default_gSig=7)
        assert seed.shape == (48, 1)
        assert len(fake_extract) == 1
        _, kwargs = fake_extract[0]
        assert kwargs['gSig'] == 7
        assert kwargs['min_area_size'] == 10 and kwargs['expand_method'] == 'closing'

    def test_make_spatial_seed_explicit_gsig(self, fake_extract: list[tuple[np.ndarray, dict]]):
        fpu.make_spatial_seed(np.zeros((4, 4)), self._seed_params(gSig=3), borders=[BorderSpec()])
        assert len(fake_extract) == 1
        _, kwargs, = fake_extract[0]
        assert kwargs['gSig'] == 3

    def test_make_spatial_seed_requires_extra(self):
        with pytest.raises(RuntimeError):
            fpu.make_spatial_seed(np.zeros((4, 4)), self._seed_params(), None)


def test_plot_masks():
    masks = np.array([[0, 1], [2, 2]])
    fig = fpu.plot_masks(masks, background=np.ones((2, 2)))
    try:
        assert len(fig.axes) == 1
    finally:
        plt.close(fig)
