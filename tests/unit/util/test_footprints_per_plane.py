"""Tests for FootprintsPerPlane and helpers that operate on lists of them (cmcode.util.footprints)"""
from collections.abc import Sequence
import copy
from types import SimpleNamespace
from typing import TypedDict
import warnings

import numpy as np
import optype.numpy as onp
import pytest

from cmcode.util import footprints as fpu
from cmcode.util.footprints import FootprintsPerPlane
from cmcode.util.image import BorderSpec
from tests.conftest import FootprintBuilder

DIMS = (6, 7)


def make_fpp(make_footprints: FootprintBuilder, cells: list[np.ndarray], z_positions=(0., -10.), dims=DIMS,
             source_session='1', space_of_session='1') -> FootprintsPerPlane:
    """Build a FootprintsPerPlane the same way load_from_session_obj does, from (planes, Y, X) arrays"""
    fp = FootprintsPerPlane(
        dims=dims,
        data=make_footprints(*cells),
        z_positions=np.array(z_positions),
        n_pixels_per_plane=np.zeros((len(z_positions), len(cells)), dtype=int),
        bboxes=[],
        footprint_type='raw',
        source_session=source_session,
        space_of_session=space_of_session,
    )
    fp.recalc_nonempty()
    fp.recalc_bboxes()
    return fp


def cell_planes(*plane_images: np.ndarray) -> np.ndarray:
    return np.stack(plane_images)


@pytest.fixture
def cells() -> list[np.ndarray]:
    """
    5 cells on 2 planes of size (6, 7):
      0: plane 0 rows 1-2, cols 1-3 (6 px)
      1: empty (empty column in the middle)
      2: plane 0 single pixel (4, 5) with value 0.5; plane 1 rows 3-5, cols 4-6 (9 px)
      3: plane 1 rows 0-1, cols 0-1 (4 px)
      4: empty (trailing empty column)
    """
    out = [np.zeros((2, *DIMS)) for _ in range(5)]
    out[0][0, 1:3, 1:4] = 1.
    out[2][0, 4, 5] = 0.5
    out[2][1, 3:6, 4:7] = 1.
    out[3][1, 0:2, 0:2] = 1.
    return out


@pytest.fixture
def fpp(make_footprints, cells) -> FootprintsPerPlane:
    return make_fpp(make_footprints, cells)


class TestBasics:
    def test_properties(self, fpp):
        assert fpp.n_planes == 2
        assert fpp.plane_pix == 42

    def test_recalc_nonempty(self, fpp: FootprintsPerPlane):
        np.testing.assert_array_equal(fpp.n_pixels_per_plane, [[6, 0, 1, 0, 0], [0, 0, 9, 4, 0]])
        np.testing.assert_array_equal(fpp.nonempty, fpp.n_pixels_per_plane > 0)

    def test_recalc_bboxes(self, fpp: FootprintsPerPlane):
        maximal = BorderSpec.maximal(DIMS)
        assert fpp.bboxes[0] == [BorderSpec(top=1, bottom=3, left=1, right=3), maximal,
                                 BorderSpec(top=4, bottom=1, left=5, right=1), maximal, maximal]
        assert fpp.bboxes[1] == [maximal, maximal, BorderSpec(top=3, bottom=0, left=4, right=0),
                                 BorderSpec(top=0, bottom=4, left=0, right=5), maximal]

    def test_plane_data(self, fpp: FootprintsPerPlane):
        np.testing.assert_array_equal(fpp.plane_data(1).toarray(), fpp.data[42:, :].toarray())
        with pytest.raises(ValueError):
            fpp.plane_data(2)
        with pytest.raises(ValueError):
            fpp.plane_data(-1)

    def test_planes(self, fpp: FootprintsPerPlane):
        planes = list(fpp.planes)
        assert len(planes) == 2
        np.testing.assert_array_equal(planes[0].toarray(), fpp.plane_data(0).toarray())


class TestSelectAndCopy:
    @pytest.mark.parametrize('index, expected', [
        (np.array([2, 0]), [2, 0]),
        (np.array([False, False, True, True, False]), [2, 3]),
        (slice(1, 3), [1, 2]),
        ([3], [3]),
    ])
    def test_select(self, fpp: FootprintsPerPlane, index, expected):
        sub = fpp.select_and_copy(index)
        np.testing.assert_array_equal(sub.data.toarray(), fpp.data.toarray()[:, expected])
        np.testing.assert_array_equal(sub.n_pixels_per_plane, fpp.n_pixels_per_plane[:, expected])
        assert sub.bboxes == [[plane[i] for i in expected] for plane in fpp.bboxes]
        assert (sub.dims, sub.footprint_type, sub.source_session) == (fpp.dims, fpp.footprint_type, fpp.source_session)

    def test_original_unchanged(self, fpp: FootprintsPerPlane):
        before = fpp.data.toarray().copy()
        sub = fpp.select_and_copy(np.array([0]))
        sub.binarize()
        np.testing.assert_array_equal(fpp.data.toarray(), before)
        assert fpp.footprint_type == 'raw'


class TestBinarize:
    def test_planewise(self, fpp: FootprintsPerPlane):
        fpp.binarize(method='max', thr=0.6)
        assert fpp.footprint_type == 'binary'
        assert fpp.data.dtype == np.bool_
        # cell 2's plane-0 pixel (0.5) is the max of its own plane, so it is kept
        np.testing.assert_array_equal(fpp.n_pixels_per_plane, [[6, 0, 1, 0, 0], [0, 0, 9, 4, 0]])

    def test_not_planewise(self, fpp: FootprintsPerPlane):
        fpp.binarize(planewise=False, method='max', thr=0.6)
        # now thresholded relative to the max over both planes (1.0), so 0.5 is dropped
        np.testing.assert_array_equal(fpp.n_pixels_per_plane, [[6, 0, 0, 0, 0], [0, 0, 9, 4, 0]])
        assert fpp.footprint_type == 'binary'

    def test_already_binary_is_noop(self, fpp: FootprintsPerPlane):
        fpp.binarize(method='max', thr=0.)
        data_before = fpp.data
        fpp.binarize(method='max', thr=0.99)
        assert fpp.data is data_before

    def test_does_not_create_explicit_zeros(self, fpp: FootprintsPerPlane):
        fpp.binarize(planewise=False, method='max', thr=0.6)
        assert fpp.data.nnz == fpp.data.count_nonzero()


class TestSmooth:
    def test_type_and_bboxes(self, fpp: FootprintsPerPlane):
        fpp.binarize(method='max', thr=0.)
        bboxes_before = copy.deepcopy(fpp.bboxes)
        fpp.smooth(sigma=0.5, truncate_sigmas=2.)  # radius 1
        assert fpp.footprint_type == 'likelihood'
        assert fpp.data.shape == (84, 5)
        # bounding boxes of nonempty cells grow by the filter radius
        assert fpp.bboxes[0][0] == bboxes_before[0][0].decreased(1)
        assert fpp.bboxes[1][2] == bboxes_before[1][2].decreased(1)

    def test_empty_planes_stay_empty(self, fpp: FootprintsPerPlane):
        fpp.binarize(method='max', thr=0.)
        fpp.smooth(sigma=1.)
        for k_plane, plane in enumerate(fpp.planes):
            for c in range(5):
                if not fpp.nonempty[k_plane, c]:
                    assert plane[:, c].nnz == 0

    def test_shallow_copy_protects_original(self, fpp: FootprintsPerPlane):
        fpp.binarize(method='max', thr=0.)
        bboxes_before = copy.deepcopy(fpp.bboxes)
        data_before = fpp.data
        fpp2 = copy.copy(fpp)
        fpp2.smooth(sigma=1.)
        assert fpp.data is data_before
        assert fpp.bboxes == bboxes_before


def remap_stack(dims, dx=0., width_factor=1) -> np.ndarray:
    """(2, Y, X) array of (x_remap, y_remap) for a translation; output(y, x) = input(y, x + dx)"""
    y, x = np.indices((dims[0], dims[1] * width_factor), dtype=np.float32)
    return np.stack([x + np.float32(dx), y])


class TestRemap:
    def test_flat_identity(self, fpp: FootprintsPerPlane):
        before = fpp.data.toarray().copy()
        fpp.remap(remap_stack(DIMS), to_sess='2')
        np.testing.assert_allclose(fpp.data.toarray(), before)
        assert fpp.space_of_session == '2'

    def test_dict_of_mappings(self, fpp: FootprintsPerPlane):
        fpp.remap({'2': remap_stack(DIMS), '3': remap_stack(DIMS, dx=1)}, to_sess='3')
        assert fpp.space_of_session == '3'
        # cell 3 (plane 1, cols 0-1) moves left by 1, so only col 0 remains
        np.testing.assert_array_equal(fpp.n_pixels_per_plane[:, 3], [0, 2])
        assert fpp.bboxes[1][3] == BorderSpec(top=0, bottom=4, left=0, right=6)

    def test_dict_requires_to_sess(self, fpp: FootprintsPerPlane):
        with pytest.raises(TypeError):
            fpp.remap({'2': remap_stack(DIMS)})

    def test_bad_first_dim(self, fpp):
        with pytest.raises(TypeError):
            fpp.remap(np.zeros((3, *DIMS), dtype=np.float32))

    def test_planewise_identity(self, fpp: FootprintsPerPlane):
        """A mapping over the concatenated planes (width = n_planes * plane width) is applied plane by plane"""
        before = fpp.data.toarray().copy()
        fpp.remap(remap_stack(DIMS, width_factor=2), to_sess='2')
        np.testing.assert_allclose(fpp.data.toarray(), before)

    def test_planewise_translation_does_not_leak_between_planes(self, fpp: FootprintsPerPlane):
        # shifting content left by 1 over the concatenated image would move plane 1's column 0 into plane 0
        fpp.remap(remap_stack(DIMS, dx=1, width_factor=2), to_sess='2')
        np.testing.assert_array_equal(fpp.n_pixels_per_plane[:, 3], [0, 2])

    def test_mismatched_shape_raises(self, fpp: FootprintsPerPlane):
        with pytest.raises(ValueError):
            fpp.remap(remap_stack((5, 5)), to_sess='2')


class TestThumbnail:
    dims = (20, 20)

    @pytest.fixture
    def thumb_fpp(self, make_footprints: FootprintBuilder) -> FootprintsPerPlane:
        cell0 = np.zeros((2, *self.dims))
        cell0[0, 8:12, 8:12] = 1.   # 16 px
        cell0[1, 9:11, 9:11] = 1.   # 4 px
        cell1 = np.zeros((2, *self.dims))
        cell1[0, 0:4, 0:4] = 1.     # in the corner
        cell1[1, 0:2, 0:2] = 1.
        cell2 = np.zeros((2, *self.dims))
        cell2[0, 8:12, 8:12] = 1.   # same as cell 0 but plane 0 only
        return make_fpp(make_footprints, [cell0, cell1, cell2], dims=self.dims)

    @pytest.fixture
    def projections(self) -> tuple[onp.Array2D[np.floating], onp.Array2D[np.floating]]:
        p0 = np.arange(np.prod(self.dims), dtype=float).reshape(self.dims)
        return p0, 2 * p0 + 1

    def test_weighted_expanded(self, thumb_fpp: FootprintsPerPlane, projections: Sequence[onp.Array2D[np.floating]]):
        # 4x4 ROI + padding 2 on each side -> 8x8 box at rows/cols 6..13
        thumb = thumb_fpp.extract_roi_thumbnail(0, projections, box_size=6, padding=2)
        assert thumb.shape == (8, 8)
        expected = (16 * projections[0] + 4 * projections[1]) / 20
        np.testing.assert_allclose(thumb, expected[6:14, 6:14])

    def test_unweighted(self, thumb_fpp: FootprintsPerPlane, projections: Sequence[onp.Array2D[np.floating]]):
        thumb = thumb_fpp.extract_roi_thumbnail(0, projections, box_size=6, padding=2, weighted=False)
        np.testing.assert_allclose(thumb, ((projections[0] + projections[1]) / 2)[6:14, 6:14])

    def test_fixed_size(self, thumb_fpp: FootprintsPerPlane, projections: Sequence[onp.Array2D[np.floating]]):
        thumb = thumb_fpp.extract_roi_thumbnail(0, projections, box_size=6, expand_box_to_contain=False, weighted=False)
        assert thumb.shape == (6, 6)
        np.testing.assert_allclose(thumb, ((projections[0] + projections[1]) / 2)[7:13, 7:13])

    def test_clipped_at_edge(self, thumb_fpp: FootprintsPerPlane, projections: Sequence[onp.Array2D[np.floating]]):
        thumb = thumb_fpp.extract_roi_thumbnail(1, projections, box_size=6, padding=2, edge_fill_value=-1.)
        assert thumb.shape == (8, 8)
        expected = (16 * projections[0] + 4 * projections[1]) / 20
        np.testing.assert_allclose(thumb[2:, 2:], expected[:6, :6])
        assert np.all(thumb[:2, :] == -1) and np.all(thumb[:, :2] == -1)

    def test_roi_on_subset_of_planes_weighted(self, thumb_fpp: FootprintsPerPlane, projections: Sequence[onp.Array2D[np.floating]]):
        thumb = thumb_fpp.extract_roi_thumbnail(2, projections, box_size=6, padding=2)
        np.testing.assert_allclose(thumb, projections[0][6:14, 6:14])

    def test_roi_on_subset_of_planes_unweighted(self, thumb_fpp: FootprintsPerPlane, projections: Sequence[onp.Array2D[np.floating]]):
        thumb = thumb_fpp.extract_roi_thumbnail(2, projections, box_size=6, padding=2, weighted=False)
        np.testing.assert_allclose(thumb, projections[0][6:14, 6:14])


class TestValidateSameSession:
    def test_all_same(self):
        fpu.validate_all_mapped_to_same_session([SimpleNamespace(space_of_session='a')] * 3)  # type: ignore

    def test_different_raises(self):
        with pytest.raises(RuntimeError):
            fpu.validate_all_mapped_to_same_session(
                [SimpleNamespace(space_of_session='a'), SimpleNamespace(space_of_session='b')])  # type: ignore

    def test_unknown_warns_once(self):
        with warnings.catch_warnings(record=True) as record:
            warnings.simplefilter('always')
            fpu.validate_all_mapped_to_same_session(
                [SimpleNamespace(space_of_session=None), SimpleNamespace(space_of_session='a'),
                 SimpleNamespace(space_of_session=None)])  # type: ignore
        assert len(record) == 1


class TwoSessions(TypedDict):
    fpp: tuple[FootprintsPerPlane, FootprintsPerPlane]
    matchings: tuple[onp.Array1D[np.integer], onp.Array1D[np.integer]]
    matched_cells: tuple[onp.Array3D[np.floating], onp.Array3D[np.floating]]

@pytest.fixture
def two_sessions(make_footprints: FootprintBuilder) -> TwoSessions:
    """
    Make 2 FootprintsPerPlane objects, one assumed to be mapped to the space of the other.
    Session A (z = 0, -10): cell 0 -> union id 5, cell 1 -> union id 0 (plane 0)
    Session B (z = -5, -15): cell 0 -> union id 0 (plane 1)
    """
    a0 = np.zeros((2, *DIMS))
    a0[0, 0, 0] = 1.
    a1 = np.zeros((2, *DIMS))
    a1[0, 2:4, 2:4] = 0.5
    a1[0, 3, 3] = 0.25
    b0 = np.zeros((2, *DIMS))
    b0[1, 3:5, 3:5] = 0.75
    fp_a = make_fpp(make_footprints, [a0, a1], z_positions=(0., -10.), space_of_session='A')
    fp_b = make_fpp(make_footprints, [b0], z_positions=(-5., -15.), source_session='B', space_of_session='A')

    return TwoSessions(
        fpp=(fp_a, fp_b),
        matchings=(np.array([5, 0]), np.array([0])),
        matched_cells=(a1[0], b0[1])
    )


class TestMaxprojPerCell:
    def test_max_over_sessions(self, two_sessions: TwoSessions):
        fps = two_sessions['fpp']
        matchings = two_sessions['matchings']
        a_img, b_img = two_sessions['matched_cells']
        borders = [BorderSpec(1, 1, 1, 1)] * 6
        maxproj = fpu.maxproj_per_cell(fps, matchings, borders)
        res = maxproj(0)
        assert res.shape == (4, 5)
        np.testing.assert_allclose(res, np.maximum(a_img, b_img)[1:5, 1:6])

    def test_unmatched_is_zero(self, two_sessions: TwoSessions):
        borders = [BorderSpec(1, 1, 1, 1)] * 6
        np.testing.assert_array_equal(
            fpu.maxproj_per_cell(two_sessions['fpp'], two_sessions['matchings'], borders)(3), np.zeros((4, 5)))

    def test_cached(self, two_sessions: TwoSessions):
        maxproj = fpu.maxproj_per_cell(two_sessions['fpp'], two_sessions['matchings'], [BorderSpec()] * 6, cached=True)
        assert maxproj(0) is maxproj(0)

    def test_requires_same_space(self, two_sessions: TwoSessions):
        fps = two_sessions['fpp']
        matchings = two_sessions['matchings']
        fps[1].space_of_session = 'B'
        with pytest.raises(RuntimeError):
            fpu.maxproj_per_cell(fps, matchings, [BorderSpec()] * 6)
