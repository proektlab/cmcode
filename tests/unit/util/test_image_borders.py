"""Tests for BorderSpec and BorderedImage in cmcode.util.image"""
from dataclasses import replace
import itertools
import pickle

import numpy as np
import pytest

from cmcode.util.image import BorderSpec, BorderedImage

from tests.helpers import identity_maps


def sides(bs: BorderSpec) -> tuple[float, float, float, float]:
    """(left, right, top, bottom) subpixel values"""
    return (bs.left_subpix, bs.right_subpix, bs.top_subpix, bs.bottom_subpix)


class TestConstruction:
    def test_positional_order_and_defaults(self):
        assert sides(BorderSpec(1, 2, 3, 4)) == (1.0, 2.0, 3.0, 4.0)
        assert sides(BorderSpec()) == (0.0, 0.0, 0.0, 0.0)
        assert sides(BorderSpec(top=2)) == (0.0, 0.0, 2.0, 0.0)

    def test_subpix_kwargs_are_defaults(self):
        bs = BorderSpec(left=1, left_subpix=5., right_subpix=2.5)
        assert sides(bs) == (1.0, 2.5, 0.0, 0.0)

    def test_replace_works(self):
        bs = replace(BorderSpec(1, 2, 3, 4), top_subpix=7.5)
        assert sides(bs) == (1.0, 2.0, 7.5, 4.0)

    def test_numpy_scalars(self):
        assert sides(BorderSpec(np.int64(1), np.float32(2.5))) == (1.0, 2.5, 0.0, 0.0)

    def test_int_properties_round_up(self):
        bs = BorderSpec(1.2, 2.0, 0.01, 3.999)
        assert (bs.left, bs.right, bs.top, bs.bottom) == (2, 2, 1, 4)
        assert all(isinstance(v, int) for v in (bs.left, bs.right, bs.top, bs.bottom))

    def test_ceil_to_border_dict(self):
        assert BorderSpec(1.2, 2.0, 0.01, 3.999).ceil() == {'left': 2, 'right': 2, 'top': 1, 'bottom': 4}

    def test_ceil_scalar(self):
        assert BorderSpec(1.2, 2.0, 0.01, 3.5).ceil_scalar() == 4

    def test_round(self):
        # Python's round(): halves go to the nearest even integer
        assert sides(BorderSpec(1.4, 1.5, 2.5, 2.6).round()) == (1.0, 2.0, 2.0, 3.0)

    def test_equal_and_maximal(self):
        assert sides(BorderSpec.equal(3)) == (3.0, 3.0, 3.0, 3.0)
        # maximal: left/right use the width (shape[1]), top/bottom the height (shape[0])
        assert sides(BorderSpec.maximal((10, 20))) == (20.0, 20.0, 10.0, 10.0)


class TestPickling:
    def test_round_trip(self):
        bs = BorderSpec(1.5, 2, 3, 4.25)
        assert sides(pickle.loads(pickle.dumps(bs))) == sides(bs)

    def test_state_includes_old_int_fields(self):
        state = BorderSpec(1.5, 2, 3, 4.25).__getstate__()
        assert (state['left'], state['right'], state['top'], state['bottom']) == (2, 2, 3, 5)

    def test_setstate_from_old_version(self):
        """Old pickles only stored integer left/right/top/bottom"""
        bs = BorderSpec.__new__(BorderSpec)
        bs.__setstate__({'left': 1, 'right': 2, 'top': 3, 'bottom': 4})
        assert sides(bs) == (1.0, 2.0, 3.0, 4.0)
        assert not hasattr(bs, '__dict__') or 'left' not in bs.__dict__


class TestComparison:
    def test_equality(self):
        assert BorderSpec(1, 2, 3, 4) == BorderSpec(1, 2, 3, 4)
        assert not (BorderSpec(1, 2, 3, 4) == BorderSpec(1, 2, 3, 5))  # ruff: ignore[negate-equal-op]
        assert BorderSpec.equal(2) == 2

    def test_equal_objects_hash_equal(self):
        assert hash(BorderSpec(1, 2, 3, 4)) == hash(BorderSpec(1., 2., 3., 4.))

    def test_unsupported_type(self):
        assert not (BorderSpec() == 'a')  # ruff: ignore[negate-equal-op]

    def test_not_equal_is_negation_of_equal(self):
        assert BorderSpec(1, 2, 3, 4) != BorderSpec(1, 2, 3, 5)
        assert BorderSpec(1, 2, 3, 4) != 1

    def test_ordering_requires_all_sides(self):
        assert BorderSpec(1, 1, 1, 1) < 2
        assert not (BorderSpec(1, 3, 1, 1) < 2)
        assert BorderSpec(1, 2, 3, 4) <= BorderSpec(1, 2, 3, 4)
        assert BorderSpec(2, 3, 4, 5) > BorderSpec(1, 2, 3, 4)
        assert not (BorderSpec(2, 3, 4, 4) > BorderSpec(1, 2, 3, 4))
        assert BorderSpec(2, 3, 4, 4) >= BorderSpec(1, 2, 3, 4)


class TestArithmetic:
    def test_increased_scalar_and_border(self):
        assert sides(BorderSpec(1, 2, 3, 4).increased(1)) == (2.0, 3.0, 4.0, 5.0)
        assert sides(BorderSpec(1, 2, 3, 4).increased(BorderSpec(0, 1, 0, 1.5))) == (1.0, 3.0, 3.0, 5.5)

    def test_increased_limited_by_shape(self):
        # limit is the maximal border: width (5) for left/right and height (3) for top/bottom
        assert sides(BorderSpec(1, 2, 1, 2).increased(3, shape=(3, 5))) == (4.0, 5.0, 3.0, 3.0)

    def test_decreased_clips_at_zero(self):
        assert sides(BorderSpec(1, 2, 3, 4).decreased(2)) == (0.0, 0.0, 1.0, 2.0)

    def test_mul_div(self):
        assert sides(BorderSpec(1, 2, 3, 4) * 2) == (2.0, 4.0, 6.0, 8.0)
        assert sides(BorderSpec(1, 2, 3, 4) / 2) == (0.5, 1.0, 1.5, 2.0)
        assert sides(BorderSpec(1, 2, 3, 4) * -1) == (0.0, 0.0, 0.0, 0.0)

    def test_shifted(self):
        # shifting the image right/down by (x, y) adds to the left/top border and removes from the right/bottom
        assert sides(BorderSpec(1, 2, 3, 4).shifted(x_shift=2, y_shift=-1)) == (3.0, 0.0, 2.0, 5.0)

    def test_shifted_subpixel(self):
        assert sides(BorderSpec().shifted(0.5, 0.25)) == (0.5, 0.0, 0.25, 0.0)

    def test_combine(self):
        b = BorderSpec(1, 5, 2, 0)
        assert BorderSpec.combine(max, None, b) is b
        assert BorderSpec.combine(max, b, None) is b
        assert sides(BorderSpec.combine(min, b, 3)) == (1.0, 3.0, 2.0, 0.0)
        with pytest.raises(TypeError):
            BorderSpec.combine(max, None, None)

    def test_max_min(self):
        a, b = BorderSpec(1, 5, 2, 0), BorderSpec(3, 1, 2, 4)
        assert sides(BorderSpec.max(a, b)) == (3.0, 5.0, 2.0, 4.0)
        assert sides(BorderSpec.min(a, b)) == (1.0, 1.0, 2.0, 0.0)
        assert sides(BorderSpec.max(2, a)) == (2.0, 5.0, 2.0, 2.0)
        assert sides(BorderSpec.min(a)) == sides(a)


class TestGeometry:
    def test_slices(self):
        assert BorderSpec(left=1, right=2, top=3, bottom=0).slices((10, 8)) == (slice(3, 10), slice(1, 6))

    def test_slices_ignore_extra_dims(self):
        assert BorderSpec.equal(1).slices((5, 6, 7)) == (slice(1, 4), slice(1, 5))

    def test_center_shape(self):
        assert BorderSpec(1, 2, 3, 0).center_shape((10, 8)) == (7, 5)
        assert BorderSpec(1.5, 2, 3, 0).center_shape_subpix((10, 8)) == (7.0, 4.5)
        assert BorderSpec.equal(10).center_shape((10, 8)) == (0, 0)

    @pytest.mark.parametrize('border', [
        BorderSpec(1, 2, 3, 0),
        BorderSpec.equal(0),
        BorderSpec.maximal((10, 8)),
        BorderSpec(left=5, right=5),  # overlapping borders
        BorderSpec(top=0, bottom=12),
    ])
    def test_slices_consistent_with_center_shape(self, border):
        img = np.zeros((10, 8))
        assert img[border.slices(img.shape)].shape == border.center_shape(img.shape)

    def test_pad_widths_inverts_slices(self):
        img = np.arange(12.).reshape(3, 4)
        bs = BorderSpec(1, 2, 3, 4)
        padded = np.pad(img, bs.pad_widths())
        assert padded.shape == (3 + 3 + 4, 4 + 1 + 2)
        np.testing.assert_array_equal(padded[bs.slices(padded.shape)], img)

    def test_flatmask(self):
        shape = (4, 5)
        bs = BorderSpec(left=2, top=1, bottom=1)
        expected = np.zeros(shape, dtype=bool)
        expected[1:3, 2:] = True
        np.testing.assert_array_equal(bs.flatmask(shape), expected.ravel(order='F'))
        np.testing.assert_array_equal(bs.flatmask(shape, order='C'), expected.ravel(order='C'))

    def test_is_center_nonempty(self):
        assert BorderSpec(1, 1, 1, 1).is_center_nonempty((3, 3))
        assert not BorderSpec(1, 2, 0, 0).is_center_nonempty((3, 3))

    def test_center_point(self):
        # rows 1..6 and columns 2..15 remain; center is in pixel-center coordinates (pixel i spans [i - 0.5, i + 0.5])
        assert BorderSpec(left=2, right=4, top=1, bottom=3).center_point((10, 20)) == (3.5, 8.5)

    def test_center_point_of_single_pixel(self):
        assert BorderSpec.equal(0).center_point((1, 1)) == (0.0, 0.0)


class TestExcludesPoints:
    """Points are (Y, X) in pixel-center coordinates: pixel i spans [i - 0.5, i + 0.5]"""
    SHAPE = (10, 12)

    @pytest.mark.parametrize('point, excluded', [
        ((0.49, 5), True), ((0.5, 5), False),     # top
        ((8.5, 5), False), ((8.51, 5), True),     # bottom (shape[0] - 1.5)
        ((5, 0.49), True), ((5, 0.5), False),     # left
        ((5, 10.5), False), ((5, 10.51), True),   # right (shape[1] - 1.5)
    ])
    def test_docstring_example(self, point, excluded):
        """With a border of 1, points < 0.5 or > shape - 1.5 are excluded (boundaries themselves are kept)"""
        assert BorderSpec.equal(1).excludes_points(self.SHAPE, np.array([point])).tolist() == [excluded]

    def test_zero_border_keeps_whole_image(self):
        points = np.array([[-0.5, -0.5], [9.5, 11.5], [-0.51, 0], [0, 11.51]])
        np.testing.assert_array_equal(BorderSpec.equal(0).excludes_points(self.SHAPE, points), [False, False, True, True])

    @pytest.mark.parametrize('border', [
        BorderSpec(1, 2, 3, 0),
        BorderSpec(left=5, right=5),  # overlapping borders
        BorderSpec.maximal((10, 12)),
    ])
    def test_pixel_centers_consistent_with_slices(self, border):
        """Every pixel center is excluded exactly when the pixel is outside border.slices"""
        ys, xs = np.mgrid[:self.SHAPE[0], :self.SHAPE[1]]
        points = np.stack([ys, xs], axis=-1).astype(float)
        inside = np.zeros(self.SHAPE, dtype=bool)
        inside[border.slices(self.SHAPE)] = True
        np.testing.assert_array_equal(border.excludes_points(self.SHAPE, points), ~inside)

    def test_subpixel_border_rounds_up(self):
        """As with slices, a fractional border excludes the whole pixel"""
        assert BorderSpec(top=0.3).excludes_points(self.SHAPE, np.array([[0., 5.]])).tolist() == [True]

    def test_dim_axis(self):
        points = np.array([[0., 5.], [5., 5.], [5., 11.]])
        expected = [True, False, True]
        bs = BorderSpec.equal(1)
        np.testing.assert_array_equal(bs.excludes_points(self.SHAPE, points.T, dim_axis=0), expected)
        np.testing.assert_array_equal(bs.excludes_points(self.SHAPE, points.T.tolist(), dim_axis=0), expected)

    def test_output_drops_dim_axis(self):
        points = np.full((3, 4, 2), 5.)
        assert BorderSpec.equal(1).excludes_points(self.SHAPE, points).shape == (3, 4)

    def test_wrong_size_along_dim_axis_raises(self):
        with pytest.raises(TypeError):
            BorderSpec.equal(1).excludes_points(self.SHAPE, np.zeros((2, 3)))


class TestAroundPoint:
    @pytest.mark.parametrize('center, edge_behavior, source, dest', [
        # (center_point, edge_behavior, source (l, r, t, b), dest (l, r, t, b)), shape (10, 10), center shape (4, 4)
        # centers are in pixel-center coordinates, so a 4-pixel window is centered exactly on a half-integer
        ((4.5, 4.5), 'shift', (3, 3, 3, 3), (0, 0, 0, 0)),  # center of the image
        ((4.5, 4.5), 'clip', (3, 3, 3, 3), (0, 0, 0, 0)),
        ((0.5, 0.5), 'shift', (0, 6, 0, 6), (0, 0, 0, 0)),
        ((0.5, 0.5), 'clip', (0, 7, 0, 7), (1, 0, 1, 0)),
        ((8.1, 8.5), 'shift', (6, 0, 6, 0), (0, 0, 0, 0)),  # y window start rounds from 6.6 to 7, then is shifted back
        ((8.5, 8.5), 'clip', (7, 0, 7, 0), (0, 1, 0, 1)),
    ])
    def test_cases(self, center, edge_behavior, source, dest):
        src, dst = BorderSpec.around_point((10, 10), center_point=center, center_shape=(4, 4), edge_behavior=edge_behavior)
        assert sides(src) == source
        assert sides(dst) == dest

    def test_odd_center_shape_centered_on_pixel(self):
        src, dst = BorderSpec.around_point((10, 10), center_point=(5, 2), center_shape=(3, 3))
        assert sides(src) == (1, 6, 4, 3)  # rows 4..6, columns 1..3
        assert dst == 0

    @pytest.mark.parametrize('edge_behavior', ['shift', 'clip'])
    def test_center_shape_larger_than_image(self, edge_behavior):
        src, dst = BorderSpec.around_point((4, 4), center_point=(1.5, 1.5), center_shape=(6, 6), edge_behavior=edge_behavior)
        assert sides(src) == (0, 0, 0, 0)
        assert sides(dst) == (1, 1, 1, 1)

    def test_window_moves_with_center(self):
        """Moving the center by one pixel moves the window by one pixel"""
        starts = [BorderSpec.around_point((12, 12), (c, c), (4, 4))[0].top for c in range(3, 8)]
        np.testing.assert_array_equal(np.diff(starts), 1)

    def test_invalid_edge_behavior(self):
        with pytest.raises(ValueError):
            BorderSpec.around_point((10, 10), (5, 5), (4, 4), edge_behavior='wrap')  # type: ignore

    @pytest.mark.parametrize('edge_behavior', ['shift', 'clip'])
    def test_source_and_dest_regions_match(self, edge_behavior):
        """For any center, the source region of the image and the destination region of the output have the same shape"""
        shape, center_shape = (12, 9), (5, 4)
        for cy, cx in itertools.product(np.linspace(-3, 15, 13), np.linspace(-3, 12, 11)):
            src, dst = BorderSpec.around_point(shape, (cy, cx), center_shape, edge_behavior=edge_behavior)
            assert src.center_shape(shape) == dst.center_shape(center_shape), (cy, cx)
            if edge_behavior == 'shift':
                # shifting always keeps the full requested size when it fits
                assert dst == 0


class TestSquares:
    def test_centered_square_of_same_size_reproduces_rows(self):
        bs = BorderSpec(left=2, right=4, top=1, bottom=3)  # center is 6 rows x 14 cols of (10, 20)
        src, dst = bs.centered_square((10, 20), 6)
        assert (src.top, src.bottom) == (1, 3)
        assert (src.left, src.right) == (6, 8)  # 6 columns centered within columns 2..15
        assert dst == 0

    def test_enclosing_square_empty_center(self):
        bs = BorderSpec.equal(10)
        src, dst, size = bs.enclosing_square((10, 10))
        assert src is bs and dst == 0 and size == 0

    def test_enclosing_square_already_square(self):
        bs = BorderSpec(left=3, right=9, top=2, bottom=10)  # 8 x 8 center of (20, 20)
        src, dst, size = bs.enclosing_square((20, 20))
        assert src is bs and dst == 0 and size == 8

    def test_enclosing_square_with_padding(self):
        bs = BorderSpec(left=4, right=10, top=5, bottom=11)  # rows 5..8, cols 4..9 of (20, 20)
        src, dst, size = bs.enclosing_square((20, 20), padding=1)
        assert size == 8
        assert sides(src) == (3, 9, 3, 9)
        assert dst == 0
        # contains the original region plus padding, and removes no more than the original on any side
        assert src <= bs.decreased(1)

    def test_enclosing_square_min_size_larger_than_image(self):
        bs = BorderSpec(left=1, right=1, top=1, bottom=1)
        src, dst, size = bs.enclosing_square((6, 6), min_size=10)
        assert size == 10
        assert src == 0
        assert sides(dst) == (2, 2, 2, 2)


class TestBorderedImage:
    def test_post_init_conversions(self):
        bimg = BorderedImage(image=[[1, 2], [3, 4]], border=1)  # type: ignore
        assert isinstance(bimg.image, np.ndarray)
        assert isinstance(bimg.border, BorderSpec) and bimg.border == 1

    def test_shapes_and_center(self):
        img = np.arange(30.).reshape(5, 6)
        bimg = BorderedImage(img, BorderSpec(left=1, right=2, top=1, bottom=0.5))
        assert bimg.plane_shape == (5, 6)
        assert bimg.center_shape == (3, 3)
        assert bimg.center_shape_subpix == (3.5, 3.0)
        np.testing.assert_array_equal(bimg.center, img[1:4, 1:4])
        assert np.shares_memory(bimg.center, img)

    def test_shifted(self):
        img = np.random.default_rng(0).random((6, 8))
        shifted = BorderedImage(img, BorderSpec(1, 1, 0, 0)).shifted(x_shift=2, y_shift=0)
        np.testing.assert_allclose(shifted.image[:, 2:], img[:, :-2])
        np.testing.assert_allclose(shifted.image[:, :2], 0)
        assert sides(shifted.border) == (3, 0, 0, 0)

    def test_remapped_none(self):
        img = np.ones((4, 4))
        bimg = BorderedImage(img, BorderSpec(1, 0, 0, 0))
        res = bimg.remapped(None, None)
        assert res.image is img
        assert res.border is bimg.border

    def test_remapped_translation(self):
        shape = (6, 10)
        img = np.random.default_rng(1).random(shape).astype(np.float32)
        x_map, y_map = identity_maps(shape)
        x_map = x_map + 2  # output(y, x) = input(y, x + 2): content moves left by 2

        res = BorderedImage(img, BorderSpec(left=3)).remapped(x_map, y_map)
        np.testing.assert_allclose(res.image[:, :-2], img[:, 2:], atol=1e-5)
        # left border shrinks by 2; the 2 rightmost columns now come from outside the image
        assert sides(res.border) == (1, 2, 0, 0)

    def test_remapped_identity_keeps_border(self):
        shape = (6, 10)
        img = np.random.default_rng(2).random(shape).astype(np.float32)
        res = BorderedImage(img, BorderSpec(1, 2, 3, 0)).remapped(*identity_maps(shape))
        np.testing.assert_allclose(res.image, img, atol=1e-5)
        assert sides(res.border) == (1, 2, 3, 0)
