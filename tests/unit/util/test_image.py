"""Tests for image helpers in cmcode.util.image (other than BorderSpec/BorderedImage, see test_image_borders.py)"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from cmcode.util import image
from cmcode.util.image import BorderSpec
from cmcode.util.scaled import make_pixel_df, make_um_df, ScaledDataFrame


def identity_maps(shape: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    """(x_remap, y_remap) for cv2.remap that leave an image unchanged"""
    y, x = np.indices(shape, dtype=np.float32)
    return x, y


def translation_maps(shape: tuple[int, int], dx: float, dy: float = 0.) -> tuple[np.ndarray, np.ndarray]:
    """
    Maps with output(y, x) = input(y + dy, x + dx), i.e. image content moves by (-dx, -dy).
    A feature at (y, x) in the input therefore appears at (y - dy, x - dx) in the output.
    """
    x, y = identity_maps(shape)
    return x + np.float32(dx), y + np.float32(dy)


# ------ colors ------ #

class TestColorize:
    def test_single_color_channel(self):
        im = np.arange(12.).reshape(3, 4)
        rgb = image.colorize(im, 'r', clip_percentile=(0, 100))
        assert rgb.shape == (3, 4, 3)
        # with 0-100 percentiles the image is linearly rescaled to [0, 1]
        np.testing.assert_allclose(rgb[..., 0], im / 11)
        np.testing.assert_array_equal(rgb[..., 1:], 0)

    def test_color_tuple_scales_channels(self):
        im = np.arange(4.).reshape(2, 2)
        rgb = image.colorize(im, (0.5, 0., 1.), clip_percentile=(0, 100))
        np.testing.assert_allclose(rgb[..., 0], 0.5 * im / 3)
        np.testing.assert_allclose(rgb[..., 2], im / 3)

    def test_single_letter_alias(self):
        im = np.arange(4.).reshape(2, 2)
        np.testing.assert_array_equal(image.colorize(im, 'c'), image.colorize(im, 'cyan'))

    def test_scalar_clip_percentile_is_symmetric(self):
        im = np.arange(101.).reshape(1, -1)  # percentile p == value p
        rgb = image.colorize(im, 'g', clip_percentile=10)
        ch = rgb[0, :, 1]
        assert np.all(ch[:11] == 0)
        assert np.all(ch[90:] == 1)
        np.testing.assert_allclose(ch[50], 0.5)

    def test_clipped_to_unit_range(self):
        im = np.random.default_rng(0).normal(size=(10, 10))
        rgb = image.colorize(im, 'b')
        assert rgb.min() >= 0 and rgb.max() <= 1

    def test_unknown_color(self):
        with pytest.raises(ValueError):
            image.colorize(np.zeros((2, 2)), 'purple')

    def test_multichannel_input_rejected(self):
        with pytest.raises(ValueError):
            image.colorize(np.zeros((2, 2, 3)), 'r')  # type: ignore


def test_make_merge():
    im1 = np.arange(4.).reshape(2, 2)
    im2 = im1[::-1]
    rgb = image.make_merge(im1, im2, clip_percentile=(0, 100))
    np.testing.assert_allclose(rgb[..., 1], im1 / 3)  # green
    np.testing.assert_allclose(rgb[..., 0], im2 / 3)  # red
    np.testing.assert_array_equal(rgb[..., 2], 0)


class TestMergeToRgb:
    def test_channels(self):
        im1 = np.arange(4.).reshape(2, 2)
        im2 = im1.T
        rgb = image.merge_to_rgb({'r': im1, (0., 1., 1.): im2}, clip_percentile=(0, 100))
        np.testing.assert_allclose(rgb[..., 0], im1 / 3)
        np.testing.assert_allclose(rgb[..., 1], im2 / 3)
        np.testing.assert_allclose(rgb[..., 2], im2 / 3)

    def test_overlap_clipped(self):
        im = np.arange(4.).reshape(2, 2)
        rgb = image.merge_to_rgb({'r': im, 'm': im}, clip_percentile=(0, 100))
        assert rgb.max() == 1.0

    def test_empty(self):
        with pytest.raises(ValueError):
            image.merge_to_rgb({})


# ------ shifting and remapping ------ #

def test_shift_image():
    img = np.random.default_rng(0).random((6, 7))
    shifted = image.shift_image(img, x_shift=2, y_shift=-1)
    np.testing.assert_allclose(shifted[:-1, 2:], img[1:, :-2])
    np.testing.assert_array_equal(shifted[-1, :], 0)
    np.testing.assert_array_equal(shifted[:, :2], 0)


class TestShiftImageLocation:
    def test_pixels(self):
        img = np.random.default_rng(0).random((6, 7))
        start = make_pixel_df({'x': [1.0], 'y': [2.0]}, pixel_size=1.0)
        end = make_pixel_df({'x': [3.0], 'y': [1.0]}, pixel_size=1.0)
        np.testing.assert_allclose(image.shift_image_location(img, start, end),
                                   image.shift_image(img, x_shift=2, y_shift=-1))

    def test_um_converted_to_pixels(self):
        img = np.random.default_rng(0).random((6, 7))
        start = make_um_df({'x': [1.0], 'y': [1.0]}, pixel_size=0.5)
        end = make_um_df({'x': [2.0], 'y': [1.0]}, pixel_size=0.5)
        np.testing.assert_allclose(image.shift_image_location(img, start, end),
                                   image.shift_image(img, x_shift=2, y_shift=0))

    def test_multiple_rows_rejected(self):
        two = make_pixel_df({'x': [1.0, 2.0], 'y': [1.0, 2.0]}, pixel_size=1.0)
        one = make_pixel_df({'x': [1.0], 'y': [1.0]}, pixel_size=1.0)
        with pytest.raises(ValueError):
            image.shift_image_location(np.zeros((3, 3)), two, one)


class TestRemapImage:
    def test_none_returns_input(self):
        img = np.zeros((3, 3))
        assert image.remap_image(img, None, None) is img

    def test_partial_none_raises(self):
        x, y = identity_maps((3, 3))
        with pytest.raises(ValueError):
            image.remap_image(np.zeros((3, 3)), x, None)
        with pytest.raises(ValueError):
            image.remap_image(np.zeros((3, 3)), None, y)

    def test_identity(self):
        img = np.random.default_rng(0).random((5, 6))
        res = image.remap_image(img, *identity_maps(img.shape))
        assert res.dtype == np.float32
        np.testing.assert_allclose(res, img, atol=1e-6)

    def test_translation(self):
        img = np.random.default_rng(0).random((5, 8))
        res = image.remap_image(img, *translation_maps(img.shape, dx=2))
        np.testing.assert_allclose(res[:, :-2], img[:, 2:], atol=1e-6)


class TestComposeMappings:
    def test_all_none(self):
        assert image.compose_mappings((None, None), (None, None)) == (None, None)

    def test_single_and_none_skipped(self):
        maps = translation_maps((4, 5), 1)
        res = image.compose_mappings((None, None), maps, (None, None))
        assert res[0] is maps[0] and res[1] is maps[1]

    def test_translations_add(self):
        shape = (10, 20)
        res_x, res_y = image.compose_mappings(translation_maps(shape, 1), translation_maps(shape, 2, dy=1))
        x, y = identity_maps(shape)
        # check away from the edges, where cubic interpolation of the map reads outside the image
        np.testing.assert_allclose(res_x[2:-4, 2:-5], (x + 3)[2:-4, 2:-5], atol=1e-4)
        np.testing.assert_allclose(res_y[2:-4, 2:-5], (y + 1)[2:-4, 2:-5], atol=1e-4)

    def test_order_matches_docstring(self):
        """[A -> B, B -> C] should give A -> C; with r1(x) = 2x and r2(x) = x + 1 that is r1(r2(x)) = 2x + 2"""
        shape = (5, 40)
        x, y = identity_maps(shape)
        r1 = (2 * x, y)
        r2 = (x + 1, y)
        res_x, res_y = image.compose_mappings(r1, r2)
        np.testing.assert_allclose(res_x[:, 2:-4], (2 * x + 2)[:, 2:-4], atol=1e-3)
        np.testing.assert_allclose(res_y[1:-2, 2:-4], y[1:-2, 2:-4], atol=1e-4)


class TestInvertMapping:
    def test_translation(self):
        shape = (20, 30)
        x_inv, y_inv = image.invert_mapping(*translation_maps(shape, dx=2, dy=-1))
        x, y = identity_maps(shape)
        interior = (slice(4, -4), slice(4, -4))
        np.testing.assert_allclose(x_inv[interior], (x - 2)[interior], atol=0.01)
        np.testing.assert_allclose(y_inv[interior], (y + 1)[interior], atol=0.01)

    def test_composition_with_inverse_is_identity(self):
        shape = (20, 30)
        x, y = identity_maps(shape)
        # smooth nonrigid warp
        warp = (x + 1.5 * np.sin(y / 5).astype(np.float32), y + 0.8 * np.cos(x / 7).astype(np.float32))
        inv = image.invert_mapping(*warp)
        comp_x, comp_y = image.compose_mappings(warp, inv)
        interior = (slice(5, -5), slice(5, -5))
        np.testing.assert_allclose(comp_x[interior], x[interior], atol=0.05)
        np.testing.assert_allclose(comp_y[interior], y[interior], atol=0.05)


class TestRemapPoints:
    shape = (30, 40)

    def test_translation(self):
        pts = np.array([[5., 10.], [20., 30.5]])  # (Y, X)
        mapped = image.remap_points(pts, *translation_maps(self.shape, dx=2))
        np.testing.assert_allclose(mapped, [[5., 8.], [20., 28.5]], atol=0.01)

    def test_precomputed_inverse(self):
        pts = np.array([[5., 10.]])
        inv = translation_maps(self.shape, dx=-2)
        mapped = image.remap_points(pts, *inv, mapping_is_inverted=True)
        np.testing.assert_allclose(mapped, [[5., 8.]], atol=1e-4)

    def test_single_point_1d(self):
        # (keep points well away from edges, where the iterative inverse is inaccurate)
        mapped = image.remap_points(np.array([15., 10.]), *translation_maps(self.shape, dx=0, dy=3))
        np.testing.assert_allclose(mapped, [[12., 10.]], atol=0.01)

    def test_none_passthrough(self):
        pts = np.array([[1., 2.], [3., 4.]])
        np.testing.assert_array_equal(image.remap_points(pts, None, None), pts)

    def test_bad_input(self):
        with pytest.raises(ValueError):
            image.remap_points(np.zeros((2, 3)), None, None)
        with pytest.raises(ValueError):
            image.remap_points(np.zeros((2, 2)), identity_maps(self.shape)[0], None)


class TestRemapPointsFromDf:
    shape = (30, 40)

    def test_plain_dataframe(self):
        df = pd.DataFrame({'y': [5., 20.], 'x': [10., 30.], 'other': ['a', 'b']}, index=pd.Series([3, 7]))
        res = image.remap_points_from_df(df, *translation_maps(self.shape, dx=2))
        np.testing.assert_allclose(res[['y', 'x']].to_numpy(), [[5., 8.], [20., 28.]], atol=0.01)
        assert list(res['other']) == ['a', 'b']
        assert list(res.index) == [3, 7]
        # input not modified
        assert list(df['x']) == [10., 30.]

    def test_missing_columns(self):
        with pytest.raises(ValueError):
            image.remap_points_from_df(pd.DataFrame({'x': [1.]}), None, None)

    def test_scaled_um(self):
        """Mapping is in pixels, so um values are converted (x: 10 um = 20 px -> 18 px = 9 um)"""
        df = make_um_df({'y': [5.], 'x': [10.], 'plane': [3.]}, pixel_size={'y': 0.5, 'x': 0.5, 'plane': 10.})
        res = image.remap_points_from_df(df, *translation_maps(self.shape, dx=2))
        assert isinstance(res, ScaledDataFrame)
        np.testing.assert_allclose(res.to_numpy(), [[5., 9., 3.]], atol=0.01)
        assert all(dt.unit == 'um' for dt in res.dtypes)
        assert res.um_per_pixel == {'y': 0.5, 'x': 0.5, 'plane': 10.}

    def test_scaled_with_nondefault_index(self):
        # note I changed this to ensure points are in bounds in pixel coordinates - 
        # otherwise it's a literal "edge case" and the remapping may not work as expected.
        df = make_um_df({'y': [5., 10.], 'x': [10., 15.]}, pixel_size=0.5, index=[10, 20])
        res = image.remap_points_from_df(df, *translation_maps(self.shape, dx=2))
        np.testing.assert_allclose(res.to_numpy(), [[5., 9.], [10., 14.]], atol=0.01)


# ------ misc ------ #

class TestPreprocessProjForSeed:
    def test_constant_image_becomes_ones(self):
        res = image.preprocess_proj_for_seed(np.full((10, 12), 5.), med_w=3)
        np.testing.assert_allclose(res, 1.)

    def test_border_zeroed(self):
        res = image.preprocess_proj_for_seed(np.full((10, 12), 5.), med_w=3, borders=[BorderSpec(1, 2, 3, 0)])
        np.testing.assert_allclose(res[3:, 1:-2], 1.)
        assert np.all(res[:3, :] == 0) and np.all(res[:, :1] == 0) and np.all(res[:, -2:] == 0)

    def test_bright_spot_relative_to_local_median(self):
        img = np.full((15, 15), 2.)
        img[7, 7] = 6.
        res = image.preprocess_proj_for_seed(img, med_w=5)
        assert res[7, 7] == pytest.approx(3.)
        assert res[0, 0] == pytest.approx(1.)

    def test_planes_processed_separately(self):
        """Planes are concatenated along axis 1; each gets its own border and normalization"""
        left = np.full((8, 6), 2.)
        right = np.full((8, 6), 10.)
        res = image.preprocess_proj_for_seed(np.concatenate([left, right], axis=1), med_w=3,
                                             borders=[BorderSpec(left=1), BorderSpec(right=2)])
        assert res.shape == (8, 12)
        np.testing.assert_allclose(res[:, 1:6], 1.)
        np.testing.assert_allclose(res[:, 6:10], 1.)
        np.testing.assert_array_equal(res[:, 0], 0.)
        np.testing.assert_array_equal(res[:, 10:], 0.)

    def test_zero_region_gives_zero_not_nan(self):
        res = image.preprocess_proj_for_seed(np.zeros((6, 6)), med_w=3)
        np.testing.assert_array_equal(res, 0.)


class TestWeightedMedian:
    @pytest.mark.parametrize('data', [[3., 1., 2.], [1., 2., 3., 4.], [5., 5., 1., 7., 2.]])
    def test_equal_weights_is_median(self, data):
        data = np.array(data)
        assert image.calc_weighted_median(data, np.ones(len(data))) == pytest.approx(np.median(data))

    def test_zero_weight_ignored(self):
        assert image.calc_weighted_median(np.array([1., 2., 100.]), np.array([1., 1., 0.])) == pytest.approx(1.5)

    def test_weight_pulls_toward_value(self):
        data = np.array([1., 2., 3.])
        heavy_last = image.calc_weighted_median(data, np.array([1., 1., 100.]))
        assert 2.9 < heavy_last <= 3.

    def test_weights_scale_invariant(self):
        data = np.array([4., 1., 3., 8.])
        w = np.array([0.1, 0.4, 0.2, 0.3])
        assert image.calc_weighted_median(data, w) == pytest.approx(image.calc_weighted_median(data, 10 * w))

    def test_axis0_stack_of_images(self):
        """How alignment.py uses it: weighted median across a stack of projections"""
        rng = np.random.default_rng(0)
        stack = rng.random((5, 3, 4))
        w = rng.random(5)
        res = image.calc_weighted_median(stack, w, axis=0)
        assert res.shape == (3, 4)
        for i in range(3):
            for j in range(4):
                assert res[i, j] == pytest.approx(image.calc_weighted_median(stack[:, i, j], w))

    @pytest.mark.parametrize('shape', [(4, 3), (3, 3)])
    def test_axis1(self, shape):
        rng = np.random.default_rng(1)
        data = rng.random(shape)
        w = rng.random(shape[1])
        res = image.calc_weighted_median(data, w, axis=1)
        expected = [image.calc_weighted_median(row, w) for row in data]
        np.testing.assert_allclose(res, expected)

    def test_negative_axis(self):
        rng = np.random.default_rng(2)
        data = rng.random((3, 3))
        w = rng.random(3)
        expected = [image.calc_weighted_median(row, w) for row in data]
        np.testing.assert_allclose(image.calc_weighted_median(data, w, axis=-1), expected)


def test_imshow_scaled():
    fig, ax = plt.subplots()
    try:
        img = np.arange(100.).reshape(10, 10)
        image.imshow_scaled(ax, img, vmin_pct=10, vmax_pct=90, cmap='gray')
        (im,) = ax.get_images()
        assert im.get_clim() == pytest.approx(tuple(np.percentile(img, [10, 90])))
        assert im.get_cmap().name == 'gray'
        assert not ax.axison
    finally:
        plt.close(fig)
