"""Tests for footprint interpolation along z in cmcode.util.footprints"""
from dataclasses import dataclass

import numpy as np
import pytest

from cmcode.util import footprints as fpu
from cmcode.util.footprints import (InterpSettings, GaussianAverageSettings, RBFInterpSettings,
                                    SmoothingSplineInterpSettings, FootprintsPerPlane)
from cmcode.util.image import BorderSpec

DIMS = (6, 7)


def make_fpp(make_footprints, cells, z_positions, space_of_session='A') -> FootprintsPerPlane:
    fp = FootprintsPerPlane(
        dims=DIMS, data=make_footprints(*cells), z_positions=np.array(z_positions),
        n_pixels_per_plane=np.zeros((len(z_positions), len(cells)), dtype=int), bboxes=[],
        footprint_type='likelihood', source_session='x', space_of_session=space_of_session)
    fp.recalc_nonempty()
    fp.recalc_bboxes()
    return fp


def linear_stack(values_at_z: dict[float, float], shape=(4, 5)) -> tuple[np.ndarray, list[float]]:
    """Footprints that are constant across space with the given value at each z"""
    zs = list(values_at_z.keys())
    return np.stack([np.full(shape, v) for v in values_at_z.values()]), zs


# ------ Gaussian average ------ #

class TestGaussianAverage:
    @pytest.fixture
    def stack(self):
        rng = np.random.default_rng(0)
        return rng.random((3, 4, 5)), [0., 10., 30.]

    def test_at_footprint_z_with_narrow_sigma(self, stack):
        fps, zs = stack
        avg = fpu.make_gaussian_average_interpolator(fps, zs, sigma=1.)
        np.testing.assert_allclose(avg(10.), fps[1], atol=1e-12)

    def test_infinite_sigma_is_plain_mean(self, stack):
        fps, zs = stack
        avg = fpu.make_gaussian_average_interpolator(fps, zs, sigma=np.inf)
        for z in [-100., 5., 1000.]:
            np.testing.assert_allclose(avg(z), fps.mean(axis=0))

    def test_midpoint_of_two(self):
        fps = np.stack([np.zeros((2, 2)), np.ones((2, 2))])
        avg = fpu.make_gaussian_average_interpolator(fps, [0., 10.], sigma=3.)
        np.testing.assert_allclose(avg(5.), 0.5)

    def test_weights_sum_to_one_inside_hull(self):
        fps, zs = linear_stack({0.: 0.7, 10.: 0.7, 30.: 0.7})
        avg = fpu.make_gaussian_average_interpolator(fps, zs, sigma=5.)
        for z in [0., 3., 17., 30.]:
            np.testing.assert_allclose(avg(z), 0.7)

    def test_decays_outside_hull(self):
        fps, zs = linear_stack({0.: 0.7, 10.: 0.7})
        sigma = 5.
        avg = fpu.make_gaussian_average_interpolator(fps, zs, sigma=sigma)
        for dist in [1., 5., 12.]:
            factor = np.exp(-0.5 * (dist / sigma) ** 2)
            np.testing.assert_allclose(avg(10. + dist), 0.7 * factor)
            np.testing.assert_allclose(avg(0. - dist), 0.7 * factor)

    def test_length_mismatch(self, stack):
        with pytest.raises(ValueError):
            fpu.make_gaussian_average_interpolator(stack[0], [0., 1.], sigma=1.)


# ------ RBF ------ #

class TestRBF:
    def test_reproduces_data_without_smoothing(self):
        rng = np.random.default_rng(1)
        fps = rng.random((3, 4, 5))
        zs = [0., 10., 25.]
        interp = fpu.make_rbf_footprint_interpolator(fps, zs, 1., 1., smoothing=0.)
        for k, z in enumerate(zs):
            res = interp(z)
            assert res.shape == (4, 5)
            np.testing.assert_allclose(res, fps[k], atol=1e-8)

    # Note: for the linear kernel, RBFInterpolator's default polynomial degree is 0 (constant term only),
    # so constant data is reproduced exactly anywhere, but linear trends are not extrapolated.

    @pytest.mark.parametrize('smoothing', [0., 1.])
    def test_constant_data_exact(self, smoothing):
        fps, zs = linear_stack({0.: 0.3, 10.: 0.3, 25.: 0.3})
        interp = fpu.make_rbf_footprint_interpolator(fps, zs, 1., 2., smoothing=smoothing)
        for z in [-20., 0., 7., 40.]:
            np.testing.assert_allclose(interp(z), 0.3, atol=1e-8)

    @pytest.mark.parametrize('smoothing', [0., 1.])
    def test_symmetric_midpoint(self, smoothing):
        """Halfway between two planes the result is the average, by symmetry"""
        fps, zs = linear_stack({0.: 0.2, 10.: 0.6})
        interp = fpu.make_rbf_footprint_interpolator(fps, zs, 1., 2., smoothing=smoothing)
        np.testing.assert_allclose(interp(5.), 0.4, atol=1e-8)

    def test_clipped_to_unit_range(self):
        high, zs = linear_stack({0.: 1.5, 10.: 1.5})
        np.testing.assert_allclose(fpu.make_rbf_footprint_interpolator(high, zs, 1., 1.)(5.), 1.)
        low, zs = linear_stack({0.: -0.5, 10.: -0.5})
        np.testing.assert_allclose(fpu.make_rbf_footprint_interpolator(low, zs, 1., 1.)(5.), 0.)

    def test_no_clipping_when_none(self):
        fps, zs = linear_stack({0.: 1.5, 10.: 1.5})
        interp = fpu.make_rbf_footprint_interpolator(fps, zs, 1., 1., min_val=None, max_val=None)
        np.testing.assert_allclose(interp(5.), 1.5, atol=1e-8)

    def test_unsorted_zs(self):
        rng = np.random.default_rng(2)
        fps = rng.random((3, 4, 5))
        zs = [0., 10., 25.]
        order = [2, 0, 1]
        interp = fpu.make_rbf_footprint_interpolator(fps, zs, 1., 1.)
        interp_shuffled = fpu.make_rbf_footprint_interpolator(fps[order], [zs[k] for k in order], 1., 1.)
        for z in [3., 18.]:
            np.testing.assert_allclose(interp_shuffled(z), interp(z), atol=1e-10)

    def test_repeated_zs(self):
        fps, _ = linear_stack({0.: 0.3, 10.: 0.3})
        fps = np.concatenate([fps, fps[:1]])
        interp = fpu.make_rbf_footprint_interpolator(fps, [10., 0., 10.], 1., 1.)  # default smoothing = 1
        np.testing.assert_allclose(interp(5.), 0.3, atol=1e-8)

    def test_reduced_neighbors(self):
        fps, zs = linear_stack({0.: 0.3, 10.: 0.3})
        interp = fpu.make_rbf_footprint_interpolator(fps, zs, 1., 1., query_zs=np.array([5.]))
        res = interp(5.)
        assert res.shape == (4, 5)
        np.testing.assert_allclose(res, 0.3, atol=1e-8)

    def test_length_mismatch(self):
        with pytest.raises(ValueError):
            fpu.make_rbf_footprint_interpolator(np.zeros((2, 3, 3)), [0.], 1., 1.)


# ------ smoothing spline ------ #

@pytest.fixture
def spline_data():
    """5 planes at z = 0..40; pixel (0, 0) constant 0.5, pixel (1, 2) linear 0.1 + 0.01 z, others 0"""
    zs = [0., 10., 20., 30., 40.]
    fps = np.zeros((5, 3, 4))
    fps[:, 0, 0] = 0.5
    fps[:, 1, 2] = [0.1 + 0.01 * z for z in zs]
    return fps, zs


class TestSmoothingSpline:
    @pytest.mark.parametrize('lam', [None, 1.])
    def test_interior(self, spline_data, lam):
        fps, zs = spline_data
        interp = fpu.make_smoothing_spline_footprint_interpolator(fps, zs, lam=lam)
        res = interp(15.)
        assert res.shape == (3, 4)
        assert res[0, 0] == pytest.approx(0.5)
        assert res[1, 2] == pytest.approx(0.25)
        res[0, 0] = res[1, 2] = 0
        np.testing.assert_array_equal(res, 0)  # pixels with no data stay exactly 0

    def test_at_data_edges(self, spline_data):
        fps, zs = spline_data
        interp = fpu.make_smoothing_spline_footprint_interpolator(fps, zs, lam=1.)
        assert interp(0.)[1, 2] == pytest.approx(0.1)
        assert interp(40.)[1, 2] == pytest.approx(0.5)

    def test_linear_ramp_to_zero_outside(self, spline_data):
        fps, zs = spline_data
        interp = fpu.make_smoothing_spline_footprint_interpolator(fps, zs, z_border=20, lam=1.)
        assert interp(-10.)[1, 2] == pytest.approx(0.05)   # halfway through the border: half the edge value
        assert interp(-10.)[0, 0] == pytest.approx(0.25)
        assert interp(50.)[1, 2] == pytest.approx(0.25)
        assert interp(55.)[0, 0] == pytest.approx(0.125)

    @pytest.mark.parametrize('z', [-20., -25., 60., 100.])
    def test_zero_beyond_border(self, spline_data, z):
        fps, zs = spline_data
        interp = fpu.make_smoothing_spline_footprint_interpolator(fps, zs, z_border=20, lam=1.)
        np.testing.assert_array_equal(interp(z), 0)

    def test_repeated_z_averaged(self, spline_data):
        fps, zs = spline_data
        extra = fps[1].copy()
        extra[1, 2] = 0.4                       # second observation at z = 10 (other is 0.2)
        fps = np.concatenate([fps, extra[np.newaxis]])
        interp = fpu.make_smoothing_spline_footprint_interpolator(fps, zs + [10.], lam=1e-8)
        assert interp(10.)[1, 2] == pytest.approx(0.3, abs=1e-4)

    def test_few_planes_augmented(self):
        """make_smoothing_spline needs 5 points; with 2 planes, ramp points are added and it still works"""
        fps, zs = linear_stack({0.: 0.5, 10.: 0.5}, shape=(2, 2))
        interp = fpu.make_smoothing_spline_footprint_interpolator(fps, zs, lam=1e-6)
        np.testing.assert_allclose(interp(0.), 0.5, atol=1e-3)
        np.testing.assert_allclose(interp(10.), 0.5, atol=1e-3)

    def test_single_plane(self):
        fps, zs = linear_stack({5.: 0.5}, shape=(2, 2))
        interp = fpu.make_smoothing_spline_footprint_interpolator(fps, zs, z_border=10, lam=1e-6)
        np.testing.assert_allclose(interp(5.), 0.5, atol=1e-3)
        np.testing.assert_allclose(interp(0.), 0.25, atol=1e-3)
        np.testing.assert_array_equal(interp(16.), 0)

    def test_clipping(self):
        """A single bump makes the cubic spline overshoot below 0 next to it"""
        zs = [0., 10., 20., 30., 40.]
        fps = np.zeros((5, 1, 1))
        fps[2] = 1.
        grid = np.linspace(0.5, 39.5, 79)
        clipped = fpu.make_smoothing_spline_footprint_interpolator(fps, zs, lam=1e-8)
        assert min(clipped(z).item() for z in grid) >= 0
        unclipped = fpu.make_smoothing_spline_footprint_interpolator(fps, zs, lam=1e-8, min_val=None, max_val=None)
        assert min(unclipped(z).item() for z in grid) < 0

    def test_errors(self, spline_data):
        fps, zs = spline_data
        with pytest.raises(ValueError):
            fpu.make_smoothing_spline_footprint_interpolator(fps, zs[:-1])
        with pytest.raises(ValueError):
            fpu.make_smoothing_spline_footprint_interpolator(fps, zs, z_border=-1)

    def test_zero_border_at_data_edge(self, spline_data):
        fps, zs = spline_data
        min_ind, max_ind = np.argmin(zs), np.argmax(zs)
        interp = fpu.make_smoothing_spline_footprint_interpolator(fps, zs, z_border=0, lam=1.)
        for ind in (min_ind, max_ind):
            assert interp(zs[ind])[0, 0] == pytest.approx(fps[ind, 0, 0])


class TestAugment:
    def test_min_total_points_one_plane(self):
        fp = np.array([[2.]])
        fps_aug, zs_aug = fpu.augment_data_for_interpolation(fp, [5.], n_border_points=0, z_border=20, min_total_points=5)
        # original first, then 2 points below and 2 above, ramping linearly to 0 at +-z_border
        np.testing.assert_allclose(zs_aug, [5., -15., -5., 25., 15.])
        np.testing.assert_allclose(fps_aug.ravel(), [2., 0., 1., 0., 1.])

    def test_min_total_points_two_planes(self):
        fps = np.array([[1.], [3.]])
        fps_aug, zs_aug = fpu.augment_data_for_interpolation(fps, [0., 10.], n_border_points=0, z_border=20, min_total_points=5)
        assert len(zs_aug) == 5
        np.testing.assert_allclose(zs_aug, [0., 10., -20., 30., 20.])
        np.testing.assert_allclose(fps_aug.ravel(), [1., 3., 0., 0., 1.5])

    def test_border_points(self):
        fps = np.array([[3.], [6.]])
        fps_aug, zs_aug = fpu.augment_data_for_interpolation(fps, [10., 0.], n_border_points=3, z_border=30)
        # min z is the 2nd entry (value 6) and max z the 1st (value 3)
        np.testing.assert_allclose(zs_aug, [10., 0., -30., -20., -10., 40., 30., 20.])
        np.testing.assert_allclose(fps_aug.ravel(), [3., 6., 0., 2., 4., 0., 1., 2.])

    def test_enough_points_unchanged(self):
        fps = np.arange(5.)[:, np.newaxis]
        fps_aug, zs_aug = fpu.augment_data_for_interpolation(fps, [0., 1., 2., 3., 4.], n_border_points=0, min_total_points=5)
        np.testing.assert_array_equal(fps_aug, fps)
        np.testing.assert_array_equal(zs_aug, [0., 1., 2., 3., 4.])


# ------ per-cell interpolator factory ------ #

@pytest.fixture
def sessions(make_footprints):
    """
    Session A (z = 0, -10): cell 0 -> union id 0, present on plane 0
    Session B (z = -5, -15): cell 0 -> union id 0, present on plane 1
    """
    a0 = np.zeros((2, *DIMS))
    a0[0, 2:4, 2:4] = 0.5
    b0 = np.zeros((2, *DIMS))
    b0[1, 3:5, 3:5] = 0.75
    fps = [make_fpp(make_footprints, [a0], (0., -10.)), make_fpp(make_footprints, [b0], (-5., -15.))]
    matchings = [np.array([0]), np.array([0])]
    return fps, matchings, (a0[0], b0[1])


class TestInterpolatorPerCell:
    def test_base_settings_rejected(self, sessions):
        fps, matchings, _ = sessions
        with pytest.raises(TypeError):
            fpu.footprint_interpolator_per_cell(fps, matchings, {0: BorderSpec()}, InterpSettings())

    def test_unknown_settings_rejected(self, sessions):
        @dataclass
        class OtherSettings(InterpSettings):
            x: int = 1
        fps, matchings, _ = sessions
        with pytest.raises(TypeError):
            fpu.footprint_interpolator_per_cell(fps, matchings, {0: BorderSpec()}, OtherSettings())

    def test_gaussian(self, sessions):
        fps, matchings, (a_img, b_img) = sessions
        borders = {0: BorderSpec(1, 1, 1, 1), 1: BorderSpec()}
        get_interp, borders_exp = fpu.footprint_interpolator_per_cell(fps, matchings, borders, GaussianAverageSettings(sigma=1.))
        assert borders_exp is borders
        interp = get_interp(0)
        np.testing.assert_allclose(interp(0.), a_img[1:5, 1:6], atol=1e-12)
        np.testing.assert_allclose(interp(-15.), b_img[1:5, 1:6], atol=1e-12)

    def test_absent_cell_gives_zeros(self, sessions):
        fps, matchings, _ = sessions
        borders = {0: BorderSpec(), 1: BorderSpec(1, 1, 1, 1)}
        get_interp, _ = fpu.footprint_interpolator_per_cell(fps, matchings, borders, GaussianAverageSettings(sigma=1.))
        np.testing.assert_array_equal(get_interp(1)(0.), np.zeros((4, 5)))

    def test_rbf_expands_borders(self, sessions):
        fps, matchings, _ = sessions
        borders = {0: BorderSpec(3, 3, 2, 2)}
        settings = RBFInterpSettings(um_per_pixel_x=1., um_per_pixel_y=1., expansion_pix=2)
        get_interp, borders_exp = fpu.footprint_interpolator_per_cell(fps, matchings, borders, settings)
        assert borders_exp == {0: BorderSpec(1, 1, 0, 0)}
        assert get_interp(0)(-5.).shape == (6, 5)

    def test_smoothing_spline(self, sessions):
        fps, matchings, (a_img, _) = sessions
        borders = {0: BorderSpec()}
        get_interp, _ = fpu.footprint_interpolator_per_cell(fps, matchings, borders, SmoothingSplineInterpSettings(lam=1e-6))
        res = get_interp(0)(0.)
        assert res.shape == DIMS
        np.testing.assert_allclose(res[a_img > 0], 0.5, atol=1e-2)

    def test_requires_same_space(self, sessions):
        fps, matchings, _ = sessions
        fps[1].space_of_session = 'B'
        with pytest.raises(RuntimeError):
            fpu.footprint_interpolator_per_cell(fps, matchings, {0: BorderSpec()}, GaussianAverageSettings(sigma=1.))

    def test_cached(self, sessions):
        fps, matchings, _ = sessions
        get_interp, _ = fpu.footprint_interpolator_per_cell(fps, matchings, {0: BorderSpec()}, GaussianAverageSettings(sigma=1.), cached=True)
        assert get_interp(0) is get_interp(0)
