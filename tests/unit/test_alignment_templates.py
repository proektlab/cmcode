"""
Tests for template alignment in cmcode.alignment: align_templates, align_templates_multiple,
align_templates_allpairs and guess_yx_positions_multiple/_planewise, using images of Gaussian blobs
with known integer displacements. Rigid alignment (max_deviation_rigid=0) recovers them exactly.

Convention (see alignment_helpers): template2 is warped to fit template1, so if template2's content is
displaced by (dy, dx) relative to template1, y_remap = y + dy and x_remap = x + dx.
"""
from typing import Any

import numpy as np
import pytest

from cmcode import alignment
from cmcode.util.image import BorderSpec, remap_image
from cmcode.util.scaled import ScaledDataFrame
from tests.unit.alignment_helpers import blob_image, random_centers, remap_offset

SHAPE = (40, 40)
RIGID: alignment.AlignOptions = {'max_deviation_rigid': 0}
# blobs away from the edges, so that shifted content stays in the image and rigid alignment is exact
CENTERS_A = random_centers(0, 12, SHAPE, margin=10)
CENTERS_B = random_centers(1, 12, SHAPE, margin=10)


def img_a(offset=(0., 0.)) -> np.ndarray:
    return blob_image(SHAPE, CENTERS_A, offset=offset)


def img_b(offset=(0., 0.)) -> np.ndarray:
    return blob_image(SHAPE, CENTERS_B, offset=offset)


def assert_offset(x_remap, y_remap, expected: tuple[float, float], x_origin=0., atol=1e-4):
    """Check that a (rigid) remap is a uniform translation by expected = (dy, dx)"""
    y, x = np.indices(x_remap.shape)
    np.testing.assert_allclose(y_remap - y, expected[0], atol=atol)
    np.testing.assert_allclose(x_remap - x - x_origin, expected[1], atol=atol)


class AlignSpy:
    """Replaces align_templates, recording its arguments and returning identity-like zero remaps"""
    def __init__(self):
        self.calls: list[dict[str, Any]] = []

    def __call__(self, template1, template2, **kwargs):
        self.calls.append({'template1': template1, 'template2': template2, **kwargs})
        shape = template2.shape if isinstance(template2, np.ndarray) else (SHAPE[0], SHAPE[1] * len(template2))
        return np.zeros(shape, np.float32), np.zeros(shape, np.float32)


@pytest.fixture
def align_spy(monkeypatch) -> AlignSpy:
    spy = AlignSpy()
    monkeypatch.setattr(alignment, 'align_templates', spy)
    return spy


# ---------- align_templates ---------- #

class TestAlignTemplates:
    def test_rigid_recovers_shift(self):
        x_remap, y_remap = alignment.align_templates(img_a(), img_a(offset=(2, -3)), align_options=RIGID)
        assert x_remap.shape == y_remap.shape == SHAPE
        assert x_remap.dtype == y_remap.dtype == np.float32
        assert_offset(x_remap, y_remap, (2, -3))

    def test_remap_warps_template2_onto_template1(self):
        template1, template2 = img_a(), img_a(offset=(2, -3))
        x_remap, y_remap = alignment.align_templates(template1, template2, align_options=RIGID)
        warped = remap_image(template2, x_remap, y_remap)
        np.testing.assert_allclose(warped[5:-5, 5:-5], template1[5:-5, 5:-5], atol=1e-4)

    def test_piecewise_recovers_shift(self):
        shape = (64, 64)
        centers = random_centers(0, 60, shape)
        template1 = blob_image(shape, centers, sigma=1.5)
        template2 = blob_image(shape, centers, sigma=1.5, offset=(2, -3))
        x_remap, y_remap = alignment.align_templates(template1, template2)  # default: piecewise
        # piecewise shifts vary a bit from patch to patch; check the median in the center
        y, x = np.indices(shape)
        center = (slice(16, -16), slice(16, -16))
        assert np.median((y_remap - y)[center]) == pytest.approx(2, abs=0.2)
        assert np.median((x_remap - x)[center]) == pytest.approx(-3, abs=0.2)

    def test_shift_guess_is_included_in_result(self):
        """The guess is how to shift template2 before aligning; the remap still maps the unshifted template2"""
        template1, template2 = img_a(), img_a(offset=(4, -6))
        options: alignment.AlignOptions = {'max_deviation_rigid': 0, 'max_shifts': (2, 2)}
        # too far for the max shift without a guess
        x_remap, y_remap = alignment.align_templates(template1, template2, align_options=options)
        assert remap_offset(x_remap, y_remap) != (4, -6)
        # an approximate guess gets it within range
        x_remap, y_remap = alignment.align_templates(
            template1, template2, align_options=options, template2_shift_guess=(-3., 5.))
        assert_offset(x_remap, y_remap, (4, -6))

    def test_border_excluded_from_alignment(self):
        """Bright artifacts in the left border, offset by 8 rows between templates, mislead alignment unless excluded"""
        template1, template2 = img_a(), img_a(offset=(2, -3))
        template1[10:20, :5] = 10.
        template2[18:28, :5] = 10.
        x_remap, y_remap = alignment.align_templates(template1, template2, align_options=RIGID)
        assert remap_offset(x_remap, y_remap) != (2, -3)

        x_remap, y_remap = alignment.align_templates(template1, template2, align_options=RIGID, border=BorderSpec(left=6))
        assert x_remap.shape == SHAPE  # the result still covers the whole plane
        assert_offset(x_remap, y_remap, (2, -3), atol=0.15)  # some content is cut off, so subpixel precision suffers

    def test_multiple_planes(self):
        """Planes are side by side along x; each plane gets its own shift and the x remap includes the plane origin"""
        template1 = np.hstack([img_a(), img_b()])
        template2 = np.hstack([img_a(offset=(1, 2)), img_b(offset=(-2, 3))])
        x_remap, y_remap = alignment.align_templates(template1, template2, align_options=RIGID, n_planes=2)
        assert x_remap.shape == (40, 80)
        assert_offset(x_remap[:, :40], y_remap[:, :40], (1, 2))
        assert_offset(x_remap[:, 40:], y_remap[:, 40:], (-2, 3), x_origin=40)

    def test_per_plane_shift_guesses(self):
        template1 = np.hstack([img_a(), img_b()])
        template2 = np.hstack([img_a(offset=(4, 5)), img_b(offset=(-5, 4))])
        options: alignment.AlignOptions = {'max_deviation_rigid': 0, 'max_shifts': (2, 2)}
        x_remap, y_remap = alignment.align_templates(
            template1, template2, align_options=options, n_planes=2,
            template2_shift_guess=(np.array([-3., 4.]), np.array([-4., -3.])))
        assert_offset(x_remap[:, :40], y_remap[:, :40], (4, 5))
        assert_offset(x_remap[:, 40:], y_remap[:, 40:], (-5, 4), x_origin=40)

    def test_shift_guess_length_must_match_planes(self):
        template = np.hstack([img_a(), img_b()])
        with pytest.raises(ValueError):
            alignment.align_templates(template, template, n_planes=2, template2_shift_guess=(np.zeros(3), np.zeros(3)))

    def test_shape_errors(self):
        with pytest.raises(ValueError, match='matching dimensions'):
            alignment.align_templates(img_a(), img_a()[:, :30])
        with pytest.raises(ValueError, match='multiple'):
            alignment.align_templates(img_a(), img_a(), n_planes=3)

    def test_mapping_templates_matched_by_depth(self):
        """With both templates as {depth: plane} mappings, each plane of template2 is compared to template1 at its depth"""
        template1 = {0.: img_a(), 10.: img_b()}
        template2 = {10.: img_b(offset=(1, 2)), 0.: img_a(offset=(-2, 3))}  # deliberately in reverse order
        x_remap, y_remap = alignment.align_templates(template1, template2, align_options=RIGID)
        assert x_remap.shape == (40, 80)
        assert_offset(x_remap[:, :40], y_remap[:, :40], (1, 2))
        assert_offset(x_remap[:, 40:], y_remap[:, 40:], (-2, 3), x_origin=40)

    def test_mapping_template1_is_interpolated(self):
        """Between template1's depths the planes are interpolated linearly; outside them the edge plane is used"""
        template1 = {0.: img_a(), 10.: 3 * img_a()}  # intensity doesn't matter for alignment
        template2 = {5.: img_a(offset=(1, 2)), 25.: img_a(offset=(-1, 1))}
        x_remap, y_remap = alignment.align_templates(template1, template2, align_options=RIGID)
        assert_offset(x_remap[:, :40], y_remap[:, :40], (1, 2))
        assert_offset(x_remap[:, 40:], y_remap[:, 40:], (-1, 1), x_origin=40)

    def test_mapping_template1_with_array_template2(self):
        template1 = {0.: img_a(), 10.: img_b()}
        template2 = np.hstack([img_a(offset=(1, 2)), img_b(offset=(-2, 3))])
        x_remap, y_remap = alignment.align_templates(template1, template2, align_options=RIGID)
        assert_offset(x_remap[:, 40:], y_remap[:, 40:], (-2, 3), x_origin=40)

    def test_mapping_template2_with_wrong_width(self):
        with pytest.raises(ValueError):
            alignment.align_templates(img_a(), {0.: img_a(), 10.: img_b()})

    def test_optical_flow_smoke(self):
        x_remap, y_remap = alignment.align_templates(img_a(), img_a(offset=(1, 1)), use_opt_flow=True)
        assert x_remap.shape == y_remap.shape == SHAPE
        assert np.all(np.isfinite(x_remap)) and np.all(np.isfinite(y_remap))


# ---------- align_templates_multiple ---------- #

DISPLACEMENTS = [(0, 0), (2, -3), (5, 1)]


def displaced_templates(displacements=DISPLACEMENTS) -> list[np.ndarray]:
    return [img_a(offset=d) for d in displacements]


class TestAlignTemplatesMultiple:
    def test_consecutive_pairs(self):
        """Remap k warps template k onto template k+1"""
        remaps = alignment.align_templates_multiple(displaced_templates(), align_options=RIGID)
        assert len(remaps) == 2
        assert_offset(*remaps[0], (-2, 3))
        assert_offset(*remaps[1], (-3, -4))

    def test_position_guesses(self):
        """Displacements beyond max_shifts are found when positions (content displacements) are given as hints"""
        options: alignment.AlignOptions = {'max_deviation_rigid': 0, 'max_shifts': (2, 2)}
        remaps = alignment.align_templates_multiple(displaced_templates(), align_options=options,
                                                    yx_position_guesses=[[0, 0], [2, -2], [4, 2]])
        assert_offset(*remaps[0], (-2, 3))
        assert_offset(*remaps[1], (-3, -4))

    def test_arguments_passed_per_pair(self, align_spy):
        templates = displaced_templates()
        alignment.align_templates_multiple(templates, borders=[1, BorderSpec(left=3), 2],
                                           yx_position_guesses=[[0, 0], [2, -3], [5, 1]])
        first, second = align_spy.calls
        assert first['template1'] is templates[1] and first['template2'] is templates[0]
        # max of the two borders (scalar borders stay scalar, so align_templates applies them to every plane)
        assert first['border'] == BorderSpec(left=3, right=1, top=1, bottom=1)
        assert first['template2_shift_guess'] == (2, -3)  # position of template1 - position of template2
        assert second['border'] == BorderSpec(left=3, right=2, top=2, bottom=2)
        assert second['template2_shift_guess'] == (3, 4)

    def test_guess_shape_errors(self):
        with pytest.raises(ValueError, match='Height'):
            alignment.align_templates_multiple(displaced_templates(), yx_position_guesses=np.zeros((2, 2)))
        with pytest.raises(ValueError, match='Width'):
            alignment.align_templates_multiple(displaced_templates(), yx_position_guesses=np.zeros((3, 3)))


# ---------- _get_common_border (borders for aligning a pair of templates) ---------- #

_IMG = np.zeros((4, 4))
_ZMAP = {0.: _IMG, 10.: _IMG}  # template as a mapping from Z position to plane


class TestGetCommonBorder:
    IMG = _IMG
    ZMAP = _ZMAP

    def test_scalars_stay_scalar(self):
        assert alignment._get_common_border(self.IMG, self.IMG, 1, BorderSpec(left=3)) == BorderSpec(3, 1, 1, 1)

    def test_sequence_broadcasts_scalar(self):
        res = alignment._get_common_border(self.IMG, self.IMG, [BorderSpec(left=3), BorderSpec(top=2)], 1)
        assert res == [BorderSpec(3, 1, 1, 1), BorderSpec(1, 1, 2, 1)]
        res = alignment._get_common_border(self.IMG, self.IMG, 1, [BorderSpec(left=3), BorderSpec(top=2)])
        assert res == [BorderSpec(3, 1, 1, 1), BorderSpec(1, 1, 2, 1)]

    def test_sequences_combined_per_plane(self):
        res = alignment._get_common_border(
            self.IMG, self.IMG, [BorderSpec(left=3), BorderSpec(top=2)], [BorderSpec(right=1), BorderSpec(top=4)])
        assert res == [BorderSpec(left=3, right=1), BorderSpec(top=4)]

    def test_plane_count_mismatch(self):
        with pytest.raises(ValueError, match='different # of planes'):
            alignment._get_common_border(self.IMG, self.IMG, [BorderSpec()] * 2, [BorderSpec()] * 3)

    def test_interpolated_template1_border_is_max_over_planes(self):
        """With Z-mapped templates, template 1 is interpolated in Z, so its per-plane borders are combined first"""
        res = alignment._get_common_border(
            self.ZMAP, self.ZMAP, [BorderSpec(left=3), BorderSpec(top=2)], [BorderSpec(), BorderSpec(right=1)])
        assert res == [BorderSpec(left=3, top=2), BorderSpec(left=3, right=1, top=2)]


# ---------- align_templates_allpairs ---------- #

class TestAlignTemplatesAllpairs:
    def test_all_pairs(self):
        """remaps[i, j] maps i -> j for j < i and i -> j+1 otherwise; each holds (x, y) remaps"""
        remaps = alignment.align_templates_allpairs(displaced_templates(), align_options=RIGID)
        assert remaps.shape == (3, 2, 2) + SHAPE
        for i in range(3):
            for k, j in enumerate([j for j in range(3) if j != i]):
                di, dj = DISPLACEMENTS[i], DISPLACEMENTS[j]
                assert_offset(remaps[i, k, 0], remaps[i, k, 1], (di[0] - dj[0], di[1] - dj[1]))

    def test_position_guesses_and_borders(self, align_spy):
        templates = displaced_templates()
        alignment.align_templates_allpairs(templates, borders=[1, 2, 3], yx_position_guesses=DISPLACEMENTS)
        assert len(align_spy.calls) == 6
        call_1_to_2 = align_spy.calls[3]  # from 1: to 0, then to 2
        assert call_1_to_2['template2'] is templates[1] and call_1_to_2['template1'] is templates[2]
        assert call_1_to_2['template2_shift_guess'] == (3, 4)
        assert call_1_to_2['border'] == BorderSpec.equal(3)

    def test_precomputed_remaps_are_reused(self, align_spy):
        """Templates 0, 2 and 3 were precomputed; only pairs involving template 1 are aligned"""
        precomputed_inds = [0, 2, 3]
        precomputed = np.zeros((3, 2, 2) + SHAPE, dtype=np.float32)
        for ip, i in enumerate(precomputed_inds):
            for jp, j in enumerate([j for j in precomputed_inds if j != i]):
                precomputed[ip, jp] = 100 * i + j  # encodes the pair

        templates = displaced_templates(DISPLACEMENTS + [(1, 1)])
        remaps = alignment.align_templates_allpairs(
            templates, precomputed_remaps=precomputed, precomputed_mask=[True, False, True, True])

        def index_of(template):
            return next(k for k, t in enumerate(templates) if t is template)

        computed_pairs = {(index_of(c['template2']), index_of(c['template1'])) for c in align_spy.calls}
        assert computed_pairs == {(1, 0), (1, 2), (1, 3), (0, 1), (2, 1), (3, 1)}
        for i in precomputed_inds:
            for k, j in enumerate([j for j in range(4) if j != i]):
                if j != 1:
                    np.testing.assert_array_equal(remaps[i, k], 100 * i + j)
                else:
                    np.testing.assert_array_equal(remaps[i, k], 0)  # from the spy

    def test_precomputed_validation(self):
        templates = displaced_templates()
        precomputed = np.zeros((2, 1, 2) + SHAPE)
        with pytest.raises(ValueError, match='precomputed_mask'):
            alignment.align_templates_allpairs(templates, precomputed_remaps=precomputed, precomputed_mask=[True, True])
        with pytest.raises(ValueError, match='Total number'):
            alignment.align_templates_allpairs(templates, precomputed_remaps=precomputed,
                                               precomputed_mask=[True, True, True])

    def test_input_errors(self):
        with pytest.raises(ValueError, match='At least one'):
            alignment.align_templates_allpairs([])
        with pytest.raises(ValueError, match='same shape'):
            alignment.align_templates_allpairs([img_a(), img_a()[:, :30]])
        with pytest.raises(ValueError, match='same shape'):
            alignment.align_templates_allpairs([{0.: img_a()}, {0.: img_a()[:, :30]}])
        with pytest.raises(ValueError, match='Height'):
            alignment.align_templates_allpairs(displaced_templates(), yx_position_guesses=np.zeros((2, 2)))

    def test_mapping_templates_with_planewise_borders_and_guesses(self):
        """With {depth: plane} templates, borders per plane and guesses of shape (n, 2, n_planes)"""
        templates = [{0.: img_a(), 10.: img_b()}, {0.: img_a(offset=(4, 1)), 10.: img_b(offset=(-1, 5))}]
        options: alignment.AlignOptions = {'max_deviation_rigid': 0, 'max_shifts': (2, 2)}
        guesses = np.array([[[0, 0], [0, 0]], [[3, -1], [1, 4]]], dtype=float)  # session x (y, x) x plane
        borders = [[BorderSpec(), BorderSpec()]] * 2
        remaps = alignment.align_templates_allpairs(templates, borders, align_options=options, yx_position_guesses=guesses)
        assert remaps.shape == (2, 1, 2, 40, 80)
        x_1to0, y_1to0 = remaps[1, 0]
        assert_offset(x_1to0[:, :40], y_1to0[:, :40], (4, 1))
        assert_offset(x_1to0[:, 40:], y_1to0[:, 40:], (-1, 5), x_origin=40)
        assert_offset(remaps[0, 0, 0][:, 40:], remaps[0, 0, 1][:, 40:], (1, -5), x_origin=40)

    def test_mapping_templates_with_default_borders(self):
        templates = [{0.: img_a(), 10.: img_b()}, {0.: img_a(offset=(1, 2)), 10.: img_b(offset=(-2, 3))}]
        remaps = alignment.align_templates_allpairs(templates, align_options=RIGID)
        assert remaps.shape == (2, 1, 2, 40, 80)


# ---------- rigid position guesses ---------- #

class TestGuessYXPositions:
    def test_multiple(self):
        res = alignment.guess_yx_positions_multiple(displaced_templates(), max_shift=10)
        assert isinstance(res, ScaledDataFrame)
        assert list(res.columns) == ['y', 'x']
        assert all(res[col].unit == 'pixels' for col in res.columns)
        np.testing.assert_allclose(res.to_numpy(), DISPLACEMENTS, atol=1e-4)

    def test_multiple_with_borders(self):
        res = alignment.guess_yx_positions_multiple(displaced_templates(), max_shift=10, borders=[2, 2, BorderSpec(top=3)])
        np.testing.assert_allclose(res.to_numpy(), DISPLACEMENTS, atol=1e-4)

    def test_max_shift_limits_search(self):
        res = alignment.guess_yx_positions_multiple(displaced_templates([(0, 0), (6, 0)]), max_shift=3)
        assert res.y.iloc[1] < 4  # (the subpixel refinement can go slightly beyond max_shift)

    def planewise_templates(self) -> list[dict[float, np.ndarray]]:
        return [{0.: img_a(), 10.: img_b()},
                {0.: img_a(offset=(1, 2)), 10.: img_b(offset=(-2, 3))},
                {0.: img_a(offset=(3, 3)), 10.: img_b(offset=(0, -1))}]

    def test_planewise(self):
        borders = [[BorderSpec(), BorderSpec()]] * 3
        res = alignment.guess_yx_positions_planewise(self.planewise_templates(), max_shift=10, borders=borders)
        assert len(res) == 2
        np.testing.assert_allclose(res[0].to_numpy(), [[0, 0], [1, 2], [3, 3]], atol=1e-4)
        np.testing.assert_allclose(res[1].to_numpy(), [[0, 0], [-2, 3], [0, -1]], atol=1e-4)

    def test_planewise_default_borders(self):
        res = alignment.guess_yx_positions_planewise(self.planewise_templates(), max_shift=10)
        np.testing.assert_allclose(res[1].to_numpy(), [[0, 0], [-2, 3], [0, -1]], atol=1e-4)

    def test_planewise_errors(self):
        with pytest.raises(ValueError, match='at least one'):
            alignment.guess_yx_positions_planewise([])
        with pytest.raises(ValueError, match='same number of planes'):
            alignment.guess_yx_positions_planewise([{0.: img_a(), 10.: img_b()}, {0.: img_a()}])
