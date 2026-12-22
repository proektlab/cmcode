"""
Tests for the cross-session registration plots in cmcode.caiman_viz: my_check_register_ROIs (which prepares
images/contours for the matplotlib or fastplotlib plot), check_session_alignment (which gathers the data for
two sessions from multisession alignment results) and make_template_registration_gridplot.

Sessions are faked (cma.load_latest is replaced) and the final plotting function is usually replaced by a
recorder so the prepared data can be checked; one smoke test draws the real matplotlib figure.
"""
import logging
import os
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from cmcode import caiman_viz as cv
from cmcode.util.footprints import map_footprints
from cmcode.util.image import make_merge, remap_image, shift_image_location
from cmcode.util.paths import get_processed_dir
from cmcode.util.scaled import make_pixel_df
from tests.helpers import flat, identity_maps, translation_maps
from tests.unit.caiman_viz_helpers import blob, Recorder


def footprints(shape: tuple[int, int], centers: list[tuple[float, float]]) -> sparse.csc_matrix:
    """One gaussian blob component per (y, x) center"""
    return sparse.csc_matrix(np.column_stack([flat(blob(shape, cy, cx)) for cy, cx in centers]))


def finite_x(coords: np.ndarray) -> np.ndarray:
    return coords[np.all(np.isfinite(coords), axis=1), 0]


# ------ my_check_register_ROIs ------ #

H, W = 6, 16  # 2 planes of width 8 side by side
BG1 = np.random.default_rng(1).random((H, W))
BG2 = np.random.default_rng(2).random((H, W))
A1 = footprints((H, W), [(3, 2), (3, 11), (3, 5)])  # in planes 0, 1, 0
A2_ORIG = footprints((H, W), [(3, 12), (3, 3)])  # in planes 1, 0
A2_MAPPED = footprints((H, W), [(3, 13), (3, 4)])  # mapped to session 1 (shifted by +1 in x)


def check_register(monkeypatch: pytest.MonkeyPatch, backend: str = 'mpl', **overrides) -> dict[str, Any]:
    """Run my_check_register_ROIs with the example data and return what it passes to the plotting function"""
    plot = Recorder(return_value='figure')
    monkeypatch.setattr(cv, f'make_registration_plot_{backend}', plot)
    x_remap, y_remap = identity_maps((H, W))
    args: dict[str, Any] = {
        'matched1': [0, 1], 'matched2': [1, 0], 'unmatched1': [2], 'unmatched2': [],
        'performance': {'recall': 2 / 3, 'precision': 1.}, 'A1': A1, 'A2': A2_MAPPED, 'A2_orig': A2_ORIG,
        'x_remap': x_remap, 'y_remap': y_remap, 'dims': (H, W), 'background1': BG1, 'background2': BG2, 'backend': backend}
    args.update(overrides)
    assert cv.my_check_register_ROIs(**args) == 'figure'
    return plot.kwargs


class TestMyCheckRegisterROIs:
    def test_images_and_merge(self, monkeypatch: pytest.MonkeyPatch):
        x_remap, y_remap = translation_maps((H, W), dx=1.)
        kw = check_register(monkeypatch, x_remap=x_remap, y_remap=y_remap)
        images = kw['images']
        assert images[0] is BG1 and images[1] is BG2
        # background 2 is mapped onto background 1 for the merge in the bottom plots
        expected_merge = make_merge(BG1, remap_image(BG2, x_remap, y_remap), color1='g', color2='r')
        np.testing.assert_allclose(images[2], expected_merge)
        np.testing.assert_allclose(images[3], expected_merge)
        assert kw['frame_apply'] is None

    def test_merge_colors(self, monkeypatch: pytest.MonkeyPatch):
        kw = check_register(monkeypatch, merge_colors=['b', 'y'])
        expected = make_merge(BG1, remap_image(BG2, *identity_maps((H, W))), color1='b', color2='y')
        np.testing.assert_allclose(kw['images'][2], expected)

    def test_missing_mapping_uses_background1(self, monkeypatch: pytest.MonkeyPatch):
        kw = check_register(monkeypatch, x_remap=pd.NA, y_remap=pd.NA)
        assert [im is bg for im, bg in zip(kw['images'], [BG1, BG2, BG1, BG1])] == [True] * 4

    def test_titles(self, monkeypatch: pytest.MonkeyPatch):
        kw = check_register(monkeypatch, contour1_name='functional', contour2_name='structural',
                            contour2_color=(1., 0., 1.))
        assert kw['titles'] == ['functional (66.67% matched) (color: g)', 'structural (100.00% matched)',
                                'Matched', 'Unmatched']

    def test_contours(self, monkeypatch: pytest.MonkeyPatch):
        kw = check_register(monkeypatch)
        # session 1 isn't mapped, so its original and aligned contours are the same
        assert kw['coordinates1_orig'] is kw['coordinates1_aligned']
        assert finite_x(kw['coordinates1_aligned'][1]).mean() == pytest.approx(11, abs=0.5)
        assert finite_x(kw['coordinates2_orig'][0]).mean() == pytest.approx(12, abs=0.5)
        assert finite_x(kw['coordinates2_aligned'][0]).mean() == pytest.approx(13, abs=0.5)
        assert (kw['matched1'], kw['matched2'], kw['unmatched1'], kw['unmatched2']) == ([0, 1], [1, 0], [2], [])

    def test_default_clims_ignore_nans_and_outliers(self, monkeypatch: pytest.MonkeyPatch):
        bg1 = BG1.copy()
        bg1[0, 0] = np.nan
        kw = check_register(monkeypatch, background1=bg1)
        np.testing.assert_allclose(kw['clims1'], np.percentile(bg1[~np.isnan(bg1)], [1, 99.96]))
        np.testing.assert_allclose(kw['clims2'], np.percentile(BG2, [1, 99.96]))

    def test_given_clims(self, monkeypatch: pytest.MonkeyPatch):
        kw = check_register(monkeypatch, clims=(0.1, 0.9))
        assert kw['clims1'] == kw['clims2'] == (0.1, 0.9)

    def test_xrange_crops_to_plane(self, monkeypatch: pytest.MonkeyPatch):
        kw = check_register(monkeypatch, xrange=slice(8, 16))
        images = kw['images']
        np.testing.assert_array_equal(images[0], BG1[:, 8:])
        np.testing.assert_array_equal(images[1], BG2[:, 8:])
        # the identity mapping, cropped and offset, is still the identity for the cropped images
        np.testing.assert_allclose(images[2], make_merge(BG1[:, 8:], BG2[:, 8:].astype(np.float32)), atol=1e-6)
        # cells outside the plane are removed (but keep their position in the matched lists)
        assert kw['matched1'] == [None, 1]
        assert kw['matched2'] == [None, 0]
        assert kw['unmatched1'] == []
        # contour coordinates are relative to the plane
        assert finite_x(kw['coordinates1_aligned'][1]).mean() == pytest.approx(3, abs=0.5)
        assert finite_x(kw['coordinates2_orig'][0]).mean() == pytest.approx(4, abs=0.5)

    def test_xrange_per_session(self, monkeypatch: pytest.MonkeyPatch):
        kw = check_register(monkeypatch, xrange=(slice(0, 8), slice(8, 16)))
        np.testing.assert_array_equal(kw['images'][0], BG1[:, :8])
        np.testing.assert_array_equal(kw['images'][1], BG2[:, 8:])
        assert kw['matched1'] == [0, None]
        assert kw['unmatched1'] == [2]
        assert kw['matched2'] == [None, 0]  # filtered by session 2's original contours

    def test_switch_columns(self, monkeypatch: pytest.MonkeyPatch):
        kw = check_register(monkeypatch, switch_columns=True, highlight1=[2], highlight2=[0], clims=None,
                            contour1_color='g', contour2_color='m')
        assert kw['images'][0] is BG2 and kw['images'][1] is BG1
        assert kw['titles'][0].startswith('second contours') and kw['titles'][1].startswith('first contours')
        assert (kw['contour1_color'], kw['contour2_color']) == ('m', 'g')
        assert (kw['matched1'], kw['matched2'], kw['unmatched1'], kw['unmatched2']) == ([1, 0], [0, 1], [], [2])
        assert (kw['highlight1'], kw['highlight2']) == ([0], [2])
        np.testing.assert_allclose(kw['clims1'], np.percentile(BG2, [1, 99.96]))
        # left column: session 2, original and mapped; right column: session 1 (not mapped)
        assert finite_x(kw['coordinates1_orig'][0]).mean() == pytest.approx(12, abs=0.5)
        assert finite_x(kw['coordinates1_aligned'][0]).mean() == pytest.approx(13, abs=0.5)
        assert kw['coordinates2_orig'] is kw['coordinates2_aligned']
        assert finite_x(kw['coordinates2_orig'][1]).mean() == pytest.approx(11, abs=0.5)

    def test_fpl_backend_flattens_rgb_merge(self, monkeypatch: pytest.MonkeyPatch):
        kw = check_register(monkeypatch, backend='fpl')
        images, frame_apply = kw['images'], kw['frame_apply']
        assert frame_apply[0] is None and frame_apply[1] is None
        merge = make_merge(BG1, remap_image(BG2, *identity_maps((H, W))), color1='g', color2='r')
        assert images[2].shape == (H, 3 * W)
        np.testing.assert_allclose(frame_apply[2](images[2]), merge)
        assert frame_apply[3] is frame_apply[2]

    def test_smoke_matplotlib(self):
        fig = cv.my_check_register_ROIs(
            matched1=[0, 1], matched2=[1, 0], unmatched1=[2], unmatched2=[],
            performance={'recall': 2 / 3, 'precision': 1.}, A1=A1, A2=A2_MAPPED, A2_orig=A2_ORIG,
            x_remap=identity_maps((H, W))[0], y_remap=identity_maps((H, W))[1], dims=(H, W),
            background1=BG1, background2=BG2, backend='mpl')
        try:
            assert [ax.get_title() for ax in fig.axes] == [
                'first contours (66.67% matched) (color: g)', 'second contours (100.00% matched) (color: r)',
                'Matched', 'Unmatched']
            top_left, top_right, bottom_left, _ = fig.axes
            # labels show union cell index (U) and session cell ID (S)
            assert {'U0\nS0', 'U1\nS1', 'S2'} <= {t.get_text() for t in top_left.texts}
            assert {'U0\nS1', 'U1\nS0'} <= {t.get_text() for t in top_right.texts}
            assert {'0', '1'} <= {t.get_text() for t in bottom_left.texts}
        finally:
            plt.close(fig)


# ------ check_session_alignment ------ #

PH, PW, NP = 6, 8, 2  # plane height, plane width, number of planes


class FakeSessionInfo:
    """The parts of SessionAnalysis used by check_session_alignment"""
    def __init__(self, seed: int, n_cells: int):
        self.background = np.random.default_rng(seed).random((PH, NP * PW))
        self.A = footprints((PH, NP * PW), [(2 + k % 3, 1 + 3 * k) for k in range(n_cells)])
        self.plane_size = (PH, PW)
        self.metadata = {'num_planes': NP}
        self.selected_uuid = None
        self.projection_kwargs: dict = {}
        self.footprint_kwargs: dict = {}

    def select_cnmf_run(self, uuid: str, quiet: bool, save: bool):
        self.selected_uuid = uuid

    def get_projection_for_seed(self, **kwargs):
        self.projection_kwargs = kwargs
        return (self.background,)

    def get_footprints(self, **kwargs):
        self.footprint_kwargs = kwargs
        return self.A


def plane_mapping(dx: float = 1.) -> tuple[np.ndarray, np.ndarray]:
    """X/Y mapping for one plane (as computed from Z-projections)"""
    return translation_maps((PH, PW), dx=dx)


def matching_rows(sess_name: str, rows: list[tuple[int, int, bool]]) -> pd.DataFrame:
    """rows are (union_cell_id, session_cell_id, accepted)"""
    return pd.DataFrame({'sess_name': sess_name, 'union_cell_id': [r[0] for r in rows],
                         'session_cell_id': [r[1] for r in rows], 'accepted': [r[2] for r in rows]})


@pytest.fixture
def sessions_info(monkeypatch: pytest.MonkeyPatch) -> dict[int, FakeSessionInfo]:
    """Fake sessions 1, 2 and 3 (tag 'b'), returned by cma.load_latest"""
    infos = {1: FakeSessionInfo(1, 5), 2: FakeSessionInfo(2, 4), 3: FakeSessionInfo(3, 2)}

    def load_latest(mouse_id, sess_id, tag, rec_type):
        assert (mouse_id, rec_type) == (7, 'rt')
        assert tag == ('b' if sess_id == 3 else '')
        return infos[sess_id]

    monkeypatch.setattr(cv.cma, 'load_latest', load_latest)
    return infos


@pytest.fixture
def align_results() -> dict[str, Any]:
    """
    Multisession results for sessions '1', '2' and '3_b'. Between sessions 1 and 2:
    union cells 0 and 1 are matched (with swapped session cell IDs), 2 is only in session 1, 3 only in
    session 2, 4 is matched but rejected in session 1, and 5 is only in session 1 and rejected.
    """
    sessions = pd.DataFrame({'mouse_id': 7, 'sess_id': [1, 2, 3], 'tag': ['', '', 'b'],
                             'sess_name': ['1', '2', '3_b'], 'cnmf_uuid': ['uuid1', 'uuid2', 'uuid3']})
    matchings = pd.concat([
        matching_rows('1', [(0, 0, True), (1, 1, True), (2, 2, True), (4, 3, False), (5, 4, False)]),
        matching_rows('2', [(0, 1, True), (1, 0, True), (3, 2, True), (4, 3, True)]),
        matching_rows('3_b', [(0, 0, True), (3, 1, True)]),
    ], ignore_index=True)
    return {'mouse_id': 7, 'rec_type': 'rt', 'grouptag': '', 'cell_subset_name': '', 'sessions': sessions,
            'matchings': matchings, 'xy_remappings': [plane_mapping(1.), plane_mapping(2.)]}


@pytest.fixture
def check_roi_plot(monkeypatch: pytest.MonkeyPatch) -> Recorder:
    rec = Recorder(return_value='figure')
    monkeypatch.setattr(cv, 'my_check_register_ROIs', rec)
    return rec


def check_alignment(align_results: dict, check_roi_plot: Recorder, first, other=None, **kwargs) -> dict[str, Any]:
    """Run check_session_alignment and return the arguments it passes to my_check_register_ROIs"""
    assert cv.check_session_alignment(align_results, first, other, **kwargs) == 'figure'
    return check_roi_plot.kwargs


class TestCheckSessionAlignment:
    def test_first_session_is_mapped_onto_the_next(self, align_results, sessions_info, check_roi_plot):
        kw = check_alignment(align_results, check_roi_plot, 1, show_accepted_only=False)
        s1, s2 = sessions_info[1], sessions_info[2]
        # "1" in my_check_register_ROIs is the later session, which is not mapped; switch_columns shows it on the right
        assert kw['switch_columns'] is True
        assert (kw['contour1_name'], kw['contour2_name']) == ('Session 2', 'Session 1')
        assert kw['background1'] is s2.background and kw['background2'] is s1.background
        np.testing.assert_array_equal(kw['A1'].toarray(), s2.A.toarray())
        np.testing.assert_array_equal(kw['A2_orig'].toarray(), s1.A.toarray())
        assert kw['dims'] == (PH, NP * PW)
        assert (s1.selected_uuid, s2.selected_uuid) == ('uuid1', 'uuid2')
        assert s1.projection_kwargs == {'realigned_from_mcorr': False, 'type': 'mean'}
        assert s1.footprint_kwargs == {'realigned_from_mcorr': False}

    def test_matched_and_unmatched_cells(self, align_results, sessions_info, check_roi_plot):
        kw = check_alignment(align_results, check_roi_plot, 1, show_accepted_only=False)
        # matched lists are aligned: entry i of each is the same union cell (0, 1, 4)
        assert kw['matched1'] == [1, 0, 3]
        assert kw['matched2'] == [0, 1, 3]
        assert kw['unmatched1'] == [2]
        assert kw['unmatched2'] == [2, 4]
        np.testing.assert_array_equal(kw['plot_labels'], [0, 1, 4])
        assert kw['performance']['recall'] == pytest.approx(3 / 4)
        assert kw['performance']['precision'] == pytest.approx(3 / 5)

    def test_no_labels(self, align_results, sessions_info, check_roi_plot):
        kw = check_alignment(align_results, check_roi_plot, 1, show_accepted_only=False, plot_labels=False)
        assert kw['plot_labels'] is False

    @pytest.mark.parametrize('show_accepted_only', [True, 'either'])
    def test_accepted_by_either(self, align_results, sessions_info, check_roi_plot, show_accepted_only):
        kw = check_alignment(align_results, check_roi_plot, 1, show_accepted_only=show_accepted_only)
        assert kw['matched1'] == [1, 0, 3]  # union cell 4 is accepted in session 2
        assert kw['matched2'] == [0, 1, 3]
        assert kw['unmatched1'] == [2]
        assert kw['unmatched2'] == [2]  # union cell 5 is not accepted anywhere
        assert kw['contour1_name'] == 'Session 2 (accepted by either)'

    def test_accepted_by_both(self, align_results, sessions_info, check_roi_plot):
        kw = check_alignment(align_results, check_roi_plot, 1, show_accepted_only='both')
        assert kw['matched1'] == [1, 0]
        assert kw['matched2'] == [0, 1]
        assert not {3, 4} & set(kw['matched2'] + kw['unmatched2'])  # rejected cells of session 1 not shown
        assert kw['contour2_name'] == 'Session 1 (accepted by both)'

    def test_invalid_accepted_option(self, align_results, sessions_info, check_roi_plot):
        with pytest.raises(ValueError):
            check_alignment(align_results, check_roi_plot, 1, show_accepted_only='neither')

    def test_cell_subset_in_title(self, align_results, sessions_info, check_roi_plot):
        align_results['cell_subset_name'] = 'accepted'
        kw = check_alignment(align_results, check_roi_plot, 1)
        assert kw['contour1_name'] == 'Session 2 (accepted, accepted by either)'

    def test_plane_mapping_repeated_for_each_plane(self, align_results, sessions_info, check_roi_plot):
        kw = check_alignment(align_results, check_roi_plot, 1)
        x_plane, y_plane = plane_mapping(1.)
        for plane in range(NP):
            cols = slice(plane * PW, (plane + 1) * PW)
            np.testing.assert_allclose(kw['x_remap'][:, cols], x_plane + plane * PW)
            np.testing.assert_allclose(kw['y_remap'][:, cols], y_plane)
        expected_A2 = map_footprints(sessions_info[1].A, (kw['x_remap'], kw['y_remap']))
        np.testing.assert_allclose(kw['A2'].toarray(), expected_A2.toarray())

    def test_full_width_mapping_used_as_is(self, align_results, sessions_info, check_roi_plot):
        full_mapping = translation_maps((PH, NP * PW), dx=1.)
        align_results['xy_remappings'] = [full_mapping, full_mapping]
        kw = check_alignment(align_results, check_roi_plot, 1)
        assert kw['x_remap'] is full_mapping[0] and kw['y_remap'] is full_mapping[1]

    def test_highlighted_union_cells_converted_to_session_cells(self, align_results, sessions_info, check_roi_plot,
                                                              caplog: pytest.LogCaptureFixture):
        with caplog.at_level(logging.WARNING):
            kw = check_alignment(align_results, check_roi_plot, 1, cells_to_highlight=[1, 3])
        assert kw['highlight1'] == [0, 2]  # session 2
        assert kw['highlight2'] == [1]  # session 1 has no union cell 3
        assert 'Not all highlighted cells found' in caplog.text

    def test_plot_options(self, align_results, sessions_info, check_roi_plot):
        kw = check_alignment(align_results, check_roi_plot, 1, contour1_color='y', backend='mpl')
        assert (kw['cmap'], kw['contour1_color'], kw['contour2_color']) == ('viridis', 'y', 'm')
        assert kw['use_contour_colors_for_top_plot'] is True
        assert kw['backend'] == 'mpl'
        assert kw['xrange'] is None

    @pytest.mark.parametrize('k_plane, expected', [
        (0, (slice(0, 8), slice(0, 8))),
        (-1, (slice(8, 16), slice(8, 16))),
        ((0, 1), (slice(8, 16), slice(0, 8))),  # (first session's plane, other session's plane), reversed
        (slice(1, None), (slice(8, 16), slice(8, 16))),
        (slice(None, -1), (slice(0, 8), slice(0, 8))),
        (slice(None), (slice(0, 16), slice(0, 16))),
    ])
    def test_k_plane(self, align_results, sessions_info, check_roi_plot, k_plane, expected):
        kw = check_alignment(align_results, check_roi_plot, 1, k_plane=k_plane)
        assert kw['xrange'] == expected

    def test_k_plane_with_gaps(self, align_results, sessions_info, check_roi_plot):
        with pytest.raises(NotImplementedError):
            check_alignment(align_results, check_roi_plot, 1, k_plane=slice(0, 2, 2))

    def test_k_plane_and_zproj_exclusive(self, align_results, sessions_info, check_roi_plot):
        with pytest.raises(RuntimeError):
            check_alignment(align_results, check_roi_plot, 1, k_plane=0, use_zproj=True)

    def test_zproj_with_plane_mapping(self, align_results, sessions_info, check_roi_plot):
        kw = check_alignment(align_results, check_roi_plot, 1, use_zproj=True)
        s1, s2 = sessions_info[1], sessions_info[2]
        np.testing.assert_array_equal(kw['background1'], np.maximum(s2.background[:, :PW], s2.background[:, PW:]))
        np.testing.assert_array_equal(kw['background2'], np.maximum(s1.background[:, :PW], s1.background[:, PW:]))
        assert kw['x_remap'] is align_results['xy_remappings'][0][0]
        assert kw['dims'] == (PH, PW)
        assert kw['A1'].shape == (PH * PW, 4)
        assert kw['A2'].shape == kw['A2_orig'].shape == (PH * PW, 5)

    def test_zproj_with_full_width_mapping(self, align_results, sessions_info, check_roi_plot):
        full_mapping = translation_maps((PH, NP * PW), dx=1.)
        align_results['xy_remappings'] = [full_mapping, full_mapping]
        kw = check_alignment(align_results, check_roi_plot, 1, use_zproj=True)
        # background of the first session is mapped before taking the projection
        mapped = remap_image(sessions_info[1].background, *full_mapping)
        np.testing.assert_allclose(kw['background2'], np.maximum(mapped[:, :PW], mapped[:, PW:]))
        assert kw['x_remap'] is None and kw['y_remap'] is None

    def test_after_realigning_planes(self, align_results, sessions_info, check_roi_plot):
        align_results['after_realigning_planes'] = True
        check_alignment(align_results, check_roi_plot, 1, background_params={'type': 'max'})
        assert sessions_info[2].projection_kwargs == {'realigned_from_mcorr': True, 'type': 'max'}
        assert sessions_info[2].footprint_kwargs == {'realigned_from_mcorr': True}

    def test_session_lookup_by_name_and_saved_mapping_file(self, align_results, sessions_info, check_roi_plot,
                                                           monkeypatch: pytest.MonkeyPatch, root_data_dir):
        """Non-consecutive sessions: the mapping is loaded from the all-pairs file"""
        del align_results['xy_remappings']
        align_results['xy_remap_file'] = 'remaps.pkl'
        mapping = plane_mapping(3.)
        load_remaps = Recorder(return_value=([True, True], np.array(mapping)[np.newaxis, np.newaxis]))
        monkeypatch.setattr(cv.alignment, 'load_remaps_allpairs', load_remaps)

        kw = check_alignment(align_results, check_roi_plot, '3_b', 1, show_accepted_only=False)
        assert load_remaps.args == (os.path.join(get_processed_dir(7, rec_type='rt'), 'alignment', 'remaps.pkl'),
                                    ['3_b', '1'])
        np.testing.assert_allclose(kw['x_remap'][:, :PW], mapping[0])
        assert (kw['contour1_name'], kw['contour2_name']) == ('Session 1', 'Session 3_b')
        assert kw['matched1'] == [0] and kw['matched2'] == [0]  # union cell 0

    def test_mapping_computed_when_not_saved(self, align_results, sessions_info, check_roi_plot,
                                             monkeypatch: pytest.MonkeyPatch, root_data_dir):
        del align_results['xy_remappings']
        align_results['xy_remap_file'] = 'remaps.pkl'
        monkeypatch.setattr(cv.alignment, 'load_remaps_allpairs', Recorder(return_value=([True, False], None)))
        mapping = plane_mapping(4.)
        load_or_compute = Recorder(return_value=(np.array(mapping)[np.newaxis, np.newaxis], 'file'))
        monkeypatch.setattr(cv.alignment, 'load_or_compute_remaps_for_sessions', load_or_compute)

        kw = check_alignment(align_results, check_roi_plot, 3, 1)
        args, call_kwargs = load_or_compute.calls[0]
        assert args == (7,)
        assert call_kwargs['sess_ids'] == [3, 1]
        assert call_kwargs['tags'] == ['b', '']
        assert call_kwargs['uuids'] == ['uuid3', 'uuid1']
        assert call_kwargs['use_saved_mappings'] is True
        np.testing.assert_allclose(kw['x_remap'][:, :PW], mapping[0])

    def test_non_consecutive_sessions_need_saved_mappings(self, align_results, sessions_info, check_roi_plot,
                                                          monkeypatch: pytest.MonkeyPatch):
        def not_found(*_args, **_kwargs):
            raise RuntimeError('mappings not found')
        monkeypatch.setattr(cv.alignment, 'load_or_compute_remaps_for_sessions', not_found)
        with pytest.raises(NotImplementedError):
            check_alignment(align_results, check_roi_plot, 1, '3_b')

    @pytest.mark.parametrize('first, other', [(3, None), (4, None), ('2_b', None), (1, 99)])
    def test_invalid_sessions(self, align_results, sessions_info, check_roi_plot, first, other):
        with pytest.raises(ValueError):
            check_alignment(align_results, check_roi_plot, first, other)


# ------ make_template_registration_gridplot ------ #

TH, TW = 6, 12  # template plane size


class FakeTemplateSession:
    def __init__(self, seed: int, n_planes: int = 2):
        self.planes: list[np.ndarray] = list(np.random.default_rng(seed).random((n_planes, TH, TW)))
        self.metadata = {'num_planes': n_planes}
        self.plane_size = (TH, TW)

    def get_zmax_projection(self, projection_params, exclude_border, realigned_from_mcorr):
        return np.max(self.planes, axis=0)

    def get_plane_projections_used_for_seed(self, exclude_border, realigned_from_mcorr):
        return list(self.planes)

    def get_plane_projections(self, projection_params, exclude_border, realigned_from_mcorr):
        return list(self.planes)


@pytest.fixture
def template_sessions(monkeypatch: pytest.MonkeyPatch) -> dict[int, FakeTemplateSession]:
    sessions = {1: FakeTemplateSession(1), 2: FakeTemplateSession(2), 3: FakeTemplateSession(3)}
    monkeypatch.setattr(cv.cma, 'load_latest', lambda mouse_id, sess_id, tag, rec_type: sessions[sess_id])
    return sessions


def axes_grid(fig) -> list[list]:
    """Axes of an n x n grid figure as nested lists [from][to]"""
    n = round(np.sqrt(len(fig.axes)))
    return [fig.axes[i * n:(i + 1) * n] for i in range(n)]


def shown_image(ax) -> np.ndarray:
    return np.asarray(ax.images[0].get_array())


class TestMakeTemplateRegistrationGridplot:
    @pytest.fixture(autouse=True)
    def close_figures(self):
        yield
        plt.close('all')

    def test_unaligned(self, template_sessions: dict[int, FakeTemplateSession]):
        fig = cv.make_template_registration_gridplot(7, [1, 2], None, tags=['', 'b'])
        zmax = {k: np.max(s.planes, axis=0) for k, s in template_sessions.items()}
        (ax11, ax12), (ax21, ax22) = axes_grid(fig)
        np.testing.assert_array_equal(shown_image(ax11), zmax[1])
        np.testing.assert_array_equal(shown_image(ax22), zmax[2])
        np.testing.assert_allclose(shown_image(ax12), make_merge(zmax[1], zmax[2], color1='m', color2='g'))
        np.testing.assert_allclose(shown_image(ax21), make_merge(zmax[2], zmax[1], color1='m', color2='g'))
        assert [ax.get_title() for ax in fig.axes] == ['Session 1', '1 (m) to 2b', '2b (m) to 1', 'Session 2b']
        assert fig.get_suptitle() == 'Mouse 7, learning_ppc, not aligned'

    def test_nonrigid_remap_for_each_pair(self, template_sessions: dict[int, FakeTemplateSession]):
        """Remaps are indexed [from session, to session (skipping from session)]"""
        remaps = np.array([[translation_maps((TH, TW), dx=1 + 3 * k + j) for j in range(2)] for k in range(3)])
        fig = cv.make_template_registration_gridplot(7, [1, 2, 3], remaps)
        zmax = [np.max(template_sessions[k].planes, axis=0) for k in (1, 2, 3)]
        grid = axes_grid(fig)
        for k_from, k_to, j in [(0, 1, 0), (0, 2, 1), (2, 0, 0), (2, 1, 1), (1, 0, 0), (1, 2, 1)]:
            mapped = remap_image(zmax[k_from], *remaps[k_from, j])
            np.testing.assert_allclose(shown_image(grid[k_from][k_to]), make_merge(mapped, zmax[k_to], 'm', 'g'))
        assert 'nonrigid aligned' in fig.get_suptitle()

    def test_wrong_remap_shape(self, template_sessions: dict[int, FakeTemplateSession]):
        remaps = np.zeros((2, 2, 2, TH, TW), dtype=np.float32)
        with pytest.raises(ValueError):
            cv.make_template_registration_gridplot(7, [1, 2], remaps)

    def test_planewise_from_concatenated_remaps(self, template_sessions: dict[int, FakeTemplateSession]):
        """A remap for the planes side by side is split into per-plane remaps (in plane coordinates)"""
        wide_remap = translation_maps((TH, 2 * TW), dx=1.)
        remaps = np.array([[wide_remap], [wide_remap]])
        fig = cv.make_template_registration_gridplot(7, [1, 2], remaps, planewise=True)
        planes1, planes2 = template_sessions[1].planes, template_sessions[2].planes
        mapped = np.max([remap_image(plane, *translation_maps((TH, TW), dx=1.)) for plane in planes1], axis=0)
        np.testing.assert_allclose(shown_image(axes_grid(fig)[0][1]),
                                   make_merge(mapped, np.max(planes2, axis=0), 'm', 'g'))

    def test_single_plane_of_planewise_remaps(self, template_sessions: dict[int, FakeTemplateSession]):
        remaps_per_plane = [np.array([[translation_maps((TH, TW), dx=dx)]] * 2) for dx in (1., 2.)]
        fig = cv.make_template_registration_gridplot(7, [1, 2], remaps_per_plane, plane=1)
        (ax11, ax12), _ = axes_grid(fig)
        np.testing.assert_array_equal(shown_image(ax11), template_sessions[1].planes[1])
        mapped = remap_image(template_sessions[1].planes[1], *translation_maps((TH, TW), dx=2.))
        np.testing.assert_allclose(shown_image(ax12), make_merge(mapped, template_sessions[2].planes[1], 'm', 'g'))

    def test_rigid_offsets(self, template_sessions: dict[int, FakeTemplateSession]):
        locations = make_pixel_df({'x': [0., 2.], 'y': [0., 1.]}, pixel_size=1.)
        fig = cv.make_template_registration_gridplot(7, [1, 2], locations)
        zmax1, zmax2 = (np.max(template_sessions[k].planes, axis=0) for k in (1, 2))
        shifted = shift_image_location(zmax1, locations.iloc[[0]], locations.iloc[[1]])
        np.testing.assert_allclose(shown_image(axes_grid(fig)[0][1]), make_merge(shifted, zmax2, 'm', 'g'))
        assert 'rigid aligned' in fig.get_suptitle()

    def test_columns(self, template_sessions: dict[int, FakeTemplateSession]):
        fig = cv.make_template_registration_gridplot(7, [1, 2], None, n_cols=3)
        assert len(fig.axes) == 6  # 2 rows x 3 columns, of which the first 4 are used
        assert [ax.get_title() for ax in fig.axes[:4]] == ['Session 1', '1 (m) to 2', '2 (m) to 1', 'Session 2']
        assert all(not ax.images for ax in fig.axes[4:])

    def test_unexpected_registration_info(self, template_sessions: dict[int, FakeTemplateSession]):
        with pytest.raises(TypeError):
            cv.make_template_registration_gridplot(7, [1, 2], {'x': 1})  # type: ignore
