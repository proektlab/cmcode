"""
Tests for the helpers and small widgets in cmcode.caiman_viz.
See also:
 - test_caiman_viz_curation.py: ManualCurationController and MetricHistogram
 - test_caiman_viz_container.py: state logic of CNMFVizWideContainer
 - test_caiman_viz_mcorr.py: motion correction plots and RawDataPreviewContainer
 - test_caiman_viz_registration.py: cross-session registration plots

Importing caiman_viz pulls in fastplotlib, holoviews, panel and bokeh, but nothing here creates a GPU canvas:
fastplotlib widgets (ImageWidget, GridPlot) are replaced by fakes wherever a function would create one.
"""
from types import SimpleNamespace
import warnings

from bokeh.layouts import column, row
from bokeh.plotting import figure
from ipywidgets import HTML, Label, VBox
from mesmerize_viz._cnmf import EvalController
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
import pytest
from scipy import sparse

from cmcode import caiman_viz as cv
from cmcode.cnmf_ext import EstimatesExt
from tests.helpers import flat
from tests.unit.caiman_viz_helpers import (blob, caiman_style_contour, NAN_ROW, quiet_widgets, Recorder,
                                           square_ring)


# ------ contour helpers ------ #

class TestGetComsOfDisconnectedCoords:
    def test_single_piece_without_nans(self):
        coms = cv.get_coms_of_disconnected_coords(square_ring(3., 4.))
        assert len(coms) == 1
        # mean of the vertices (the closing vertex is counted twice, hence "approximate")
        np.testing.assert_allclose(coms[0], square_ring(3., 4.).mean(axis=0))

    def test_one_com_per_nan_separated_piece(self):
        coords = np.concatenate([square_ring(2., 2.), NAN_ROW, square_ring(20., 10.)])
        coms = cv.get_coms_of_disconnected_coords(coords)
        assert len(coms) == 2
        np.testing.assert_allclose(coms[0], square_ring(2., 2.).mean(axis=0))
        np.testing.assert_allclose(coms[1], square_ring(20., 10.).mean(axis=0))

    def test_dist_thresh_drops_coms_close_to_earlier_ones(self):
        rings = [square_ring(0., 0.), square_ring(10., 0.), square_ring(100., 0.)]
        coords = np.concatenate([rings[0], NAN_ROW, rings[1], NAN_ROW, rings[2]])
        coms = cv.get_coms_of_disconnected_coords(coords, dist_thresh=50)
        np.testing.assert_allclose(coms, [rings[0].mean(axis=0), rings[2].mean(axis=0)])

    def test_caiman_contour_gives_one_finite_com_per_blob(self):
        coords = caiman_style_contour(square_ring(2., 2.), square_ring(20., 10.))
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)  # mean of empty slice
            coms = cv.get_coms_of_disconnected_coords(coords)
        assert len(coms) == 2
        assert np.all(np.isfinite(coms))


class TestCropPlane:
    def test_crops_plane_from_concatenated_frame(self):
        frame = np.arange(4 * 9).reshape(4, 9)  # 3 planes of width 3
        np.testing.assert_array_equal(cv._crop_plane(frame, plane=1, n_planes=3), frame[:, 3:6])

    def test_crops_last_axis_of_stack(self):
        stack = np.arange(2 * 4 * 6).reshape(2, 4, 6)
        np.testing.assert_array_equal(cv._crop_plane(stack, plane=1, n_planes=2), stack[..., 3:])

    def test_pre_apply_sees_full_frame(self):
        frame = np.arange(4 * 6).reshape(4, 6)
        seen_shapes = []

        def flip_lr(f: np.ndarray) -> np.ndarray:
            seen_shapes.append(f.shape)
            return f[:, ::-1]

        cropped = cv._crop_plane(frame, plane=0, n_planes=2, pre_apply=flip_lr)
        assert seen_shapes == [(4, 6)]
        # plane 0 of the flipped frame is the mirror image of the original plane 1
        np.testing.assert_array_equal(cropped, frame[:, 3:][:, ::-1])


class TestNormalizePlaneOffsets:
    def test_none_means_zeros(self):
        np.testing.assert_array_equal(cv.normalize_plane_offsets(None, 3), np.zeros((3, 2)))

    def test_dataframe_converted_to_xy(self):
        # same format as MCResult.get_min_rigid_shifts_to_align
        offsets = pd.DataFrame({'y': [1., -1.], 'x': [5., -5.]})
        np.testing.assert_array_equal(cv.normalize_plane_offsets(offsets, 2), [[5., 1.], [-5., -1.]])

    def test_dataframe_column_order_does_not_matter(self):
        offsets = pd.DataFrame({'x': [5., -5.], 'y': [1., -1.]})
        np.testing.assert_array_equal(cv.normalize_plane_offsets(offsets, 2), [[5., 1.], [-5., -1.]])

    def test_array_in_yx_order_converted_to_xy(self):
        np.testing.assert_array_equal(cv.normalize_plane_offsets([[1, 5], [2, 6]], 2), [[5., 1.], [6., 2.]])

    def test_input_array_not_modified_or_aliased(self):
        offsets_yx = np.array([[1., 5.], [2., 6.]])
        out = cv.normalize_plane_offsets(offsets_yx, 2)
        out[:] = 0
        np.testing.assert_array_equal(offsets_yx, [[1., 5.], [2., 6.]])

    @pytest.mark.parametrize('offsets', [
        np.zeros((3, 2)),  # wrong number of planes
        np.zeros((2, 1)),
        np.zeros((2, 3)),
        np.zeros(4),
    ])
    def test_wrong_shape(self, offsets: np.ndarray):
        with pytest.raises(ValueError):
            cv.normalize_plane_offsets(offsets, 2)


class TestGetContoursPerPlane:
    Y, W = 8, 6  # plane size

    def footprints(self, *planes_per_comp: np.ndarray) -> sparse.csc_matrix:
        """Each argument is a (n_planes, Y, W) stack; planes are concatenated along X (F-order)"""
        return sparse.csc_matrix(np.column_stack([
            flat(np.concatenate(list(stack), axis=1)) for stack in planes_per_comp]))

    def test_one_entry_per_component_in_each_plane(self):
        comp0 = np.stack([blob((self.Y, self.W), 3, 2), np.zeros((self.Y, self.W)), np.zeros((self.Y, self.W))])
        comp1 = np.stack([np.zeros((self.Y, self.W)), np.zeros((self.Y, self.W)), blob((self.Y, self.W), 4, 3)])
        contours = cv.get_contours_per_plane(self.footprints(comp0, comp1), (self.Y, 3 * self.W), n_planes=3)
        assert len(contours) == 3
        assert all(len(plane_contours) == 2 for plane_contours in contours)

    def test_plane_local_xy_coordinates(self):
        comp = np.stack([np.zeros((self.Y, self.W)), blob((self.Y, self.W), cy=5, cx=2)])
        contours = cv.get_contours_per_plane(self.footprints(comp), (self.Y, 2 * self.W), n_planes=2)
        coords = contours[1][0]
        coords = coords[np.all(np.isfinite(coords), axis=1)]
        assert len(coords) > 0
        # contour surrounds the blob center at x=2, y=5 (in plane 1's own coordinates, not x = W + 2)
        x_center, y_center = (coords.min(axis=0) + coords.max(axis=0)) / 2
        assert x_center == pytest.approx(2, abs=0.5)
        assert y_center == pytest.approx(5, abs=0.5)
        assert coords[:, 0].max() < self.W

    def test_placeholder_for_plane_without_pixels(self):
        comp = np.stack([np.zeros((self.Y, self.W)), blob((self.Y, self.W), 3, 3)])
        contours = cv.get_contours_per_plane(self.footprints(comp), (self.Y, 2 * self.W), n_planes=2)
        placeholder = contours[0][0]
        assert placeholder.ndim == 2 and placeholder.shape[1] == 2
        assert np.all(np.isnan(placeholder))

    def test_width_not_divisible_by_planes(self):
        A = sparse.csc_matrix(np.ones((self.Y * 7, 1)))
        with pytest.raises(ValueError):
            cv.get_contours_per_plane(A, (self.Y, 7), n_planes=2)


# ------ image/widget helpers ------ #

class TestMakeRgbFrameApply:
    @pytest.mark.parametrize('n_chan', [3, 4])
    def test_round_trip(self, n_chan: int):
        rgb = np.random.default_rng(0).random((4, 5, n_chan))
        image_flat, frame_apply = cv.make_rgb_frame_apply(rgb)
        assert image_flat.shape == (4, 5 * n_chan)
        np.testing.assert_array_equal(frame_apply(image_flat), rgb)

    def test_stack_round_trip_per_frame(self):
        rgb = np.random.default_rng(0).random((2, 4, 5, 3))
        image_flat, frame_apply = cv.make_rgb_frame_apply(rgb)  # 4D also works
        assert image_flat.shape == (2, 4, 15)
        np.testing.assert_array_equal(frame_apply(image_flat[1]), rgb[1])

    def test_wrong_number_of_channels(self):
        with pytest.raises(RuntimeError):
            cv.make_rgb_frame_apply(np.zeros((4, 5, 2)))


class FakeOutputContext:
    """Stands in for fastplotlib's JupyterOutputContext (has .frame.canvas.layout)"""
    def __init__(self):
        self.frame = SimpleNamespace(canvas=SimpleNamespace(layout=SimpleNamespace(max_height='300px')))


class TestMakePlotsTaller:
    @pytest.fixture
    def plots(self, monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
        monkeypatch.setattr(cv, 'JupyterOutputContext', FakeOutputContext)
        header = SimpleNamespace(frame=SimpleNamespace(canvas=SimpleNamespace(layout=SimpleNamespace(max_height='1px'))))
        return SimpleNamespace(children=[header, FakeOutputContext(), FakeOutputContext()])

    def test_default_height(self, plots: SimpleNamespace):
        cv.make_plots_taller(plots)  # type: ignore
        assert [child.frame.canvas.layout.max_height for child in plots.children] == ['1px', '3000px', '3000px']

    def test_custom_height(self, plots: SimpleNamespace):
        cv.make_plots_taller(plots, new_max_height=500)  # type: ignore
        assert plots.children[1].frame.canvas.layout.max_height == '500px'


def test_bokeh_apply_dark_background():
    fig = figure()
    layout = column(row(fig))
    cv.bokeh_apply_dark_background(layout, bg_color='#123456')
    assert fig.background_fill_color == '#123456'
    assert fig.border_fill_color == '#123456'
    assert layout.styles == {'background-color': '#123456'}


class TestVisibleRangeCriterion:
    def test_properties_follow_widgets(self):
        crit = cv.VisibleRangeCriterion(metric='spatial_corr', lower=0.2, upper=0.9)
        assert (crit.metric, crit.lower, crit.upper) == ('spatial_corr', 0.2, 0.9)
        crit.metric_wgt.value = 'cnn_score'
        crit.lower_wgt.value = 0.5
        crit.upper_wgt.value = 0.75
        assert (crit.metric, crit.lower, crit.upper) == ('cnn_score', 0.5, 0.75)

    def test_layout_contains_all_controls(self):
        crit = cv.VisibleRangeCriterion()
        assert list(crit.layout.children) == [crit.metric_wgt, crit.lower_wgt, crit.upper_wgt, crit.remove_button]

    @pytest.mark.parametrize('metric_name', cv.MetricName.__args__)
    def test_metric_options_are_estimates_metrics(self, metric_name: str):
        """The metric dropdown values and histogram names are looked up as MetricInfo properties of EstimatesExt"""
        assert metric_name in cv.VisibleRangeCriterion().metric_wgt.options
        assert isinstance(getattr(EstimatesExt, metric_name), property)


# ------ eval controller patch ------ #

def fake_cnmf_for_limits(snr, r_values, cnn_preds, **quality_overrides) -> SimpleNamespace:
    """Just the parts of a CNMF object used by EvalController.set_limits"""
    quality = {'min_SNR': 2., 'SNR_lowest': 1., 'rval_thr': 0.8, 'rval_lowest': 0.2,
               'min_cnn_thr': 0.9, 'cnn_lowest': 0.1, 'use_cnn': True, **quality_overrides}
    return SimpleNamespace(
        estimates=SimpleNamespace(SNR_comp=np.asarray(snr, dtype=float), r_values=np.asarray(r_values, dtype=float),
                                  cnn_preds=cnn_preds),
        params=SimpleNamespace(get_group=lambda group: {'quality': quality}[group]))


class TestMySetLimits:
    def test_limits_ignore_nonfinite_values(self):
        ctrl = EvalController()
        cv.my_set_limits(ctrl, fake_cnmf_for_limits(  # type: ignore
            snr=[1., np.inf, 3., np.nan], r_values=[-np.inf, 0.1, 0.9], cnn_preds=np.array([0.2, 0.7])))
        for widget in ctrl._widgets['min_SNR'].values():
            assert (widget.min, widget.max) == (1., 3.)
            assert widget.step == pytest.approx(0.02)  # 100 steps
            assert widget.value == 2.
            assert not widget.disabled
        slider = ctrl._widgets['rval_lowest']['slider']
        assert (slider.min, slider.max, slider.value) == (0.1, 0.9, 0.2)
        assert not ctrl._block_handlers

    @pytest.mark.parametrize('cnn_preds', [[], np.array([])])
    def test_no_cnn_disables_cnn_controls(self, cnn_preds):
        ctrl = EvalController()
        cv.my_set_limits(ctrl, fake_cnmf_for_limits(snr=[1., 3.], r_values=[0.1, 0.9], cnn_preds=cnn_preds))  # type: ignore
        assert ctrl._widgets['min_cnn_thr']['slider'].disabled
        assert ctrl._widgets['cnn_lowest']['spinbox'].disabled
        assert not ctrl._widgets['min_SNR']['slider'].disabled
        assert ctrl.use_cnn_checkbox.value is False
        assert ctrl.use_cnn_checkbox.disabled

    def test_all_nonfinite_metric_is_disabled(self):
        ctrl = EvalController()
        cv.my_set_limits(ctrl, fake_cnmf_for_limits(  # type: ignore
            snr=[np.nan, np.inf], r_values=[0.1, 0.9], cnn_preds=np.array([0.2, 0.7])))
        assert ctrl._widgets['min_SNR']['slider'].disabled
        assert ctrl._widgets['SNR_lowest']['spinbox'].disabled

    def test_cnn_checkbox_follows_params_when_available(self):
        ctrl = EvalController()
        ctrl.use_cnn_checkbox.disabled = True
        cv.my_set_limits(ctrl, fake_cnmf_for_limits(  # type: ignore
            snr=[1., 3.], r_values=[0.1, 0.9], cnn_preds=np.array([0.2, 0.95]), use_cnn=False))
        assert not ctrl.use_cnn_checkbox.disabled
        assert ctrl.use_cnn_checkbox.value is False

    def test_limits_can_move_to_a_disjoint_range(self):
        ctrl = EvalController()
        cv.my_set_limits(ctrl, fake_cnmf_for_limits(  # type: ignore
            snr=[1., 3.], r_values=[0.1, 0.9], cnn_preds=np.array([0.2, 0.7])))
        cv.my_set_limits(ctrl, fake_cnmf_for_limits(  # type: ignore
            snr=[10., 20.], r_values=[0.1, 0.9], cnn_preds=np.array([0.2, 0.7]), min_SNR=15., SNR_lowest=12.))
        slider = ctrl._widgets['min_SNR']['slider']
        assert (slider.min, slider.max, slider.value) == (10., 20., 15.)


# ------ ButtonWithFeedback ------ #

class TestButtonWithFeedback:
    def test_runs_callbacks_in_order_then_shows_done(self, monkeypatch: pytest.MonkeyPatch):
        shown = quiet_widgets(monkeypatch)
        button = cv.ButtonWithFeedback('Go')
        order = []
        button.on_click(lambda _: order.append(1))
        button.on_click(lambda _: order.append(2))
        button.button_cb(None)
        assert order == [1, 2]
        assert shown == [button.loading, button.done]

    def test_stops_at_first_failure(self, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture):
        shown = quiet_widgets(monkeypatch)
        button = cv.ButtonWithFeedback('Go')
        order = []

        def fail(_):
            order.append('fail')
            raise ValueError('boom')

        button.on_click(lambda _: order.append(1))
        button.on_click(fail)
        button.on_click(lambda _: order.append(3))
        button.button_cb(None)  # does not raise
        assert order == [1, 'fail']
        assert shown == [button.loading, button.failed]
        assert 'boom' in capsys.readouterr().err

    def test_removed_callback_not_called(self, monkeypatch: pytest.MonkeyPatch):
        quiet_widgets(monkeypatch)
        button = cv.ButtonWithFeedback('Go')
        cb = Recorder()
        button.on_click(cb)
        button.on_click(cb, remove=True)
        button.button_cb(None)
        assert cb.calls == []


# ------ saving alignment plot snapshots ------ #

class FakeClock:
    """Replacement for caiman_viz.time whose sleep advances the clock instantly"""
    def __init__(self):
        self.now = 0.

    def time(self) -> float:
        return self.now

    def sleep(self, seconds: float):
        self.now += seconds


def fake_alignment_plot(frames_per_plane: list[list]) -> SimpleNamespace:
    """
    Object shaped like the output of make_alignment_plot: alternating header and plot children,
    where each plot's canvas.get_frame returns the given frames in order (then keeps returning the last).
    """
    children = []
    for frames in frames_per_plane:
        frame_iter = iter(frames)
        last = [None]

        def get_frame(frame_iter=frame_iter, last=last):
            last[0] = next(frame_iter, last[0])
            return last[0]

        children += [HTML('header'), SimpleNamespace(frame=SimpleNamespace(canvas=SimpleNamespace(get_frame=get_frame)))]
    return SimpleNamespace(children=children)


class TestSavePlaneImage:
    def test_waits_for_frame_and_saves_png(self, monkeypatch: pytest.MonkeyPatch, tmp_path):
        monkeypatch.setattr(cv, 'time', FakeClock())
        frame0 = np.zeros((3, 4, 4), dtype=np.uint8)
        frame1 = np.random.default_rng(0).integers(0, 255, size=(3, 4, 4), dtype=np.uint8)
        plot = fake_alignment_plot([[frame0], [None, None, frame1]])
        cv.save_plane_image(plot, plane=1, name=str(tmp_path / 'plane1'))  # type: ignore
        saved = np.asarray(Image.open(tmp_path / 'plane1.png'))
        np.testing.assert_array_equal(saved, frame1)

    def test_keeps_png_extension(self, monkeypatch: pytest.MonkeyPatch, tmp_path):
        monkeypatch.setattr(cv, 'time', FakeClock())
        frame = np.zeros((3, 4, 4), dtype=np.uint8)
        cv.save_plane_image(fake_alignment_plot([[frame]]), plane=0, name=str(tmp_path / 'a.png'))  # type: ignore
        assert [p.name for p in tmp_path.iterdir()] == ['a.png']

    def test_timeout(self, monkeypatch: pytest.MonkeyPatch, tmp_path):
        monkeypatch.setattr(cv, 'time', FakeClock())
        with pytest.raises(TimeoutError):
            cv.save_plane_image(fake_alignment_plot([[None]]), plane=0, name=str(tmp_path / 'x'), timeout=5)  # type: ignore
        assert list(tmp_path.iterdir()) == []


# ------ matplotlib figures ------ #

def test_plot_background_components():
    dims = (3, 5)
    rng = np.random.default_rng(0)
    b = rng.random((15, 2))
    f = rng.random((2, 20))
    fig = cv.plot_background_components(f, b, dims)
    try:
        im_axes = [ax for ax in fig.axes if ax.images]
        line_axes = [ax for ax in fig.axes if ax.lines]
        assert len(im_axes) == len(line_axes) == 2
        for i, (im_ax, t_ax) in enumerate(zip(im_axes, line_axes)):
            np.testing.assert_array_equal(im_ax.images[0].get_array(), b[:, i].reshape(dims, order='F'))
            np.testing.assert_array_equal(t_ax.lines[0].get_ydata(), f[i])
            assert im_ax.get_title() == f'Component {i + 1}'
    finally:
        plt.close(fig)


class TestPlotMeanInSquareRegion:
    dims = (12, 16)
    T = 7

    @pytest.fixture
    def movie(self) -> np.ndarray:
        return np.random.default_rng(0).random(self.dims + (self.T,))

    @pytest.fixture
    def plot_contours(self, monkeypatch: pytest.MonkeyPatch, movie: np.ndarray) -> Recorder:
        """Fake the memmap loading (pixels x time in F order) and record calls to my_plot_contours"""
        Yr = movie.reshape((-1, self.T), order='F')
        monkeypatch.setattr(cv.caiman, 'load_memmap', lambda path: (Yr, self.dims, self.T))
        rec = Recorder()
        monkeypatch.setattr(cv, 'my_plot_contours', rec)
        return rec

    def sessinfo(self, **overrides) -> SimpleNamespace:
        info = SimpleNamespace(
            mmap_file_transposed='movie.mmap',
            cnmf_fit=SimpleNamespace(estimates=SimpleNamespace(idx_components=np.array([0, 2]))),
            get_projection=lambda kind: {'mean': np.full(self.dims, 0.5)}[kind])
        info.__dict__.update(overrides)
        return info

    def test_trace_is_mean_over_square(self, plot_contours: Recorder, movie: np.ndarray):
        cv.plot_mean_in_square_region(self.sessinfo(), center=(5, 9), radius=2)  # type: ignore
        try:
            trace_ax = plt.gcf().axes[1]
            expected = movie[3:7, 7:11].mean(axis=(0, 1))  # side length 2 * radius
            np.testing.assert_allclose(np.asarray(trace_ax.lines[0].get_ydata()), expected)
        finally:
            plt.close('all')

    def test_contour_options(self, plot_contours: Recorder):
        sessinfo = self.sessinfo()
        cv.plot_mean_in_square_region(sessinfo, center=(5, 9))  # type: ignore
        plt.close('all')
        kwargs = plot_contours.kwargs
        np.testing.assert_array_equal(kwargs['idx'], [0, 2])
        assert kwargs['accept_color'] == 'b'
        np.testing.assert_array_equal(kwargs['img'], 0.5)  # mean projection by default
        assert plot_contours.args == (sessinfo.cnmf_fit.estimates,)

    def test_hide_accepted_and_custom_options(self, plot_contours: Recorder):
        bg = np.zeros(self.dims)
        cv.plot_mean_in_square_region(self.sessinfo(), center=(5, 9), show_accepted=False,  # type: ignore
                                      bg_img=bg, accept_color='g')
        plt.close('all')
        assert plot_contours.kwargs['idx'] is None
        assert plot_contours.kwargs['accept_color'] == 'g'
        assert plot_contours.kwargs['img'] is bg

    @pytest.mark.parametrize('missing', ['mmap_file_transposed', 'cnmf_fit'])
    def test_requires_previous_stages(self, missing: str):
        with pytest.raises(RuntimeError):
            cv.plot_mean_in_square_region(self.sessinfo(**{missing: None}), center=(5, 9))  # type: ignore


# ------ fastplotlib-based widgets with fake fastplotlib objects ------ #

class FakeSubplot:
    def __init__(self):
        self.name = None
        self.images: list[np.ndarray] = []

    def add_image(self, image: np.ndarray, **_kwargs):
        self.images.append(image)


class FakeGridPlot:
    def __init__(self, shape: tuple[int, int], **kwargs):
        self.shape = shape
        self.kwargs = kwargs
        self.subplots = [FakeSubplot() for _ in range(shape[0] * shape[1])]

    def __iter__(self):
        return iter(self.subplots)

    def show(self):
        return Label('grid')


class TestMakeAlignmentPlot:
    @pytest.fixture
    def calls(self, monkeypatch: pytest.MonkeyPatch, fake_cluster) -> dict[str, list]:
        """Fake sbx loading: session 2 has no files; other sessions' mean images are 2-plane stacks"""
        calls: dict[str, list] = {'average': [], 'grids': []}

        def find_files(mouse_id, sess_id, rec_type, remove_ext):
            return ([] if sess_id == 2 else [f'{mouse_id}_{sess_id:03d}_000'], None, None)

        def average(sbx_files, **kwargs):
            calls['average'].append((sbx_files, kwargs))
            sess_id = int(sbx_files[0].split('_')[1])
            return np.stack([np.full((4, 5), 10 * sess_id + plane) for plane in range(2)], axis=-1)

        def make_grid(shape, **kwargs):
            grid = FakeGridPlot(shape, **kwargs)
            calls['grids'].append(grid)
            return grid

        monkeypatch.setattr(cv, 'find_sess_sbx_files', find_files)
        monkeypatch.setattr(cv, 'average_raw_frames', average)
        monkeypatch.setattr(cv, 'fpl', SimpleNamespace(GridPlot=make_grid))
        return calls

    def test_one_grid_per_plane_with_one_image_per_session(self, calls: dict[str, list]):
        widget = cv.make_alignment_plot(5, rec_type='rt', channel=1, sessions=[1, 2, 3], n_cols=4)
        assert isinstance(widget, VBox)
        assert [child.value for child in widget.children[::2]] == ['<h1>Plane 0</h1>', '<h1>Plane 1</h1>']
        for plane, grid in enumerate(calls['grids']):
            assert grid.shape == (1, 4)
            used = grid.subplots[:2]
            assert [sp.name for sp in used] == ['Session 1', 'Session 3']
            assert [sp.images[0][0, 0] for sp in used] == [10 + plane, 30 + plane]
            assert all(sp.images == [] for sp in grid.subplots[2:])

    def test_loading_options(self, calls: dict[str, list]):
        cv.make_alignment_plot(5, rec_type='rt', channel=1, sessions=[1], n_cols=4)
        ((files, kwargs),) = calls['average']
        assert files == ['5_001_000']
        assert kwargs['channel'] == 1
        assert kwargs['frames'] == slice(0, 30)

    def test_rows_wrap(self, calls: dict[str, list]):
        cv.make_alignment_plot(5, rec_type='rt', channel=0, sessions=[1, 3, 4, 5], n_cols=3)
        assert calls['grids'][0].shape == (2, 3)


def test_mcorr_compare_widget_flattens_planes_along_x(monkeypatch: pytest.MonkeyPatch):
    created = []

    class FakeImageWidget:
        def __init__(self, data, **kwargs):
            self.data = data
            self.kwargs = kwargs
            created.append(self)

        def show(self):
            return 'shown'

    monkeypatch.setattr(cv, 'fpl', SimpleNamespace(ImageWidget=FakeImageWidget))
    rng = np.random.default_rng(0)
    movie_orig = rng.random((3, 4, 5, 2))  # T x Y x X x planes
    movie_mcorr = rng.random((3, 4, 5, 2))
    assert cv.mcorr_compare_widget(movie_orig, movie_mcorr) == 'shown'
    (iw,) = created
    for flattened, movie in zip(iw.data, [movie_orig, movie_mcorr]):
        assert flattened.shape == (3, 4, 10)
        np.testing.assert_array_equal(flattened[..., 5:], movie[..., 1])  # plane 1 to the right of plane 0
    assert iw.kwargs['names'] == ['Input', 'Motion corrected']
