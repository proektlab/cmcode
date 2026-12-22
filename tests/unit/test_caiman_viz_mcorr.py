"""
Tests for the motion correction plots in cmcode.caiman_viz (shift plots, quiver plots, PC views)
and for RawDataPreviewContainer (bidirectional offset preview).

Shift datasets are built with the real MCResult.shifts_rig_hv/shifts_els_hv code on a fake MCResult, so that
the tests use the same dataset layout as the pipeline. Plots are checked through their HoloViews elements;
nothing is rendered.
"""
from types import SimpleNamespace
from typing import Any, cast, Optional

import holoviews as hv
from ipywidgets import HBox, IntSlider, Label, VBox
import jupyter_bokeh as jbk
import numpy as np
import pytest

from cmcode import caiman_viz as cv, mcorr
from tests.unit.caiman_viz_helpers import quiet_widgets, Recorder


def rigid_shifts_dataset(shifts_rig: list[np.ndarray]) -> hv.Dataset:
    """MCResult.shifts_rig_hv for the given rigid shifts (one (2 [y, x], frames) array per plane)"""
    return mcorr.MCResult.shifts_rig_hv.func(SimpleNamespace(shifts_rig=shifts_rig))


def els_shifts_dataset(monkeypatch: pytest.MonkeyPatch, shifts_els: list[np.ndarray],
                       ypatch: list[float], xpatch: list[float]) -> hv.Dataset:
    """
    MCResult.shifts_els_hv for the given piecewise shifts (one (2 [y, x], frames, patches) array per plane,
    with patches in row-major order over a grid with the given patch centers)
    """
    monkeypatch.setattr(mcorr, 'get_full_movie_patch_centers', lambda *_args: {'y': ypatch, 'x': xpatch})
    fake_result = SimpleNamespace(shifts_els=shifts_els, dims=(1, 1), motion_params=object(), suite2p_reg_params=None)
    dataset = mcorr.MCResult.shifts_els_hv.func(fake_result)
    assert dataset is not None
    return dataset


# ------ shifts over time ------ #

N_FRAMES = 4
PATCH_OFFSETS = {'y': np.array([-1., 0., 0., 0., 0., 2.]), 'x': np.array([-3., 0., 0., 0., 0., 1.])}


def example_shifts() -> tuple[list[np.ndarray], list[np.ndarray]]:
    """
    Rigid and piecewise shifts for 2 planes. Rigid shifts differ by plane, dim and frame; the piecewise
    shifts are the rigid shifts plus per-patch offsets (scaled by plane + 1), so the spread around the rigid
    shift is different for each dim and plane.
    """
    t = np.arange(N_FRAMES)
    shifts_rig = [np.stack([10. * (p + 1) + t, -10. * (p + 1) - 2 * t]) for p in range(2)]
    shifts_els = [
        np.stack([shifts_rig[p][d][:, np.newaxis] + (p + 1) * PATCH_OFFSETS[dim][np.newaxis, :]
                  for d, dim in enumerate(['y', 'x'])])
        for p in range(2)]
    return shifts_rig, shifts_els


def panels_by_label(layout: hv.Layout) -> dict[str, hv.Element]:
    return {panel.label: panel for panel in layout}


class TestMakeShiftsPlot:
    @pytest.fixture
    def no_rasterize(self, monkeypatch: pytest.MonkeyPatch):
        """Skip datashader rasterization so the elements' data can be inspected"""
        monkeypatch.setattr(cv, 'rasterize', lambda element, **_kwargs: element)

    @pytest.fixture
    def mc_result(self, monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
        shifts_rig, shifts_els = example_shifts()
        return SimpleNamespace(
            shifts_rig=shifts_rig, shifts_els=shifts_els, shifts_rig_hv=rigid_shifts_dataset(shifts_rig),
            shifts_els_hv=els_shifts_dataset(monkeypatch, shifts_els, [5., 15.], [5., 15., 25.]))

    def test_one_panel_per_dim_and_plane(self, no_rasterize, mc_result: SimpleNamespace):
        layout = cv.make_shifts_plot(mc_result)  # type: ignore
        assert sorted(panels_by_label(layout)) == [
            'Plane 0, x shift', 'Plane 0, y shift', 'Plane 1, x shift', 'Plane 1, y shift']
        assert layout._max_cols == 2  # one column per plane

    def test_rigid_shift_and_patch_spread(self, no_rasterize, mc_result: SimpleNamespace):
        panels = panels_by_label(cv.make_shifts_plot(mc_result))  # type: ignore
        for p in range(2):
            for d, dim in enumerate(['y', 'x']):
                curve, spread = panels[f'Plane {p}, {dim} shift']
                assert isinstance(curve, hv.Curve) and isinstance(spread, hv.Spread)
                np.testing.assert_array_equal(curve.dimension_values('frame'), np.arange(N_FRAMES))
                np.testing.assert_array_equal(curve.dimension_values('shift'), mc_result.shifts_rig[p][d])
                np.testing.assert_array_equal(spread.dimension_values('shift'), mc_result.shifts_rig[p][d])
                # spread goes from the minimum to the maximum shift over patches
                np.testing.assert_allclose(spread.dimension_values('lower'), -(p + 1) * PATCH_OFFSETS[dim].min())
                np.testing.assert_allclose(spread.dimension_values('upper'), (p + 1) * PATCH_OFFSETS[dim].max())

    def test_ylims_include_patch_range(self, no_rasterize, mc_result: SimpleNamespace):
        panels = panels_by_label(cv.make_shifts_plot(mc_result))  # type: ignore
        for p in range(2):
            for d, dim in enumerate(['y', 'x']):
                ymin, ymax = mc_result.shifts_els[p][d].min(), mc_result.shifts_els[p][d].max()
                extra = max(0.1 * (ymax - ymin), 0.5)
                ylim = panels[f'Plane {p}, {dim} shift'].opts.get().kwargs['ylim']
                np.testing.assert_allclose(ylim, (ymin - extra, ymax + extra))

    def test_rigid_only(self, no_rasterize):
        shifts_rig = [np.stack([np.array([10., 13., 11.]), np.array([0., 0.1, 0.])])]
        mc_result = SimpleNamespace(shifts_rig_hv=rigid_shifts_dataset(shifts_rig), shifts_els_hv=None)
        panels = panels_by_label(cv.make_shifts_plot(mc_result))  # type: ignore
        assert sorted(panels) == ['Plane 0, x shift', 'Plane 0, y shift']
        y_panel = panels['Plane 0, y shift']
        assert isinstance(y_panel, hv.Curve)
        np.testing.assert_allclose(y_panel.opts.get().kwargs['ylim'], (9.5, 13.5))  # 10% of 3 < 0.5
        x_panel = panels['Plane 0, x shift']
        np.testing.assert_allclose(x_panel.opts.get().kwargs['ylim'], (-0.5, 0.6))

    def test_smoke_with_rasterize(self, mc_result: SimpleNamespace):
        layout = cv.make_shifts_plot(mc_result)  # type: ignore
        assert isinstance(layout, hv.Layout)
        assert len(layout) == 4


# ------ piecewise shift vectors ------ #

class TestPatchShiftMagAndAngle:
    def test_per_patch_and_frame(self, monkeypatch: pytest.MonkeyPatch):
        rng = np.random.default_rng(0)
        shifts = rng.normal(size=(2, 3, 6))  # [y, x] x frames x (2 x 3 patches)
        ypatch, xpatch = [5., 15.], [5., 15., 25.]
        result = cv.patch_shift_mag_and_angle(els_shifts_dataset(monkeypatch, [shifts], ypatch, xpatch))
        assert [d.name for d in result.vdims] == ['shift_mag', 'shift_angle']
        assert 'dim' not in [d.name for d in result.kdims]
        for frame in range(3):
            for k in range(6):
                iy, ix = divmod(k, 3)
                point = result.select(frame=frame, ypatch=ypatch[iy], xpatch=xpatch[ix])
                y_shift, x_shift = shifts[0, frame, k], shifts[1, frame, k]
                assert point.dimension_values('shift_mag') == pytest.approx([np.hypot(x_shift, y_shift)])
                assert point.dimension_values('shift_angle') == pytest.approx([np.arctan2(y_shift, x_shift)])


PATCH_Y, PATCH_X = [5., 15.], [5., 15.]


def two_plane_patch_shifts() -> list[np.ndarray]:
    """
    2 planes, 2 frames, 2 x 2 patches. In plane 0 every patch moves by (y=1, x=2) and then (y=1, x=-2), so the
    mean vector is (1, 0) although each frame's vector has length sqrt(5). Plane 1 is constant (y=0, x=3).
    """
    plane0 = np.zeros((2, 2, 4))
    plane0[0] = 1.
    plane0[1, 0] = 2.
    plane0[1, 1] = -2.
    plane1 = np.zeros((2, 2, 4))
    plane1[1] = 3.
    return [plane0, plane1]


class TestMakeElsShiftQuiverPlot:
    @pytest.fixture
    def mc_result(self, monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
        return SimpleNamespace(
            shifts_els_hv=els_shifts_dataset(monkeypatch, two_plane_patch_shifts(), PATCH_Y, PATCH_X))

    def test_requires_piecewise_shifts(self):
        with pytest.raises(RuntimeError):
            cv.make_els_shift_quiver_plot(SimpleNamespace(shifts_els_hv=None))  # type: ignore

    def test_mean_averages_vectors_before_magnitude(self, mc_result: SimpleNamespace):
        layout = cv.make_els_shift_quiver_plot(mc_result, mean=True)  # type: ignore
        fields = dict(layout.items())
        assert sorted(fields) == [0, 1]
        assert all(isinstance(field, hv.VectorField) for field in fields.values())
        np.testing.assert_allclose(fields[0].dimension_values('shift_mag'), 1.)
        np.testing.assert_allclose(fields[0].dimension_values('shift_angle'), np.pi / 2)
        np.testing.assert_allclose(fields[1].dimension_values('shift_mag'), 3.)
        np.testing.assert_allclose(fields[1].dimension_values('shift_angle'), 0.)

    def test_slider_over_frames(self, mc_result: SimpleNamespace):
        dmap = cv.make_els_shift_quiver_plot(mc_result, mean=False)  # type: ignore
        assert isinstance(dmap, hv.DynamicMap)
        assert [d.name for d in dmap.kdims] == ['frame']
        assert list(dmap.kdims[0].values) == [0, 1]
        fields = dict(dmap[1].items())
        np.testing.assert_allclose(fields[0].dimension_values('shift_mag'), np.sqrt(5))
        np.testing.assert_allclose(fields[0].dimension_values('shift_angle'), np.arctan2(1, -2))
        assert sorted(set(fields[0].dimension_values('xpatch'))) == PATCH_X

    @pytest.mark.parametrize('mean', [True, False])
    def test_single_plane(self, monkeypatch: pytest.MonkeyPatch, mean: bool):
        mc_result = SimpleNamespace(
            shifts_els_hv=els_shifts_dataset(monkeypatch, two_plane_patch_shifts()[:1], PATCH_Y, PATCH_X))
        plot = cv.make_els_shift_quiver_plot(mc_result, mean=mean)  # type: ignore
        field = plot if mean else plot[0]
        assert isinstance(field, hv.VectorField)


# ------ registration principal components ------ #

class TestViewMcorrPcs:
    @pytest.fixture
    def pc_metrics(self) -> tuple[np.ndarray, np.ndarray]:
        """(tPC, regPC) as returned by suite2p's get_pc_metrics: frames x PCs and (bottom/top) x PCs x Y x X"""
        rng = np.random.default_rng(0)
        return np.arange(12.).reshape(6, 2), rng.normal(size=(2, 2, 3, 4))

    def test_plane_pc_view(self, pc_metrics: tuple[np.ndarray, np.ndarray]):
        tPC, regPC = pc_metrics
        dmap = cv.view_plane_mcorr_pcs(tPC, regPC, sample_rate=2.)
        assert list(dmap.kdims[0].values) == [0, 1]
        curve, image = dmap[1]
        np.testing.assert_array_equal(curve.dimension_values('time'), np.arange(6) / 2.)
        np.testing.assert_array_equal(curve.dimension_values('PC value'), tPC[:, 1])
        np.testing.assert_allclose(image.dimension_values('top-bottom', flat=False), regPC[1, 1] - regPC[0, 1])

    def test_smoke_all_planes(self, pc_metrics: tuple[np.ndarray, np.ndarray]):
        model = cv.view_mcorr_pcs([pc_metrics, pc_metrics], sample_rate=2.)
        assert isinstance(model, jbk.BokehModel)


# ------ RawDataPreviewContainer ------ #

def bare_preview(mean_data: np.ndarray, curr_offset: int = 0) -> cv.RawDataPreviewContainer:
    """RawDataPreviewContainer with the given mean data, without loading sbx files or creating a canvas"""
    preview = cv.RawDataPreviewContainer.__new__(cv.RawDataPreviewContainer)
    preview.mean_data_3d = mean_data
    preview.offset_data_3d = np.copy(mean_data, order='F')
    preview.curr_offset = curr_offset
    preview.is_odd_row = np.arange(mean_data.shape[0]) % 2 == 1
    preview.image_widget = SimpleNamespace(set_data=Recorder())  # type: ignore
    return preview


def set_data_calls(preview: cv.RawDataPreviewContainer) -> list:
    """Calls to the (fake) image widget's set_data"""
    return cast(Recorder, preview.image_widget.set_data).calls


def scan_with_offset(true_image: np.ndarray, offset: int) -> np.ndarray:
    """Simulate bidirectional scanning where odd rows are shifted to the right by offset (left if negative)"""
    measured = true_image.copy()
    measured[1::2] = np.roll(true_image[1::2], offset, axis=1)
    return measured


def planes_side_by_side(image: np.ndarray) -> np.ndarray:
    """(Y, X, planes) -> (Y, X * planes)"""
    return np.concatenate(list(np.moveaxis(image, -1, 0)), axis=1)


class TestBidiOffsetCorrection:
    true_image = np.random.default_rng(0).random((6, 10, 2))  # Y x X x planes

    @pytest.mark.parametrize('offset', [2, -3])
    def test_corrects_odd_rows(self, offset: int):
        measured = scan_with_offset(self.true_image, offset)
        corrected = bare_preview(measured, curr_offset=offset).get_corrected_image()
        expected = self.true_image.copy()
        # columns shifted in from outside the image are 0
        if offset > 0:
            expected[1::2, -offset:] = 0
        else:
            expected[1::2, :-offset] = 0
        np.testing.assert_allclose(corrected, planes_side_by_side(expected))

    def test_zero_offset(self):
        corrected = bare_preview(self.true_image).get_corrected_image()
        np.testing.assert_array_equal(corrected, planes_side_by_side(self.true_image))

    def test_back_to_zero_restores_data(self):
        preview = bare_preview(self.true_image.copy(), curr_offset=3)
        preview.get_corrected_image()
        preview.curr_offset = 0
        np.testing.assert_array_equal(preview.get_corrected_image(), planes_side_by_side(self.true_image))
        np.testing.assert_array_equal(preview.mean_data_3d, self.true_image)

    def test_single_plane(self):
        """average_raw_frames returns a 2D image for single-plane data"""
        image = self.true_image[..., 0]
        measured = scan_with_offset(image, 2)
        corrected = bare_preview(measured, curr_offset=2).get_corrected_image()
        np.testing.assert_allclose(corrected[:, :-2], image[:, :-2])

    def test_set_offset_updates_image(self):
        preview = bare_preview(scan_with_offset(self.true_image, 2))
        preview.set_offset(2)
        assert preview.curr_offset == 2
        (image,), kwargs = set_data_calls(preview)[0]
        np.testing.assert_array_equal(image[:, :8], planes_side_by_side(self.true_image)[:, :8])
        assert kwargs == {'reset_vmin_vmax': False, 'reset_indices': False}

    def test_set_same_offset_does_nothing(self):
        preview = bare_preview(self.true_image, curr_offset=2)
        preview.set_offset(2)
        assert set_data_calls(preview) == []


class FakeImageWidget:
    """Stands in for fastplotlib.ImageWidget"""
    def __init__(self, data, **kwargs):
        self.data = data
        self.kwargs = kwargs
        self.set_data = Recorder()

    def show(self):
        return Label('image')


class TestRawDataPreviewContainer:
    """Construction from (fake) sbx files"""
    Y, X, Z = 8, 10, 2

    @pytest.fixture
    def scan_modes(self, monkeypatch: pytest.MonkeyPatch) -> dict[str, str]:
        """Fake sbx metadata (scan mode per file, filled in by each test) and frame averaging"""
        modes: dict[str, str] = {}
        monkeypatch.setattr(cv.sbx_utils, 'sbx_meta_data', lambda f: {'scanning_mode': modes[f]})
        monkeypatch.setattr(cv.sbx_utils, 'sbx_shape', lambda f: (1, self.X, self.Y, self.Z, 100))  # (C, X, Y, Z, T)
        monkeypatch.setattr(cv.cma, 'cluster', SimpleNamespace(dview='dview'))
        monkeypatch.setattr(cv, 'fpl', SimpleNamespace(ImageWidget=FakeImageWidget))
        quiet_widgets(monkeypatch)
        return modes

    def make(self, monkeypatch: pytest.MonkeyPatch, n_rows: Optional[int] = None, **kwargs
             ) -> tuple[cv.RawDataPreviewContainer, Recorder]:
        average = Recorder(return_value=np.random.default_rng(0).random((n_rows or self.Y, self.X, self.Z)))
        monkeypatch.setattr(cv, 'average_raw_frames', average)
        all_kwargs: dict[str, Any] = {'curr_offset': 0, **kwargs}
        return cv.RawDataPreviewContainer(['f1', 'f2'], 20, **all_kwargs), average

    def test_bidirectional(self, monkeypatch: pytest.MonkeyPatch, scan_modes: dict[str, str]):
        scan_modes.update(f1='bidirectional', f2='bidirectional')
        preview, average = self.make(monkeypatch, channel=1)
        assert preview.bidi
        assert preview.use_offset  # always offer the offset interface for bidirectional data
        assert average.args == (['f1', 'f2'], 20)
        assert average.kwargs == {'channel': 1, 'crop_dead': True, 'subinds_spatial': (), 'dview': 'dview'}

    def test_unidirectional(self, monkeypatch: pytest.MonkeyPatch, scan_modes: dict[str, str]):
        scan_modes.update(f1='unidirectional', f2='unidirectional')
        preview, average = self.make(monkeypatch, curr_offset=None)
        assert not preview.bidi
        assert not preview.use_offset
        assert preview.curr_offset == 0
        assert average.kwargs['crop_dead'] is False
        assert preview.show() is not None
        assert preview.widget is not None and not isinstance(preview.widget, VBox)

    def test_unidirectional_with_saved_offset(self, monkeypatch: pytest.MonkeyPatch, scan_modes: dict[str, str]):
        scan_modes.update(f1='unidirectional', f2='unidirectional')
        preview, _ = self.make(monkeypatch, curr_offset=2)
        assert preview.use_offset

    def test_mixed_scan_modes(self, monkeypatch: pytest.MonkeyPatch, scan_modes: dict[str, str]):
        scan_modes.update(f1='bidirectional', f2='unidirectional')
        with pytest.raises(RuntimeError):
            self.make(monkeypatch)

    def test_initial_image_uses_saved_offset(self, monkeypatch: pytest.MonkeyPatch, scan_modes: dict[str, str]):
        scan_modes.update(f1='bidirectional', f2='bidirectional')
        preview, average = self.make(monkeypatch, curr_offset=2, title='Mouse 1')
        mean = average.return_value
        image_widget = cast(FakeImageWidget, preview.image_widget)
        (image,) = image_widget.data
        np.testing.assert_array_equal(image[1, :self.X - 2], mean[1, 2:, 0])  # odd row moved left by 2
        np.testing.assert_array_equal(image[0, :self.X], mean[0, :, 0])
        assert image_widget.kwargs['names'] == ['Mouse 1']

    def test_odd_rows_counted_from_uncropped_data(self, monkeypatch: pytest.MonkeyPatch, scan_modes: dict[str, str]):
        scan_modes.update(f1='bidirectional', f2='bidirectional')
        preview, _ = self.make(monkeypatch, n_rows=4, subinds_spatial=(slice(3, 7), slice(None)))
        assert preview.is_odd_row.tolist() == [True, False, True, False]  # rows 3, 4, 5, 6

    def test_show_offset_slider_and_save(self, monkeypatch: pytest.MonkeyPatch, scan_modes: dict[str, str]):
        scan_modes.update(f1='bidirectional', f2='bidirectional')
        save = Recorder()
        preview, _ = self.make(monkeypatch, offset_save_callback=save)
        widget = preview.show()
        assert isinstance(widget, VBox)
        _image, controls, save_button = widget.children
        assert isinstance(controls, HBox) and save_button is preview.save_button
        slider = controls.children[1]
        assert isinstance(slider, IntSlider)

        slider.value = -3
        assert preview.curr_offset == -3
        assert len(set_data_calls(preview)) == 1

        assert preview.save_button is not None
        preview.save_button.button_cb(None)
        assert save.args == (-3,)

    def test_no_save_button_without_callback(self, monkeypatch: pytest.MonkeyPatch, scan_modes: dict[str, str]):
        scan_modes.update(f1='bidirectional', f2='bidirectional')
        preview, _ = self.make(monkeypatch)
        assert preview.save_button is None
        assert len(preview.show().children) == 2
