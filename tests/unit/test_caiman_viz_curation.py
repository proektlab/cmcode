"""
Tests for the manual curation controller and metric histograms in cmcode.caiman_viz
(the parts of the CNMF viewer that work without a canvas). CNMF objects are faked with SimpleNamespace.
"""
from types import SimpleNamespace
from typing import Optional

import holoviews as hv
from ipywidgets import Button
import numpy as np
import pytest

from cmcode import caiman_viz as cv
from cmcode.cnmf_ext import MetricInfo
from tests.unit.caiman_viz_helpers import quiet_widgets, Recorder


# ------ ManualCurationController ------ #

def fake_cnmf_with_eval(accepted=(), rejected=(), good: Optional[tuple] = (0, 1, 2), bad=(3, 4)) -> SimpleNamespace:
    """CNMF object with evaluation results and manual curation lists"""
    est = SimpleNamespace(
        idx_components_eval=None if good is None else np.array(good),
        idx_components_bad_eval=np.array(bad),
        accepted_list=np.array(accepted, dtype=int),
        rejected_list=np.array(rejected, dtype=int))
    return SimpleNamespace(estimates=est)


def fake_viz(component_index: int = 0) -> SimpleNamespace:
    """The parts of a CNMFVizContainer used by ManualCurationController"""
    return SimpleNamespace(component_index=component_index,
                           _eval_controller=SimpleNamespace(button_save_eval=Button()))


class TestManualCurationController:
    @pytest.fixture
    def shown(self, monkeypatch: pytest.MonkeyPatch) -> list:
        return quiet_widgets(monkeypatch)

    @pytest.fixture
    def ctrl(self, shown: list) -> cv.ManualCurationController:
        """Controller connected to a viewer, with accepted cells {3, 4} and rejected cells {1}"""
        ctrl = cv.ManualCurationController()
        ctrl.set_viz(fake_viz())  # type: ignore
        ctrl.set_data_from_cnmf(fake_cnmf_with_eval(accepted=[4, 3], rejected=[1]))  # type: ignore
        return ctrl

    @staticmethod
    def record_lists(ctrl: cv.ManualCurationController) -> list[tuple[list, list]]:
        """Add a handler that records the (accepted, rejected) lists each time it's called"""
        snapshots = []
        ctrl.add_handler(lambda: snapshots.append((sorted(ctrl.accept_list), sorted(ctrl.reject_list))))
        return snapshots

    def test_set_data_requires_eval(self, shown: list):
        ctrl = cv.ManualCurationController()
        with pytest.raises(RuntimeError):
            ctrl.set_data_from_cnmf(fake_cnmf_with_eval(good=None))  # type: ignore

    def test_set_data_loads_lists_and_selectors(self, ctrl: cv.ManualCurationController):
        assert ctrl.get_data() == {'accept': {3, 4}, 'reject': {1}}
        assert ctrl._accept_selector.options == ('3', '4')
        assert ctrl._reject_selector.options == ('1',)

    def test_set_data_does_not_call_handlers(self, ctrl: cv.ManualCurationController):
        snapshots = self.record_lists(ctrl)
        ctrl.set_data_from_cnmf(fake_cnmf_with_eval(accepted=[0]))  # type: ignore
        assert snapshots == []
        assert ctrl.get_data() == {'accept': {0}, 'reject': set()}

    def test_handlers_blocked_until_data_set(self, shown: list):
        ctrl = cv.ManualCurationController()
        ctrl.set_viz(fake_viz(component_index=2))  # type: ignore
        snapshots = self.record_lists(ctrl)
        ctrl._add_cell(b_accept=True)
        assert ctrl.accept_list == {2}
        assert snapshots == []

    def test_add_requires_viewer(self, shown: list):
        ctrl = cv.ManualCurationController()
        with pytest.raises(RuntimeError):
            ctrl._add_cell(b_accept=True)

    def test_add_new_cell(self, ctrl: cv.ManualCurationController):
        snapshots = self.record_lists(ctrl)
        ctrl._viz_container.component_index = 0  # type: ignore
        ctrl._add_cell(b_accept=False)
        assert snapshots == [([3, 4], [0, 1])]
        assert ctrl._reject_selector.options == ('0', '1')

    def test_add_moves_cell_from_other_list(self, ctrl: cv.ManualCurationController):
        snapshots = self.record_lists(ctrl)
        ctrl._viz_container.component_index = 1  # type: ignore
        ctrl._add_cell(b_accept=True)
        assert ctrl.get_data() == {'accept': {1, 3, 4}, 'reject': set()}
        assert snapshots[-1] == ([1, 3, 4], [])  # (there's also an intermediate call with 1 in neither list)
        assert ctrl._accept_selector.options == ('1', '3', '4')
        assert ctrl._reject_selector.options == ()

    def test_add_existing_cell_does_nothing(self, ctrl: cv.ManualCurationController):
        snapshots = self.record_lists(ctrl)
        ctrl._viz_container.component_index = 3  # type: ignore
        ctrl._add_cell(b_accept=True)
        assert snapshots == []
        assert ctrl.get_data() == {'accept': {3, 4}, 'reject': {1}}

    def test_remove_selected_cells(self, ctrl: cv.ManualCurationController):
        snapshots = self.record_lists(ctrl)
        ctrl._viz_container.component_index = 4  # type: ignore
        ctrl._accept_selector.value = ('3',)
        ctrl._remove_cell(b_accept=True)
        assert ctrl.accept_list == {4}  # current component not removed when there is a selection
        assert snapshots == [([4], [1])]

    def test_remove_defaults_to_current_component(self, ctrl: cv.ManualCurationController):
        ctrl._viz_container.component_index = 1  # type: ignore
        ctrl._remove_cell(b_accept=False)
        assert ctrl.reject_list == set()

    def test_selection_kept_only_for_cells_still_in_list(self, ctrl: cv.ManualCurationController):
        ctrl._accept_selector.value = ('3', '4')
        ctrl._remove_cell(b_accept=True, which_cells={4})
        assert ctrl._accept_selector.options == ('3',)
        assert ctrl._accept_selector.value == ('3',)

    def test_buttons_call_add_and_remove(self, ctrl: cv.ManualCurationController):
        ctrl._viz_container.component_index = 0  # type: ignore
        ctrl._add_reject.click()
        assert ctrl.reject_list == {0, 1}
        ctrl._remove_reject.click()  # nothing selected -> current component
        assert ctrl.reject_list == {1}

    def test_apply_to_cnmf(self, ctrl: cv.ManualCurationController):
        cnmf = fake_cnmf_with_eval()
        ctrl.apply_to_cnmf(cnmf)  # type: ignore
        assert sorted(cnmf.estimates.accepted_list) == [3, 4]
        assert cnmf.estimates.rejected_list.tolist() == [1]
        assert cnmf.estimates.accepted_list.dtype.kind == 'i'

    def test_apply_empty_lists(self, shown: list):
        ctrl = cv.ManualCurationController()
        cnmf = fake_cnmf_with_eval(accepted=[1], rejected=[2])
        ctrl.apply_to_cnmf(cnmf)  # type: ignore
        assert cnmf.estimates.accepted_list.size == 0
        assert cnmf.estimates.accepted_list.dtype.kind == 'i'

    def test_remove_handler(self, ctrl: cv.ManualCurationController):
        handler = Recorder()
        ctrl.add_handler(handler)
        ctrl.remove_handler(handler)
        ctrl._remove_cell(b_accept=True, which_cells={3})
        assert handler.calls == []

    def test_clear_handlers_keeps_selector_updates(self, ctrl: cv.ManualCurationController):
        handler = Recorder()
        ctrl.add_handler(handler)
        ctrl.clear_handlers()
        ctrl._remove_cell(b_accept=True, which_cells={3})
        assert handler.calls == []
        assert ctrl._accept_selector.options == ('4',)

    def test_save_button_shares_eval_save_callbacks(self, shown: list):
        ctrl = cv.ManualCurationController()
        viz = fake_viz()
        ctrl.set_viz(viz)  # type: ignore
        on_save = Recorder()
        viz._eval_controller.button_save_eval.on_click(on_save)  # registered after set_viz
        ctrl._save_button.button_cb(ctrl._save_button.button)
        assert len(on_save.calls) == 1
        assert shown[-1] is ctrl._save_button.done

    def test_save_before_viewer_connected_fails(self, shown: list, capsys: pytest.CaptureFixture):
        ctrl = cv.ManualCurationController()
        ctrl._save_button.button_cb(None)
        assert shown[-1] is ctrl._save_button.failed
        assert 'Save callback has not been set' in capsys.readouterr().err


# ------ MetricHistogram ------ #

THRESHOLDS = {'min_SNR': 2., 'SNR_lowest': 1., 'rval_thr': 0.8, 'rval_lowest': 0.2, 'min_cnn_thr': 0.9, 'cnn_lowest': 0.1}


def snr_info(vals) -> MetricInfo:
    return MetricInfo('SNR (normal)', None if vals is None else np.asarray(vals, dtype=float), 'min_SNR', 'SNR_lowest')


def corr_info(vals) -> MetricInfo:
    return MetricInfo('Spatial correlation (r)', np.asarray(vals, dtype=float), 'rval_thr', 'rval_lowest')


def cnn_info(vals) -> MetricInfo:
    return MetricInfo('CNN score', None if vals is None else np.asarray(vals, dtype=float), 'min_cnn_thr', 'cnn_lowest')


def histogram_for(name: str, estimates: Optional[SimpleNamespace] = None, n_bins: int = 3,
                  **metrics: MetricInfo) -> cv.MetricHistogram:
    """MetricHistogram whose container has the given estimates, or estimates with the given metrics"""
    if estimates is None:
        estimates = SimpleNamespace(**metrics)
    container = SimpleNamespace(_cnmf_obj_ext=SimpleNamespace(estimates=estimates))
    return cv.MetricHistogram(name, container, n_bins=n_bins)  # type: ignore


def build(hist: cv.MetricHistogram, curr_row=0, cell_id=0, use_cnn=True, **threshold_overrides) -> hv.Overlay:
    """Call the histogram callback with parameters as they would come from a MetricStream"""
    return hist._build_histogram(curr_row=curr_row, cell_id=cell_id, use_cnn=use_cnn,
                                 **{**THRESHOLDS, **threshold_overrides})


def histogram_parts(overlay: hv.Overlay) -> tuple[hv.Histogram, list[hv.VLine]]:
    """Returns the histogram and the vertical lines (min threshold, accept threshold, current cell)"""
    (hist,) = [el for el in overlay if isinstance(el, hv.Histogram)]
    vlines = [el for el in overlay if isinstance(el, hv.VLine)]
    assert len(vlines) == 3
    return hist, vlines


def line_positions(vlines: list[hv.VLine]) -> list[float]:
    return [float(line.data) for line in vlines]


def line_colors(vlines: list[hv.VLine]) -> list[str]:
    return [line.opts.get().kwargs['color'] for line in vlines]


class TestMetricHistogram:
    def test_histogram_of_finite_values(self):
        hist = histogram_for('snr', snr=snr_info([0.5, 1.5, np.inf, 2.5, np.nan, 3.5]))
        h, _ = histogram_parts(build(hist))
        np.testing.assert_allclose(h.edges, [0.5, 1.5, 2.5, 3.5])
        np.testing.assert_array_equal(h.dimension_values(1), [1, 1, 2])
        assert h.kdims[0].name == 'SNR (normal)'

    def test_threshold_and_cell_lines(self):
        hist = histogram_for('spatial_corr', spatial_corr=corr_info([0.1, 0.5, 0.9]))
        _, vlines = histogram_parts(build(hist, cell_id=1))
        # thresholds are looked up by the metric's param names
        assert line_positions(vlines) == pytest.approx([0.2, 0.8, 0.5])
        assert line_colors(vlines) == ['red', 'green', 'white']

    @pytest.mark.parametrize('cell_id, expected', [(2, 3.5), (0, 0.5)])
    def test_cell_line_clipped_to_histogram_range(self, cell_id: int, expected: float):
        hist = histogram_for('snr', snr=snr_info([-np.inf, 0.5, np.inf, 3.5]))
        _, vlines = histogram_parts(build(hist, cell_id=cell_id))
        assert line_positions(vlines)[2] == expected

    def test_axis_limits(self):
        hist = histogram_for('snr', snr=snr_info([0.5, 1.5, 2.5, 3.5, 3.5]))
        opts = build(hist).opts.get().kwargs
        assert opts['xlim'] == (0.5, 3.5)
        assert opts['ylim'][0] == 0
        assert opts['ylim'][1] == pytest.approx(3 * 1.1 + 1)  # tallest bin has 3 values

    def test_each_row_has_its_own_histogram(self):
        estimates = SimpleNamespace(snr=snr_info([0., 1., 2., 3.]))
        hist = histogram_for('snr', estimates)
        h0, _ = histogram_parts(build(hist, curr_row=0))
        estimates.snr = snr_info([10., 20., 30.])  # e.g. a different CNMF run was selected
        h1, _ = histogram_parts(build(hist, curr_row=1))
        assert (h0.edges[0], h0.edges[-1]) == (0., 3.)
        assert (h1.edges[0], h1.edges[-1]) == (10., 30.)
        # going back to the first row reuses its histogram
        h0_again, _ = histogram_parts(build(hist, curr_row=0))
        np.testing.assert_array_equal(h0_again.edges, h0.edges)

    def test_cnn_disabled_is_gray(self):
        hist = histogram_for('cnn_score', cnn_score=cnn_info([0.2, 0.4, 0.6, 0.8]))
        _, vlines = histogram_parts(build(hist, cell_id=3, use_cnn=False))
        assert line_colors(vlines) == ['gray', 'gray', 'white']
        assert line_positions(vlines)[2] == 0.2  # cell value not shown (0, clipped to the histogram range)

    def test_cnn_histogram_computed_once_available(self):
        """CNN predictions may only be computed after the use_cnn box is checked"""
        estimates = SimpleNamespace(cnn_score=cnn_info(None))
        hist = histogram_for('cnn_score', estimates)
        h, vlines = histogram_parts(build(hist, use_cnn=False))
        # placeholder range around the thresholds
        np.testing.assert_allclose(h.edges, [0.1 - 1, 0.9 + 1])
        np.testing.assert_array_equal(h.dimension_values(1), [0])

        estimates.cnn_score = cnn_info([0.25, 0.5, 0.75, 1.])
        h, vlines = histogram_parts(build(hist, cell_id=1, use_cnn=True))
        np.testing.assert_allclose(h.edges, [0.25, 0.5, 0.75, 1.])
        assert line_positions(vlines)[2] == 0.5

    def test_get_histogram_follows_stream(self):
        hist = histogram_for('snr', snr=snr_info([0.5, 1.5, 2.5, 3.5]))
        stream = cv.MetricStream(**THRESHOLDS)
        dmap = hist.get_histogram(stream)
        stream.event(cell_id=1)
        _, vlines = histogram_parts(dmap[()])
        assert line_positions(vlines) == [1., 2., 1.5]
