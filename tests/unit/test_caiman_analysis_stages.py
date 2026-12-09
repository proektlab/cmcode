"""
Tests for the SessionAnalysis pipeline stages up to motion correction/transposition:
- the stage invariant: stage_has_data, last_valid_stage, last_stage_with_data, invalidate_from_stage and update_params
- process_stage / process_up_to_stage orchestration
- convert_to_tif, do_mcorr_only, do_motion_correction, concat_and_transpose and apply_motion_correction,
  with the heavy work (Scanbox conversion, motion correction, transposition) faked, checking which fields get set
  and when results cached on disk (with matching params JSON files) are reused.
CNMF selection and post-processing are tested in test_caiman_analysis_cnmf.py.
"""
import glob
import logging
import os
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from cmcode import caiman_analysis as cma, caiman_params as cmp
from cmcode.caiman_params import AnalysisStage
from cmcode.mcorr import MCResult, PlaneMcorrResult
from cmcode.util import paths
from cmcode.util.image import BorderSpec
from cmcode.util.types import NoMatchingResultError
from tests.unit.caiman_analysis_helpers import (
    FakeScanbox, fake_metadata, fill_results, mc_result_for, write_batch)

S = AnalysisStage
STAGES_WITH_RESULTS = [S.CONVERT, S.MCORR, S.TRANSPOSE, S.CNMF, S.CNMF_POST, S.DFF, S.EVAL]


def reached_stage(filled: AnalysisStage) -> AnalysisStage:
    """The stage reached after fill_results(sess, filled) (filling EVAL also fills DFF, so both are done, i.e. FINAL)"""
    return S.FINAL if filled == S.EVAL else filled


def remove_dff(fit: Any):
    """Clear the dF/F results of a fake CNMF fit (e.g. to get evaluation results without dF/F)"""
    fit.estimates.F_dff = None
    fit.estimates.F_dff_denoised = None


# all paths are under a temporary root data dir, and no real cluster is started
pytestmark = pytest.mark.usefixtures('root_data_dir', 'no_root_mappings', 'fake_cluster')


class TestStageHasData:
    """stage_has_data checks only the given stage's own result, regardless of earlier stages"""
    def test_start_always_has_data(self, sess):
        assert sess.stage_has_data(S.START)

    def test_nothing_without_results(self, sess):
        assert not any(sess.stage_has_data(stage) for stage in S if stage != S.START)

    @pytest.mark.parametrize('stage', STAGES_WITH_RESULTS, ids=lambda s: s._name_)
    def test_true_for_filled_stages(self, sess, stage):
        fill_results(sess, stage)
        assert all(sess.stage_has_data(s) for s in S if s <= stage)

    @pytest.mark.parametrize('stage', [S.MCORR, S.TRANSPOSE], ids=lambda s: s._name_)
    def test_independent_of_earlier_stages(self, sess, stage):
        fill_results(sess, stage)
        sess.plane_tifs = None
        assert sess.stage_has_data(stage)
        assert not sess.stage_has_data(S.CONVERT)

    def test_dff_needs_both_traces(self, sess):
        fit = fill_results(sess, S.DFF)
        fit.estimates.F_dff_denoised = None
        assert not sess.stage_has_data(S.DFF)

    def test_eval_without_dff(self, sess):
        remove_dff(fill_results(sess, S.EVAL))
        assert sess.stage_has_data(S.EVAL)
        assert not sess.stage_has_data(S.DFF)

    @pytest.mark.parametrize('dff, evaluated, expected', [
        (True, True, True), (True, False, False), (False, True, False)], ids=['both', 'dff_only', 'eval_only'])
    def test_final_needs_dff_and_eval(self, sess, dff, evaluated, expected):
        fit = fill_results(sess, S.EVAL)
        if not dff:
            remove_dff(fit)
        if not evaluated:
            fit.estimates.idx_components_eval = None
        assert sess.stage_has_data(S.FINAL) == expected


class TestLastValidStage:
    @pytest.mark.parametrize('stage', [S.START] + STAGES_WITH_RESULTS, ids=lambda s: s._name_)
    def test_derived_from_result_fields(self, sess, stage):
        fill_results(sess, stage)
        assert sess.last_valid_stage == reached_stage(stage)

    def test_eval_without_dff(self, sess):
        """dF/F and evaluation are independent, so evaluation results count without dF/F"""
        remove_dff(fill_results(sess, S.EVAL))
        assert sess.last_valid_stage == S.EVAL

    def test_cnmf_uuid_from_selected_fit(self, sess):
        """With a CNMF fit selected, cnmf_uuid comes from the batch item whose output is that fit"""
        fill_results(sess, S.EVAL, uuid='run1')
        sess._cnmf_uuid = None
        assert sess.cnmf_uuid == 'run1'
        assert sess.last_valid_stage == S.FINAL

    def test_deleted_cnmf_run_not_counted(self, sess):
        fill_results(sess, S.TRANSPOSE)
        write_batch(sess.data_dir, {'other': True})
        sess._cnmf_uuid = 'deleted'
        assert sess.last_valid_stage == S.TRANSPOSE
        assert sess._cnmf_uuid is None

    def test_unloadable_cnmf_fit_dropped(self, sess, monkeypatch):
        fill_results(sess, S.EVAL)
        sess._cnmf_fit = None
        monkeypatch.setattr(cma, 'load_cnmf', lambda filename, quiet=True: None)
        assert sess.last_valid_stage == S.CNMF
        assert sess.cnmf_fit_filename is None

    def test_missing_earlier_result_hides_later_ones(self, sess):
        """Each result field is a 'stage done' flag; the first missing one determines the stage"""
        fill_results(sess, S.TRANSPOSE)
        sess.plane_tifs = None
        assert sess.last_valid_stage == S.START


class TestLastStageWithData:
    @pytest.mark.parametrize('stage', [S.START] + STAGES_WITH_RESULTS, ids=lambda s: s._name_)
    def test_matches_last_valid_stage_without_gaps(self, sess, stage):
        fill_results(sess, stage)
        assert sess.last_stage_with_data == sess.last_valid_stage == reached_stage(stage)

    @pytest.mark.parametrize('cleared_field, expected_valid', [
        ('plane_tifs', S.START), ('mc_result', S.CONVERT), ('mmap_file_transposed', S.MCORR)])
    def test_ignores_gaps(self, sess, cleared_field, expected_valid):
        fill_results(sess, S.EVAL)
        setattr(sess, cleared_field, None)
        assert sess.last_valid_stage == expected_valid
        assert sess.last_stage_with_data == S.FINAL

    def test_eval_counts_as_later_than_dff(self, sess):
        remove_dff(fill_results(sess, S.EVAL))
        assert sess.last_stage_with_data == S.EVAL

    def test_dff_without_eval(self, sess):
        fill_results(sess, S.DFF)
        assert sess.last_stage_with_data == S.DFF


class TestInvalidateFromStage:
    @pytest.mark.parametrize('stage, expected', [
        (S.CONVERT, S.START), (S.MCORR, S.CONVERT), (S.TRANSPOSE, S.MCORR), (S.CNMF, S.TRANSPOSE),
        (S.CNMF_POST, S.CNMF),
        (S.DFF, S.EVAL),  # evaluation results don't depend on dF/F, so they are kept
        (S.EVAL, S.DFF),
    ], ids=lambda s: s._name_)
    def test_back_to_previous_stage(self, sess, stage, expected):
        fill_results(sess, S.EVAL)
        sess.invalidate_from_stage(stage)
        assert sess.last_valid_stage == expected
        assert sess.last_stage_with_data == expected

    def test_convert_clears_everything(self, sess):
        fill_results(sess, S.EVAL)
        sess.invalidate_from_stage(S.CONVERT)
        assert sess.plane_tifs is None and sess.mc_result is None and sess.mmap_file_transposed is None
        assert sess._cnmf_uuid is None and sess.cnmf_fit_filename is None and sess._cnmf_fit is None

    def test_cnmf_post_keeps_cnmf_run(self, sess):
        fill_results(sess, S.EVAL, uuid='run1')
        sess.invalidate_from_stage(S.CNMF_POST)
        assert sess.cnmf_fit_filename is None and sess._cnmf_fit is None
        assert sess.cnmf_uuid == 'run1'

    def test_dff_keeps_eval_results(self, sess):
        """Evaluation doesn't depend on dF/F, so only the dF/F fields are cleared"""
        fit = fill_results(sess, S.EVAL)
        sess.invalidate_from_stage(S.DFF)
        assert fit.estimates.F_dff is None and fit.estimates.F_dff_denoised is None
        assert fit.estimates.idx_components_eval is not None

    def test_eval_marks_cnmf_changed(self, sess):
        """So that the next save() writes the cleared evaluation to the CNMF file"""
        fit = fill_results(sess, S.EVAL)
        sess.invalidate_from_stage(S.EVAL)
        assert fit.estimates.idx_components_eval is None and fit.estimates.idx_components_bad_eval is None
        assert fit.estimates.F_dff is not None
        assert sess._cnmf_changed_flag

    def test_later_stage_than_reached_is_noop(self, sess):
        fill_results(sess, S.CONVERT)
        sess.invalidate_from_stage(S.CNMF)
        assert sess.plane_tifs is not None

    def test_results_after_a_gap_are_cleared(self, sess):
        fill_results(sess, S.TRANSPOSE)
        sess.plane_tifs = None
        sess.invalidate_from_stage(S.MCORR)
        assert sess.mc_result is None and sess.mmap_file_transposed is None

    def test_eval_results_after_a_gap_are_cleared(self, sess):
        fit = fill_results(sess, S.EVAL)
        sess.mmap_file_transposed = None
        sess.invalidate_from_stage(S.EVAL)
        assert fit.estimates.idx_components_eval is None
        assert fit.estimates.F_dff is not None
        assert sess.last_stage_with_data == S.DFF


class TestUpdateParams:
    """update_params must clear exactly the results that depend on the changed params"""
    @pytest.mark.parametrize('changes, expected_stage', [
        ({'conversion': {'channel': 1}}, S.START),
        ({'mcorr_extra': {'use_suite2p': False}}, S.CONVERT),
        ({'suite2p_register': {'nimg_init': 100}}, S.CONVERT),
        ({'transposition': {'highpass_cutoff': 0.}}, S.MCORR),
        ({'cnmf_extra': {'seed_params': {'norm_medw': 31}}}, S.TRANSPOSE),
        ({'cnmf_post': {'crossplane_merge_thr': 0.7}}, S.CNMF),
        ({'dff': {'baseline_window': 100}}, S.EVAL),  # evaluation results are kept
        ({'eval_extra': {'snr_type': 'normal'}}, S.DFF),
        ({'motion': {'max_deviation_rigid': 3}}, S.CONVERT),
        ({'init': {'K': 5}}, S.TRANSPOSE),
        ({'merging': {'merge_thr': 0.5}}, S.TRANSPOSE),
        ({'temporal': {'p': 2}}, S.TRANSPOSE),
        ({'quality': {'min_SNR': 4.}}, S.DFF),
    ], ids=lambda x: next(iter(x)) if isinstance(x, dict) else x._name_)
    def test_invalidates_dependent_results(self, sess, changes, expected_stage):
        fill_results(sess, S.EVAL)
        sess.update_params(changes)
        assert sess.last_valid_stage == expected_stage

    def test_new_values_applied(self, sess):
        sess.update_params({'transposition': {'highpass_cutoff': 0.2}, 'motion': {'max_deviation_rigid': 3}})
        assert sess.highpass_cutoff == 0.2
        assert sess.params.motion.max_deviation_rigid == 3

    def test_unchanged_values_keep_results(self, sess):
        fit = fill_results(sess, S.EVAL)
        sess.update_params({'transposition': {'highpass_cutoff': sess.highpass_cutoff},
                            'eval_extra': {'snr_type': sess.snr_type}})
        assert sess.last_valid_stage == S.FINAL
        assert not sess._cnmf_changed_flag and fit.estimates.idx_components_eval is not None

    def test_machine_specific_params_keep_results(self, sess):
        """These are blanked out whenever a session is loaded, so they must not invalidate anything"""
        fill_results(sess, S.EVAL)
        sess.update_params({'data': {'fnames': None}, 'spatial': {'n_pixels_per_process': None}})
        assert sess.last_valid_stage == S.FINAL

    def test_unknown_group_raises(self, sess):
        with pytest.raises(RuntimeError):
            sess.update_params({'not_a_group': {'x': 1}})

    def test_from_cnmf_file(self, sess, monkeypatch):
        """A path means 'match the params saved in this CNMF HDF5 file'"""
        fill_results(sess, S.EVAL)
        new_params = sess.params.model_copy()
        calls = []

        def fake_change(params_self, path, metadata):
            calls.append(path)
            return new_params, S.CNMF
        monkeypatch.setattr(cmp.SessionAnalysisParams, 'change_from_cnmf_h5_and_get_stage_to_invalidate', fake_change)
        sess.update_params('fit.hdf5')
        assert calls == ['fit.hdf5']
        assert sess.params is new_params
        assert sess.last_valid_stage == S.TRANSPOSE


STAGE_METHODS = ['convert_to_tif', 'do_mcorr_only', 'concat_and_transpose', 'do_cnmf', 'do_cnmf_postprocessing',
                 'make_df_over_f', 'do_cnmf_evaluation', 'save']


def record_stage_methods(sess: cma.SessionAnalysis, monkeypatch, fail: tuple[str, ...] = ()) -> list[tuple[str, dict]]:
    """Replace the stage methods (and save) on sess by recorders; methods named in fail raise NoMatchingResultError"""
    calls: list[tuple[str, dict]] = []

    def make_recorder(name):
        def record(**kwargs):
            calls.append((name, kwargs))
            if name in fail:
                raise NoMatchingResultError(name)
        return record

    for name in STAGE_METHODS:
        monkeypatch.setattr(sess, name, make_recorder(name))
    return calls


class TestProcessUpToStage:
    def test_runs_missing_stages_then_saves_once(self, sess, monkeypatch):
        calls = record_stage_methods(sess, monkeypatch)
        sess.process_up_to_stage(S.TRANSPOSE)
        assert calls == [('convert_to_tif', {'load': None, 'save': False}),
                         ('do_mcorr_only', {'load': None, 'save': False}),
                         ('concat_and_transpose', {'load': None, 'save': False}),
                         ('save', {'save_cnmf': False})]

    def test_starts_after_last_valid_stage(self, sess, monkeypatch):
        fill_results(sess, S.MCORR)
        calls = record_stage_methods(sess, monkeypatch)
        sess.process_up_to_stage(S.TRANSPOSE, load=True)
        assert [name for name, _ in calls] == ['concat_and_transpose', 'save']
        assert calls[0][1]['load'] is True

    def test_cnmf_postprocessing_does_remaining_stages(self, sess, monkeypatch):
        fill_results(sess, S.TRANSPOSE)
        calls = record_stage_methods(sess, monkeypatch)
        sess.run_to_end()
        assert calls == [('do_cnmf', {'load': None, 'save': False, 'do_postprocessing': False}),
                         ('do_cnmf_postprocessing', {'load': None, 'save': False}),
                         ('save', {'save_cnmf': True})]

    @pytest.mark.parametrize('load, recalc', [(None, False), (True, False), (False, True)])
    def test_dff_and_eval_stages(self, sess, monkeypatch, load, recalc):
        fill_results(sess, S.CNMF_POST)
        calls = record_stage_methods(sess, monkeypatch)
        sess.process_up_to_stage(S.FINAL, load=load)
        assert [name for name, _ in calls] == ['make_df_over_f', 'do_cnmf_evaluation', 'save']
        assert calls[0][1] == {'recalc': recalc, 'save': False}
        assert calls[1][1]['recalc'] == recalc

    def test_eval_stage_respects_save_false(self, sess, monkeypatch):
        calls = record_stage_methods(sess, monkeypatch)
        sess.process_stage(S.EVAL, save=False)
        assert calls == [('do_cnmf_evaluation', {'recalc': False, 'save': False})]

    def test_already_reached_only_saves(self, sess, monkeypatch):
        fill_results(sess, S.TRANSPOSE)
        calls = record_stage_methods(sess, monkeypatch)
        sess.process_up_to_stage(S.MCORR)
        assert calls == [('save', {'save_cnmf': False})]

    def test_no_save(self, sess, monkeypatch):
        calls = record_stage_methods(sess, monkeypatch)
        sess.process_up_to_stage(S.CONVERT, save=False)
        assert [name for name, _ in calls] == ['convert_to_tif']

    def test_missing_result_raises_without_saving(self, sess, monkeypatch):
        calls = record_stage_methods(sess, monkeypatch, fail=('do_mcorr_only',))
        with pytest.raises(NoMatchingResultError):
            sess.process_up_to_stage(S.TRANSPOSE, load=True)
        assert [name for name, _ in calls] == ['convert_to_tif', 'do_mcorr_only']

    def test_missing_results_skipped_if_allowed(self, sess, monkeypatch):
        calls = record_stage_methods(sess, monkeypatch, fail=('convert_to_tif', 'concat_and_transpose'))
        with pytest.raises(ExceptionGroup) as exc_info:
            sess.process_up_to_stage(S.TRANSPOSE, load=True, allow_skipping_missing_results=True)
        assert [name for name, _ in calls] == ['convert_to_tif', 'do_mcorr_only', 'concat_and_transpose', 'save']
        assert [str(e) for e in exc_info.value.exceptions] == ['convert_to_tif', 'concat_and_transpose']


class TestResultFileParams:
    def test_matches_after_writing_params(self, sess, tmp_path):
        result = tmp_path / 'result.tif'
        result.touch()
        sess.write_params_for_result_file(result, S.CONVERT)
        assert Path(paths.params_file_for_result(result)).is_file()
        assert sess.result_file_matches_params(result, S.CONVERT)
        assert list(sess.get_nonmatching_params_for_result_file(result, S.CONVERT)) == []

    def test_only_params_up_to_stage_matter(self, sess, tmp_path):
        result = tmp_path / 'result.tif'
        result.touch()
        sess.write_params_for_result_file(result, S.CONVERT)
        sess.update_params({'transposition': {'highpass_cutoff': 0.3}})
        assert sess.result_file_matches_params(result, S.CONVERT)
        sess.update_params({'conversion': {'channel': 1}})
        assert not sess.result_file_matches_params(result, S.CONVERT)
        assert list(sess.get_nonmatching_params_for_result_file(result, S.CONVERT)) == ['conversion.channel']

    def test_missing_result_file(self, sess, tmp_path):
        sess.write_params_for_result_file(tmp_path / 'result.tif', S.CONVERT)
        assert not sess.result_file_matches_params(tmp_path / 'result.tif', S.CONVERT)

    def test_missing_params_file(self, sess, tmp_path):
        result = tmp_path / 'result.tif'
        result.touch()
        assert not sess.result_file_matches_params(result, S.CONVERT)
        with pytest.raises(FileNotFoundError):
            sess.result_file_matches_params(result, S.CONVERT, raise_on_missing_params=True)


def params_file(result_path: str) -> Path:
    return Path(paths.params_file_for_result(result_path))


def mc_of(sess: cma.SessionAnalysis) -> MCResult:
    assert sess.mc_result is not None
    return sess.mc_result


class TestConvertToTif:
    def test_single_plane(self, sess, fake_scanbox: FakeScanbox):
        sess.convert_to_tif(save=False)
        tif = os.path.join(sess.data_dir, 'conversion', '123_004_plane0.tif')
        assert sess.plane_tifs == [tif]
        assert sess.last_valid_stage == S.CONVERT
        (call,) = fake_scanbox.convert_calls
        assert call['filenames'] == sess.sbx_files and call['fileout'] == tif
        assert call['plane'] is None  # whole (single-plane) movie
        assert call['subindices'] == (slice(None),) + sess.crop_slices
        assert call['dtype'] == 'int16'
        assert not {'crop', 'downsample_factor', 'keep_3d', 'to32'} & call.keys()
        assert params_file(tif).is_file()

    def test_each_plane_converted(self, make_sess, fake_scanbox: FakeScanbox):
        fake_scanbox.metadata = fake_metadata(num_planes=2)
        sess = make_sess()
        sess.convert_to_tif(save=False)
        assert [os.path.basename(f) for f in sess.plane_tifs] == ['123_004_plane0.tif', '123_004_plane1.tif']
        assert [(c['fileout'], c['plane']) for c in fake_scanbox.convert_calls] == list(zip(sess.plane_tifs, [0, 1]))

    def test_keep_3d(self, make_sess, fake_scanbox: FakeScanbox):
        fake_scanbox.metadata = fake_metadata(num_planes=2)
        sess = make_sess(param_overrides={'conversion': {'keep_3d': True}})
        sess.convert_to_tif(save=False)
        assert [os.path.basename(f) for f in sess.plane_tifs] == ['123_004.tif']
        assert fake_scanbox.convert_calls[0]['plane'] is None

    def test_downsampling_and_crop_subindices(self, make_sess, fake_scanbox: FakeScanbox):
        sess = make_sess(downsample_factor=3)
        sess.convert_to_tif(crop={'left': 2, 'right': 0, 'top': 1, 'bottom': 1}, save=False)
        assert fake_scanbox.convert_calls[0]['subindices'] == (slice(None, None, 3), slice(1, 29), slice(2, 40))

    def test_kwargs_update_params(self, sess, fake_scanbox: FakeScanbox):
        sess.convert_to_tif(channel=1, save=False)
        assert sess.params.conversion.channel == 1
        assert fake_scanbox.convert_calls[0]['channel'] == 1

    def test_to32_converted_to_dtype(self, sess, fake_scanbox: FakeScanbox):
        sess.update_params({'mcorr_extra': {'use_suite2p': False}})
        sess.convert_to_tif(dtype=None, to32=True, save=False)
        assert fake_scanbox.convert_calls[0]['dtype'] == 'float32'

    def test_saves_session(self, sess):
        sess.convert_to_tif()
        assert os.path.isfile(sess.sess_filename)

    def test_existing_matching_tif_reused(self, sess, fake_scanbox: FakeScanbox):
        sess.convert_to_tif(save=False)
        sess.plane_tifs = None
        sess.convert_to_tif(save=False)
        assert len(fake_scanbox.convert_calls) == 1
        assert sess.plane_tifs is not None

    def test_changed_params_reconverted(self, sess, fake_scanbox: FakeScanbox):
        sess.convert_to_tif(save=False)
        sess.convert_to_tif(channel=1, save=False)
        assert len(fake_scanbox.convert_calls) == 2
        assert sess.result_file_matches_params(sess.plane_tifs[0], S.CONVERT)

    def test_load_false_reconverts(self, sess, fake_scanbox: FakeScanbox):
        sess.convert_to_tif(save=False)
        sess.convert_to_tif(load=False, save=False)
        assert len(fake_scanbox.convert_calls) == 2

    def test_load_true_with_nonmatching_tif_raises(self, sess, fake_scanbox: FakeScanbox):
        sess.convert_to_tif(save=False)
        with pytest.raises(NoMatchingResultError):
            sess.convert_to_tif(channel=1, load=True, save=False)
        assert len(fake_scanbox.convert_calls) == 1

    def test_load_true_without_tif_raises(self, sess, fake_scanbox: FakeScanbox):
        with pytest.raises(NoMatchingResultError):
            sess.convert_to_tif(load=True, save=False)
        assert fake_scanbox.convert_calls == []

    def test_dead_pixels_estimated_for_bidirectional(self, make_sess, fake_scanbox: FakeScanbox, caplog):
        fake_scanbox.metadata = fake_metadata(scanning_mode='bidirectional')
        sess = make_sess()
        with caplog.at_level(logging.WARNING):
            sess.convert_to_tif(save=False)
        assert fake_scanbox.ndead_calls == sess.sbx_files
        assert sess.params.conversion.odd_row_ndead == [3, 3, 3]
        assert fake_scanbox.convert_calls[0]['odd_row_ndead'] == [3, 3, 3]
        assert 'odd_row_offset is set to be estimated automatically' in caplog.text

    def test_dead_pixels_not_estimated_for_unidirectional(self, sess, fake_scanbox: FakeScanbox):
        sess.convert_to_tif(save=False)
        assert fake_scanbox.ndead_calls == []
        assert sess.params.conversion.odd_row_ndead is None


class FakeMotionCorrection:
    """
    Replaces mcorr.motion_correct_file (writes a placeholder mmap in the mcorr dir, numbered per call)
    and mcorr.get_candidate_mcorr_result_files (existing mmaps for the TIF, newest first)
    """
    def __init__(self, monkeypatch):
        self.calls: list[tuple[str, Any]] = []
        monkeypatch.setattr(cma.mcorr, 'motion_correct_file', self.motion_correct_file)
        monkeypatch.setattr(cma.mcorr, 'get_candidate_mcorr_result_files', self.get_candidates)

    @staticmethod
    def mcorr_prefix(tif_path: str) -> str:
        return os.path.join(os.path.dirname(os.path.dirname(tif_path)), 'mcorr', Path(tif_path).stem)

    def motion_correct_file(self, tif_path, params, dview=None) -> PlaneMcorrResult:
        self.calls.append((tif_path, params))
        mmap_path = f'{self.mcorr_prefix(tif_path)}_{len(self.calls):03d}.mmap'
        os.makedirs(os.path.dirname(mmap_path), exist_ok=True)
        Path(mmap_path).touch()
        return PlaneMcorrResult(mmap_path=mmap_path, shifts_rig=np.zeros((2, 5)), shifts_els=None,
                                border_to_0=1, border_asym=BorderSpec.equal(1))

    def get_candidates(self, tif_path, is_piecewise) -> list[str]:
        return sorted(glob.glob(f'{self.mcorr_prefix(tif_path)}_*.mmap'), reverse=True)


@pytest.fixture
def fake_mcorr(monkeypatch) -> FakeMotionCorrection:
    return FakeMotionCorrection(monkeypatch)


@pytest.fixture
def converted(make_sess, fake_scanbox: FakeScanbox) -> cma.SessionAnalysis:
    """Two-plane session with plane TIFs"""
    fake_scanbox.metadata = fake_metadata(num_planes=2)
    sess = make_sess()
    sess.convert_to_tif(save=False)
    return sess


class TestDoMcorrOnly:
    def test_each_plane_corrected(self, converted, fake_mcorr):
        converted.do_mcorr_only(save=False)
        assert [tif for tif, _ in fake_mcorr.calls] == converted.plane_tifs
        mc = converted.mc_result
        assert mc is not None
        assert [os.path.basename(f) for f in mc.mmap_files] == ['123_004_plane0_001.mmap', '123_004_plane1_002.mmap']
        assert mc.dims == converted.plane_size
        assert mc.motion_params == converted.params.motion
        assert mc.suite2p_reg_params == converted.params.suite2p_register  # defaults use suite2p
        assert all(res is not None for res in mc._loaded_results)
        assert all(params_file(f).is_file() for f in mc.mmap_files)
        assert converted.last_valid_stage == S.MCORR

    def test_no_suite2p_params_without_suite2p(self, converted, fake_mcorr):
        converted.update_params({'mcorr_extra': {'use_suite2p': False}})
        converted.do_mcorr_only(save=False)
        assert mc_of(converted).suite2p_reg_params is None

    def test_matching_results_reused(self, converted, fake_mcorr):
        converted.do_mcorr_only(save=False)
        first_files = mc_of(converted).mmap_files
        converted.mc_result = None
        converted.do_mcorr_only(save=False)
        assert len(fake_mcorr.calls) == 2
        assert mc_of(converted).mmap_files == first_files
        assert mc_of(converted)._loaded_results == [None, None]  # loaded lazily from disk

    def test_load_false_recomputes(self, converted, fake_mcorr):
        converted.do_mcorr_only(save=False)
        converted.do_mcorr_only(load=False, save=False)
        assert len(fake_mcorr.calls) == 4

    def test_changed_params_recomputed_or_raise(self, converted, fake_mcorr):
        converted.do_mcorr_only(save=False)
        converted.update_params({'suite2p_register': {'nimg_init': 100}})
        with pytest.raises(NoMatchingResultError):
            converted.do_mcorr_only(load=True, save=False)
        converted.do_mcorr_only(save=False)
        assert len(fake_mcorr.calls) == 4
        assert [os.path.basename(f) for f in mc_of(converted).mmap_files] == [
            '123_004_plane0_003.mmap', '123_004_plane1_004.mmap']

    def test_newest_matching_result_used(self, converted, fake_mcorr):
        converted.do_mcorr_only(save=False)
        converted.do_mcorr_only(load=False, save=False)
        converted.do_mcorr_only(load=True, save=False)
        assert [os.path.basename(f) for f in mc_of(converted).mmap_files] == [
            '123_004_plane0_003.mmap', '123_004_plane1_004.mmap']

    def test_load_without_tifs(self, converted, fake_mcorr):
        """Results can be loaded even if the TIFs are gone (e.g. when selecting an old CNMF run)"""
        converted.do_mcorr_only(save=False)
        converted.plane_tifs = None
        converted.mc_result = None
        converted.do_mcorr_only(load=True, save=False)
        assert converted.mc_result is not None and len(fake_mcorr.calls) == 2

    def test_computing_requires_tifs(self, converted, fake_mcorr):
        converted.plane_tifs = None
        with pytest.raises(RuntimeError, match='Must convert'):
            converted.do_mcorr_only(save=False)

    def test_adjusted_indices_used_for_running_only(self, converted, fake_mcorr):
        """With indices_exclude_fringe, dead pixels are excluded when running, but params files keep the original indices"""
        converted.update_params({'mcorr_extra': {'indices_exclude_fringe': True}, 'conversion': {'odd_row_ndead': [4, 4, 4]}})
        converted.plane_tifs = [converted.get_tif_file_path(k) for k in range(2)]  # (the ndead change invalidated them)
        converted.do_mcorr_only(save=False)
        run_params = fake_mcorr.calls[0][1]
        assert run_params.motion.indices[1].start == 4
        motion_params = mc_of(converted).motion_params
        assert motion_params is not None and motion_params.indices[1].start == 4
        assert converted.params.motion.indices[1].start is None
        assert converted.result_file_matches_params(mc_of(converted).mmap_files[0], S.MCORR)

    def test_saves_session(self, converted, fake_mcorr):
        converted.do_mcorr_only()
        assert os.path.isfile(converted.sess_filename)


def record_on(sess, monkeypatch, *names) -> list[tuple[str, dict]]:
    calls: list[tuple[str, dict]] = []
    for name in names:
        monkeypatch.setattr(sess, name, lambda name=name, **kwargs: calls.append((name, kwargs)))
    return calls


class TestDoMotionCorrection:
    def test_runs_mcorr_if_missing(self, sess, monkeypatch):
        calls = record_on(sess, monkeypatch, 'do_mcorr_only', 'concat_and_transpose')
        sess.do_motion_correction(save=False)
        assert calls == [('do_mcorr_only', {'load': None, 'save': False}),
                         ('concat_and_transpose', {'load': None, 'save': False})]

    def test_existing_mcorr_kept(self, sess, monkeypatch):
        fill_results(sess, S.MCORR)
        calls = record_on(sess, monkeypatch, 'do_mcorr_only', 'concat_and_transpose')
        sess.do_motion_correction(load=True)
        assert calls == [('concat_and_transpose', {'load': True, 'save': True})]

    def test_load_false_redoes_mcorr(self, sess, monkeypatch):
        fill_results(sess, S.MCORR)
        calls = record_on(sess, monkeypatch, 'do_mcorr_only', 'concat_and_transpose')
        sess.do_motion_correction(load=False)
        assert [name for name, _ in calls] == ['do_mcorr_only', 'concat_and_transpose']


class TestConcatAndTranspose:
    def test_requires_mcorr(self, sess):
        with pytest.raises(RuntimeError):
            sess.concat_and_transpose()

    @pytest.mark.parametrize('load', [None, True, False])
    def test_sets_transposed_file(self, make_sess, monkeypatch, load):
        sess = make_sess(downsample_factor=2)
        fill_results(sess, S.MCORR)
        calls = []

        def fake_transpose(mc_result, params, fr, metadata, dview=None, load=None):
            calls.append({'mc_result': mc_result, 'params': params, 'fr': fr, 'metadata': metadata, 'load': load})
            return 'transposed.mmap'
        monkeypatch.setattr(cma.mcorr, 'do_or_load_transpose', fake_transpose)
        sess.concat_and_transpose(load=load, save=False)
        assert sess.mmap_file_transposed == 'transposed.mmap'
        (call,) = calls
        assert call['mc_result'] is sess.mc_result and call['params'] is sess.params
        assert call['fr'] == sess.sample_rate == sess.metadata['frame_rate'] / 2
        assert call['load'] is load


def plane_result(path: str, shifts=0.) -> PlaneMcorrResult:
    return PlaneMcorrResult(mmap_path=path, shifts_rig=np.full((2, 5), shifts), shifts_els=None,
                            border_to_0=0, border_asym=BorderSpec.equal(0))


def other_channel_result(sess: cma.SessionAnalysis, suite2p=False, shifts=0.) -> MCResult:
    """Rigid motion correction result of another recording with the same planes"""
    files = [os.path.join(sess.data_dir, 'other', f'other_plane{k}.mmap') for k in range(sess.metadata['num_planes'])]
    return MCResult(mmap_files=tuple(files), dims=sess.plane_size, motion_params=sess.params.motion.replace(max_shifts=(5, 5)),
                    suite2p_reg_params=cmp.Suite2pRegistrationParams() if suite2p else None,
                    _loaded_results=[plane_result(f, shifts) for f in files])


class FakeApplyShifts:
    """Replaces the mcorr functions that apply existing shifts to a TIF (output: <tif stem>_applied.mmap)"""
    def __init__(self, monkeypatch):
        self.calls: list[tuple[str, str]] = []
        monkeypatch.setattr(cma.mcorr, 'apply_mcorr_to_file_suite2p', self.apply_suite2p)
        monkeypatch.setattr(cma.mcorr, 'apply_mcorr_to_file_caiman', self.apply_caiman)
        monkeypatch.setattr(MCResult, 'get_mcorr_object', lambda mc_self, plane: f'mcorr_obj{plane}')

    def output(self, tif_path) -> Path:
        return Path(tif_path).parent / f'{Path(tif_path).stem}_applied.mmap'

    def apply_suite2p(self, tif_path, plane_result, motion_params, reg_params) -> Path:
        self.calls.append(('suite2p', tif_path))
        return self.output(tif_path)

    def apply_caiman(self, tif_path, mcorr_obj) -> Path:
        self.calls.append(('caiman', tif_path))
        return self.output(tif_path)


@pytest.fixture
def fake_apply(monkeypatch) -> FakeApplyShifts:
    return FakeApplyShifts(monkeypatch)


class TestApplyMotionCorrection:
    def test_requires_tifs(self, sess):
        with pytest.raises(RuntimeError, match='convert'):
            sess.apply_motion_correction(mc_result_for(sess))

    def test_plane_count_must_match(self, converted):
        mc = other_channel_result(converted)
        mc = MCResult(mmap_files=mc.mmap_files[:1], dims=mc.dims, motion_params=mc.motion_params)
        with pytest.raises(RuntimeError, match='Number of planes'):
            converted.apply_motion_correction(mc)

    def test_requires_motion_params_and_dims(self, converted):
        with pytest.raises(RuntimeError, match='motion parameters and dims'):
            converted.apply_motion_correction(MCResult(mmap_files=('a.mmap', 'b.mmap')))

    def test_caiman_shifts_applied(self, converted, fake_apply, monkeypatch):
        mc = other_channel_result(converted)
        converted.apply_motion_correction(mc, load=False, save=False, use_suite2p=False)
        assert fake_apply.calls == [('caiman', tif) for tif in converted.plane_tifs]
        new_mc = converted.mc_result
        assert new_mc is not None
        assert new_mc.mmap_files == tuple(str(fake_apply.output(tif)) for tif in converted.plane_tifs)
        assert new_mc.motion_params == mc.motion_params
        assert mc.motion_params is not None and converted.params.motion.max_shifts == mc.motion_params.max_shifts
        assert not converted.params.mcorr_extra.use_suite2p
        assert all(params_file(f).is_file() for f in new_mc.mmap_files)

    def test_suite2p_used_by_default(self, converted, fake_apply):
        converted.apply_motion_correction(other_channel_result(converted), load=False, save=False)
        assert [kind for kind, _ in fake_apply.calls] == ['suite2p', 'suite2p']

    def test_suite2p_result_applied(self, converted, fake_apply):
        mc = other_channel_result(converted, suite2p=True)
        converted.apply_motion_correction(mc, load=False, save=False)
        assert converted.params.mcorr_extra.use_suite2p
        assert converted.mc_result is not None and converted.mc_result.suite2p_reg_params == mc.suite2p_reg_params

    def fake_loaded_mcorr(self, sess, monkeypatch, shifts: float):
        """do_motion_correction(load=True) 'finds' existing results with the given (constant) shifts"""
        def load(load=None, save=True):
            assert load is True
            sess.mc_result = other_channel_result(sess, shifts=shifts)
        monkeypatch.setattr(sess, 'do_motion_correction', load)

    def test_existing_results_with_same_shifts_kept(self, converted, fake_apply, monkeypatch):
        self.fake_loaded_mcorr(converted, monkeypatch, shifts=0.)
        converted.apply_motion_correction(other_channel_result(converted), save=False, use_suite2p=False)
        assert fake_apply.calls == []
        assert converted.mc_result is not None

    def test_existing_results_with_other_shifts_reapplied(self, converted, fake_apply, monkeypatch):
        self.fake_loaded_mcorr(converted, monkeypatch, shifts=1.)
        converted.apply_motion_correction(other_channel_result(converted), save=False, use_suite2p=False)
        assert len(fake_apply.calls) == 2

    def test_load_true_with_other_shifts_raises(self, converted, fake_apply, monkeypatch):
        self.fake_loaded_mcorr(converted, monkeypatch, shifts=1.)
        with pytest.raises(NoMatchingResultError):
            converted.apply_motion_correction(other_channel_result(converted), load=True, save=False, use_suite2p=False)
        assert fake_apply.calls == []
