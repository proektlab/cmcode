"""
Tests for the CNMF part of SessionAnalysis: the mesmerize batch of CNMF runs (finding, selecting and diffing runs),
loading matching runs in start_cnmf_with_mescore/do_cnmf, post-processing (merging, dF/F, evaluation) and evaluate_cnmf.

Batches are real mesmerize batch files with fake runs (caiman_analysis_helpers.write_batch); CNMF results are fakes
with only the fields SessionAnalysis uses. Starting actual CNMF runs through mesmerize is not tested here.
"""
import asyncio
import inspect
import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Optional

import numpy as np
import pandas as pd
import pytest

from cmcode import caiman_analysis as cma, caiman_params as cmp
from cmcode.caiman_params import AnalysisStage
from cmcode.util import paths
from cmcode.util.image import BorderSpec
from cmcode.util.types import NoBatchFileError, NoMatchingResultError
from tests.unit.caiman_analysis_helpers import (
    FakeScanbox, batch_path_for, fake_cnmf_fit, fake_metadata, fill_results, fit_path, write_batch)
from tests.unit.caiman_params_helpers import changed

S = AnalysisStage


# all paths are under a temporary root data dir, and no real cluster is started
pytestmark = pytest.mark.usefixtures('root_data_dir', 'no_root_mappings', 'fake_cluster')


def write_run_params(sess: cma.SessionAnalysis, uuid: str, params: Optional[cmp.SessionAnalysisParams] = None,
                     stage: Optional[AnalysisStage] = None):
    """Write the params JSON for a run's CNMF result (default: the session's current params)"""
    params = sess.params if params is None else params
    params.write_params(paths.params_file_for_result(fit_path(sess.data_dir, uuid)), stage=stage)


class TestGetGridsearchResults:
    def test_missing_batch(self, sess):
        with pytest.raises(NoBatchFileError):
            sess.get_gridsearch_results()
        assert len(sess.get_gridsearch_results(allow_create=True)) == 0
        assert batch_path_for(sess.data_dir).is_file()

    def test_tagged_session_has_own_batch(self, make_sess):
        sess = make_sess(tag='ds2')
        write_batch(sess.data_dir, {'untagged': True})
        write_batch(sess.data_dir, {'tagged': True}, tag='ds2')
        assert list(sess.get_gridsearch_results().uuid) == ['tagged']

    def test_old_input_movie_path_made_relative_to_raw_data_root(self, sess, root_data_dir, monkeypatch):
        """Input paths saved relative to the data dir (from before batches moved to cnmf/) are fixed and saved"""
        monkeypatch.setattr(cma.mc.batch_utils, 'PARENT_DATA_PATH', root_data_dir.resolve())
        os.makedirs(os.path.join(sess.data_dir, 'mcorr'))
        Path(sess.data_dir, 'mcorr', 'movie.mmap').touch()
        write_batch(sess.data_dir, {'u1': True}, input_movie_path='mcorr/movie.mmap')

        expected = 'processed/learning_ppc/123/mcorr/movie.mmap'
        assert list(sess.get_gridsearch_results().input_movie_path) == [expected]
        assert list(pd.read_pickle(batch_path_for(sess.data_dir)).input_movie_path) == [expected]

    def test_other_input_movie_paths_unchanged(self, sess):
        write_batch(sess.data_dir, {'u1': True}, input_movie_path='processed/learning_ppc/123/mcorr/movie.mmap')
        assert list(sess.get_gridsearch_results().input_movie_path) == ['processed/learning_ppc/123/mcorr/movie.mmap']


class TestSelectedRun:
    def test_nothing_selected(self, sess):
        write_batch(sess.data_dir, {'u1': True})
        assert sess.get_selected_index() is None and sess.get_selected_uuid() is None

    def test_no_batch_file(self, sess):
        sess.cnmf_fit_filename = fit_path(sess.data_dir, 'u1')
        assert sess.get_selected_index() is None

    def test_found_by_result_filename(self, sess):
        write_batch(sess.data_dir, {'u1': True, 'unfinished': False, 'u2': True})
        sess.cnmf_fit_filename = fit_path(sess.data_dir, 'u2')
        assert sess.get_selected_index() == 2
        assert sess.get_selected_uuid() == 'u2'

    def test_fit_not_in_batch(self, sess):
        write_batch(sess.data_dir, {'u1': True})
        sess.cnmf_fit_filename = fit_path(sess.data_dir, 'deleted')
        assert sess.get_selected_uuid() is None

    def test_setting_other_uuid_unselects_fit(self, sess):
        write_batch(sess.data_dir, {'u1': True, 'u2': True})
        sess.cnmf_fit_filename = fit_path(sess.data_dir, 'u1')
        sess.cnmf_uuid = 'u1'
        assert sess.cnmf_fit_filename is not None
        sess.cnmf_uuid = 'u2'
        assert sess.cnmf_fit_filename is None
        assert sess.cnmf_uuid == 'u2'


class TestStartCnmfLoading:
    """start_cnmf_with_mescore with load != False first looks for a finished run with matching params"""
    def test_matching_run_returned(self, sess):
        fill_results(sess, S.TRANSPOSE)
        write_batch(sess.data_dir, {'u1': True, 'u2': True})
        # this is what is saved before a run starts (merging and eval differ, but they are fixed in post-processing)
        write_run_params(sess, 'u2', sess.params.copy_with_mesmerize_run_differences())
        uuid, proc = sess.start_cnmf_with_mescore()
        assert uuid == 'u2'
        assert isinstance(proc, cma.DummyProcess)
        assert len(sess.get_gridsearch_results()) == 2  # no run added

    def test_runs_with_other_cnmf_params_not_used(self, sess):
        write_batch(sess.data_dir, {'u1': True})
        write_run_params(sess, 'u1', changed(sess.params, {'cnmf_extra': {'seed_params': {'norm_medw': 31}}}, sess.metadata))
        # nothing to load, so it tries to start a run, which needs motion correction results
        with pytest.raises(RuntimeError, match='No MC results'):
            sess.start_cnmf_with_mescore()

    def test_load_true_without_match_raises_no_matching_result(self, sess):
        write_batch(sess.data_dir, {'u1': True})
        with pytest.raises(NoMatchingResultError):
            sess.start_cnmf_with_mescore(load=True)

    def test_load_false_needs_transposed_movie(self, sess):
        fill_results(sess, S.MCORR)
        with pytest.raises(RuntimeError, match='No transposed data file'):
            sess.start_cnmf_with_mescore(load=False)


class TestDoCnmf:
    @pytest.fixture
    def calls(self, sess, monkeypatch) -> list[tuple[str, dict]]:
        calls: list[tuple[str, dict]] = []

        def start(**kwargs):
            calls.append(('start', kwargs))
            return 'u1', cma.DummyProcess()
        monkeypatch.setattr(sess, 'start_cnmf_with_mescore', start)
        monkeypatch.setattr(sess, 'do_cnmf_postprocessing', lambda **kwargs: calls.append(('post', kwargs)))
        write_batch(sess.data_dir, {'u1': True})
        return calls

    def test_runs_locally_and_postprocesses(self, sess, calls):
        sess.do_cnmf(load=True, save=False)
        assert calls == [('start', {'load': True, 'backend': 'local', 'wait': True}),
                         ('post', {'load': True, 'save': False})]
        assert sess.cnmf_uuid == 'u1'

    def test_without_postprocessing(self, sess, calls):
        sess.do_cnmf(do_postprocessing=False)
        assert [name for name, _ in calls] == ['start']
        assert sess._cnmf_uuid == 'u1'


@pytest.fixture
def fake_load_fit(monkeypatch) -> SimpleNamespace:
    """Replaces cnmf_ext.load_CNMFExt; set .fit to what it should return. Records loaded filenames."""
    fake = SimpleNamespace(fit=fake_cnmf_fit(), calls=[])

    def load(filename, dview=None, quiet=True):
        fake.calls.append(str(filename))
        return fake.fit
    monkeypatch.setattr(cma.cnmf_ext, 'load_CNMFExt', load)
    return fake


class TestSelectCnmfRun:
    @pytest.fixture
    def transposed(self, sess) -> cma.SessionAnalysis:
        fill_results(sess, S.TRANSPOSE)
        write_batch(sess.data_dir, {'u1': True, 'u2': True, 'unfinished': False})
        return sess

    def test_uuid_and_index_raises(self, transposed):
        with pytest.raises(ValueError):
            transposed.select_cnmf_run('u1', index=0)

    def test_unfinished_run_raises(self, transposed):
        with pytest.raises(RuntimeError, match='not completed'):
            transposed.select_cnmf_run('unfinished')

    @pytest.mark.parametrize('by', ['uuid', 'index'])
    def test_selects_run_with_its_params(self, transposed, fake_load_fit, by):
        saved = changed(transposed.params, {'quality': {'min_SNR': 4.}}, transposed.metadata)
        write_run_params(transposed, 'u2', saved)
        uuid = transposed.select_cnmf_run('u2') if by == 'uuid' else transposed.select_cnmf_run(index=1)
        assert uuid == 'u2'
        assert transposed.cnmf_fit_filename == str(fit_path(transposed.data_dir, 'u2'))
        assert fake_load_fit.calls == [transposed.cnmf_fit_filename]
        assert transposed.cnmf_fit is fake_load_fit.fit
        assert transposed.params.quality.min_SNR == 4.
        assert transposed.cnmf_uuid == 'u2' and transposed.get_selected_uuid() == 'u2'
        assert transposed.last_valid_stage == S.FINAL
        assert os.path.isfile(transposed.sess_filename)

    def test_already_selected_not_reloaded(self, transposed, fake_load_fit):
        write_run_params(transposed, 'u1')
        transposed.select_cnmf_run('u1', save=False)
        transposed.select_cnmf_run('u1', force_reload=False)
        assert len(fake_load_fit.calls) == 1

    def test_enforce_matches_to_cnmf(self, transposed, fake_load_fit):
        orig_params = transposed.params
        write_run_params(transposed, 'u1', changed(orig_params, {'transposition': {'highpass_cutoff': 0.3}}, transposed.metadata))
        with pytest.raises(NoMatchingResultError):
            transposed.select_cnmf_run('u1', enforce_matches_to_cnmf=True)
        assert transposed.params is orig_params and transposed.cnmf_fit_filename is None

    @pytest.mark.parametrize('allow_rerunning_prereqs, load', [(False, True), (True, None)])
    def test_prerequisites_reloaded_for_run_params(self, transposed, fake_load_fit, monkeypatch, allow_rerunning_prereqs, load):
        """Results that don't match the run's params are invalidated and reloaded (or recomputed if allowed)"""
        write_run_params(transposed, 'u1', changed(transposed.params, {'transposition': {'highpass_cutoff': 0.3}}, transposed.metadata))
        transpose_calls = []
        monkeypatch.setattr(transposed, 'concat_and_transpose', lambda **kwargs: transpose_calls.append(kwargs))
        transposed.select_cnmf_run('u1', save=False, allow_rerunning_prereqs=allow_rerunning_prereqs)
        assert transpose_calls == [{'load': load, 'save': False}]
        assert transposed.highpass_cutoff == 0.3
        assert transposed.cnmf_fit_filename is not None

    def test_missing_prerequisites_still_selected(self, transposed, fake_load_fit, monkeypatch, caplog):
        write_run_params(transposed, 'u1', changed(transposed.params, {'transposition': {'highpass_cutoff': 0.3}}, transposed.metadata))

        def no_result(**kwargs):
            raise NoMatchingResultError('no transposed file')
        monkeypatch.setattr(transposed, 'concat_and_transpose', no_result)
        assert transposed.select_cnmf_run('u1', save=False) == 'u1'
        assert transposed.mmap_file_transposed is None and transposed.cnmf_fit_filename is not None
        assert 'Cannot load all prerequisite results' in caplog.text

    def test_without_params_file_uses_cnmf_file_params(self, transposed, fake_load_fit, monkeypatch):
        calls = []
        monkeypatch.setattr(transposed, 'update_params', calls.append)
        transposed.select_cnmf_run('u1', save=False)
        assert calls == [str(fit_path(transposed.data_dir, 'u1'))]

    def test_select_successful_run(self, sess, fake_load_fit):
        fill_results(sess, S.TRANSPOSE)
        write_batch(sess.data_dir, {'u1': True, 'unfinished': False})
        write_run_params(sess, 'u1')
        assert sess.select_successful_run() == 'u1'

    def test_select_successful_run_ambiguous(self, sess):
        write_batch(sess.data_dir, {'u1': True, 'u2': True})
        assert sess.select_successful_run() is None


class TestGridsearchDiffs:
    def test_params_differing_from_current(self, sess):
        write_batch(sess.data_dir, {'u1': True, 'u2': True})
        write_run_params(sess, 'u1')
        write_run_params(sess, 'u2', changed(sess.params, {'transposition': {'highpass_cutoff': 0.3}}, sess.metadata))
        diffs = sess.get_gridsearch_diffs()
        assert list(diffs.columns) == ['transposition.highpass_cutoff', 'uuid']
        assert list(diffs['transposition.highpass_cutoff']) == [sess.highpass_cutoff, 0.3]
        assert list(diffs.uuid) == ['u1', 'u2']

    def test_quality_params_included(self, sess):
        write_batch(sess.data_dir, {'u1': True})
        write_run_params(sess, 'u1', changed(sess.params, {'quality': {'min_SNR': 4.}}, sess.metadata))
        assert list(sess.get_gridsearch_diffs().columns) == ['quality.min_SNR', 'uuid']


class PostprocEnv:
    """
    do_cnmf_postprocessing with select_cnmf_run faked (it 'loads' self.run_params and a fake fit) and the
    individual post-processing steps recorded. merge_result is what do_crossplane_merging returns.
    """
    def __init__(self, sess: cma.SessionAnalysis, monkeypatch):
        fill_results(sess, S.CNMF, uuid='u1')
        self.sess = sess
        self.target = sess.params
        self.run_params = sess.params
        self.fit = fake_cnmf_fit()
        self.fit.estimates.interpolate_t = lambda factor, frames: self.calls.append(('interpolate', factor, list(frames)))
        self.merge_result: Any = 0
        self.calls: list[tuple] = []
        monkeypatch.setattr(sess, 'select_cnmf_run', self.select)
        monkeypatch.setattr(sess, 'do_crossplane_merging', self.merge)
        monkeypatch.setattr(sess, 'make_df_over_f', lambda **kwargs: self.calls.append(('dff', kwargs, self.fit.estimates.F_dff)))
        monkeypatch.setattr(sess, 'do_cnmf_evaluation', lambda **kwargs: self.calls.append(('eval', kwargs)))
        monkeypatch.setattr(sess, 'save', lambda **kwargs: self.calls.append(('save', kwargs)))

    def select(self, **kwargs):
        self.calls.append(('select', kwargs))
        self.sess.params = self.run_params
        self.sess.cnmf_fit_filename = fit_path(self.sess.data_dir, 'u1')
        self.sess._cnmf_fit = self.fit

    def merge(self, save=True):
        self.calls.append(('merge', {'save': save}))
        if isinstance(self.merge_result, Exception):
            raise self.merge_result
        return self.merge_result

    def names(self) -> list[str]:
        return [call[0] for call in self.calls]


@pytest.fixture
def post(sess, monkeypatch) -> PostprocEnv:
    return PostprocEnv(sess, monkeypatch)


class TestDoCnmfPostprocessing:
    def test_matching_run_only_fills_dff(self, post):
        post.sess.do_cnmf_postprocessing()
        assert post.calls[0] == ('select', {'quiet': True, 'force_reload': True, 'enforce_matches_to_cnmf': True, 'save': False})
        assert post.names() == ['select', 'dff', 'save']
        assert post.calls[1][1] == {'recalc': False, 'save': False}
        assert post.calls[2][1] == {'save_cnmf': True}
        assert post.sess.params is post.target

    @pytest.mark.parametrize('n_merged', [0, 2])
    def test_new_mesmerize_run_merged_and_evaluated(self, post, n_merged):
        """A fresh run has no crossplane merging and 'normal' SNR evaluation; both are redone for the target params"""
        post.run_params = post.target.copy_with_mesmerize_run_differences()
        post.merge_result = n_merged
        post.sess.do_cnmf_postprocessing()
        assert post.names() == ['select', 'merge', 'dff', 'eval', 'save']
        assert post.calls[1][1] == {'save': False}
        assert post.calls[3][1] == {'recalc': True, 'save': False}
        assert post.sess.params is post.target

    def test_merge_triggers_eval(self, post):
        post.run_params = changed(post.target, {'cnmf_post': {'crossplane_merge_thr': None}}, post.sess.metadata)
        post.merge_result = 0
        post.sess.do_cnmf_postprocessing()
        assert post.names() == ['select', 'merge', 'dff', 'save']
        post.calls.clear()
        post.merge_result = 1
        post.sess.do_cnmf_postprocessing()
        assert post.names() == ['select', 'merge', 'dff', 'eval', 'save']

    def test_eval_difference_only_reevaluates(self, post):
        post.run_params = changed(post.target, {'eval_extra': {'snr_type': 'normal'}}, post.sess.metadata)
        post.sess.do_cnmf_postprocessing()
        assert post.names() == ['select', 'dff', 'eval', 'save']

    def test_load_false_redoes_everything(self, post):
        post.sess.do_cnmf_postprocessing(load=False)
        assert post.names() == ['select', 'merge', 'dff', 'eval', 'save']
        assert post.calls[2][1]['recalc'] is True

    def test_load_true_with_matching_run_just_saves(self, post):
        post.sess.do_cnmf_postprocessing(load=True)
        assert post.names() == ['select', 'save']

    def test_load_true_with_differences_raises(self, post):
        post.run_params = post.target.copy_with_mesmerize_run_differences()
        with pytest.raises(NoMatchingResultError):
            post.sess.do_cnmf_postprocessing(load=True)
        assert post.sess.cnmf_fit_filename is None
        assert post.sess.params is post.target

    def test_unfixable_difference_raises(self, post):
        post.run_params = changed(post.target, {'transposition': {'highpass_cutoff': 0.3}}, post.sess.metadata)
        with pytest.raises(RuntimeError, match='cannot be satisfied'):
            post.sess.do_cnmf_postprocessing()
        assert post.sess.cnmf_fit_filename is None

    def test_dff_difference_recomputes_dff(self, post):
        post.run_params = changed(post.target, {'dff': {'baseline_window': 100}}, post.sess.metadata)
        post.sess.do_cnmf_postprocessing()
        (dff_call,) = [call for call in post.calls if call[0] == 'dff']
        assert dff_call[1]['recalc'] is True or dff_call[2] is None  # recomputed, or invalidated before filling

    def test_merge_failure_unselects_run(self, post):
        post.run_params = post.target.copy_with_mesmerize_run_differences()
        post.merge_result = ValueError('merge failed')
        with pytest.raises(RuntimeError, match='Post-processing failed'):
            post.sess.do_cnmf_postprocessing()
        assert post.sess.cnmf_fit_filename is None

    def test_downsampled_session_interpolated(self, make_sess, monkeypatch, fake_scanbox: FakeScanbox):
        fake_scanbox.frames = {'123_004_001': 12}
        post = PostprocEnv(make_sess(downsample_factor=2), monkeypatch)
        post.sess.do_cnmf_postprocessing()
        assert post.calls[1] == ('interpolate', 2, [10, 12, 10])


class FakeEstimates(SimpleNamespace):
    """Estimates with recording dF/F and merge methods"""
    def __init__(self, **fields):
        super().__init__(calls=[], **fields)

    def fill_dff_raw(self, dff_params):
        self.calls.append(('raw', dff_params))
        self.F_dff = 'raw'

    def fill_dff_denoised(self, dff_params):
        self.calls.append(('denoised', dff_params))
        self.F_dff_denoised = 'denoised'

    def manual_merge(self, groups, params, dff_params, tot_corrs):
        self.calls.append(('merge', groups, params, dff_params, tot_corrs))


def set_fit(sess: cma.SessionAnalysis, est: FakeEstimates, **fit_fields) -> Any:
    fit = SimpleNamespace(estimates=est, **fit_fields)
    sess.cnmf_fit_filename = 'fit.hdf5'
    sess._cnmf_fit = fit  # type: ignore
    return fit


class TestMakeDfOverF:
    def test_requires_fit(self, sess):
        with pytest.raises(RuntimeError):
            sess.make_df_over_f()

    def test_fills_missing(self, sess, monkeypatch):
        est = FakeEstimates(F_dff=None, F_dff_denoised='old')
        set_fit(sess, est)
        saves = []
        monkeypatch.setattr(sess, 'save', lambda **kwargs: saves.append(kwargs))
        sess.make_df_over_f()
        assert est.calls == [('raw', sess.params.dff)]
        assert est.F_dff_denoised == 'old'
        assert saves == [{'save_cnmf': True, 'save_analysis': False}]

    def test_recalc(self, sess):
        est = FakeEstimates(F_dff='old', F_dff_denoised='old')
        set_fit(sess, est)
        sess.make_df_over_f(recalc=True, save=False)
        assert [kind for kind, _ in est.calls] == ['raw', 'denoised']


class TestDoCnmfEvaluation:
    @pytest.fixture
    def evaluated(self, sess, monkeypatch) -> SimpleNamespace:
        """
        Session with an evaluated fit whose params file matches the current params; evaluate_cnmf is recorded
        (the fake mcorr result has no info files to read borders from, so get_borders is stubbed)
        """
        fit = fill_results(sess, S.EVAL)
        write_run_params(sess, 'run1', stage=S.EVAL)
        env = SimpleNamespace(sess=sess, fit=fit, eval_calls=[], saves=[], borders=[BorderSpec.equal(2)])
        monkeypatch.setattr(cma, 'evaluate_cnmf', lambda *args, **kwargs: env.eval_calls.append((args, kwargs)))
        monkeypatch.setattr(sess, 'get_borders', lambda: env.borders)
        monkeypatch.setattr(sess, 'save', lambda **kwargs: env.saves.append(kwargs))
        return env

    def test_requires_transposed_movie_and_fit(self, sess):
        fill_results(sess, S.CNMF)
        with pytest.raises(RuntimeError, match='CNMF fit not found'):
            sess.do_cnmf_evaluation()
        sess.mmap_file_transposed = None
        with pytest.raises(RuntimeError, match='input file'):
            sess.do_cnmf_evaluation()

    def test_skipped_if_eval_params_unchanged(self, evaluated):
        evaluated.sess.do_cnmf_evaluation()
        assert evaluated.eval_calls == [] and evaluated.saves == []

    def test_invalidated_eval_reloaded_from_file(self, evaluated, monkeypatch):
        evaluated.sess.invalidate_from_stage(S.EVAL)
        reloaded = fake_cnmf_fit()
        monkeypatch.setattr(cma, 'load_cnmf', lambda filename, quiet=True: reloaded)
        evaluated.sess.do_cnmf_evaluation()
        assert evaluated.eval_calls == []
        assert evaluated.sess.cnmf_fit is reloaded

    def test_changed_quality_params_reevaluated(self, evaluated):
        """Changing quality params invalidates the evaluation, which then reruns with the new params"""
        sess = evaluated.sess
        sess.update_params({'quality': {'min_SNR': 4.}})
        assert sess.last_valid_stage == S.DFF
        sess.do_cnmf_evaluation(save=False)
        ((args, kwargs),) = evaluated.eval_calls
        assert args == (evaluated.fit, sess.mmap_file_transposed)
        assert kwargs['snr_type'] == sess.snr_type and kwargs['recalc'] is False
        assert kwargs['new_quality_params']['min_SNR'] == 4.
        assert kwargs['borders'] is evaluated.borders  # motion correction borders, for rejecting ROIs at the edges
        assert evaluated.saves == [{'save_cnmf': False, 'save_analysis': False}]

    def test_recalc_always_evaluates(self, evaluated):
        evaluated.sess.do_cnmf_evaluation(recalc=True)
        assert evaluated.eval_calls[0][1]['recalc'] is True
        assert evaluated.saves == [{'save_cnmf': True, 'save_analysis': False}]


class TestCrossplaneMerging:
    @pytest.fixture
    def merge_env(self, sess, monkeypatch) -> SimpleNamespace:
        """Session with a fake fit; get_ROIs_to_merge_crossplane returns env.groups"""
        est = FakeEstimates(C=np.zeros((4, 10)), crossplane_merge_thr_used=None, have_post_merged_within_planes=False,
                            dilation_used=0, sigma_used=0.)
        fit = set_fit(sess, est, params='cnmf params')
        env = SimpleNamespace(sess=sess, est=est, fit=fit, groups=[np.array([0, 1])], roi_calls=[], saves=[])

        def get_rois(**kwargs):
            env.roi_calls.append(kwargs)
            return env.groups, np.full(len(env.groups), 0.9)
        monkeypatch.setattr(sess, 'get_ROIs_to_merge_crossplane', get_rois)
        monkeypatch.setattr(sess, 'save', lambda **kwargs: env.saves.append(kwargs))
        return env

    def test_merges_and_records_settings(self, merge_env):
        sess, est = merge_env.sess, merge_env.est
        post = sess.params.cnmf_post
        assert sess.do_crossplane_merging() == 1
        sigma = post.post_merge_sigma_s * sess.sample_rate
        assert merge_env.roi_calls == [{'thr': post.crossplane_merge_thr, 'dilation': post.post_merge_dilation,
                                        'include_within_planes': post.post_merge_within_planes, 'smooth_sigma': sigma}]
        (merge_call,) = est.calls
        assert merge_call[1] == merge_env.groups and merge_call[2] == 'cnmf params' and merge_call[3] == sess.params.dff
        assert (est.crossplane_merge_thr_used, est.dilation_used, est.sigma_used) == (
            post.crossplane_merge_thr, post.post_merge_dilation, sigma)
        assert est.have_post_merged_within_planes == post.post_merge_within_planes
        assert merge_env.saves == [{'save_cnmf': True}]

    def test_nothing_to_merge(self, merge_env):
        merge_env.groups = []
        assert merge_env.sess.do_crossplane_merging(save=False) == 0
        assert merge_env.est.calls == [] and merge_env.saves == []
        assert merge_env.est.crossplane_merge_thr_used == merge_env.sess.crossplane_merge_thr

    @pytest.mark.parametrize('previous, match', [
        ({'crossplane_merge_thr_used': 0.5}, 'higher threshold'),
        ({'dilation_used': 5}, 'lower dilation'),
        ({'sigma_used': 1000.}, 'lower sigma'),
    ])
    def test_cannot_undo_previous_merging(self, merge_env, previous, match):
        for name, val in previous.items():
            setattr(merge_env.est, name, val)
        with pytest.raises(RuntimeError, match=match):
            merge_env.sess.do_crossplane_merging()

    def test_cannot_go_back_to_crossplane_only(self, merge_env):
        merge_env.est.have_post_merged_within_planes = True
        sess = merge_env.sess
        sess.params = changed(sess.params, {'cnmf_post': {'post_merge_within_planes': False}}, sess.metadata)
        with pytest.raises(RuntimeError, match='only-crossplane'):
            merge_env.sess.do_crossplane_merging()


class TestROIsToMergeCrossplane:
    @pytest.fixture
    def two_plane_sess(self, make_sess, fake_scanbox: FakeScanbox, make_footprints, monkeypatch) -> SimpleNamespace:
        """
        Two planes of 2x3 pixels; components 0, 2 and 3 are in plane 0 and component 1 in plane 1.
        The merge groups found on the collapsed footprints are faked: [0, 1] (across planes) and [2, 3] (within plane 0).
        """
        fake_scanbox.metadata = fake_metadata(num_planes=2, frame_size=(2, 3), etl_pos=[0, -20])
        sess = make_sess()
        planes = np.zeros((4, 2, 2, 3))
        planes[0, 0, 0, 0] = planes[1, 1, 1, 1] = planes[2, 0, 1, 2] = planes[3, 0, 1, 1] = 1.
        A = make_footprints(*planes)
        est = SimpleNamespace(A=A, C=np.zeros((4, 10)), crossplane_merge_thr_used=None)
        set_fit(sess, est)  # type: ignore
        monkeypatch.setattr(sess, 'get_xy_footprints', lambda **kwargs: 'xy footprints')
        env = SimpleNamespace(sess=sess, est=est, calls=[])

        def get_rois(A_flat, C, dims, **kwargs):
            env.calls.append((A_flat, dims, kwargs))
            return [np.array([0, 1]), np.array([2, 3])], np.array([0.9, 0.8])
        monkeypatch.setattr(cma.cmcustom, 'get_ROIs_to_merge_w_dilation', get_rois)
        return env

    def test_no_threshold_means_no_merging(self, two_plane_sess):
        groups, corrs = two_plane_sess.sess.get_ROIs_to_merge_crossplane(thr=None)
        assert groups == [] and len(corrs) == 0
        assert two_plane_sess.calls == []

    def test_within_planes_included(self, two_plane_sess):
        groups, corrs = two_plane_sess.sess.get_ROIs_to_merge_crossplane(thr=0.6, dilation=2, smooth_sigma=1.5)
        assert [list(g) for g in groups] == [[0, 1], [2, 3]]
        np.testing.assert_array_equal(corrs, [0.9, 0.8])
        ((A_flat, dims, kwargs),) = two_plane_sess.calls
        assert A_flat == 'xy footprints' and tuple(dims) == (2, 3)
        assert kwargs == {'thr': 0.6, 'dilation': 2, 'smooth_sigma': 1.5, 'ensure_all_pairwise_corr': True}

    def test_only_crossplane_groups_kept(self, two_plane_sess):
        groups, corrs = two_plane_sess.sess.get_ROIs_to_merge_crossplane(thr=0.6, include_within_planes=False)
        assert [list(g) for g in groups] == [[0, 1]]
        np.testing.assert_array_equal(corrs, [0.9])


class FakeCnmfForEval:
    """CNMF object for evaluate_cnmf: records evaluate_components/filter_components and param changes"""
    def __init__(self, A, dims, idx_bad=()):
        self.calls: list[tuple] = []
        self.estimates_base = SimpleNamespace(A=A, dims=dims, idx_components_bad=np.array(idx_bad, dtype=int),
                                              idx_components=None)
        self.estimates = SimpleNamespace(
            snr_type=None,
            evaluate_components=lambda images, params, dview=None: self.calls.append(('evaluate', images, params)),
            filter_components=lambda images, params, new_dict, dview=None: self.calls.append(('filter', images, new_dict)))
        self.params = SimpleNamespace(change_params=lambda changes: self.calls.append(('change_params', changes)))


class TestEvaluateCnmf:
    def test_requires_cnmf_results(self):
        fit = FakeCnmfForEval(A=None, dims=(4, 4))
        with pytest.raises(RuntimeError):
            cma.evaluate_cnmf(fit, np.zeros((2, 4, 4)))  # type: ignore

    def test_recalc_with_new_quality_params(self, make_footprints):
        fit = FakeCnmfForEval(A=make_footprints(np.eye(4)), dims=(4, 4))
        images = np.zeros((2, 4, 4))
        cma.evaluate_cnmf(fit, images, snr_type='normal', new_quality_params={'min_SNR': 3.}, recalc=True)  # type: ignore
        assert fit.estimates.snr_type == 'normal'
        assert fit.calls[0] == ('change_params', {'quality': {'min_SNR': 3.}})
        assert fit.calls[1][0] == 'evaluate' and fit.calls[1][1] is images

    def test_filter_without_recalc(self, make_footprints):
        fit = FakeCnmfForEval(A=make_footprints(np.eye(4)), dims=(4, 4))
        cma.evaluate_cnmf(fit, np.zeros((2, 4, 4)), new_quality_params=None)  # type: ignore
        assert [c[0] for c in fit.calls] == ['filter']
        assert fit.calls[0][2] == {}
        assert fit.estimates.snr_type == 'gamma'

    def test_movie_loaded_from_mmap(self, make_footprints, monkeypatch):
        """The memmap is (pixels x frames) in F order; the images passed on are (frames, Y, X)"""
        Yr = np.arange(2 * 3 * 5).reshape(6, 5)  # 6 pixels of a 2x3 image, 5 frames
        monkeypatch.setattr(cma.cm, 'load_memmap', lambda path: (Yr, (2, 3), 5))
        fit = FakeCnmfForEval(A=make_footprints(np.eye(2, 3)), dims=(2, 3))
        cma.evaluate_cnmf(fit, 'movie.mmap')  # type: ignore
        images = fit.calls[0][1]
        assert images.shape == (5, 2, 3)
        assert images[4, 1, 2] == Yr[1 + 2 * 2, 4]

    @staticmethod
    def roi(*pixels: tuple[int, int]) -> np.ndarray:
        """(6, 10) image (2 planes of 6x5 concatenated along X) with the given (y, x) pixels set to 1"""
        img = np.zeros((6, 10))
        for y, x in pixels:
            img[y, x] = 1.
        return img

    def test_rois_outside_plane_borders_rejected(self, make_footprints):
        """Planes are concatenated along X; ROIs centered within each plane's border are rejected"""
        roi = self.roi
        # centered in plane 0, at the right edge of plane 0, at the top edge of plane 1, centered in plane 1
        A = make_footprints(roi((3, 2)), roi((3, 4)), roi((0, 7)), roi((3, 7)))
        fit = FakeCnmfForEval(A=A, dims=(6, 10), idx_bad=[3])
        cma.evaluate_cnmf(fit, np.zeros((2, 6, 10)), borders=[BorderSpec.equal(1)] * 2)  # type: ignore
        np.testing.assert_array_equal(fit.estimates_base.idx_components_bad, [1, 2, 3])
        np.testing.assert_array_equal(fit.estimates_base.idx_components, [0])

    def test_each_plane_uses_its_own_border(self, make_footprints):
        roi = self.roi
        # both at local x = 1 of their plane
        A = make_footprints(roi((3, 1)), roi((3, 6)))
        fit = FakeCnmfForEval(A=A, dims=(6, 10))
        cma.evaluate_cnmf(fit, np.zeros((2, 6, 10)), borders=[BorderSpec(left=2), BorderSpec.equal(0)])  # type: ignore
        np.testing.assert_array_equal(fit.estimates_base.idx_components_bad, [0])
        np.testing.assert_array_equal(fit.estimates_base.idx_components, [1])

    def test_roi_in_several_planes_checked_in_each(self, make_footprints):
        """An ROI with pixels in several planes (e.g. after cross-plane merging) is rejected if its center
        in any plane is within that plane's border"""
        roi = self.roi
        # centered in both planes; centered in plane 0 but at the top edge of plane 1
        A = make_footprints(roi((3, 2), (3, 7)), roi((3, 2), (0, 7)))
        fit = FakeCnmfForEval(A=A, dims=(6, 10))
        cma.evaluate_cnmf(fit, np.zeros((2, 6, 10)), borders=[BorderSpec.equal(1)] * 2)  # type: ignore
        np.testing.assert_array_equal(fit.estimates_base.idx_components_bad, [1])
        np.testing.assert_array_equal(fit.estimates_base.idx_components, [0])

    def test_no_border_rejection_without_borders(self, make_footprints):
        fit = FakeCnmfForEval(A=make_footprints(self.roi((0, 0))), dims=(6, 10))
        cma.evaluate_cnmf(fit, np.zeros((2, 6, 10)))  # type: ignore
        assert len(fit.estimates_base.idx_components_bad) == 0
        assert fit.estimates_base.idx_components is None

    def test_zero_borders_reject_nothing(self, make_footprints):
        A = make_footprints(self.roi((0, 0)), self.roi((5, 9)))
        fit = FakeCnmfForEval(A=A, dims=(6, 10))
        cma.evaluate_cnmf(fit, np.zeros((2, 6, 10)), borders=[BorderSpec.equal(0)] * 2)  # type: ignore
        assert len(fit.estimates_base.idx_components_bad) == 0
        np.testing.assert_array_equal(fit.estimates_base.idx_components, [0, 1])


class TestCloneCnmfResult:
    def test_requires_current_run(self, sess):
        write_batch(sess.data_dir, {})
        with pytest.raises(RuntimeError, match='No current CNMF result'):
            sess.clone_cnmf_result()


class TestDoCnmfGridsearchRemote:
    @pytest.fixture
    def started(self, monkeypatch) -> list[inspect.BoundArguments]:
        """
        Replaces remoteops.start_command_on_host (which do_cnmf_gridsearch_remote reaches through start_script_on_host).
        The fake binds its arguments to the real function's signature, so arguments the real one doesn't accept
        raise TypeError, and returns a task that finishes with exit status 0.
        """
        calls: list[inspect.BoundArguments] = []
        real_signature = inspect.signature(cma.remoteops.start_command_on_host)

        async def fake_start_command_on_host(*args, **kwargs) -> asyncio.Task:
            calls.append(real_signature.bind(*args, **kwargs))

            async def finish():
                return SimpleNamespace(returncode=0)
            return asyncio.create_task(finish())

        monkeypatch.setattr(cma.remoteops, 'start_command_on_host', fake_start_command_on_host)
        return calls

    def test_script_started_on_resolved_host(self, sess, network, started):
        async def run():
            task = await sess.do_cnmf_gridsearch_remote({('init', 'K'): [5, 10]}, host='localhost')
            await task
        asyncio.run(run())

        (call,) = started
        assert call.arguments['host_spec'] == cma.remoteops.resolve_host('localhost')[0]
        assert call.arguments['check'] is True
        assert '--wait' in call.arguments['command'] and '--wait' in call.arguments['slurm_opts']
