"""
Tests for saving and loading SessionAnalysis objects (save, load, load_latest) and for exporting CNMF results
(save_estimates, tabularize_estimates_metadata, load_cell_metadata, load_selected_metadata, identify_marked_rois).
Backwards compatibility of loading old pickles is tested in tests/unit/util/test_compat.py.
"""
from datetime import date
import logging
import os
from pathlib import Path
import pickle
import re
from types import SimpleNamespace
from typing import Any

import h5py
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from cmcode import caiman_analysis as cma
from cmcode.caiman_params import AnalysisStage
from cmcode.util import scaled
from tests.helpers import get_raw_dir, touch_trials
from tests.unit.caiman_analysis_helpers import (
    MOUSE, FakeScanbox, fake_cnmf_fit, fake_metadata, fill_results, fit_path, processed_dir,
    write_batch)

S = AnalysisStage
TIMESTAMP_RE = r'\d{4}-\d\d-\d\d_\d\d-\d\d-\d\d'


# temporary root data dir, no real cluster, and a clean cache for cma.load
pytestmark = pytest.mark.usefixtures('root_data_dir', 'no_root_mappings', 'fake_cluster')


def read_pickle(path: str) -> dict[str, Any]:
    with open(path, 'rb') as file:
        return pickle.load(file)


def rename_with_timestamp(sess_file: str, timestamp: str) -> str:
    """Move a saved session (pkl + json) to a name with the given timestamp; returns the new pkl path"""
    base = os.path.splitext(sess_file)[0]
    new_base = base[:-len('2025-01-01_00-00-00')] + timestamp
    for ext in ('.pkl', '.json'):
        os.rename(base + ext, new_base + ext)
    return new_base + '.pkl'


class TestSave:
    def test_first_save_creates_timestamped_file(self, sess):
        sess.save()
        name = os.path.basename(sess.sess_filename)
        assert os.path.dirname(sess.sess_filename) == sess.data_dir
        assert re.fullmatch(rf'123_004_{TIMESTAMP_RE}\.pkl', name)
        assert os.path.isfile(sess.sess_filename)
        assert os.path.isfile(os.path.splitext(sess.sess_filename)[0] + '.json')

    def test_tag_in_filename(self, make_sess):
        sess = make_sess(tag='ds2')
        sess.save()
        assert os.path.basename(sess.sess_filename).startswith('123_004_ds2_')

    def test_later_saves_overwrite(self, sess):
        sess.save()
        first = sess.sess_filename
        sess.update_params({'transposition': {'highpass_cutoff': 0.3}})
        sess.save()
        assert sess.sess_filename == first
        assert len([f for f in os.listdir(sess.data_dir) if f.endswith('.pkl')]) == 1

    def test_params_json_matches_params(self, sess):
        sess.update_params({'transposition': {'highpass_cutoff': 0.3}})
        sess.save()
        json_path = os.path.splitext(sess.sess_filename)[0] + '.json'
        saved = cma.SessionAnalysisParams.read_from_file(json_path)
        assert saved.transposition.highpass_cutoff == 0.3
        assert saved.do_params_match(sess.params, metadata=sess.metadata)

    def test_paths_saved_relative_to_root(self, sess, root_data_dir):
        fill_results(sess, S.EVAL)
        sess.save(save_cnmf=False)
        saved = read_pickle(sess.sess_filename)
        assert saved['data_dir'] == 'processed/learning_ppc/123'
        assert saved['sbx_files'] == [f'raw/learning_ppc/123/123_004_00{t}' for t in range(3)]
        assert saved['plane_tifs'] == ['processed/learning_ppc/123/conversion/123_004_plane0.tif']
        assert saved['mc_result'].mmap_files == ('processed/learning_ppc/123/mcorr/mc_plane0.mmap',)
        assert saved['mmap_file_transposed'] == 'processed/learning_ppc/123/mcorr/transposed.mmap'
        assert saved['cnmf_fit_filename'] == 'processed/learning_ppc/123/cnmf/run1/run1.hdf5'
        # the object itself keeps absolute paths
        assert sess.data_dir == str(processed_dir(root_data_dir))

    def test_transient_fields_not_saved(self, sess):
        fill_results(sess, S.EVAL)
        sess.cluster_args = {'n_processes': 2}
        sess.save(save_cnmf=False)
        saved = read_pickle(sess.sess_filename)
        assert not {'sess_filename', 'cluster_args', '_cnmf_fit', '_cnmf_changed_flag'} & saved.keys()
        assert {'params', 'metadata', 'mouse_id', 'sess_id', 'tag', 'rec_type', 'source_sessions', 'trial_numbers',
                'source_session_per_trial', '_cnmf_uuid'} <= saved.keys()


class TestSaveCnmf:
    @pytest.fixture
    def with_fit(self, sess, monkeypatch) -> SimpleNamespace:
        fit = fill_results(sess, S.EVAL)
        env = SimpleNamespace(sess=sess, fit=fit, cache_clears=[])
        monkeypatch.setattr(cma.cnmf_ext, 'clear_cnmf_cache', lambda: env.cache_clears.append(True))
        return env

    def test_saves_fit_with_params(self, with_fit):
        sess = with_fit.sess
        sess._cnmf_changed_flag = True
        sess.save(save_cnmf=True)
        assert with_fit.fit.saved_to == [sess.cnmf_fit_filename]
        assert sess.result_file_matches_params(sess.cnmf_fit_filename, S.EVAL)
        assert not sess._cnmf_changed_flag
        assert with_fit.cache_clears == [True]

    @pytest.mark.parametrize('flag', [False, True])
    def test_default_follows_changed_flag(self, with_fit, flag):
        with_fit.sess._cnmf_changed_flag = flag
        with_fit.sess.save()
        assert len(with_fit.fit.saved_to) == int(flag)

    def test_only_cnmf(self, with_fit):
        with_fit.sess.save(save_cnmf=True, save_analysis=False)
        assert with_fit.sess.sess_filename == ''
        assert len(with_fit.fit.saved_to) == 1

    def test_no_fit_nothing_to_save(self, sess):
        sess.save(save_cnmf=True)  # no error
        assert os.path.isfile(sess.sess_filename)


class TestLoad:
    def test_round_trip(self, sess):
        sess.update_params({'transposition': {'highpass_cutoff': 0.3}})
        sess.save()
        loaded = cma.load(sess.sess_filename)
        for field in ('mouse_id', 'sess_id', 'tag', 'rec_type', 'data_dir', 'sbx_files', 'metadata'):
            assert getattr(loaded, field) == getattr(sess, field), field
        assert list(loaded.source_sessions) == [4]
        np.testing.assert_array_equal(loaded.trial_numbers, sess.trial_numbers)
        np.testing.assert_array_equal(loaded.source_session_per_trial, sess.source_session_per_trial)
        assert loaded.params.do_params_match(sess.params, metadata=sess.metadata)
        assert loaded.highpass_cutoff == 0.3
        assert loaded.last_valid_stage == S.START

    def test_round_trip_multiple_source_sessions(self, root_data_dir, fake_scanbox):
        raw_dir = get_raw_dir(root_data_dir)
        touch_trials(raw_dir, 4, [0, 1])
        touch_trials(raw_dir, 6, [0])
        sess = cma.SessionAnalysis(MOUSE, 4, source_sessions=[4, 6], tag='cat')
        sess.save()
        loaded = cma.load(sess.sess_filename)
        assert list(loaded.source_sessions) == [4, 6] and loaded.tag == 'cat'
        np.testing.assert_array_equal(loaded.source_session_per_trial, [4, 4, 6])
        np.testing.assert_array_equal(loaded.trial_numbers, [0, 1, 0])

    def test_converted_tifs_kept(self, sess):
        sess.convert_to_tif()
        loaded = cma.load(sess.sess_filename)
        assert loaded.plane_tifs == sess.plane_tifs
        assert loaded.last_valid_stage == S.CONVERT

    def test_machine_specific_params_blanked(self, sess):
        sess.update_params({'data': {'fnames': ['some_movie.mmap']}})
        sess.save()
        assert cma.load(sess.sess_filename).params.data.fnames is None

    def test_field_overrides(self, sess):
        sess.save()
        assert cma.load(sess.sess_filename, tag='other').tag == 'other'

    def test_param_overrides(self, sess):
        sess.save()
        info = read_pickle(sess.sess_filename)
        info['sess_filename'] = sess.sess_filename
        loaded = cma.SessionAnalysis(loaded_info=info, param_overrides={'transposition': {'highpass_cutoff': 0.4}})
        assert loaded.highpass_cutoff == 0.4

    def test_metadata_reread_if_incomplete(self, sess, fake_scanbox: FakeScanbox):
        """Sessions saved before 'ended_time' was part of the metadata get their metadata read again"""
        sess.save()
        info = read_pickle(sess.sess_filename)
        del info['metadata']['ended_time']
        info['metadata']['frame_size'] = np.array([30, 40], dtype=np.uint16)
        with open(sess.sess_filename, 'wb') as file:
            pickle.dump(info, file)
        n_reads = len(fake_scanbox.meta_calls)
        loaded = cma.load(sess.sess_filename)
        assert fake_scanbox.meta_calls[n_reads:] == [sess.sbx_files[0]]
        assert 'ended_time' in loaded.metadata
        assert loaded.metadata['frame_size'] == [30, 40] and all(type(sz) is int for sz in loaded.metadata['frame_size'])

    @pytest.fixture
    def saved_with_fit(self, sess, monkeypatch) -> SimpleNamespace:
        """Session saved with a selected CNMF run (and no earlier results) whose result and params files exist; load_cnmf is faked"""
        write_batch(sess.data_dir, {'run1': True})
        sess.cnmf_fit_filename = fit_path(sess.data_dir, 'run1')
        sess.write_params_for_result_file(sess.cnmf_fit_filename, S.EVAL)
        sess.save()
        env = SimpleNamespace(sess=sess, fit=fake_cnmf_fit(), calls=[])

        def load_cnmf(filename, quiet=True):
            env.calls.append(filename)
            return env.fit
        monkeypatch.setattr(cma, 'load_cnmf', load_cnmf)
        return env

    def test_lazy_cnmf_loading(self, saved_with_fit):
        loaded = cma.load(saved_with_fit.sess.sess_filename)
        assert saved_with_fit.calls == [] and loaded._cnmf_fit is None
        assert loaded.cnmf_fit is saved_with_fit.fit
        assert loaded.cnmf_fit_filename == saved_with_fit.sess.cnmf_fit_filename

    def test_eager_cnmf_loading(self, saved_with_fit):
        loaded = cma.load(saved_with_fit.sess.sess_filename, lazy=False)
        assert saved_with_fit.calls == [saved_with_fit.sess.cnmf_fit_filename]
        assert loaded._cnmf_fit is saved_with_fit.fit

    def test_eager_loading_of_missing_cnmf_unselects(self, saved_with_fit):
        saved_with_fit.fit = None
        loaded = cma.load(saved_with_fit.sess.sess_filename, lazy=False)
        assert loaded.cnmf_fit_filename is None


class TestLoadLatest:
    def test_newest_timestamp_wins(self, sess):
        sess.save()
        rename_with_timestamp(sess.sess_filename, '2020-01-01_00-00-00')
        sess.sess_filename = ''
        sess.update_params({'transposition': {'highpass_cutoff': 0.3}})
        sess.save()
        rename_with_timestamp(sess.sess_filename, '2021-06-01_00-00-00')
        sess.sess_filename = ''
        sess.update_params({'transposition': {'highpass_cutoff': 0.2}})
        sess.save()
        rename_with_timestamp(sess.sess_filename, '2019-01-01_00-00-00')
        assert cma.load_latest(MOUSE, 4).highpass_cutoff == 0.3

    def test_other_sessions_and_tags_ignored(self, root_data_dir, fake_scanbox):
        raw_dir = get_raw_dir(root_data_dir)
        for sess_id in (4, 40):
            touch_trials(raw_dir, sess_id, [0])
        for sess_id, tag, cutoff in [(4, None, 0.1), (4, 'ds2', 0.2), (40, None, 0.3)]:
            sess = cma.SessionAnalysis(MOUSE, sess_id, tag=tag, param_overrides={'transposition': {'highpass_cutoff': cutoff}})
            sess.save()
        assert cma.load_latest(MOUSE, 4).highpass_cutoff == 0.1
        assert cma.load_latest(MOUSE, 4, tag='ds2').highpass_cutoff == 0.2
        assert cma.load_latest(MOUSE, '4_ds2').highpass_cutoff == 0.2
        assert cma.load_latest(MOUSE, 40).highpass_cutoff == 0.3

    def test_other_rec_type(self, root_data_dir, fake_scanbox):
        touch_trials(get_raw_dir(root_data_dir, rec_type='dlx'), 4, [0])
        cma.SessionAnalysis(MOUSE, 4, rec_type='dlx').save()
        assert cma.load_latest(MOUSE, 4, rec_type='dlx').rec_type == 'dlx'
        with pytest.raises(RuntimeError, match='No saved analysis'):
            cma.load_latest(MOUSE, 4)

    def test_none_saved(self, sess):
        with pytest.raises(RuntimeError, match='No saved analysis'):
            cma.load_latest(MOUSE, 4)


def estimates_for_export(make_footprints, n_frames=6) -> SimpleNamespace:
    """Estimates of 3 components in a single 4x5 plane, evaluated, curated and with dF/F"""
    rng = np.random.default_rng(1)
    imgs = np.zeros((3, 4, 5))
    imgs[0, 1, 1] = imgs[1, 2, 3] = imgs[2, 3, 4] = 1.
    traces = {name: rng.random((3, n_frames)) for name in ('C', 'F_dff', 'F_dff_denoised', 'S', 'YrA')}
    return SimpleNamespace(
        A=make_footprints(*imgs), dims=(4, 5), f=rng.random((1, n_frames)), b=rng.random((20, 1)), **traces,
        idx_components=np.array([0, 2]), idx_components_eval=np.array([0, 1]), accepted_list=np.array([2]),
        rejected_list=np.array([1]), idx_components_marked=None, SNR_comp=np.array([3., 1., 2.]),
        r_values=np.array([.9, .5, .7]), cnn_preds=np.array([]))


class ExportEnv:
    """Session with a selected CNMF run 'u1' whose (fake) fit is returned by cnmf_ext.load_CNMFExt"""
    def __init__(self, sess: cma.SessionAnalysis, est: SimpleNamespace, monkeypatch):
        self.sess = sess
        self.est = est
        self.fit = SimpleNamespace(estimates=est)
        write_batch(sess.data_dir, {'u1': True}, tag=sess.tag)
        sess.cnmf_fit_filename = fit_path(sess.data_dir, 'u1')
        monkeypatch.setattr(cma.cnmf_ext, 'load_CNMFExt', lambda filename, dview=None, quiet=True: self.fit)
        self.export_dir = Path(sess.data_dir) / 'export'


@pytest.fixture
def export(make_sess, make_footprints, monkeypatch, fake_scanbox: FakeScanbox) -> ExportEnv:
    fake_scanbox.metadata = fake_metadata(frame_size=(4, 5))
    fake_scanbox.frames = {'123_004_001': 7}
    return ExportEnv(make_sess(), estimates_for_export(make_footprints), monkeypatch)


class TestSaveEstimates:
    def test_npz_with_separate_metadata(self, export):
        data_file, meta_file = export.sess.save_estimates(format='.npz')
        assert data_file == str(export.export_dir / '123_004_u1_activity.npz')
        assert meta_file == str(export.export_dir / '123_004_u1_metadata.pkl')
        with np.load(data_file) as data:
            assert set(data.files) == {'C', 'F_dff', 'F_dff_denoised', 'S', 'YrA'}
            np.testing.assert_array_equal(data['F_dff'], export.est.F_dff)

        meta = read_pickle(meta_file)
        assert {'cells', 'trials', 'pixel_spacing', 'mouse_id', 'sess_id', 'tag', 'metadata', 'scan_day',
                'source_sessions', 'sbx_files'} == meta.keys()
        assert (meta['mouse_id'], meta['sess_id'], meta['tag']) == (MOUSE, 4, '')
        assert meta['scan_day'] == date(2025, 3, 4)
        assert meta['sbx_files'] == [f'raw/learning_ppc/123/123_004_00{t}' for t in range(3)]
        assert list(meta['trials'].n_frames) == [10, 7, 10]
        cells = meta['cells']
        assert list(cells.cell_id) == [0, 1, 2]
        np.testing.assert_allclose(cells[['com_y', 'com_x', 'com_z']].to_numpy(dtype=float), [[1, 1, 0], [2, 3, 0], [3, 4, 0]])

    def test_background_included_on_request(self, export):
        data_file, _ = export.sess.save_estimates(format='.npz', save_background=True)
        with np.load(data_file) as data:
            assert {'f', 'b'} <= set(data.files)

    def test_mat_format(self, export):
        data_file, _ = export.sess.save_estimates()
        assert data_file.endswith('_activity.mat')
        with h5py.File(data_file, 'r') as file:
            assert {'C', 'F_dff', 'F_dff_denoised', 'S', 'YrA'} <= set(file.keys())
        export.sess.save_estimates()  # overwriting an existing file works

    def test_combined_file(self, export):
        data_file, meta_file = export.sess.save_estimates(format='.npz', separate_metadata=False)
        assert data_file == meta_file == str(export.export_dir / '123_004_u1_estimates.npz')
        with np.load(data_file, allow_pickle=True) as data:
            assert {'C', 'idx_components', 'SNR_comp', 'trial_numbers', 'frames_per_trial'} <= set(data.files)
            np.testing.assert_allclose(data['com_3d'], [[1, 1, 0], [2, 3, 0], [3, 4, 0]])

    def test_metadata_only(self, export):
        data_file, meta_file = export.sess.save_estimates(format='.npz', save_fluor_data=False)
        assert not os.path.exists(data_file) and os.path.isfile(meta_file)

    def test_metadata_only_needs_separate_file(self, export, caplog):
        with caplog.at_level(logging.WARNING):
            data_file, _ = export.sess.save_estimates(format='.npz', separate_metadata=False, save_fluor_data=False)
        assert os.path.isfile(data_file)
        assert 'Cannot save metadata without fluorescence data' in caplog.text

    def test_tag_in_names(self, make_sess, make_footprints, monkeypatch, fake_scanbox: FakeScanbox):
        fake_scanbox.metadata = fake_metadata(frame_size=(4, 5))
        sess = make_sess(tag='ds2')
        ExportEnv(sess, estimates_for_export(make_footprints), monkeypatch)
        _, meta_file = sess.save_estimates(format='.npz')
        assert os.path.basename(meta_file) == '123_004_ds2_u1_metadata.pkl'
        assert read_pickle(meta_file)['tag'] == 'ds2'

    def test_missing_dff_computed_and_saved(self, export, monkeypatch):
        export.est.F_dff = None
        calls = []

        def make_dff(**kwargs):
            calls.append(('dff', kwargs))
            export.est.F_dff = export.est.F_dff_denoised
        monkeypatch.setattr(export.sess, 'make_df_over_f', make_dff)
        monkeypatch.setattr(export.sess, 'save', lambda **kwargs: calls.append(('save', kwargs)))
        export.sess.save_estimates(format='.npz')
        assert calls == [('dff', {}), ('save', {'save_cnmf': True})]

    def test_auto_selects_single_successful_run(self, export, monkeypatch):
        export.sess.cnmf_fit_filename = None

        def select(quiet=True):
            export.sess.cnmf_fit_filename = fit_path(export.sess.data_dir, 'u1')
            return 'u1'
        monkeypatch.setattr(export.sess, 'select_successful_run', select)
        _, meta_file = export.sess.save_estimates(format='.npz')
        assert os.path.basename(meta_file) == '123_004_u1_metadata.pkl'

    def test_no_selectable_run_raises(self, export, monkeypatch):
        export.sess.cnmf_fit_filename = None
        monkeypatch.setattr(export.sess, 'select_successful_run', lambda quiet=True: None)
        with pytest.raises(RuntimeError, match='No CNMF results'):
            export.sess.save_estimates()


class TestLoadCellMetadata:
    def test_round_trip_with_save_estimates(self, export):
        _, meta_file = export.sess.save_estimates(format='.npz')
        meta = cma.load_cell_metadata(MOUSE, 4, 'u1')
        pd.testing.assert_frame_equal(meta['cells'], read_pickle(meta_file)['cells'])

    def test_tag_and_rec_type(self, root_data_dir):
        export_dir = processed_dir(root_data_dir, rec_type='dlx') / 'export'
        export_dir.mkdir(parents=True)
        with open(export_dir / '123_004_ds2_u1_metadata.pkl', 'wb') as file:
            pickle.dump({'x': 1}, file)
        assert cma.load_cell_metadata(MOUSE, 4, 'u1', tag='ds2', rec_type='dlx') == {'x': 1}

    def test_missing_raises(self, root_data_dir):
        with pytest.raises(RuntimeError, match='Could not find cell metadata'):
            cma.load_cell_metadata(MOUSE, 4, 'u1')

    def test_selected_run_metadata(self, monkeypatch):
        calls = []

        def load_latest(mouse_id, sess_id, rec_type, tag, lazy):
            calls.append((mouse_id, sess_id, rec_type, tag))
            return SimpleNamespace(get_selected_uuid=lambda: 'u1')
        monkeypatch.setattr(cma, 'load_latest', load_latest)
        monkeypatch.setattr(cma, 'load_cell_metadata', lambda *args, **kwargs: ('meta', args, kwargs))
        assert cma.load_selected_metadata(MOUSE, 4, tag='ds2', rec_type='dlx') == (
            'meta', (MOUSE, 4), {'uuid': 'u1', 'tag': 'ds2', 'rec_type': 'dlx'})
        assert calls == [(MOUSE, 4, 'dlx', 'ds2')]

    def test_no_selected_run_raises(self, monkeypatch):
        monkeypatch.setattr(cma, 'load_latest', lambda *args, **kwargs: SimpleNamespace(get_selected_uuid=lambda: None))
        with pytest.raises(RuntimeError, match='No selected CNMF run'):
            cma.load_selected_metadata(MOUSE, 4)


def coms(y, x, plane=None) -> scaled.ScaledDataFrame:
    data = {'y': y, 'x': x} if plane is None else {'y': y, 'x': x, 'plane': plane}
    return scaled.make_pixel_df(data, pixel_size={'y': 1.1, 'x': 1.0, 'plane': None} if plane is not None else {'y': 1.1, 'x': 1.0})


def tabularize(**overrides) -> dict[str, Any]:
    kwargs: dict[str, Any] = {
        'com_3d': coms([1., 2., 3.], [4., 5., 6.], [0., 1., 1.]), 'SNR_comp': np.array([3., 1., 2.]),
        'r_values': np.array([.9, .5, .7]), 'cnn_preds': np.array([.1, .2, .3]),
        'source_session_per_trial': np.array([4, 4, 6]), 'trial_numbers': np.array([0, 1, 0]),
        'frames_per_trial': np.array([10, 12, 9]), 'idx_components': np.array([0, 2]),
        'idx_components_eval': np.array([0, 1]), 'accepted_list': np.array([2]), 'rejected_list': np.array([1]),
        'mouse_id': MOUSE}
    kwargs.update(overrides)
    data = {'F_dff_denoised': np.array([[1., 3.], [0., 0.], [2., 2.]])}
    return cma.tabularize_estimates_metadata(data, **kwargs)


class TestTabularizeEstimatesMetadata:
    def test_cells_table(self):
        cells = tabularize()['cells']
        assert list(cells.cell_id) == [0, 1, 2]
        np.testing.assert_allclose(cells[['com_y', 'com_x', 'com_z']].to_numpy(dtype=float), [[1, 4, 0], [2, 5, 1], [3, 6, 1]])
        assert list(cells.snr) == [3., 1., 2.] and list(cells.spatial_corr) == [.9, .5, .7]
        assert list(cells.cnn_score) == [.1, .2, .3]
        assert list(cells.auto_accepted) == [True, True, False]
        assert list(cells.manual_accepted) == [False, False, True]
        assert list(cells.manual_rejected) == [False, True, False]
        assert list(cells.accepted) == [True, False, True]
        assert list(cells.mean_dff) == [2., 0., 2.]
        assert cells.matched_to_structural.isna().all()

    def test_no_cnn_scores(self):
        assert tabularize(cnn_preds=np.array([]))['cells'].cnn_score.isna().all()

    def test_single_plane_coms(self):
        assert list(tabularize(com_3d=coms([1., 2., 3.], [4., 5., 6.]))['cells'].com_z) == [0, 0, 0]

    def test_marked_cells(self):
        cells = tabularize(idx_components_marked=np.array([1]))['cells']
        assert list(cells.matched_to_structural) == [False, True, False]

    def test_trials_table_and_other_metadata(self):
        result = tabularize()
        trials = result['trials']
        assert list(trials.columns) == ['source_session', 'imaging_trial_number', 'n_frames']
        assert trials.to_numpy().tolist() == [[4, 0, 10], [4, 1, 12], [6, 0, 9]]
        assert result['mouse_id'] == MOUSE
        assert result['pixel_spacing'] == coms([1.], [1.], [0.]).um_per_pixel


class TestIdentifyMarkedRois:
    @pytest.fixture
    def env(self, make_footprints, monkeypatch) -> SimpleNamespace:
        imgs = np.zeros((3, 4, 5))
        imgs[0, 1, 1] = imgs[1, 2, 3] = imgs[2, 3, 4] = 1.
        est = SimpleNamespace(A=make_footprints(*imgs), dims=(4, 5), idx_components=np.array([0, 2]), structural_reg_res=None)
        env = SimpleNamespace(est=est, saved=[], reg_calls=[], cache_clears=[])
        env.cnmf = SimpleNamespace(estimates=est, save=env.saved.append)

        def register(A1, A2, dims, **kwargs):
            env.reg_calls.append((A1, A2, dims, kwargs))
            return SimpleNamespace(components_used=None)
        monkeypatch.setattr(cma.alignment, 'register_ROIs', register)
        monkeypatch.setattr(cma.cnmf_ext, 'clear_cnmf_cache', lambda: env.cache_clears.append(True))
        return env

    def test_registers_accepted_components_and_saves(self, env):
        templates = (np.zeros((4, 5)), np.ones((4, 5)))
        cma.identify_marked_rois(env.cnmf, 'fit.hdf5', 'A_structural', templates[0], templates[1],  # type: ignore
                                 subset='accepted', n_planes=1, border=2, align_flag=False)
        ((A1, A2, dims, kwargs),) = env.reg_calls
        np.testing.assert_array_equal(A1.toarray(), env.est.A.toarray()[:, [0, 2]])
        assert A2 == 'A_structural' and dims == (4, 5)
        assert kwargs['template1'] is templates[1] and kwargs['template2'] is templates[0]
        assert (kwargs['n_planes'], kwargs['border'], kwargs['align_flag'], kwargs['use_opt_flow']) == (1, 2, False, False)
        np.testing.assert_array_equal(env.est.structural_reg_res.components_used, [0, 2])
        assert env.saved == ['fit.hdf5'] and env.cache_clears == [True]

    def test_all_components(self, env):
        cma.identify_marked_rois(env.cnmf, None, 'A_structural', np.zeros((4, 5)), np.zeros((4, 5)))  # type: ignore
        np.testing.assert_array_equal(env.est.structural_reg_res.components_used, [0, 1, 2])
        assert env.saved == []

    @pytest.mark.parametrize('est_changes, subset', [({'A': None}, 'all'), ({'idx_components': None}, 'accepted'), ({}, 'bad')])
    def test_invalid_input_raises(self, env, est_changes, subset):
        for name, val in est_changes.items():
            setattr(env.est, name, val)
        with pytest.raises(RuntimeError):
            cma.identify_marked_rois(env.cnmf, None, 'A_structural', np.zeros((4, 5)), np.zeros((4, 5)), subset=subset)  # type: ignore


class TestRoiThumbnails:
    def test_existing_thumbnails_skipped(self, sess, make_footprints):
        fill_results(sess, S.EVAL, uuid='u1')
        sess._cnmf_fit.estimates.A = make_footprints(np.eye(30, 40))
        thumb_dir = Path(sess.data_dir) / 'export' / 'thumbnails'
        thumb_dir.mkdir(parents=True)
        for roi in (3, 5):
            (thumb_dir / f'123_004_u1_roi{roi}_25x25.png').touch()
        assert sess.save_roi_thumbnails([3, 5]) == []


def test_save_contour_plot_as_pdf_enlarges_figure(tmp_path):
    fig = plt.figure(figsize=(2, 3))
    cma.save_contour_plot_as_pdf(fig, tmp_path / 'contours.pdf')
    assert tuple(fig.get_size_inches()) == (30, 45)
    assert (tmp_path / 'contours.pdf').is_file()
    plt.close(fig)
