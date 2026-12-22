"""
Tests for the backwards-compatibility code in cmcode.util.compat that runs when a saved SessionAnalysis is loaded.

_update_loaded_fields and _params_from_loaded_fields work on the dict of unpickled fields. TestReconstruct runs
reconstruct_sessdata_obj on a real (blank) SessionAnalysis to check how the steps fit together; params file
validation against real saved results belongs in integration tests.
"""
import logging
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Optional

from caiman.source_extraction.cnmf.params import CNMFParams
import numpy as np
import pytest

from cmcode import caiman_analysis as cma
from cmcode.mcorr import MCResult
from cmcode.util import compat


@pytest.fixture(autouse=True)
def isolated_paths(root_data_dir, no_root_mappings):
    """Loading normalizes every path field, so always use a temporary root data dir and no root mappings"""


@pytest.fixture
def sess_dir(root_data_dir) -> Path:
    """Processed data dir of a session under the temporary root data dir"""
    sess_dir = root_data_dir / 'processed' / 'learning_ppc' / '123'
    sess_dir.mkdir(parents=True)
    return sess_dir


def loaded(data_dir, **fields) -> dict[str, Any]:
    """
    Minimal dict of unpickled fields (_update_loaded_fields needs sess_id and sbx_files, and data_dir to fix CNMF paths)
    """
    return {'sess_id': 4, 'data_dir': str(data_dir), 'sbx_files': [], **fields}


def unpickled_mc_result(mmap_files: list[str], mmap_file_transposed: Optional[str] = None) -> MCResult:
    """An MCResult as unpickled from an old session file (pickle skips __init__, which rejects mmap_file_transposed)"""
    mc = MCResult.__new__(MCResult)
    mc.__setstate__({'mmap_files': mmap_files, 'mmap_file_transposed': mmap_file_transposed})
    return mc


class TestFillMissingFields:
    def test_defaults(self):
        info: dict[str, Any] = {'sess_id': 4, 'sbx_files': []}
        compat._update_loaded_fields(info)
        sess_per_trial, trial_numbers = info.pop('source_session_per_trial'), info.pop('trial_numbers')
        assert info == {'sess_id': 4, 'sbx_files': [], 'tag': None, 'source_sessions': [4], 'plane_tifs': None,
                        'mc_result': None, 'mmap_file_transposed': None, 'rec_type': None}
        assert sess_per_trial.size == 0 and trial_numbers.size == 0

    def test_existing_values_kept(self, sess_dir):
        info = loaded(sess_dir, tag='ds2', source_sessions=[4, 5], rec_type='my_rec')
        compat._update_loaded_fields(info)
        assert (info['tag'], info['source_sessions'], info['rec_type']) == ('ds2', [4, 5], 'my_rec')

    def test_rec_type_from_data_dir(self, sess_dir):
        info = loaded('processed/learning_ppc/123')
        compat._update_loaded_fields(info)
        assert info['rec_type'] == 'learning_ppc'
        assert info['data_dir'] == str(sess_dir)

    def test_transposed_mmap_moved_from_mc_result(self, sess_dir):
        """Has to happen before normalization, which rebuilds mc_result and would reject mmap_file_transposed"""
        mc = unpickled_mc_result(['processed/learning_ppc/123/p0.mmap'],
                                 mmap_file_transposed='processed/learning_ppc/123/t.mmap')
        info = loaded(sess_dir, mc_result=mc)
        compat._update_loaded_fields(info)
        assert info['mmap_file_transposed'] == str(sess_dir / 't.mmap')  # normalized as its own field
        assert info['mc_result'].mmap_file_transposed is None
        assert info['mc_result'].mmap_files == (str(sess_dir / 'p0.mmap'),)

    def test_transposed_mmap_existing_field_wins(self, sess_dir):
        mc = unpickled_mc_result([str(sess_dir / 'p0.mmap')], mmap_file_transposed=str(sess_dir / 'old.mmap'))
        info = loaded(sess_dir, mc_result=mc, mmap_file_transposed=str(sess_dir / 'new.mmap'))
        compat._update_loaded_fields(info)
        assert info['mmap_file_transposed'] == str(sess_dir / 'new.mmap')
        assert info['mc_result'].mmap_file_transposed is None


class TestDiscardAndRename:
    def test_obsolete_fields_discarded(self, sess_dir):
        info = loaded(sess_dir, tif_file='obsolete.tif', cnmf_fit1=object(), image_dir='processed/images',
                      gridsearch_batch_path='processed/learning_ppc/123/cnmf/batch.pickle', mouse_id=123)
        compat._update_loaded_fields(info)
        assert not {'tif_file', 'cnmf_fit1', 'image_dir', 'gridsearch_batch_path'} & info.keys()
        assert info['mouse_id'] == 123

    @pytest.mark.parametrize('field', ['frames_per_trial', '_frames_per_trial'])
    def test_frames_per_trial_stored_as_array(self, sess_dir, field):
        info = loaded(sess_dir, **{field: [10, 20]})
        compat._update_loaded_fields(info)
        assert 'frames_per_trial' not in info
        assert isinstance(info['_frames_per_trial'], np.ndarray)
        np.testing.assert_array_equal(info['_frames_per_trial'], [10, 20])

    def test_unset_frames_per_trial_kept(self, sess_dir):
        info = loaded(sess_dir, _frames_per_trial=None)
        compat._update_loaded_fields(info)
        assert info['_frames_per_trial'] is None

    @pytest.mark.parametrize('initial', [{}, {'cnmf_fit_filename': None}], ids=['new_field_missing', 'new_field_none'])
    def test_old_cnmf_field_name_moved(self, sess_dir, initial):
        target = str(sess_dir / 'cnmf' / 'fit.hdf5')
        info = loaded(sess_dir, cnmf_fit2_filename=target, **initial)
        compat._update_loaded_fields(info)
        assert info['cnmf_fit_filename'] == target
        assert 'cnmf_fit2_filename' not in info

    def test_old_cnmf_field_ignored_if_new_set(self, sess_dir):
        new = str(sess_dir / 'cnmf' / 'new.hdf5')
        info = loaded(sess_dir, cnmf_fit_filename=new, cnmf_fit2_filename=str(sess_dir / 'cnmf' / 'old.hdf5'))
        compat._update_loaded_fields(info)
        assert info['cnmf_fit_filename'] == new
        assert 'cnmf_fit2_filename' not in info


class TestNormalizePaths:
    def test_path_fields_normalized(self, root_data_dir, sess_dir):
        info = loaded('processed/learning_ppc/123', sbx_files=['raw/learning_ppc/123/123_004_001'],
                      mmap_file_transposed='processed/learning_ppc/123/t.mmap', mouse_id=123)
        compat._update_loaded_fields(info)
        assert info['data_dir'] == str(sess_dir)
        assert info['sbx_files'] == [str(root_data_dir / 'raw' / 'learning_ppc' / '123' / '123_004_001')]
        assert info['mmap_file_transposed'] == str(sess_dir / 't.mmap')
        assert info['mouse_id'] == 123

    def test_old_cnmf_fit_in_root_renamed_normalized_and_moved(self, sess_dir):
        """All three steps apply to a relative path saved under the old field name"""
        (sess_dir / 'fit.hdf5').write_bytes(b'h5')
        info = loaded('processed/learning_ppc/123', cnmf_fit2_filename='processed/learning_ppc/123/fit.hdf5')
        compat._update_loaded_fields(info)
        new = sess_dir / 'cnmf' / 'fit.hdf5'
        assert info['cnmf_fit_filename'] == str(new)
        assert 'cnmf_fit2_filename' not in info
        assert new.read_bytes() == b'h5' and not (sess_dir / 'fit.hdf5').exists()


def raw_files(*sess_trials: tuple[int, int]) -> list[str]:
    """sbx_files as pickled by an older SessionAnalysis (relative to the root data dir, extension removed)"""
    return [f'raw/learning_ppc/123/123_{sess:03d}_{trial:03d}' for sess, trial in sess_trials]


class TestSbxTrialInfo:
    @pytest.mark.parametrize('present', [{}, {'trial_numbers': np.array([0, 2, 2])},
                                         {'source_session_per_trial': np.array([4, 4, 5])}],
                             ids=['neither', 'only_trial_numbers', 'only_sessions'])
    def test_inferred_from_sbx_files_unless_both_present(self, sess_dir, present):
        """
        Sessions saved before source_session_per_trial existed may have trial_numbers offset by the number of
        trials in earlier source sessions (here 0, 2, 2), so both are recomputed relative to each session
        """
        info = loaded(sess_dir, source_sessions=[4, 5], sbx_files=raw_files((4, 0), (4, 2), (5, 0)), **present)
        compat._update_loaded_fields(info)
        np.testing.assert_array_equal(info['source_session_per_trial'], [4, 4, 5])
        np.testing.assert_array_equal(info['trial_numbers'], [0, 2, 0])
        assert info['source_session_per_trial'].dtype.kind == 'i' and info['trial_numbers'].dtype.kind == 'i'

    def test_existing_values_kept(self, sess_dir):
        sess_per_trial, trial_numbers = np.array([7, 7]), np.array([5, 6])
        info = loaded(sess_dir, sbx_files=raw_files((4, 0), (4, 1)),
                      source_session_per_trial=sess_per_trial, trial_numbers=trial_numbers)
        compat._update_loaded_fields(info)
        assert info['source_session_per_trial'] is sess_per_trial and info['trial_numbers'] is trial_numbers

    def test_unparseable_filename_raises(self, sess_dir):
        info = loaded(sess_dir, sbx_files=raw_files((4, 0)) + ['raw/learning_ppc/123/stack'])
        with pytest.raises(RuntimeError, match='could not be inferred'):
            compat._update_loaded_fields(info)

    def test_missing_sbx_files_raises(self, sess_dir):
        info = loaded(sess_dir)
        del info['sbx_files']
        with pytest.raises(RuntimeError, match='sbx_files'):
            compat._update_loaded_fields(info)


class TestMovePlaneTifs:
    def test_already_in_conversion_dir(self, sess_dir):
        path = str(sess_dir / 'conversion' / 'p0.tif')
        info = loaded(sess_dir, plane_tifs=[path])
        compat._update_loaded_fields(info)
        assert info['plane_tifs'] == [path]

    def test_moves_existing_file(self, sess_dir):
        old = sess_dir / 'p0.tif'
        old.write_bytes(b'tif')
        info = loaded(sess_dir, plane_tifs=[str(old)])
        compat._update_loaded_fields(info)
        new = sess_dir / 'conversion' / 'p0.tif'
        assert info['plane_tifs'] == [str(new)]
        assert new.read_bytes() == b'tif'
        assert not old.exists()

    def test_missing_file_path_still_updated(self, sess_dir):
        info = loaded(sess_dir, plane_tifs=[str(sess_dir / 'p0.tif')])
        compat._update_loaded_fields(info)
        assert info['plane_tifs'] == [str(sess_dir / 'conversion' / 'p0.tif')]

    def test_both_exist_uses_new_and_warns(self, sess_dir, caplog):
        old = sess_dir / 'p0.tif'
        old.write_bytes(b'old')
        (sess_dir / 'conversion').mkdir()
        new = sess_dir / 'conversion' / 'p0.tif'
        new.write_bytes(b'new')
        info = loaded(sess_dir, plane_tifs=[str(old)])
        with caplog.at_level(logging.WARNING):
            compat._update_loaded_fields(info)
        assert info['plane_tifs'] == [str(new)]
        assert new.read_bytes() == b'new' and old.exists()
        assert 'exists in both' in caplog.text


class TestMoveCnmfFit:
    def test_file_in_root_moved_to_cnmf_subdir(self, sess_dir):
        old = sess_dir / 'fit.hdf5'
        old.write_bytes(b'h5')
        info = loaded(sess_dir, cnmf_fit_filename=str(old))
        compat._update_loaded_fields(info)
        new = sess_dir / 'cnmf' / 'fit.hdf5'
        assert info['cnmf_fit_filename'] == str(new)
        assert new.read_bytes() == b'h5' and not old.exists()

    def test_missing_file_in_root_path_still_updated(self, sess_dir):
        info = loaded(sess_dir, cnmf_fit_filename=str(sess_dir / 'fit.hdf5'))
        compat._update_loaded_fields(info)
        assert info['cnmf_fit_filename'] == str(sess_dir / 'cnmf' / 'fit.hdf5')

    def test_mesmerize_subdir_path_updated_without_moving(self, sess_dir):
        (sess_dir / 'uuid1').mkdir()
        old = sess_dir / 'uuid1' / 'uuid1.hdf5'
        old.write_bytes(b'h5')
        info = loaded(sess_dir, cnmf_fit_filename=str(old))
        compat._update_loaded_fields(info)
        assert info['cnmf_fit_filename'] == str(sess_dir / 'cnmf' / 'uuid1' / 'uuid1.hdf5')
        assert old.exists() and not (sess_dir / 'cnmf').exists()

    def test_already_in_cnmf_subdir(self, sess_dir):
        path = str(sess_dir / 'cnmf' / 'uuid1' / 'uuid1.hdf5')
        info = loaded(sess_dir, cnmf_fit_filename=path)
        compat._update_loaded_fields(info)
        assert info['cnmf_fit_filename'] == path

    def test_outside_data_dir_unchanged(self, root_data_dir, sess_dir):
        path = str(root_data_dir / 'elsewhere' / 'fit.hdf5')
        info = loaded(sess_dir, cnmf_fit_filename=path)
        compat._update_loaded_fields(info)
        assert info['cnmf_fit_filename'] == path

    def test_no_fit(self, sess_dir):
        info = loaded(sess_dir, cnmf_fit_filename=None)
        compat._update_loaded_fields(info)
        assert info['cnmf_fit_filename'] is None
        assert not (sess_dir / 'cnmf').exists()

    def test_missing_data_dir_raises(self, sess_dir):
        with pytest.raises(RuntimeError, match='data_dir'):
            compat._update_loaded_fields({'sess_id': 4, 'sbx_files': [], 'cnmf_fit_filename': str(sess_dir / 'fit.hdf5')})

    def test_both_exist_uses_new_and_warns(self, sess_dir, caplog):
        old = sess_dir / 'fit.hdf5'
        old.write_bytes(b'old')
        (sess_dir / 'cnmf').mkdir()
        (sess_dir / 'cnmf' / 'fit.hdf5').write_bytes(b'new')
        info = loaded(sess_dir, cnmf_fit_filename=str(old))
        with caplog.at_level(logging.WARNING):
            compat._update_loaded_fields(info)
        assert info['cnmf_fit_filename'] == str(sess_dir / 'cnmf' / 'fit.hdf5')
        assert old.read_bytes() == b'old'
        assert 'exists in both' in caplog.text


class TestParamsFromLoadedFields:
    @pytest.fixture
    def fake_read(self, monkeypatch):
        calls = []
        def read_from_file(path):
            calls.append(path)
            return 'params from json'
        monkeypatch.setattr(compat.cmp.SessionAnalysisParams, 'read_from_file', read_from_file)
        return calls

    @pytest.fixture
    def fake_load_cnmf(self, monkeypatch):
        """Replaces cma.load_cnmf; set .result to what it should return. Records the filenames it is called with."""
        fake = SimpleNamespace(calls=[], result=None)
        def load_cnmf(cnmf_filename, quiet=True):
            fake.calls.append(cnmf_filename)
            return fake.result
        monkeypatch.setattr(cma, 'load_cnmf', load_cnmf)
        return fake

    def test_json_file_preferred(self, tmp_path, fake_read):
        (tmp_path / 'sess.json').write_text('{}')
        info = {'params': 'pickled params', 'cnmf_params': None, 'sess_filename': str(tmp_path / 'sess.pkl'), 'other': 1}
        assert compat._params_from_loaded_fields(info) == 'params from json'
        assert fake_read == [str(tmp_path / 'sess.json')]
        assert info == {'other': 1}  # params-related entries are removed

    def test_pickled_params_without_json(self, tmp_path, fake_read):
        info = {'params': 'pickled params', 'sess_filename': str(tmp_path / 'sess.pkl')}
        assert compat._params_from_loaded_fields(info) == 'pickled params'
        assert fake_read == []
        assert info == {}

    def test_no_params_raises(self, tmp_path):
        with pytest.raises(ValueError):
            compat._params_from_loaded_fields({'sess_filename': str(tmp_path / 'sess.pkl')})

    def test_legacy_fields_removed_with_pickled_params(self, tmp_path):
        """These are now in params (and several are read-only properties), so they must not be copied to the object"""
        info = {'params': 'pickled params', 'sess_filename': str(tmp_path / 'sess.pkl'), 'mouse_id': 123,
                'snr_type': 'gamma', 'highpass_cutoff': 0.5, 'crossplane_merge_thr': 0.7, 'odd_row_ndeads': [1]}
        compat._params_from_loaded_fields(info)
        assert info == {'mouse_id': 123}

    def cnmf_info(self, tmp_path, **fields) -> dict[str, Any]:
        """Fields of a session saved before SessionAnalysisParams existed (after _update_loaded_fields)"""
        return {'cnmf_params': CNMFParams(), 'sess_filename': str(tmp_path / 'sess.pkl'), 'rec_type': 'learning_ppc',
                'mc_result': None, **fields}

    def test_cnmf_params_legacy_fields_used(self, tmp_path):
        info = self.cnmf_info(tmp_path, snr_type='gamma', highpass_cutoff=0.5)
        params = compat._params_from_loaded_fields(info)
        assert params.eval_extra.snr_type == 'gamma'
        assert params.transposition.highpass_cutoff == 0.5
        assert 'snr_type' not in info and 'highpass_cutoff' not in info

    def test_cnmf_params_legacy_crossplane_merge_thr_used(self, tmp_path):
        params = compat._params_from_loaded_fields(self.cnmf_info(tmp_path, snr_type='normal', crossplane_merge_thr=0.7))
        assert params.cnmf_post.crossplane_merge_thr == 0.7

    @pytest.mark.parametrize('rec_type, channel', [('learning_ppc_dlx', 1), ('dlx_calibration', 1)])
    def test_cnmf_params_structural_rec_type_channel(self, tmp_path, rec_type, channel):
        params = compat._params_from_loaded_fields(self.cnmf_info(tmp_path, snr_type='normal', rec_type=rec_type))
        assert params.conversion.channel == channel

    def test_cnmf_params_fit_filename_kept(self, tmp_path, fake_load_cnmf):
        fit = str(tmp_path / 'cnmf' / 'fit.hdf5')
        info = self.cnmf_info(tmp_path, snr_type='normal', cnmf_fit_filename=fit)
        compat._params_from_loaded_fields(info)
        assert info['cnmf_fit_filename'] == fit
        assert fake_load_cnmf.calls == []  # snr_type was given, so no need to load

    def test_cnmf_params_seed_params_inferred_from_fit_dir(self, tmp_path):
        run_dir = tmp_path / 'cnmf' / 'uuid1'
        run_dir.mkdir(parents=True)
        np.save(run_dir / 'Ain_caiman_from_mean_medw_25.npy', np.zeros(1))
        info = self.cnmf_info(tmp_path, snr_type='normal', cnmf_fit_filename=str(run_dir / 'uuid1.hdf5'))
        params = compat._params_from_loaded_fields(info)
        assert params.cnmf_extra.seed_params.type == 'mean'
        assert params.cnmf_extra.seed_params.norm_medw == 25

    @pytest.mark.parametrize('gamma_vals, snr_type', [(None, 'normal'), (np.ones(3), 'gamma')])
    def test_cnmf_params_snr_type_inferred_from_fit(self, tmp_path, fake_load_cnmf, gamma_vals, snr_type):
        fit = str(tmp_path / 'cnmf' / 'fit.hdf5')
        fake_load_cnmf.result = SimpleNamespace(estimates=SimpleNamespace(snr_gamma_vals=gamma_vals))
        info = self.cnmf_info(tmp_path, cnmf_fit_filename=fit)
        params = compat._params_from_loaded_fields(info)
        assert params.eval_extra.snr_type == snr_type
        assert fake_load_cnmf.calls == [fit]
        assert info['cnmf_fit_filename'] == fit

    def test_cnmf_params_unloadable_fit_cleared(self, tmp_path, fake_load_cnmf):
        """Same as the SessionAnalysis.cnmf_fit property: CNMF results that can't be loaded are dropped"""
        info = self.cnmf_info(tmp_path, cnmf_fit_filename=str(tmp_path / 'cnmf' / 'fit.hdf5'))
        params = compat._params_from_loaded_fields(info)
        assert info['cnmf_fit_filename'] is None
        assert params.eval_extra.snr_type == 'normal'  # default


class TestFixMcResult:
    def test_fills_missing_dims_and_motion_params(self):
        motion = {'pw_rigid': True}
        sess = SimpleNamespace(mc_result=MCResult(mmap_files=('a.mmap',)), plane_size=(10, 20),
                               params=SimpleNamespace(motion=motion))
        compat._fix_mc_result(sess)  # type: ignore
        assert sess.mc_result.dims == (10, 20)
        assert sess.mc_result.motion_params == motion
        assert sess.mc_result.motion_params is not motion  # copied
        assert sess.mc_result.mmap_files == ('a.mmap',)

    def test_existing_values_kept(self):
        mc = MCResult(mmap_files=('a.mmap',), dims=(5, 5), motion_params={'x': 1})  # type: ignore
        sess = SimpleNamespace(mc_result=mc, plane_size=(10, 20), params=SimpleNamespace(motion={}))
        compat._fix_mc_result(sess)  # type: ignore
        assert sess.mc_result is mc

    def test_none(self):
        sess = SimpleNamespace(mc_result=None)
        compat._fix_mc_result(sess)  # type: ignore
        assert sess.mc_result is None


class _StopBeforeReconstruct(Exception):
    pass


@pytest.fixture
def blank_sess(monkeypatch) -> cma.SessionAnalysis:
    """
    A real SessionAnalysis in the state its constructor leaves it in right before calling
    reconstruct_sessdata_obj (e.g. cnmf_fit_filename and _frames_per_trial initialized to None).
    """
    captured = []
    def stop(sessdata, loaded_info):
        captured.append(sessdata)
        raise _StopBeforeReconstruct
    monkeypatch.setattr(cma, 'reconstruct_sessdata_obj', stop)
    with pytest.raises(_StopBeforeReconstruct):
        cma.SessionAnalysis(loaded_info={})
    return captured[0]


@pytest.fixture
def gridsearch_calls(monkeypatch, tmp_path) -> list[bool]:
    """
    Records calls to SessionAnalysis.get_gridsearch_results
    (the gridsearch_batch_path property calls it with allow_create=True, which creates a batch file)
    """
    calls = []
    def fake_get_gridsearch_results(self, allow_create=False):
        calls.append(allow_create)
        return SimpleNamespace(paths=SimpleNamespace(get_batch_path=lambda: tmp_path / 'cnmf' / 'batch.pickle'))
    monkeypatch.setattr(cma.SessionAnalysis, 'get_gridsearch_results', fake_get_gridsearch_results)
    return calls


class TestReconstruct:
    @staticmethod
    def old_info(tmp_path: Path, **fields) -> dict[str, Any]:
        """Fields as pickled by an older SessionAnalysis (paths relative to the root data dir), plus sess_filename"""
        return {'mouse_id': 123, 'sess_id': 4, 'data_dir': 'processed/learning_ppc/123',
                'sess_filename': str(tmp_path / 'sess.pkl'), 'frames_per_trial': [10, 20],
                'sbx_files': raw_files((4, 0), (4, 1)), **fields}

    def test_old_session_without_gridsearch_side_effect(self, blank_sess, root_data_dir, tmp_path, gridsearch_calls):
        params = SimpleNamespace(motion={})
        info = self.old_info(tmp_path, params=params, cnmf_fit_filename=None,
                             gridsearch_batch_path='processed/learning_ppc/123/cnmf/batch.pickle')
        compat.reconstruct_sessdata_obj(blank_sess, info)
        assert gridsearch_calls == []
        assert blank_sess.params is params
        assert blank_sess.data_dir == str(root_data_dir / 'processed' / 'learning_ppc' / '123')
        assert (blank_sess.rec_type, blank_sess.tag, blank_sess.source_sessions) == ('learning_ppc', None, [4])
        assert isinstance(blank_sess._frames_per_trial, np.ndarray)
        np.testing.assert_array_equal(blank_sess.frames_per_trial, [10, 20])
        assert blank_sess.sbx_files == [str(root_data_dir / 'raw' / 'learning_ppc' / '123' / f'123_004_00{t}')
                                        for t in range(2)]
        np.testing.assert_array_equal(blank_sess.source_session_per_trial, [4, 4])
        np.testing.assert_array_equal(blank_sess.trial_numbers, [0, 1])
        assert blank_sess.cnmf_fit_filename is None

    def test_legacy_params_fields_with_pickled_params(self, blank_sess, tmp_path, gridsearch_calls):
        """snr_type and highpass_cutoff are read-only properties now, so copying them to the object would raise"""
        info = self.old_info(tmp_path, params=SimpleNamespace(motion={}), snr_type='gamma', highpass_cutoff=0.5)
        compat.reconstruct_sessdata_obj(blank_sess, info)
        assert 'snr_type' not in vars(blank_sess) and 'highpass_cutoff' not in vars(blank_sess)

    @pytest.mark.parametrize('params_source', ['params', 'cnmf_params'])
    def test_fit_in_root_moved_to_cnmf_subdir(self, params_source, blank_sess, sess_dir, tmp_path,
                                              gridsearch_calls, monkeypatch):
        # validation needs real params files / CNMF results; out of scope here
        monkeypatch.setattr(compat, '_validate_or_write_missing_params_files', lambda sessdata: None)
        (sess_dir / 'fit.hdf5').write_bytes(b'h5')

        if params_source == 'params':
            fields: dict[str, Any] = {'params': SimpleNamespace(motion={})}
        else:
            # snr_type is given so _params_from_loaded_fields doesn't try to load the fake fit file to infer it
            fields = {'cnmf_params': CNMFParams(), 'snr_type': 'normal'}
        info = self.old_info(tmp_path, cnmf_fit_filename='processed/learning_ppc/123/fit.hdf5', **fields)

        compat.reconstruct_sessdata_obj(blank_sess, info)
        assert blank_sess.cnmf_fit_filename == str(sess_dir / 'cnmf' / 'fit.hdf5')
        assert (sess_dir / 'cnmf' / 'fit.hdf5').read_bytes() == b'h5'
        assert gridsearch_calls == []
