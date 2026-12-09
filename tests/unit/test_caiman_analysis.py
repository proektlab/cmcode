"""
Tests for cmcode.caiman_analysis: constructing a SessionAnalysis (finding raw files, reading metadata, initial params),
naming helpers, and small helpers/properties.
Pipeline stages are tested in test_caiman_analysis_stages.py and saving/loading/export in test_caiman_analysis_io.py.

Scanbox file access is faked (caiman_analysis_helpers.FakeScanbox); raw files are empty, touched .sbx files.
"""
from datetime import date, datetime
import json
import logging
import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from cmcode import caiman_analysis as cma, caiman_params as cmp
from cmcode.util.types import NoBatchFileError
from tests.helpers import get_raw_dir, touch_trials
from tests.unit.caiman_analysis_helpers import (
    MOUSE, FakeScanbox, fake_metadata, processed_dir, write_batch)


# all paths are under a temporary root data dir, and no real cluster is started
pytestmark = pytest.mark.usefixtures('root_data_dir', 'no_root_mappings', 'fake_cluster')


def write_mouse_params(root: Path, params: dict[str, Any], mouse=MOUSE):
    (root / 'mouse_params').mkdir(exist_ok=True)
    (root / 'mouse_params' / f'params_{mouse}.json').write_text(json.dumps(params))


class TestGetMouseParams:
    def test_no_file_gives_no_overrides(self):
        assert cma.get_mouse_params(MOUSE) == {}

    def test_reads_json_without_comment(self, root_data_dir):
        write_mouse_params(root_data_dir, {'_comment': 'why', 'motion': {'max_deviation_rigid': 3}})
        assert cma.get_mouse_params(MOUSE) == {'motion': {'max_deviation_rigid': 3}}
        assert cma.get_mouse_params(456) == {}


class TestSessionAnalysisFilePattern:
    @pytest.mark.parametrize('mouse_id, sess_id, tag, expected', [
        (123, 4, None, '123_004_%dt.pkl'),
        (123, 4, 'ds2', '123_004_ds2_%dt.pkl'),
        ('abc12', 12, None, 'abc12_012_%dt.pkl'),
        (123, '4', None, '123_004_%dt.pkl'),
        (123, '4_ds2', None, '123_004_ds2_%dt.pkl'),
        (123, '004ds2', None, '123_004_ds2_%dt.pkl'),
    ])
    def test_pattern(self, mouse_id, sess_id, tag, expected):
        assert cma.get_session_analysis_file_pattern(mouse_id, sess_id, tag=tag) == expected

    def test_string_session_and_tag_raises(self):
        with pytest.raises(ValueError):
            cma.get_session_analysis_file_pattern(123, '4_ds2', tag='other')


class TestGetBatchForSession:
    def test_creates_batch_in_cnmf_subdir(self, root_data_dir):
        batch = cma.get_batch_for_session(MOUSE, 4)
        expected = processed_dir(root_data_dir) / 'cnmf' / '123_004_batch.pickle'
        assert expected.is_file()
        assert batch.paths.get_batch_path() == expected.resolve()
        assert len(batch) == 0

    def test_name_with_tag_or_session_name(self, root_data_dir):
        cma.get_batch_for_session(MOUSE, 4, tag='ds2')
        cma.get_batch_for_session(MOUSE, '5_ds2')
        cnmf_dir = processed_dir(root_data_dir) / 'cnmf'
        assert {p.name for p in cnmf_dir.iterdir()} == {'123_004_ds2_batch.pickle', '123_005_ds2_batch.pickle'}

    def test_string_session_and_tag_raises(self):
        with pytest.raises(ValueError):
            cma.get_batch_for_session(MOUSE, '4_ds2', tag='other')

    def test_missing_without_create_raises(self, root_data_dir):
        data_dir = processed_dir(root_data_dir)
        data_dir.mkdir(parents=True)
        with pytest.raises(NoBatchFileError):
            cma.get_batch_for_session(MOUSE, 4, data_dir=str(data_dir), create=False)
        assert not (data_dir / 'cnmf').exists()

    def test_existing_batch_loaded(self, root_data_dir):
        data_dir = str(processed_dir(root_data_dir))
        write_batch(data_dir, {'u1': True, 'u2': False})
        batch = cma.get_batch_for_session(MOUSE, 4, create=False)
        assert list(batch.uuid) == ['u1', 'u2']

    def test_explicit_data_dir_ignores_rec_type(self, root_data_dir):
        data_dir = root_data_dir / 'elsewhere'
        cma.get_batch_for_session(MOUSE, 4, rec_type='other', data_dir=str(data_dir))
        assert (data_dir / 'cnmf' / '123_004_batch.pickle').is_file()
        assert not (root_data_dir / 'processed' / 'other').exists()

    def test_batch_in_old_location_moved(self, root_data_dir):
        data_dir = str(processed_dir(root_data_dir))
        new_path = write_batch(data_dir, {'u1': True})
        old_path = Path(data_dir) / new_path.name
        new_path.rename(old_path)
        batch = cma.get_batch_for_session(MOUSE, 4, create=False)
        assert list(batch.uuid) == ['u1']
        assert new_path.is_file() and not old_path.exists()


class TestConstruction:
    def test_finds_files_of_session(self, make_sess, root_data_dir):
        raw_dir = get_raw_dir(root_data_dir)
        touch_trials(raw_dir, 5, [0])  # other session
        (raw_dir / '123_004_000.mat').touch()
        sess = make_sess(4, trials=[2, 0, 1])

        assert sess.sbx_files == [str(raw_dir / f'123_004_00{t}') for t in range(3)]  # sorted, extension removed
        assert (sess.mouse_id, sess.sess_id, sess.rec_type, sess.tag) == (MOUSE, 4, 'learning_ppc', None)
        assert list(sess.source_sessions) == [4]
        np.testing.assert_array_equal(sess.source_session_per_trial, [4, 4, 4])
        np.testing.assert_array_equal(sess.trial_numbers, [0, 1, 2])

    def test_data_dir_created(self, make_sess, root_data_dir):
        sess = make_sess()
        assert sess.data_dir == str(processed_dir(root_data_dir))
        assert os.path.isdir(sess.data_dir)

    def test_other_rec_type(self, root_data_dir, fake_scanbox):
        touch_trials(get_raw_dir(root_data_dir, rec_type='dlx'), 4, [0])
        sess = cma.SessionAnalysis(MOUSE, 4, rec_type='dlx')
        assert sess.rec_type == 'dlx'
        assert sess.data_dir == str(processed_dir(root_data_dir, rec_type='dlx'))
        assert sess.sbx_files == [str(get_raw_dir(root_data_dir, rec_type='dlx') / '123_004_000')]

    def test_trials_to_include(self, make_sess):
        sess = make_sess(trials=range(4), trials_to_include=[0, 2])
        np.testing.assert_array_equal(sess.trial_numbers, [0, 2])
        assert [os.path.basename(f) for f in sess.sbx_files] == ['123_004_000', '123_004_002']

    def test_trials_to_exclude(self, make_sess):
        sess = make_sess(trials=range(4), trials_to_exclude=[1])
        np.testing.assert_array_equal(sess.trial_numbers, [0, 2, 3])

    def test_trials_per_session_rejected_for_single_session(self, make_sess):
        """Without source_sessions, the session is scalar, so trials must be given as a flat list"""
        with pytest.raises(TypeError):
            make_sess(trials=range(4), trials_to_include=[[0, 2, 3]], trials_to_exclude=[[3]])

    def test_multiple_source_sessions(self, root_data_dir, fake_scanbox):
        """Files are concatenated in source session order; trial numbers are relative to each source session"""
        raw_dir = get_raw_dir(root_data_dir)
        touch_trials(raw_dir, 4, [0, 1])
        touch_trials(raw_dir, 6, [0, 1, 2])
        sess = cma.SessionAnalysis(MOUSE, 4, source_sessions=[4, 6], tag='cat')
        assert [os.path.basename(f) for f in sess.sbx_files] == [
            '123_004_000', '123_004_001', '123_006_000', '123_006_001', '123_006_002']
        np.testing.assert_array_equal(sess.source_session_per_trial, [4, 4, 6, 6, 6])
        np.testing.assert_array_equal(sess.trial_numbers, [0, 1, 0, 1, 2])
        assert list(sess.source_sessions) == [4, 6]
        assert sess.sess_id == 4

    def test_multiple_source_sessions_with_trials_per_session(self, root_data_dir, fake_scanbox):
        raw_dir = get_raw_dir(root_data_dir)
        touch_trials(raw_dir, 4, [0, 1])
        touch_trials(raw_dir, 6, [0, 1, 2])
        sess = cma.SessionAnalysis(MOUSE, 4, source_sessions=[4, 6], tag='cat',
                                   trials_to_include=[[1], None], trials_to_exclude=[None, [0]])
        np.testing.assert_array_equal(sess.source_session_per_trial, [4, 6, 6])
        np.testing.assert_array_equal(sess.trial_numbers, [1, 1, 2])

    def test_no_files_raises(self, root_data_dir, fake_scanbox):
        get_raw_dir(root_data_dir)
        with pytest.raises(RuntimeError, match=cma.NO_FILES_MSG):
            cma.SessionAnalysis(MOUSE, 4)

    def test_empty_source_sessions_raises(self, make_sess):
        with pytest.raises(ValueError):
            make_sess(source_sessions=[])

    def test_first_source_session_mismatch_warns(self, root_data_dir, fake_scanbox, caplog):
        touch_trials(get_raw_dir(root_data_dir), 6, [0])
        with caplog.at_level(logging.WARNING):
            sess = cma.SessionAnalysis(MOUSE, 4, source_sessions=[6])
        assert 'First source session does not match' in caplog.text
        np.testing.assert_array_equal(sess.source_session_per_trial, [6])

    def test_empty_tag_means_no_tag(self, make_sess, caplog):
        with caplog.at_level(logging.WARNING):
            sess = make_sess(tag='')
        assert sess.tag is None
        assert 'Empty string tag' in caplog.text

    @pytest.mark.parametrize('tag', ['2nd', '_x'])
    def test_ambiguous_tag_raises(self, make_sess, tag):
        with pytest.raises(ValueError):
            make_sess(tag=tag)

    def test_metadata_read_from_first_file(self, make_sess, fake_scanbox: FakeScanbox):
        sess = make_sess(trials=[3, 5])
        assert fake_scanbox.meta_calls == [sess.sbx_files[0]]
        assert sess.metadata['frame_size'] == [30, 40]
        assert all(type(sz) is int for sz in sess.metadata['frame_size'])

    def test_read_metadata_from_other_file(self, make_sess, fake_scanbox: FakeScanbox):
        sess = make_sess(trials=[3, 5])
        sess.read_metadata(file_ind=1)
        assert fake_scanbox.meta_calls[-1] == sess.sbx_files[1]
        assert sess.metadata['filename'] == '123_004_005.sbx'


class TestInitialParams:
    def test_defaults_from_metadata(self, make_sess, fake_scanbox: FakeScanbox):
        sess = make_sess()
        assert sess.params.data.fr == fake_scanbox.metadata['frame_rate']
        assert sess.downsample_factor is None
        assert sess.snr_type == 'gamma'
        assert sess.params.quality.min_SNR == cmp.quality_params['gamma']['min_SNR']

    def test_downsample_factor(self, make_sess, fake_scanbox: FakeScanbox):
        sess = make_sess(downsample_factor=2)
        assert sess.downsample_factor == 2
        assert sess.params.conversion.downsample_factor == 2
        assert sess.params.data.fr == fake_scanbox.metadata['frame_rate'] / 2

    def test_mouse_params_applied(self, make_sess, root_data_dir):
        write_mouse_params(root_data_dir, {'transposition': {'highpass_cutoff': 0.5}, 'motion': {'max_deviation_rigid': 3}})
        sess = make_sess()
        assert sess.highpass_cutoff == 0.5
        assert sess.params.motion.max_deviation_rigid == 3

    def test_param_overrides_applied_after_mouse_params(self, make_sess, root_data_dir):
        write_mouse_params(root_data_dir, {'transposition': {'highpass_cutoff': 0.5, 'blur_kernel_size': 3}})
        sess = make_sess(param_overrides={'transposition': {'highpass_cutoff': 0.2}})
        assert sess.highpass_cutoff == 0.2
        assert sess.params.transposition.blur_kernel_size == 3

    @pytest.mark.parametrize('source', ['mouse_params', 'param_overrides'])
    def test_snr_type_override_also_sets_quality_defaults(self, make_sess, root_data_dir, source):
        """The default quality params depend on snr_type, so an snr_type override must be known when making them"""
        override = {'eval_extra': {'snr_type': 'normal'}}
        if source == 'mouse_params':
            write_mouse_params(root_data_dir, override)
            sess = make_sess()
        else:
            sess = make_sess(param_overrides=override)
        assert sess.snr_type == 'normal'
        assert sess.params.quality.min_SNR == cmp.quality_params['normal']['min_SNR']

    def test_param_override_snr_type_wins_over_mouse_params_for_quality_defaults(self, make_sess, root_data_dir):
        write_mouse_params(root_data_dir, {'eval_extra': {'snr_type': 'normal'}})
        sess = make_sess(param_overrides={'eval_extra': {'snr_type': 'gamma'}})
        assert sess.snr_type == 'gamma'
        assert sess.params.quality.min_SNR == cmp.quality_params['gamma']['min_SNR']

    def test_unknown_override_group_raises(self, make_sess):
        with pytest.raises(RuntimeError):
            make_sess(param_overrides={'not_a_group': {'x': 1}})


class TestFramesPerTrial:
    def test_read_lazily_from_each_file(self, make_sess, fake_scanbox: FakeScanbox):
        fake_scanbox.frames = {'123_004_000': 10, '123_004_001': 12, '123_004_002': 7}
        sess = make_sess(downsample_factor=2)  # downsampling doesn't matter
        assert sess._frames_per_trial is None
        np.testing.assert_array_equal(sess.frames_per_trial, [10, 12, 7])

    def test_cached(self, make_sess, fake_scanbox: FakeScanbox):
        sess = make_sess()
        first = sess.frames_per_trial
        fake_scanbox.frames = {'123_004_000': 99}
        assert sess.frames_per_trial is first


class TestScanDay:
    def test_from_metadata_ended_time(self, make_sess):
        assert make_sess().scan_day == date(2025, 3, 4)

    def set_mtime(self, path: str, day: date):
        stamp = datetime(day.year, day.month, day.day, 12).timestamp()
        os.utime(path, (stamp, stamp))

    def test_from_most_common_file_date(self, make_sess, fake_scanbox: FakeScanbox, caplog):
        fake_scanbox.metadata['ended_time'] = None
        sess = make_sess()
        for file, day in zip(sess.sbx_files, [date(2024, 1, 2), date(2024, 1, 3), date(2024, 1, 3)]):
            self.set_mtime(file + '.sbx', day)
        with caplog.at_level(logging.WARNING):
            assert sess.scan_day == date(2024, 1, 3)
        assert 'Multiple recording dates' in caplog.text

    def test_mat_file_used_if_sbx_missing(self, make_sess, fake_scanbox: FakeScanbox):
        fake_scanbox.metadata['ended_time'] = None
        sess = make_sess(trials=[0])
        os.remove(sess.sbx_files[0] + '.sbx')
        Path(sess.sbx_files[0] + '.mat').touch()
        self.set_mtime(sess.sbx_files[0] + '.mat', date(2023, 5, 6))
        assert sess.scan_day == date(2023, 5, 6)


class TestDerivedProperties:
    def test_sample_rate_accounts_for_downsampling(self, make_sess, fake_scanbox: FakeScanbox):
        assert make_sess().sample_rate == fake_scanbox.metadata['frame_rate']
        assert make_sess(downsample_factor=3).sample_rate == fake_scanbox.metadata['frame_rate'] / 3

    def test_plane_size_and_crop(self, make_sess):
        sess = make_sess()
        assert tuple(sess.plane_size) == (30, 40)
        sess.update_params({'conversion': {'crop': {'left': 2, 'right': 3, 'top': 1, 'bottom': 0}}})
        assert tuple(sess.plane_size) == (29, 35)
        ys, xs = sess.crop_slices
        assert (ys.start, ys.stop, xs.start, xs.stop) == (1, 30, 2, 37)

    def test_param_properties_mirror_params(self, make_sess):
        sess = make_sess(param_overrides={'cnmf_post': {'crossplane_merge_thr': 0.7}, 'transposition': {'highpass_cutoff': 0.3}})
        assert sess.crossplane_merge_thr == 0.7
        assert sess.highpass_cutoff == 0.3
        assert sess.snr_type == sess.params.eval_extra.snr_type


class TestGetTifFilePath:
    def test_plane_and_3d_names(self, make_sess):
        sess = make_sess()
        conv_dir = os.path.join(sess.data_dir, 'conversion')
        assert sess.get_tif_file_path(plane=1) == os.path.join(conv_dir, '123_004_plane1.tif')
        assert sess.get_tif_file_path(plane=None) == os.path.join(conv_dir, '123_004.tif')

    def test_tag_included(self, make_sess):
        sess = make_sess(tag='ds2')
        assert os.path.basename(sess.get_tif_file_path(plane=0)) == '123_004_ds2_plane0.tif'


class TestRelativeDepths:
    def test_single_plane(self, make_sess):
        np.testing.assert_array_equal(make_sess().get_relative_depths(), [0.])

    def test_top_plane_is_zero(self, make_sess, fake_scanbox: FakeScanbox):
        fake_scanbox.metadata = fake_metadata(num_planes=3, etl_pos=[100, 70, 45])
        np.testing.assert_array_equal(make_sess().get_relative_depths(), [0, -30, -55])

    def test_multiplane_without_etl_raises(self, make_sess, fake_scanbox: FakeScanbox):
        fake_scanbox.metadata = fake_metadata(num_planes=2, etl_pos=[])
        with pytest.raises(RuntimeError):
            make_sess().get_relative_depths()


def set_footprints(sess: cma.SessionAnalysis, A, dims=None):
    """Give sess a fake CNMF fit with the given footprints"""
    sess.cnmf_fit_filename = 'fit.hdf5'
    sess._cnmf_fit = SimpleNamespace(estimates=SimpleNamespace(A=A, dims=dims))  # type: ignore


class TestFootprints:
    @pytest.fixture
    def two_plane_sess(self, make_sess, fake_scanbox: FakeScanbox) -> cma.SessionAnalysis:
        fake_scanbox.metadata = fake_metadata(num_planes=2, frame_size=(4, 5), etl_pos=[0, -20])
        return make_sess()

    def plane_images(self, plane: int, y: int, x: int) -> np.ndarray:
        """(planes, Y, X) image with a single pixel set"""
        img = np.zeros((2, 4, 5))
        img[plane, y, x] = 1.
        return img

    def test_no_cnmf_raises(self, two_plane_sess):
        with pytest.raises(RuntimeError):
            two_plane_sess.get_footprints()

    def test_get_footprints_subset(self, two_plane_sess, make_footprints):
        A = make_footprints(self.plane_images(0, 1, 1), self.plane_images(1, 2, 3), self.plane_images(1, 0, 0))
        set_footprints(two_plane_sess, A)
        sub = two_plane_sess.get_footprints(cell_indexer=np.array([2, 0]))
        assert sparse.issparse(sub) and sub.format == 'csc'
        np.testing.assert_array_equal(sub.toarray(), A.toarray()[:, [2, 0]])

    def test_get_footprints_index_out_of_range(self, two_plane_sess, make_footprints):
        set_footprints(two_plane_sess, make_footprints(self.plane_images(0, 1, 1)))
        with pytest.raises(ValueError):
            two_plane_sess.get_footprints(cell_indexer=np.array([3]))

    def test_realigned_needs_mcorr(self, two_plane_sess, make_footprints):
        set_footprints(two_plane_sess, make_footprints(self.plane_images(0, 1, 1)))
        with pytest.raises(RuntimeError):
            two_plane_sess.get_footprints(realigned_from_mcorr=True)

    def test_realigned_with_zero_shifts_unchanged(self, two_plane_sess, make_footprints, monkeypatch):
        A = make_footprints(self.plane_images(0, 1, 1), self.plane_images(1, 2, 3))
        set_footprints(two_plane_sess, A)
        two_plane_sess.mc_result = SimpleNamespace(
            get_min_rigid_shifts_to_align=lambda: pd.DataFrame({'y': [0., 0.], 'x': [0., 0.]}))
        np.testing.assert_array_equal(two_plane_sess.get_footprints(realigned_from_mcorr=True).toarray(), A.toarray())

    def test_xy_footprints_collapse_planes(self, two_plane_sess, make_footprints):
        A = make_footprints(self.plane_images(0, 1, 1) * 2, self.plane_images(1, 2, 3))
        set_footprints(two_plane_sess, A)
        xy = two_plane_sess.get_xy_footprints(normalize=False)
        assert xy.shape == (20, 2)
        expected = make_footprints(self.plane_images(0, 1, 1)[0] * 2, self.plane_images(1, 2, 3)[1])
        np.testing.assert_array_equal(xy.toarray(), expected.toarray())

    def test_coms_3d(self, two_plane_sess, make_footprints):
        A = make_footprints(self.plane_images(0, 1, 2), self.plane_images(1, 3, 4))
        set_footprints(two_plane_sess, A)
        coms = two_plane_sess.get_coms_3d(unit='pixels')
        np.testing.assert_allclose(coms[['y', 'x', 'plane']].to_numpy(dtype=float), [[1, 2, 0], [3, 4, 1]])

    def test_dims_in_um(self, two_plane_sess, fake_scanbox: FakeScanbox):
        set_footprints(two_plane_sess, None, dims=(4, 10))
        y, x = two_plane_sess.get_dims_in_um()
        umpp_x, umpp_y = fake_scanbox.metadata['um_per_pixel_x'], fake_scanbox.metadata['um_per_pixel_y']
        assert isinstance(y, slice) and isinstance(x, slice)
        assert (y.start, y.stop, y.step) == (0, 4 * umpp_y, umpp_y)
        assert (x.start, x.stop, x.step) == (0, 10 * umpp_x, umpp_x)

    def test_dims_in_um_3d_uses_etl(self, two_plane_sess):
        set_footprints(two_plane_sess, None, dims=(4, 5, 2))
        assert two_plane_sess.get_dims_in_um()[2] == [0, -20]


class TestSetupCluster:
    def test_deprecated_wrapper_forwards_to_cluster(self, monkeypatch, caplog):
        calls = []
        monkeypatch.setattr(cma, 'cluster', SimpleNamespace(start=lambda *args, **kwargs: calls.append((args, kwargs))))
        with caplog.at_level(logging.WARNING):
            cma.setup_cluster(backend='single', n_cores_to_exclude=2)
        assert calls == [((), {'backend': 'single', 'n_cores_to_exclude': 2})]
        assert 'deprecated' in caplog.text
