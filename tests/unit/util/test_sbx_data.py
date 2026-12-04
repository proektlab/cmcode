"""Tests for cmcode.util.sbx_data, with Scanbox file access replaced by in-memory fakes"""
import logging
import os

import numpy as np
import pytest

from cmcode.util import sbx_data


class FakeSbx:
    """In-memory stand-in for caiman.utils.sbx_utils, keyed by filename. Data arrays are (frames, Y, X)."""
    def __init__(self):
        self.data: dict[str, np.ndarray] = {}
        self.ndead: dict[str, int] = {}
        self.read_calls: list[dict] = []

    def add(self, name: str, data: np.ndarray, ndead=0):
        self.data[name] = data
        self.ndead[name] = ndead

    def sbx_shape(self, filename, info=None):
        frames, y, x = self.data[filename].shape
        return (1, x, y, 1, frames)  # (chans, X, Y, Z, frames)

    def get_odd_row_ndead(self, filename):
        return self.ndead[filename]

    def sbxread(self, filename, subindices, **kwargs):
        self.read_calls.append({'filename': filename, 'subindices': subindices, **kwargs})
        t, y, x = tuple(subindices) + (slice(None),) * (3 - len(subindices))
        data = self.data[filename][t][:, y][:, :, x]
        return data.astype(kwargs.get('dtype') or data.dtype)


@pytest.fixture
def fake_sbx(monkeypatch) -> FakeSbx:
    fake = FakeSbx()
    for name in ('sbx_shape', 'get_odd_row_ndead', 'sbxread'):
        monkeypatch.setattr(sbx_data.sbx_utils, name, getattr(fake, name))
    return fake


@pytest.fixture
def three_files(fake_sbx) -> list[str]:
    """3 files of 10 frames each, (4, 6) pixels, with values = global frame index * 100 + pixel index"""
    names = ['f0', 'f1', 'f2']
    pix = np.arange(24.).reshape(4, 6)
    for k, name in enumerate(names):
        frames = np.arange(10 * k, 10 * (k + 1))
        fake_sbx.add(name, frames[:, None, None] * 100. + pix[None], ndead=2)
    return names


def all_frames(fake_sbx: FakeSbx, names) -> np.ndarray:
    return np.concatenate([fake_sbx.data[n] for n in names])


class TestSubindsPerFile:
    def test_contiguous_slice(self, three_files):
        frames_map, total, dims = sbx_data.subinds_per_file(three_files, slice(5, 25))
        assert frames_map == {0: slice(5, 10, 1), 1: slice(0, 10, 1), 2: slice(0, 5, 1)}
        assert total == 20
        assert dims == (4, 6, 1)  # (Y, X, Z)

    def test_int_means_first_n(self, three_files):
        frames_map, total, _ = sbx_data.subinds_per_file(three_files, 15)
        assert frames_map == {0: slice(0, 10, 1), 1: slice(0, 5, 1)}
        assert total == 15

    def test_step(self, three_files):
        frames_map, total, _ = sbx_data.subinds_per_file(three_files, slice(0, 30, 3))
        assert total == 10
        # each per-file slice must select exactly the requested frames
        selected = np.concatenate([np.arange(10)[frames_map[k]] + 10 * k for k in sorted(frames_map)])
        np.testing.assert_array_equal(selected, np.arange(0, 30, 3))

    def test_negative_step(self, three_files):
        frames_map, total, _ = sbx_data.subinds_per_file(three_files, slice(None, None, -2))
        assert total == 15
        selected = np.concatenate([np.arange(10)[frames_map[k]] + 10 * k for k in sorted(frames_map)])
        np.testing.assert_array_equal(np.sort(selected), np.arange(1, 30, 2))

    def test_mismatched_dims(self, fake_sbx):
        fake_sbx.add('a', np.zeros((2, 4, 6)))
        fake_sbx.add('b', np.zeros((2, 4, 5)))
        with pytest.raises(RuntimeError):
            sbx_data.subinds_per_file(['a', 'b'], 1)

    def test_empty(self, fake_sbx):
        with pytest.raises(RuntimeError):
            sbx_data.subinds_per_file([], 1)


class TestAverageRawFrames:
    def test_mean_across_files(self, fake_sbx, three_files):
        res = sbx_data.average_raw_frames(three_files, slice(5, 25), crop_dead=False, quiet=True)
        np.testing.assert_allclose(res, all_frames(fake_sbx, three_files)[5:25].mean(axis=0))

    def test_step(self, fake_sbx, three_files):
        res = sbx_data.average_raw_frames(three_files, slice(1, 30, 4), crop_dead=False, quiet=True)
        np.testing.assert_allclose(res, all_frames(fake_sbx, three_files)[1:30:4].mean(axis=0))

    def test_crop_dead(self, fake_sbx, three_files):
        res = sbx_data.average_raw_frames(three_files, 12, quiet=True)
        np.testing.assert_allclose(res, all_frames(fake_sbx, three_files)[:12, :, 2:].mean(axis=0))

    def test_crop_dead_with_offset(self, fake_sbx, three_files):
        # dead columns are reduced by odd_row_offset // 2
        res = sbx_data.average_raw_frames(three_files, 12, odd_row_offset=2, quiet=True)
        assert res.shape == (4, 5)
        assert fake_sbx.read_calls[0]['odd_row_offset'] == 2

    def test_crop_dead_with_row_subinds(self, fake_sbx, three_files):
        res = sbx_data.average_raw_frames(three_files, 12, subinds_spatial=(slice(1, 3),), quiet=True)
        np.testing.assert_allclose(res, all_frames(fake_sbx, three_files)[:12, 1:3, 2:].mean(axis=0))

    def test_crop_dead_with_column_subinds(self, fake_sbx, three_files):
        res = sbx_data.average_raw_frames(three_files, 12, subinds_spatial=(slice(None), slice(1, 5)), quiet=True)
        # columns 1-4 requested, minus the 2 dead columns -> 2-4
        np.testing.assert_allclose(res, all_frames(fake_sbx, three_files)[:12, :, 2:5].mean(axis=0))

    def test_read_arguments(self, fake_sbx, three_files):
        sbx_data.average_raw_frames(three_files, 5, channel=1, plane=0, dtype=np.float32, quiet=True)
        (call,) = fake_sbx.read_calls
        assert call['filename'] == 'f0'
        assert call['channel'] == 1 and call['plane'] == 0
        assert call['odd_row_ndead'] == 0 and call['interp'] is False
        assert call['dtype'] == np.float32


class TestSessIdsAndTrialNumbers:
    def test_extract(self):
        files = [os.path.join('dir', '123_001_002.sbx'), os.path.join('dir', '123_004_010'),
                 'bad.sbx', os.path.join('dir', '123_001_x.sbx')]
        sess_ids, numbers, valid = sbx_data.get_sess_ids_and_trial_numbers_from_files(files)
        np.testing.assert_array_equal(sess_ids, [1, 4])
        np.testing.assert_array_equal(numbers, [2, 10])
        np.testing.assert_array_equal(valid, [True, True, False, False])
        assert sess_ids.dtype.kind == 'i' and numbers.dtype.kind == 'i' and valid.dtype == bool

    def test_string_mouse_id(self):
        sess_ids, numbers, valid = sbx_data.get_sess_ids_and_trial_numbers_from_files(['abc12_003_007.sbx'])
        np.testing.assert_array_equal(sess_ids, [3])
        np.testing.assert_array_equal(numbers, [7])
        np.testing.assert_array_equal(valid, [True])


@pytest.fixture
def raw_dir(root_data_dir):
    d = root_data_dir / 'raw' / 'learning_ppc' / '123'
    d.mkdir(parents=True)
    return d


def touch_trials(raw_dir, sess: int, trials, mouse='123'):
    for tr in trials:
        (raw_dir / f'{mouse}_{sess:03d}_{tr:03d}.sbx').touch()


def sess_trial_pairs(sess_ids, numbers) -> list[tuple[int, int]]:
    return list(zip(sess_ids.tolist(), numbers.tolist()))


class TestFindSessSbxFiles:
    def test_single_session(self, raw_dir):
        touch_trials(raw_dir, 1, [2, 0, 3, 1])
        touch_trials(raw_dir, 2, [0])
        (raw_dir / '123_001_000.mat').touch()
        files, sess_ids, numbers = sbx_data.find_sess_sbx_files(123, 1)
        assert files == [str(raw_dir / f'123_001_{t:03d}.sbx') for t in range(4)]
        np.testing.assert_array_equal(sess_ids, [1, 1, 1, 1])
        np.testing.assert_array_equal(numbers, [0, 1, 2, 3])
        assert sess_ids.dtype.kind == 'i' and numbers.dtype.kind == 'i'

    def test_remove_ext(self, raw_dir):
        touch_trials(raw_dir, 1, [0])
        files, _, _ = sbx_data.find_sess_sbx_files(123, 1, remove_ext=True)
        assert files == [str(raw_dir / '123_001_000')]

    def test_include_exclude(self, raw_dir):
        touch_trials(raw_dir, 1, range(4))
        files, sess_ids, numbers = sbx_data.find_sess_sbx_files(123, 1, trials_to_include=[1, 3])
        assert [os.path.basename(f) for f in files] == ['123_001_001.sbx', '123_001_003.sbx']
        np.testing.assert_array_equal(sess_ids, [1, 1])
        np.testing.assert_array_equal(numbers, [1, 3])
        _, sess_ids, numbers = sbx_data.find_sess_sbx_files(123, 1, trials_to_exclude=[0])
        np.testing.assert_array_equal(sess_ids, [1, 1, 1])
        np.testing.assert_array_equal(numbers, [1, 2, 3])

    def test_missing_requested_trial_warns(self, raw_dir, caplog):
        touch_trials(raw_dir, 1, range(2))
        with caplog.at_level(logging.WARNING):
            _, _, numbers = sbx_data.find_sess_sbx_files(123, 1, trials_to_include=[1, 7])
        np.testing.assert_array_equal(numbers, [1])
        assert 'Not all requested trials were found' in caplog.text

    def test_file_without_trial_number_ignored(self, raw_dir, caplog):
        touch_trials(raw_dir, 1, range(2))
        (raw_dir / '123_001_abc.sbx').touch()
        with caplog.at_level(logging.WARNING):
            files, sess_ids, numbers = sbx_data.find_sess_sbx_files(123, 1)
        assert len(files) == 2
        np.testing.assert_array_equal(sess_ids, [1, 1])
        np.testing.assert_array_equal(numbers, [0, 1])
        assert 'no trial number' in caplog.text

    def test_numpy_session_id(self, raw_dir):
        touch_trials(raw_dir, 1, range(2))
        files, sess_ids, _ = sbx_data.find_sess_sbx_files(123, np.int64(1))
        assert len(files) == 2
        np.testing.assert_array_equal(sess_ids, [1, 1])

    def test_multiple_sessions_numbers_relative_to_session(self, raw_dir):
        touch_trials(raw_dir, 1, range(4))
        touch_trials(raw_dir, 2, range(3))
        files, sess_ids, numbers = sbx_data.find_sess_sbx_files(123, [1, 2])
        assert len(files) == 7
        assert os.path.basename(files[4]) == '123_002_000.sbx'
        np.testing.assert_array_equal(sess_ids, [1, 1, 1, 1, 2, 2, 2])
        np.testing.assert_array_equal(numbers, [0, 1, 2, 3, 0, 1, 2])

    def test_multiple_sessions_with_gap(self, raw_dir):
        """Trial numbers are taken from the filenames, so gaps don't shift later sessions' numbers"""
        touch_trials(raw_dir, 1, [0, 1, 3])
        touch_trials(raw_dir, 2, [0, 1])
        _, sess_ids, numbers = sbx_data.find_sess_sbx_files(123, [1, 2])
        assert sess_trial_pairs(sess_ids, numbers) == [(1, 0), (1, 1), (1, 3), (2, 0), (2, 1)]

    def test_session_order_follows_argument(self, raw_dir):
        touch_trials(raw_dir, 1, range(2))
        touch_trials(raw_dir, 2, range(1))
        files, sess_ids, numbers = sbx_data.find_sess_sbx_files(123, [2, 1])
        assert [os.path.basename(f) for f in files] == ['123_002_000.sbx', '123_001_000.sbx', '123_001_001.sbx']
        assert sess_trial_pairs(sess_ids, numbers) == [(2, 0), (1, 0), (1, 1)]

    def test_multiple_sessions_per_session_include(self, raw_dir):
        touch_trials(raw_dir, 1, range(4))
        touch_trials(raw_dir, 2, range(3))
        _, sess_ids, numbers = sbx_data.find_sess_sbx_files(
            123, [1, 2], trials_to_include=[[0], None], trials_to_exclude=[None, [1]])
        assert sess_trial_pairs(sess_ids, numbers) == [(1, 0), (2, 0), (2, 2)]

    @pytest.mark.parametrize('remove_ext', [False, True])
    def test_consistent_with_parsing_filenames(self, raw_dir, remove_ext):
        """
        compat fills in source_session_per_trial and trial_numbers for old sessions by parsing sbx_files,
        so that has to give the same result as find_sess_sbx_files did for the same files
        """
        touch_trials(raw_dir, 1, [0, 1, 3, 4])
        touch_trials(raw_dir, 2, [1, 2, 5])
        files, sess_ids, numbers = sbx_data.find_sess_sbx_files(
            123, [1, 2], trials_to_exclude=[[1], [2]], remove_ext=remove_ext)
        parsed_sess_ids, parsed_numbers, valid = sbx_data.get_sess_ids_and_trial_numbers_from_files(files)
        assert valid.all()
        np.testing.assert_array_equal(parsed_sess_ids, sess_ids)
        np.testing.assert_array_equal(parsed_numbers, numbers)

    def test_session_without_files_keeps_int_dtype(self, raw_dir):
        touch_trials(raw_dir, 1, range(2))
        _, sess_ids, numbers = sbx_data.find_sess_sbx_files(123, [1, 5])
        assert sess_trial_pairs(sess_ids, numbers) == [(1, 0), (1, 1)]
        assert sess_ids.dtype.kind == 'i' and numbers.dtype.kind == 'i'

    def test_wrong_trial_list_nesting(self, raw_dir):
        touch_trials(raw_dir, 1, range(2))
        with pytest.raises(TypeError):
            sbx_data.find_sess_sbx_files(123, 1, trials_to_include=[[0]])
        with pytest.raises(TypeError):
            sbx_data.find_sess_sbx_files(123, 1, trials_to_exclude=[[0]])
        with pytest.raises(TypeError):
            sbx_data.find_sess_sbx_files(123, [1, 2], trials_to_include=[0, 1])
        with pytest.raises(TypeError):
            sbx_data.find_sess_sbx_files(123, [1, 2], trials_to_exclude=[0])
