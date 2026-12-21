"""
Tests for the session-offset part of cmcode.alignment: Scanbox helpers, z-stack loading (with Scanbox access
faked), fix_offset, stack-based alignment bookkeeping, get_daily_offsets_robust (with the stack matching
step faked) and the daily offsets csv files.
"""
from datetime import date
import logging
from pathlib import Path
from types import SimpleNamespace, MappingProxyType
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from cmcode import alignment, caiman_analysis as cma
from cmcode.util.scaled import ScaledDataFrame, make_pixel_df, make_um_df
from cmcode.util.types import BadFitError
from tests.unit.alignment_helpers import MOUSE, UM_PER_PIXEL, FakeSessions


# ---------- Scanbox helpers ---------- #

def test_sbx_shape_from_file(monkeypatch):
    monkeypatch.setattr(alignment.sbx_utils, 'sbx_shape', lambda filename, info=None: (2, 40, 30, 3, 100))
    assert alignment.SbxShape.from_file('f') == alignment.SbxShape(n_chan=2, n_x=40, n_y=30, n_planes=3, n_frames=100)


class TestIsBidi:
    @pytest.mark.parametrize('scanmode, expected', [(0, True), (1, False)])
    def test_from_info(self, scanmode, expected):
        assert alignment.is_bidi(info={'scanmode': scanmode}) is expected

    @pytest.mark.parametrize('filename', ['dir/rec.sbx', 'dir/rec', 'dir/rec.mat'])
    def test_loads_mat_file_for_any_extension(self, monkeypatch, filename):
        loaded = []
        monkeypatch.setattr(alignment.sbx_utils, 'loadmat_sbx', lambda f: loaded.append(f) or {'scanmode': 0})
        assert alignment.is_bidi(filename)
        assert loaded == ['dir/rec.mat']

    def test_requires_file_or_info(self):
        with pytest.raises(RuntimeError):
            alignment.is_bidi()


class TestGetStackFile:
    @pytest.fixture
    def stack_dir(self, root_data_dir: Path) -> Path:
        stack_dir = root_data_dir / 'raw' / 'dlx_calibration' / str(MOUSE)
        stack_dir.mkdir(parents=True)
        for name in ['005_000', '005_002', '005_001', '006_000']:
            (stack_dir / f'{MOUSE}_{name}.sbx').touch()
        return stack_dir

    def test_defaults_to_highest_trial(self, stack_dir):
        assert alignment.get_stack_file(MOUSE, 5) == str(stack_dir / f'{MOUSE}_005_002')

    def test_specific_run(self, stack_dir):
        assert alignment.get_stack_file(MOUSE, 5, run_id=1) == str(stack_dir / f'{MOUSE}_005_001')

    def test_missing(self, stack_dir):
        with pytest.raises(RuntimeError, match='not found'):
            alignment.get_stack_file(MOUSE, 7)
        with pytest.raises(RuntimeError, match='not found'):
            alignment.get_stack_file(MOUSE, 5, run_id=4)

    def test_other_rec_type(self, stack_dir, root_data_dir):
        other = root_data_dir / 'raw' / 'other_stacks' / str(MOUSE)
        other.mkdir(parents=True)
        (other / f'{MOUSE}_005_000.sbx').touch()
        assert alignment.get_stack_file(MOUSE, 5, stack_rec_type='other_stacks') == str(other / f'{MOUSE}_005_000')


# ---------- z-stack loading ---------- #

def knobby_info(z_diffs, start_frames, dxcal=1.5, dycal=2.0) -> dict[str, Any]:
    """Minimal .mat info: knobby schedule column 2 = z step (um), column 4 = (total) frame where the step starts"""
    schedule = np.zeros((len(z_diffs), 5), dtype=int)
    schedule[:, 2] = z_diffs
    schedule[:, 4] = start_frames
    return {'config': {'knobby': {'schedule': schedule}}, 'dxcal': dxcal, 'dycal': dycal, 'scanmode': 1}


class FakeAverager:
    """Replaces average_raw_frames; each returned image is filled with the first frame it averaged"""
    def __init__(self, dims=(4, 6)):
        self.dims = dims
        self.calls: list[dict[str, Any]] = []

    def __call__(self, files, frames: slice, **kwargs):
        self.calls.append({'files': files, 'frames': frames, **kwargs})
        return np.full(self.dims, float(frames.start))


@pytest.fixture
def averager(monkeypatch) -> FakeAverager:
    fake = FakeAverager()
    monkeypatch.setattr(alignment, 'average_raw_frames', fake)
    return fake


class TestLoadZstack:
    def test_averages_each_step_after_discarding(self, averager):
        info = knobby_info([0, -2, -2], [0, 10, 20])
        stack, umpp, z_pos = alignment.load_zstack(
            'f', info=info, shape=alignment.SbxShape(1, 6, 4, 1, 30), knobby_frames_to_discard=2)
        assert [c['frames'] for c in averager.calls] == [slice(2, 10), slice(12, 20), slice(22, 30)]
        assert stack.shape == (4, 6, 3)
        np.testing.assert_array_equal(stack[0, 0], [2, 12, 22])
        np.testing.assert_array_equal(z_pos, [0, -2, -4])
        assert umpp == {'x': 1.5, 'y': 2.0, 'z': 2.0}

    def test_multiplane_frame_indices_are_per_plane(self, averager):
        """The knobby table counts total frames; with 3 planes each step starts at frame // 3, discard rounds up"""
        info = knobby_info([0, 3, 3], [0, 30, 60])
        alignment.load_zstack('f', info=info, shape=alignment.SbxShape(1, 6, 4, 3, 30), knobby_frames_to_discard=2)
        assert [c['frames'] for c in averager.calls] == [slice(1, 10), slice(11, 20), slice(21, 30)]

    def test_steps_beyond_recording_are_dropped(self, averager, caplog):
        info = knobby_info([0, -2, -2, -2], [0, 10, 20, 40])
        with caplog.at_level(logging.WARNING):
            stack, _, z_pos = alignment.load_zstack('f', info=info, shape=alignment.SbxShape(1, 6, 4, 1, 35))
        assert stack.shape[-1] == 2
        np.testing.assert_array_equal(z_pos, [0, -2])
        assert 'does not match knobby table' in caplog.text

    def test_skip_odd(self, averager):
        info = knobby_info([0, -2], [0, 10])
        _, umpp, _ = alignment.load_zstack('f', info=info, shape=alignment.SbxShape(1, 6, 4, 1, 20), skip_odd=True)
        call = averager.calls[0]
        assert call['subinds_spatial'][0] == slice(0, None, 2)
        assert call['crop_dead'] is False
        assert umpp['y'] == 4.0

    def test_plane_selection(self, averager):
        info = knobby_info([0, -2], [0, 10])
        shape = alignment.SbxShape(1, 6, 4, 3, 20)
        alignment.load_zstack('f', plane=1, info=info, shape=shape)
        assert averager.calls[-1]['plane'] == 1
        assert averager.calls[-1]['subinds_spatial'][2] == slice(None)

        # a slice of planes is applied through the spatial subindices instead
        alignment.load_zstack('f', plane=slice(0, 2), info=info, shape=shape)
        assert averager.calls[-1]['plane'] is None
        assert averager.calls[-1]['subinds_spatial'][2] == slice(0, 2)

    def test_nonuniform_stack_raises(self, averager):
        with pytest.raises(RuntimeError, match='non-uniform'):
            alignment.load_zstack('f', info=knobby_info([0, -2, -3], [0, 10, 20]), shape=alignment.SbxShape(1, 6, 4, 1, 30))


class TestLoadNZstacks:
    @pytest.fixture
    def stacks(self, monkeypatch) -> dict[str, Any]:
        """
        'a': Y=4, X=6, 5 z-steps starting at 0 um; 'b': Y=4, X=5 (more dead pixels cropped), 4 steps starting at 2 um.
        Without averaging, a time axis of 3 resp. 2 frames comes first.
        """
        rng = np.random.default_rng(0)
        umpp = {'x': 1.5, 'y': 2.0, 'z': 2.0}
        data = {
            'a': (rng.random((4, 6, 5)), rng.random((3, 4, 6, 5)), np.array([0., -2, -4, -6, -8])),
            'b': (rng.random((4, 5, 4)), rng.random((2, 4, 5, 4)), np.array([2., 0, -2, -4])),
        }
        calls = []

        def fake_load_zstack(file, plane, average=True, info=None, shape=None, **kwargs):
            calls.append({'file': file, 'plane': plane, 'average': average, **kwargs})
            avg, movie, z_pos = data[file]
            return (avg if average else movie), dict(umpp), z_pos

        monkeypatch.setattr(alignment, 'load_zstack', fake_load_zstack)
        return {'data': data, 'calls': calls, 'umpp': umpp}

    def test_truncates_to_common_shape(self, stacks):
        zstacks, umpp, z_offsets = alignment.load_n_zstacks(['a', 'b'], planes=0)
        a, b = stacks['data']['a'][0], stacks['data']['b'][0]
        # extra planes are removed from the bottom and extra columns from the left (dead pixel side)
        np.testing.assert_array_equal(zstacks[0], a[:, 1:, :4])
        np.testing.assert_array_equal(zstacks[1], b)
        assert umpp == stacks['umpp']
        # the 2nd stack starts 2 um higher
        np.testing.assert_array_equal(z_offsets, [0, 2])

    def test_without_averaging_time_stays_first(self, stacks):
        zstacks, _, _ = alignment.load_n_zstacks(['a', 'b'], planes=0, average=False)
        a, b = stacks['data']['a'][1], stacks['data']['b'][1]
        np.testing.assert_array_equal(zstacks[0], a[:, :, 1:, :4])
        np.testing.assert_array_equal(zstacks[1], b)

    def test_planes_per_file(self, stacks):
        alignment.load_n_zstacks(['a', 'b'], planes=2)
        alignment.load_n_zstacks(['a', 'b'], planes=[0, 1])
        assert [c['plane'] for c in stacks['calls']] == [2, 2, 0, 1]
        with pytest.raises(ValueError):
            alignment.load_n_zstacks(['a', 'b'], planes=[0])

    def test_center_and_norm(self, stacks):
        zstacks, _, _ = alignment.load_n_zstacks(['a', 'b'], planes=0, center_and_norm=True)
        for zstack in zstacks:
            assert zstack.min() == 0 and zstack.max() == 1

    def test_pixel_size_mismatch(self, stacks, monkeypatch):
        orig = alignment.load_zstack

        def load_with_other_size(file, **kwargs):
            stack, umpp, z_pos = orig(file, **kwargs)
            return stack, ({**umpp, 'x': 1.0} if file == 'b' else umpp), z_pos

        monkeypatch.setattr(alignment, 'load_zstack', load_with_other_size)
        with pytest.raises(RuntimeError, match='mismatched pixel size'):
            alignment.load_n_zstacks(['a', 'b'], planes=0)


# ---------- fix_offset ---------- #

class TestFixOffset:
    def offset(self, y=4., x=1., z=2.) -> ScaledDataFrame:
        """Offset in pixels of a stack loaded with skip_odd (so the y pixel size is doubled)"""
        return make_pixel_df({'y': [y], 'x': [x], 'z': [z]}, pixel_size={'y': 2.0, 'x': 1.5, 'z': 3.0})

    def test_no_correction(self):
        res = alignment.fix_offset(self.offset(), skip_odd_y=False, accounted_for_z_offset=0.)
        pd.testing.assert_frame_equal(res, self.offset())

    def test_skip_odd_y_halves_pixel_size(self):
        """The um offset stays the same, but in the original movie a y pixel is half as large"""
        res = alignment.fix_offset(self.offset(), skip_odd_y=True, accounted_for_z_offset=0.)
        assert res.um_per_pixel == {'y': 1.0, 'x': 1.5, 'z': 3.0}
        np.testing.assert_allclose(res.to_numpy(), [[8., 1., 2.]])
        np.testing.assert_allclose(res.to_um().to_numpy(), self.offset().to_um().to_numpy())

    def test_accounted_z_offset_is_subtracted_in_um(self):
        res = alignment.fix_offset(self.offset(z=2.), skip_odd_y=False, accounted_for_z_offset=3.)
        assert res.z.unit == 'pixels'
        assert res.to_um().z.item() == pytest.approx(2. * 3. - 3.)

    def test_per_row_z_offsets(self):
        offsets = make_um_df({'y': [0., 0.], 'x': [0., 0.], 'z': [5., 5.]}, pixel_size={'y': 1., 'x': 1., 'z': 1.})
        res = alignment.fix_offset(offsets, skip_odd_y=False, accounted_for_z_offset=np.array([0., 2.]))
        np.testing.assert_allclose(res.z, [5., 3.])

    def test_input_not_modified(self):
        offset = self.offset()
        alignment.fix_offset(offset, skip_odd_y=True, accounted_for_z_offset=3.)
        pd.testing.assert_frame_equal(offset, self.offset())
        assert offset.um_per_pixel == {'y': 2.0, 'x': 1.5, 'z': 3.0}

    def test_um_input_not_modified(self):
        offset = make_um_df({'y': [4.], 'x': [1.], 'z': [2.]}, pixel_size={'y': 2.0, 'x': 1.5, 'z': 3.0})
        alignment.fix_offset(offset, skip_odd_y=True, accounted_for_z_offset=0.)
        assert offset.um_per_pixel['y'] == 2.0

    def test_skip_odd_requires_pixel_size(self):
        offset = make_pixel_df({'y': [4.], 'x': [1.], 'z': [2.]}, pixel_size=None)
        with pytest.raises(RuntimeError, match='pixel size'):
            alignment.fix_offset(offset, skip_odd_y=True, accounted_for_z_offset=0.)


# ---------- align_sessions_from_stacks (file access and registration faked) ---------- #

class TestAlignSessionsFromStacks:
    @pytest.fixture
    def fake(self, monkeypatch) -> SimpleNamespace:
        """Base session 1 (3 planes) and session 2; registration returns fixed pixel shifts (y, x, z) = (2, -3, 1)"""
        state = SimpleNamespace(
            n_planes={'stack_1': 3, 'stack_2': 3}, scanmode={'stack_1': 1, 'stack_2': 1},
            load_calls=[], register_calls=[], z_offset=4.)

        monkeypatch.setattr(alignment, 'get_stack_file', lambda mouse_id, sess, run, rec_type: f'stack_{sess}')
        monkeypatch.setattr(alignment.sbx_utils, 'loadmat_sbx',
                            lambda f: {'scanmode': state.scanmode[f.removesuffix('.mat')]})
        monkeypatch.setattr(alignment.sbx_utils, 'sbx_shape',
                            lambda f, info=None: (1, 10, 8, state.n_planes[f], 30))

        def fake_load(files, planes, skip_odd, **kwargs):
            state.load_calls.append({'files': files, 'planes': planes, 'skip_odd': skip_odd})
            umpp = {'x': 1.5, 'y': 4.0 if skip_odd else 2.0, 'z': 2.0}
            stacks = [np.full((4, 10, 5), k + 1.) for k in range(2)]
            return stacks, umpp, np.array([0., state.z_offset])

        def fake_register(src, target, **kwargs):
            state.register_calls.append((src, target, kwargs))
            return (np.array([2., -3., 1.]),)

        monkeypatch.setattr(alignment, 'load_n_zstacks', fake_load)
        monkeypatch.setattr(alignment, 'register_translation_3d', fake_register)
        return state

    def test_planes_matched_one_to_one(self, fake):
        res = alignment.align_sessions_from_stacks(MOUSE, 1, 2)
        assert list(res.index) == [(0, 0), (1, 1), (2, 2)]
        assert [c['planes'] for c in fake.load_calls] == [(0, 0), (1, 1), (2, 2)]
        np.testing.assert_allclose(res.to_numpy(), [[2. * 2., -3. * 1.5, 1. * 2. - 4.]] * 3)
        assert all(res[col].unit == 'um' for col in res.columns)

    def test_registers_align_stack_to_base(self, fake):
        alignment.align_sessions_from_stacks(MOUSE, 1, 2, planes=[0])
        src, target, kwargs = fake.register_calls[0]
        assert src[0, 0, 0] == 2 and target[0, 0, 0] == 1  # stacks[1] (align) is the source
        assert kwargs['max_shifts'] == (30, 30, 5 // 2 + 1)

    def test_pixel_unit_and_bidirectional(self, fake):
        fake.scanmode['stack_2'] = 0
        res = alignment.align_sessions_from_stacks(MOUSE, 1, 2, planes=[1], unit='pixels')
        assert fake.load_calls[0]['skip_odd']
        # y pixels are converted back to the full-resolution movie (2x as many)
        np.testing.assert_allclose(res.loc[(1, 1)].to_numpy(dtype=float), [4., -3., 1. - 4. / 2.])
        assert res.um_per_pixel == {'y': 2.0, 'x': 1.5, 'z': 2.0}

    def test_explicit_plane_pairs(self, fake):
        res = alignment.align_sessions_from_stacks(MOUSE, 1, 2, planes=[1, (0, 2)])
        assert list(res.index) == [(1, 1), (0, 2)]

    def test_different_plane_counts_need_explicit_planes(self, fake):
        fake.n_planes['stack_2'] = 2
        with pytest.raises(RuntimeError, match='different number of planes'):
            alignment.align_sessions_from_stacks(MOUSE, 1, 2)

    def test_base_plane_out_of_range(self, fake):
        with pytest.raises(RuntimeError, match='base stack'):
            alignment.align_sessions_from_stacks(MOUSE, 1, 2, planes=[(3, 0)])

    def test_align_plane_out_of_range(self, fake):
        fake.n_planes['stack_2'] = 2
        with pytest.raises(RuntimeError, match='stack to align'):
            alignment.align_sessions_from_stacks(MOUSE, 1, 2, planes=[(0, 2)])


# ---------- get_offset_of_stack_from_ref (file access faked) ---------- #

class TestGetOffsetOfStackFromRef:
    UMPP = MappingProxyType({'x': 1.5, 'y': 2.0, 'z': 2.0})

    @pytest.fixture
    def fake(self, monkeypatch) -> SimpleNamespace:
        """Stack: Y=20, X=24, 1 plane, 7 z steps; the reference matches the stack best at z = 0"""
        rng = np.random.default_rng(1)
        texture = rng.random((20, 24, 1))
        z_pos = np.arange(6., -8., -2.)
        weights = np.exp(-z_pos ** 2 / 20)
        stack = np.stack([w * texture + (1 - w) * rng.random(texture.shape) for w in weights], axis=-1)
        state = SimpleNamespace(ref_files=['ref'], texture=texture)

        monkeypatch.setattr(alignment, 'get_stack_file', lambda **kwargs: 'stack')
        monkeypatch.setattr(alignment.sbx_utils, 'loadmat_sbx', lambda f: {'scanmode': 1})
        monkeypatch.setattr(alignment, 'find_sess_sbx_files', lambda **kwargs: (state.ref_files, [], []))
        monkeypatch.setattr(alignment, 'average_raw_frames', lambda files, **kwargs: texture.copy())
        monkeypatch.setattr(alignment, 'load_zstack', lambda f, **kwargs: (stack.copy(), dict(self.UMPP), z_pos))
        return state

    def test_same_session_without_reference_is_zero(self, fake, caplog):
        fake.ref_files = []
        res = alignment.get_offset_of_stack_from_ref(MOUSE, ref_sess=3, stack_sess=3)
        np.testing.assert_array_equal(res.to_numpy(), [[0., 0., 0.]])
        assert res.um_per_pixel == self.UMPP

    def test_no_reference_and_no_backup(self, fake):
        fake.ref_files = []
        with pytest.raises(RuntimeError, match='Reference file not found'):
            alignment.get_offset_of_stack_from_ref(MOUSE, ref_sess=3, stack_sess=3, allow_stack_as_backup=False)

    def test_aligned_stack_has_zero_xy_offset(self, fake):
        # (max_shift must be small for this tiny image; lags with only a few overlapping pixels are noisy)
        res = alignment.get_offset_of_stack_from_ref(MOUSE, ref_sess=3, stack_sess=3, max_shift=5)
        assert res.x.item() == 0 and res.y.item() == 0
        assert res.z.item() == pytest.approx(0., abs=0.5)


# ---------- get_daily_offsets_robust (stack matching faked) ---------- #

class FakeStackMatching:
    """
    Each session s has a reference recording position R[s] and a stack position S[s] (x, y, z in um);
    get_offset_of_stack_from_ref(ref_sess=r, stack_sess=s) returns S[s] - R[r].
    """
    def __init__(self, sessions: list[int], seed=0):
        rng = np.random.default_rng(seed)
        self.R = {s: rng.normal(scale=5, size=3) for s in sessions}
        self.S = {s: self.R[s] + rng.normal(scale=3, size=3) for s in sessions}
        self.bad_pairs: set[tuple[int, int]] = set()
        self.calls: list[tuple[int, int, str]] = []

    def __call__(self, mouse_id, ref_sess, stack_sess, bad_fit_behavior='warning', **kwargs) -> ScaledDataFrame:
        self.calls.append((ref_sess, stack_sess, bad_fit_behavior))
        if bad_fit_behavior == 'error' and (ref_sess, stack_sess) in self.bad_pairs:
            raise BadFitError('bad fit')
        off = self.S[stack_sess] - self.R[ref_sess]
        return make_um_df({'x': [off[0]], 'y': [off[1]], 'z': [off[2]]}, pixel_size={'x': 1.5, 'y': 2.0, 'z': None})

    def expected(self, sessions: list[int], first: int) -> np.ndarray:
        return np.array([self.R[s] - self.R[first] for s in sessions])


def sess_date(sess: int) -> date:
    return date(2024, 2, sess)


@pytest.fixture
def recordings(monkeypatch) -> dict[tuple[int, str], date]:
    """Which (session, rec_type) recordings exist; cma.SessionAnalysis is replaced by a lookup in this dict"""
    available: dict[tuple[int, str], date] = {}

    def fake_session_analysis(mouse_id, sess_id, rec_type):
        if (sess_id, rec_type) not in available:
            raise RuntimeError('No .sbx files found')
        return SimpleNamespace(scan_day=available[sess_id, rec_type])

    monkeypatch.setattr(cma, 'SessionAnalysis', fake_session_analysis)
    return available


def add_refs(recordings: dict, sessions, rec_type='learning_ppc_dlx'):
    for s in sessions:
        recordings[s, rec_type] = sess_date(s)


class TestGetDailyOffsetsRobust:
    def run(self, monkeypatch, matcher: FakeStackMatching, sessions, **kwargs) -> ScaledDataFrame:
        monkeypatch.setattr(alignment, 'get_offset_of_stack_from_ref', matcher)
        return alignment.get_daily_offsets_robust(MOUSE, sessions, plot=False, **kwargs)

    def test_indirect_recovers_reference_positions(self, monkeypatch, recordings):
        sessions = [3, 4, 5, 6]
        add_refs(recordings, sessions)
        matcher = FakeStackMatching(sessions)
        res = self.run(monkeypatch, matcher, sessions)
        assert list(res.index) == [sess_date(s) for s in sessions]
        assert list(res.columns) == ['x', 'y', 'z']
        np.testing.assert_allclose(res.to_numpy(dtype=float), matcher.expected(sessions, first=3), atol=1e-10)

    def test_gaps(self, monkeypatch, recordings):
        """Session 4 only has a stack (its date is used), session 5 has nothing and is skipped"""
        add_refs(recordings, [3, 6])
        recordings[4, 'dlx_calibration'] = sess_date(4)
        matcher = FakeStackMatching([3, 4, 5, 6])
        res = self.run(monkeypatch, matcher, [3, 4, 5, 6])
        assert list(res.index) == [sess_date(s) for s in [3, 4, 6]]
        np.testing.assert_allclose(res.to_numpy(dtype=float), matcher.expected([3, 4, 6], first=3), atol=1e-10)

        with pytest.raises(RuntimeError, match='allow_gaps'):
            self.run(monkeypatch, matcher, [3, 4, 5, 6], allow_gaps=False)

    def test_bad_fits_are_skipped(self, monkeypatch, recordings):
        sessions = [3, 4, 5]
        add_refs(recordings, sessions)
        matcher = FakeStackMatching(sessions)
        matcher.bad_pairs.add((5, 4))
        res = self.run(monkeypatch, matcher, sessions)
        np.testing.assert_allclose(res.to_numpy(dtype=float), matcher.expected(sessions, first=3), atol=1e-10)

    def test_compares_to_n_previous_sessions(self, monkeypatch, recordings):
        sessions = [1, 2, 3, 4, 5]
        add_refs(recordings, sessions)
        matcher = FakeStackMatching(sessions)
        self.run(monkeypatch, matcher, sessions, n_prev_to_match=2)
        cross_pairs = {(r, s) for r, s, behavior in matcher.calls if behavior == 'error'}
        assert cross_pairs == {(2, 1), (3, 2), (3, 1), (4, 3), (4, 2), (5, 4), (5, 3)}

    def test_plot(self, monkeypatch, recordings):
        sessions = [3, 4, 5]
        add_refs(recordings, sessions)
        monkeypatch.setattr(alignment, 'get_offset_of_stack_from_ref', FakeStackMatching(sessions))
        alignment.get_daily_offsets_robust(MOUSE, sessions, plot=True)
        assert len(plt.gcf().axes) >= 3
        plt.close('all')

    def test_direct_recovers_reference_positions(self, monkeypatch, recordings):
        sessions = [3, 4, 5]
        add_refs(recordings, sessions)
        matcher = FakeStackMatching(sessions)
        res = self.run(monkeypatch, matcher, sessions, method='direct')
        np.testing.assert_allclose(res.to_numpy(dtype=float), matcher.expected(sessions, first=3), atol=1e-10)

    def test_direct_with_date_key_session(self, monkeypatch, recordings):
        sessions = [3, 4, 5]
        add_refs(recordings, sessions)
        matcher = FakeStackMatching(sessions)
        self.run(monkeypatch, matcher, sessions, method='direct', key_session=sess_date(4))
        assert {stack for _, stack, _ in matcher.calls} == {4}


# ---------- daily offsets files ---------- #

@pytest.fixture
def offsets_dir(root_data_dir: Path) -> Path:
    path = root_data_dir / 'daily_offsets'
    path.mkdir()
    return path


def write_offsets_csv(offsets_dir: Path, rows: dict[int, tuple[float, float, float]], name=f'{MOUSE}_daily_offsets.csv'):
    """Write a hand-made offsets file (as it might look after editing), keyed by session -> sess_date(session)"""
    lines = ['# offsets edited by hand', ',x,y,z,end']
    lines += [f'{sess_date(s).isoformat()},{x},{y},{z},' for s, (x, y, z) in rows.items()]
    (offsets_dir / name).write_text('\n'.join(lines) + '\n')


class TestDailyOffsetsFiles:
    def offsets(self) -> ScaledDataFrame:
        return make_um_df({'x': [0., 1.5], 'y': [0., -2.], 'z': [0., 3.25]}, pixel_size={'x': 1.5, 'y': 2.0, 'z': None},
                          index=[sess_date(3), sess_date(5)])

    def test_round_trip(self, offsets_dir):
        alignment.save_daily_offsets(MOUSE, self.offsets())
        assert (offsets_dir / f'{MOUSE}_daily_offsets.csv').exists()
        loaded = alignment.load_daily_offsets(MOUSE)
        assert list(loaded.columns) == ['x', 'y', 'z']
        assert [d.date() for d in loaded.index] == [sess_date(3), sess_date(5)]
        np.testing.assert_allclose(loaded.to_numpy(), self.offsets().to_numpy())

    def test_custom_filename(self, offsets_dir):
        alignment.save_daily_offsets(MOUSE, self.offsets(), filename_fmt='{}_other.csv')
        assert (offsets_dir / f'{MOUSE}_other.csv').exists()
        assert len(alignment.load_daily_offsets(MOUSE, filename_fmt='{}_other.csv')) == 2

    def test_overwrite(self, offsets_dir):
        alignment.save_daily_offsets(MOUSE, self.offsets())
        with pytest.raises(FileExistsError):
            alignment.save_daily_offsets(MOUSE, self.offsets())
        alignment.save_daily_offsets(MOUSE, self.offsets().iloc[:1], allow_overwrite=True)
        assert len(alignment.load_daily_offsets(MOUSE)) == 1

    def test_load_ignores_comments_and_end_column(self, offsets_dir):
        write_offsets_csv(offsets_dir, {3: (0, 0, 0), 4: (1, 2, 3)})
        loaded = alignment.load_daily_offsets(MOUSE)
        assert list(loaded.columns) == ['x', 'y', 'z']
        np.testing.assert_array_equal(loaded.to_numpy(), [[0, 0, 0], [1, 2, 3]])


class TestLoadOffsetsForSessions:
    @pytest.fixture
    def sessions(self, monkeypatch, offsets_dir) -> FakeSessions:
        write_offsets_csv(offsets_dir, {3: (3., 4., 5.), 4: (6., 8., 10.), 5: (-3., 2., 1.)})
        fake = FakeSessions.install(monkeypatch)
        for name in ['3', '4', '4_a', '4_b', '5']:
            fake.add(name, scan_day=sess_date(int(name[0])))
        return fake

    def test_selects_sessions_by_date(self, sessions):
        res = alignment.load_offsets_for_sessions(MOUSE, [3, 5], zero_first=False)
        assert list(res.index) == ['3', '5']
        np.testing.assert_array_equal(res.to_numpy(), [[3., 4., 5.], [-3., 2., 1.]])
        assert all(res[col].unit == 'um' for col in res.columns)
        assert res.um_per_pixel == {'x': UM_PER_PIXEL['x'], 'y': UM_PER_PIXEL['y'], 'z': None}

    def test_zero_first(self, sessions):
        res = alignment.load_offsets_for_sessions(MOUSE, [3, 4, 5])
        np.testing.assert_array_equal(res.to_numpy(), [[0., 0., 0.], [3., 4., 5.], [-6., -2., -4.]])

    def test_zero_first_unsorted(self, sessions):
        res = alignment.load_offsets_for_sessions(MOUSE, [5, 4, 3])
        np.testing.assert_allclose(res.loc['5', :], 0.)

    def test_offset_order_unsorted(self, sessions):
        id_list = [5, 4, 3]
        res = alignment.load_offsets_for_sessions(MOUSE, id_list)
        assert list(res.index) == [str(id) for id in id_list]

    def test_xy_convert_to_pixels(self, sessions):
        res = alignment.load_offsets_for_sessions(MOUSE, [4], zero_first=False)
        pix = res.loc[:, ['y', 'x']].to_pixels()
        np.testing.assert_allclose(pix.to_numpy(), [[8. / UM_PER_PIXEL['y'], 6. / UM_PER_PIXEL['x']]])

    def test_tags(self, sessions):
        res = alignment.load_offsets_for_sessions(MOUSE, [4, 5], tags=['a', None], zero_first=False)
        assert ('4_a', 'learning_ppc') in sessions.calls
        np.testing.assert_array_equal(res.to_numpy(), [[6., 8., 10.], [-3., 2., 1.]])

    def test_session_names(self, sessions):
        res = alignment.load_offsets_for_sessions(MOUSE, ['4_b', '5'], zero_first=False)
        assert sessions.calls[0][0] == '4_b'
        assert list(res.index) == ['4_b', '5']

    def test_one_row_per_session(self, sessions):
        """Different tags of the same session should have their own rows with the same offsets"""
        res = alignment.load_offsets_for_sessions(MOUSE, [4, 4], tags=['a', 'b'], zero_first=False)
        assert list(res.index) == ['4_a', '4_b']
        assert (res.iloc[0, :] == res.iloc[1, :]).all()

    def test_pixel_size_mismatch(self, sessions):
        sessions.sessions['5'].metadata = {'um_per_pixel_x': 1.0, 'um_per_pixel_y': UM_PER_PIXEL['y']}
        with pytest.raises(RuntimeError, match='Pixel resolution mismatch'):
            alignment.load_offsets_for_sessions(MOUSE, [3, 5])

    def test_unknown_scan_day(self, sessions):
        sessions.sessions['5'].scan_day = None
        with pytest.raises(RuntimeError, match='scan day'):
            alignment.load_offsets_for_sessions(MOUSE, [3, 5])

    def test_date_missing_from_file(self, sessions):
        sessions.add('6', scan_day=sess_date(6))
        with pytest.raises(KeyError):
            alignment.load_offsets_for_sessions(MOUSE, [3, 6])

    def test_missing_file(self, sessions):
        with pytest.raises(FileNotFoundError):
            alignment.load_offsets_for_sessions(MOUSE, [3], filename_fmt='{}_nonexistent.csv')
