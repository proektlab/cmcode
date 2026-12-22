"""
Tests for cmcode.mcorr's output file naming/location and the functions that run or apply motion correction
(motion_correct_file*, apply_mcorr_to_file*).

CaImAn's MotionCorrect and suite2p's registration functions are replaced by fakes to test the orchestration,
except for a few real (rigid and piecewise) CaImAn runs on a tiny synthetic movie (~0.2 s each), which check
the parts that depend on CaImAn's conventions. Real suite2p shifting is only run on the CPU.
"""
from dataclasses import asdict, dataclass, field
from functools import partial
import inspect
import os
from pathlib import Path
import re
from types import SimpleNamespace
from typing import Any, Optional
import warnings

from caiman.base.movies import get_file_size
from caiman.motion_correction import MotionCorrect
import caiman.paths
from caiman.paths import fn_relocated, memmap_frames_filename
from caiman.source_extraction.cnmf.params import MotionParams
import numpy as np
import pytest
import scipy.ndimage as ndi
import suite2p
from suite2p.registration import register as s2p_register
import tifffile
import torch

# cmcode.mcorr can't be imported before cmcode.caiman_analysis (circular import), so import that first
from cmcode import caiman_params as cmp, mcorr
from cmcode.mcorr import MCResult, PlaneMcorrResult
from cmcode.util.image import BorderSpec

from tests.helpers import load_movie

CPU = torch.device('cpu')
DT = r'\d{4}-\d\d-\d\d_\d\d-\d\d-\d\d'  # timestamp format of paths.make_timestamped_filename
REAL_SHIFT_FRAMES_AND_WRITE = s2p_register.shift_frames_and_write
REAL_REGISTRATION_WRAPPER = suite2p.registration_wrapper


# ----------------------------------------------- helpers ----------------------------------------------- #

@pytest.fixture
def sess_dir(tmp_path) -> Path:
    """Session dir with a 'conversion' folder for input TIFs (outputs go to the sibling 'mcorr' folder)"""
    (tmp_path / 'sess' / 'conversion').mkdir(parents=True)
    return tmp_path / 'sess'


def write_tif(path: Path, movie: np.ndarray) -> str:
    tifffile.imwrite(path, movie)
    return str(path)


def info_file(mmap_path) -> str:
    return os.path.splitext(mmap_path)[0] + '.npz'


def suite2p_device(fn, kwargs: dict[str, Any]) -> torch.device:
    """Device a suite2p function runs on, given the keyword arguments it was called with"""
    return kwargs.get('device', inspect.signature(fn).parameters['device'].default)


N_FRAMES = 42
N_DISPLACED = 6
SHAPE = (32, 32)
DY = 3
DX = 2
OFFSETS = np.tile([[DY], [DX]], (1, N_DISPLACED))

def displaced_movie(n_frames=N_FRAMES, n_displaced=N_DISPLACED, shape=SHAPE, dy=DY, dx=DX, seed=1) -> np.ndarray:
    """
    Movie of a smooth random template where the last n_displaced frames have the content moved down by dy
    and right by dx (uncovered pixels filled with the baseline). 42 frames because CaImAn splits the movie
    into 14 chunks (splits_rig/splits_els) and fails on single-frame chunks.
    """
    rng = np.random.default_rng(seed)
    template = (100 + 50 * ndi.gaussian_filter(rng.standard_normal(shape), 1.5)).astype(np.float32)
    movie = np.repeat(template[None], n_frames, axis=0)
    movie[-n_displaced:] = 100.
    movie[-n_displaced:, dy:, dx:] = template[:-dy, :-dx]
    return movie


# -------------------------------------------- output naming -------------------------------------------- #

class TestMotionCorrectNames:
    @pytest.mark.parametrize('is_piecewise, with_dt, name', [
        (True, False, 'mov_els_'), (False, False, 'mov_rig_'),
        (True, True, 'mov_%dt_els_'), (False, True, 'mov_%dt_rig_')])
    def test_basename_in_sibling_mcorr_dir(self, sess_dir, is_piecewise, with_dt, name):
        tif = str(sess_dir / 'conversion' / 'mov.tif')
        basename = mcorr._build_motion_correct_basename(tif, is_piecewise=is_piecewise, with_dt=with_dt)
        assert basename == str(sess_dir / 'mcorr' / name)

    def test_path_encodes_dims_and_frames(self, sess_dir):
        """Same naming as CaImAn's memmap_frames_filename (F order, Y then X, d3 = 1 for 2D)"""
        tif = write_tif(sess_dir / 'conversion' / 'mov.tif', np.zeros((5, 6, 8), np.int16))
        assert mcorr._build_motion_correct_path(tif, is_piecewise=True) == (
            sess_dir / 'mcorr' / 'mov_els__d1_6_d2_8_d3_1_order_F_frames_5.mmap')
        assert mcorr._build_motion_correct_path(tif, is_piecewise=False, with_dt=True) == (
            sess_dir / 'mcorr' / 'mov_%dt_rig__d1_6_d2_8_d3_1_order_F_frames_5.mmap')


class TestSetOutputLocation:
    @pytest.fixture(autouse=True)
    def no_caiman_temp(self, monkeypatch):
        monkeypatch.delenv('CAIMAN_TEMP', raising=False)

    def test_creates_dir_and_redirects_caiman_temp_files(self, tmp_path):
        out = tmp_path / 'sess' / 'mcorr' / 'x.mmap'
        with mcorr.set_output_location(out):
            assert out.parent.is_dir()
            assert caiman.paths.get_tempdir() == str(out.parent)
            assert fn_relocated('y_rig_') == str(out.parent / 'y_rig_')  # how CaImAn places mcorr outputs
        assert 'CAIMAN_TEMP' not in os.environ

    def test_restores_previous_value(self, tmp_path, monkeypatch):
        monkeypatch.setenv('CAIMAN_TEMP', str(tmp_path))
        with mcorr.set_output_location(str(tmp_path / 'mcorr' / 'x.mmap')):
            assert os.environ['CAIMAN_TEMP'] == str(tmp_path / 'mcorr')
        assert os.environ['CAIMAN_TEMP'] == str(tmp_path)

    def test_restores_on_error(self, tmp_path, monkeypatch):
        monkeypatch.setenv('CAIMAN_TEMP', str(tmp_path))
        with pytest.raises(KeyError), mcorr.set_output_location(tmp_path / 'mcorr' / 'x.mmap'):
            raise KeyError
        assert os.environ['CAIMAN_TEMP'] == str(tmp_path)

    def test_nested_same_location(self, tmp_path):
        out = tmp_path / 'mcorr' / 'x.mmap'
        with mcorr.set_output_location(out):
            with mcorr.set_output_location(out):
                assert os.environ['CAIMAN_TEMP'] == str(out.parent)
            assert os.environ['CAIMAN_TEMP'] == str(out.parent)
        assert 'CAIMAN_TEMP' not in os.environ


class TestCandidateMcorrResultFiles:
    @staticmethod
    def name(stem='mov', dt='_2025-03-01_10-00-00', kind='els', dims='d1_6_d2_8_d3_1', frames=5, ext='.mmap'):
        return f'{stem}{dt}_{kind}__{dims}_order_F_frames_{frames}{ext}'

    def test_matching_results_newest_first_undated_last(self, sess_dir):
        tif = write_tif(sess_dir / 'conversion' / 'mov.tif', np.zeros((5, 6, 8), np.int16))
        mcorr_dir = sess_dir / 'mcorr'
        mcorr_dir.mkdir()
        newest, older, undated = (self.name(dt='_2025-03-01_10-00-00'), self.name(dt='_2024-12-31_23-59-59'),
                                  self.name(dt=''))
        others = [
            self.name(kind='rig'), self.name(frames=6), self.name(dims='d1_8_d2_6_d3_1'), self.name(stem='mov2'),
            self.name(ext='.npz'), self.name(ext='_params.json'), self.name(dt='_2025-03-01'),
        ]
        for filename in [older, undated, newest] + others:
            (mcorr_dir / filename).touch()

        assert mcorr.get_candidate_mcorr_result_files(tif, is_piecewise=True) == [
            str(mcorr_dir / newest), str(mcorr_dir / older), str(mcorr_dir / undated)]
        assert mcorr.get_candidate_mcorr_result_files(tif, is_piecewise=False) == [str(mcorr_dir / self.name(kind='rig'))]

    def test_no_mcorr_dir(self, sess_dir):
        tif = write_tif(sess_dir / 'conversion' / 'mov.tif', np.zeros((5, 6, 8), np.int16))
        assert mcorr.get_candidate_mcorr_result_files(tif, is_piecewise=True) == []


# ------------------------------------------ motion_correct_file ---------------------------------------- #

def mcorr_params(use_suite2p: bool, dtype: Optional[str]) -> cmp.UpToMcorrParamStruct:
    return cmp.UpToMcorrParamStruct(
        conversion=cmp.ConversionParams(dtype=dtype), motion=MotionParams(pw_rigid=True),
        suite2p_register=cmp.Suite2pRegistrationParams(block_size=(64, 64)),
        mcorr_extra=cmp.McorrParamsExtra(use_suite2p=use_suite2p))


class TestMotionCorrectFileDispatch:
    @pytest.fixture
    def calls(self, monkeypatch) -> list[tuple]:
        calls = []
        monkeypatch.setattr(mcorr, 'motion_correct_file_caiman', lambda *args, **kwargs: calls.append(('caiman', args, kwargs)))
        monkeypatch.setattr(mcorr, 'motion_correct_file_suite2p', lambda *args, **kwargs: calls.append(('suite2p', args, kwargs)))
        return calls

    @pytest.mark.parametrize('dtype', [None, 'float32', 'uint16'])
    def test_suite2p_requires_int16(self, calls, dtype):
        with pytest.raises(RuntimeError, match='int16'):
            mcorr.motion_correct_file('mov.tif', mcorr_params(True, dtype))  # type: ignore
        assert calls == []

    def test_suite2p(self, calls):
        params = mcorr_params(True, 'int16')
        mcorr.motion_correct_file('mov.tif', params, dview='dview')  # type: ignore
        assert calls == [('suite2p', ('mov.tif', params.suite2p_register, params.motion), {})]

    def test_caiman(self, calls):
        params = mcorr_params(False, None)
        mcorr.motion_correct_file('mov.tif', params, dview='dview')  # type: ignore
        assert calls == [('caiman', ('mov.tif', params.motion), {'dview': 'dview'})]


@dataclass
class FakeCaimanRun:
    """Preset shifts for FakeMotionCorrect and a log of what it was asked to do"""
    shifts_rig: np.ndarray                    # (Y/X, frames), as mcorr stores them
    shifts_els: Optional[np.ndarray] = None   # (Y/X, frames, patches)
    events: list[tuple] = field(default_factory=list)


class FakeMotionCorrect:
    """
    Stand-in for caiman.motion_correction.MotionCorrect with preset shifts that writes (empty) output files
    where CaImAn would. Module-level so that mcorr can pickle it into the info file.
    """
    def __init__(self, fname, dview=None, *, run: FakeCaimanRun, **params):
        self.fname = [fname]
        self.run = run
        self.pw_rigid = params['pw_rigid']
        self.indices = params['indices']
        run.events.append(('init', fname, os.path.exists(fname), os.environ.get('CAIMAN_TEMP')))

    def motion_correct(self, template=None, save_movie=False):
        self.run.events.append(('motion_correct', save_movie, os.environ.get('CAIMAN_TEMP')))
        self.shifts_rig = [tuple(frame_shifts) for frame_shifts in self.run.shifts_rig.T]  # one (Y, X) per frame
        if self.pw_rigid:
            assert self.run.shifts_els is not None
            # CaImAn's x_shifts_els holds the shifts along Y and vice versa (see MotionCorrect.apply_shifts_movie)
            self.x_shifts_els = list(self.run.shifts_els[0])
            self.y_shifts_els = list(self.run.shifts_els[1])
        if save_movie:
            # same naming as caiman.motion_correction.motion_correct_batch_rigid/pwrigid
            base_name = os.path.splitext(os.path.basename(self.fname[0]))[0] + ('_els_' if self.pw_rigid else '_rig_')
            self.mmap_file = [self._write_output(self.fname[0], fn_relocated(base_name))]

    def apply_shifts_movie(self, fname, save_memmap=False, save_base_name='MC', order='F', remove_min=True):
        self.run.events.append(('apply_shifts_movie', fname, save_memmap, save_base_name, remove_min))
        return self._write_output(fname, save_base_name, order)

    @staticmethod
    def _write_output(input_file: str, base_name: str, order='F') -> str:
        dims, T = get_file_size(input_file)
        assert isinstance(T, int), 'single file'
        path = memmap_frames_filename(base_name, tuple(dims), T, order)
        np.memmap(path, mode='w+', dtype=np.float32, shape=(int(np.prod(dims)), T)).flush()
        return path


@pytest.fixture
def fake_caiman(monkeypatch):
    """Returns a function that installs FakeMotionCorrect with the given preset shifts and returns its log"""
    monkeypatch.delenv('CAIMAN_TEMP', raising=False)
    def install(shifts_rig, shifts_els=None) -> FakeCaimanRun:
        run = FakeCaimanRun(np.asarray(shifts_rig, dtype=float),
                            None if shifts_els is None else np.asarray(shifts_els, dtype=float))
        monkeypatch.setattr(mcorr, 'MotionCorrect', partial(FakeMotionCorrect, run=run))
        return run
    return install


RIG = np.array([[1., -2., 0.5, 0.], [0., 3., -1., 0.25]])   # 4 frames
ELS = np.arange(2 * 4 * 3, dtype=float).reshape(2, 4, 3) / 4 - 3


class TestMotionCorrectFileCaiman:
    @pytest.fixture
    def tif(self, sess_dir) -> str:
        return write_tif(sess_dir / 'conversion' / 'mov.tif', np.ones((4, 6, 8), np.float32))

    def test_rigid_result_saved_in_mcorr_dir(self, tif, sess_dir, fake_caiman):
        run = fake_caiman(RIG)
        res = mcorr.motion_correct_file_caiman(tif, MotionParams(pw_rigid=False))
        mcorr_dir = sess_dir / 'mcorr'
        assert re.fullmatch(re.escape(str(mcorr_dir / 'mov_')) + DT + r'_rig__d1_6_d2_8_d3_1_order_F_frames_4\.mmap',
                            res.mmap_path)
        assert os.path.isfile(res.mmap_path)
        assert mcorr.get_candidate_mcorr_result_files(tif, is_piecewise=False) == [res.mmap_path]

        # CaImAn was run on a timestamped link to the input, with its output dir set to the mcorr folder
        (_, linked_input, link_existed, caiman_temp), motion_correct_event = run.events
        assert re.fullmatch(re.escape(str(sess_dir / 'conversion' / 'mov_')) + DT + r'\.tif', linked_input)
        assert link_existed and caiman_temp == str(mcorr_dir)
        assert motion_correct_event == ('motion_correct', True, str(mcorr_dir))
        assert 'CAIMAN_TEMP' not in os.environ

    def test_rigid_shifts_and_info_file(self, tif, fake_caiman):
        fake_caiman(RIG)
        res = mcorr.motion_correct_file_caiman(tif, MotionParams(pw_rigid=False))
        np.testing.assert_array_equal(res.shifts_rig, -RIG)
        assert res.shifts_els is None
        assert res.border_asym == mcorr.compute_border_asym(-RIG)
        assert res.border_to_0 == res.border_asym.ceil_scalar() == 3

        loaded = MCResult(mmap_files=(res.mmap_path,))  # loads from the info file
        np.testing.assert_array_equal(loaded.shifts_rig[0], -RIG)
        assert loaded.border_asym == [res.border_asym]
        with np.load(info_file(res.mmap_path), allow_pickle=True) as info:
            assert isinstance(info['mcorr_obj'].item(), FakeMotionCorrect)

    def test_piecewise_shifts_in_y_x_order(self, tif, fake_caiman):
        """mcorr stores shifts_els as (Y/X, frames, patches), undoing CaImAn's swapped x/y_shifts_els naming"""
        fake_caiman(RIG, ELS)
        res = mcorr.motion_correct_file_caiman(tif, MotionParams(pw_rigid=True))
        assert '_els__' in res.mmap_path
        assert res.shifts_els is not None
        np.testing.assert_array_equal(res.shifts_els, -ELS)
        assert res.border_asym == mcorr.compute_border_asym(-ELS)  # border from piecewise shifts

    def test_indices_fit_then_apply_to_whole_movie(self, tif, sess_dir, fake_caiman):
        run = fake_caiman(RIG)
        mcorr.motion_correct_file_caiman(tif, MotionParams(pw_rigid=False, indices=(slice(1, 5), slice(None))))
        _init_event, fit_event, apply_event = run.events
        assert fit_event == ('motion_correct', False, str(sess_dir / 'mcorr'))
        _, _, save_memmap, base_name, remove_min = apply_event
        assert save_memmap and not remove_min
        assert os.path.dirname(base_name) == str(sess_dir / 'mcorr') and base_name.endswith('_rig_')

    def test_strided_indices_scale_shifts_to_full_movie(self, tif, fake_caiman):
        fake_caiman(RIG, ELS)
        res = mcorr.motion_correct_file_caiman(tif, MotionParams(pw_rigid=True, indices=(slice(None), slice(0, None, 2))))
        np.testing.assert_array_equal(res.shifts_rig, -RIG * [[1.], [2.]])  # negate to convert to offset
        assert res.shifts_els is not None
        np.testing.assert_array_equal(res.shifts_els, -ELS * np.array([1., 2.])[:, None, None])

    def test_get_mcorr_object_rebuilds_caiman_shifts(self, tif, fake_caiman, monkeypatch, tmp_path, fake_cluster):
        """MCResult.get_mcorr_object (without a saved object) gives back the shifts CaImAn's object had"""
        run = fake_caiman(RIG, ELS)
        motion = MotionParams(pw_rigid=True, indices=(slice(None), slice(0, None, 2)))
        res = mcorr.motion_correct_file_caiman(tif, motion)
        res.save(info_file(res.mmap_path))  # overwrite without the pickled MotionCorrect object

        monkeypatch.setattr(mcorr, 'MotionCorrect', MotionCorrect)
        monkeypatch.setenv('CAIMAN_TEMP', str(tmp_path))
        obj = MCResult(mmap_files=(res.mmap_path,), motion_params=motion).get_mcorr_object(0)
        assert run.shifts_els is not None
        np.testing.assert_allclose(np.array(obj.shifts_rig), run.shifts_rig.T)
        np.testing.assert_allclose(np.array(obj.x_shifts_els), run.shifts_els[0])
        np.testing.assert_allclose(np.array(obj.y_shifts_els), run.shifts_els[1])


def run_real_caiman(tif_dir: Path, motion: MotionParams) -> tuple[str, PlaneMcorrResult]:
    (tif_dir / 'conversion').mkdir(parents=True)
    tif = write_tif(tif_dir / 'conversion' / 'mov.tif', displaced_movie())
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)  # CaImAn's nanmean over all-NaN border pixels
        return tif, mcorr.motion_correct_file_caiman(tif, motion)


@pytest.fixture(scope='module')
def real_rigid_run(tmp_path_factory) -> tuple[str, PlaneMcorrResult]:
    """Real rigid CaImAn run, with invalid (uncovered) pixels set to NaN"""
    return run_real_caiman(tmp_path_factory.mktemp('rigid'), MotionParams(pw_rigid=False, border_nan=True))


@pytest.fixture(scope='module')
def real_rigid_run_with_indices(tmp_path_factory) -> tuple[str, PlaneMcorrResult]:
    return run_real_caiman(tmp_path_factory.mktemp('rigid_inds'),
                           MotionParams(pw_rigid=False, indices=(slice(2, 30), slice(None))))


class TestMotionCorrectFileCaimanReal:
    def test_rigid_output_found_and_loadable(self, real_rigid_run):
        tif, res = real_rigid_run
        assert mcorr.get_candidate_mcorr_result_files(tif, is_piecewise=False) == [res.mmap_path]
        assert load_movie(res.mmap_path).shape == (N_FRAMES,) + SHAPE
        np.testing.assert_array_equal(MCResult(mmap_files=(res.mmap_path,)).shifts_rig[0], res.shifts_rig)

    def test_rigid_shift_size(self, real_rigid_run):
        _, res = real_rigid_run
        assert res.shifts_rig.shape == (2, N_FRAMES)
        np.testing.assert_allclose(res.shifts_rig[:, -N_DISPLACED:], OFFSETS, atol=0.3)
        np.testing.assert_allclose(res.shifts_rig[:, :-N_DISPLACED], 0., atol=0.3)

    @pytest.mark.parametrize('which', ['plane_result.border_asym', 'MCResult.border_strict'])
    def test_border_covers_invalid_pixels(self, real_rigid_run, which):
        _, res = real_rigid_run
        if which == 'plane_result.border_asym':
            border = res.border_asym
        else:
            border = MCResult(mmap_files=(res.mmap_path,)).border_strict[0]
        corrected = load_movie(res.mmap_path)
        assert np.isnan(corrected[-1]).any(), 'border_nan=True should mark invalid pixels with NaN'
        center = corrected[(slice(None),) + border.slices(SHAPE)]
        nan_rows = np.flatnonzero(np.isnan(corrected).all(axis=2).any(axis=0))  # rows that are all NaN in some frame
        nan_cols = np.flatnonzero(np.isnan(corrected).all(axis=1).any(axis=0))
        assert not np.isnan(center).any(), f'{border} does not exclude NaN rows {nan_rows} / columns {nan_cols}'

    def test_piecewise_shifts_in_y_x_order(self, tmp_path):
        """
        Real CaImAn check of the x/y_shifts_els swap: averaged over patches, the piecewise shifts of each
        dimension match the rigid shifts of the same dimension (which differ: 3 pixels in Y vs. 2 in X)
        """
        motion = MotionParams(pw_rigid=True, strides=(12, 12), overlaps=(6, 6), max_shifts=(5, 5),
                              max_deviation_rigid=1)
        _, res = run_real_caiman(tmp_path, motion)
        assert res.shifts_els is not None
        assert res.shifts_els.shape == (2, N_FRAMES, 9)
        np.testing.assert_allclose(res.shifts_els[:, -N_DISPLACED:].mean(axis=2), res.shifts_rig[:, -N_DISPLACED:], atol=0.5)
        np.testing.assert_allclose(res.shifts_els[:, -N_DISPLACED:].mean(axis=2), OFFSETS, atol=0.5)

    def test_with_indices_mmap_path_exists(self, real_rigid_run_with_indices):
        _, res = real_rigid_run_with_indices
        assert os.path.isfile(res.mmap_path), f'{os.path.basename(res.mmap_path)} not in {os.listdir(os.path.dirname(res.mmap_path))}'
        assert os.path.isfile(info_file(res.mmap_path))

    def test_with_indices_result_found_later(self, real_rigid_run_with_indices):
        tif, _ = real_rigid_run_with_indices
        assert len(mcorr.get_candidate_mcorr_result_files(tif, is_piecewise=False)) == 1


# ----------------------------------------- suite2p registration ---------------------------------------- #

@dataclass
class FakeRegistration:
    """Stand-in for suite2p.registration_wrapper: writes 2 * raw + 1 to f_reg and returns preset offsets/ranges"""
    outputs: dict[str, Any]
    calls: list[dict] = field(default_factory=list)

    def __call__(self, f_reg, f_raw, **kwargs):
        self.calls.append({'raw': np.array(f_raw), 'reg_shape': f_reg.shape, **kwargs})
        f_reg[:] = 2 * np.asarray(f_raw, dtype=np.float32) + 1
        return self.outputs


@pytest.fixture
def fake_registration(monkeypatch):
    """Returns a function that installs FakeRegistration with the given outputs"""
    def install(yoff, xoff, yrange, xrange, yoff1=None, xoff1=None) -> FakeRegistration:
        fake = FakeRegistration({'yoff': np.asarray(yoff), 'xoff': np.asarray(xoff), 'yrange': yrange,
                                 'xrange': xrange, 'yoff1': yoff1, 'xoff1': xoff1})
        monkeypatch.setattr(suite2p, 'registration_wrapper', fake)
        return fake
    return install


RAW = (np.arange(5 * 6 * 8) % 97).astype(np.int16).reshape(5, 6, 8)   # (frames, Y, X)
YOFF, XOFF = [1, -2, 0, 0, 0], [0, 0, 3, 0, -1]


class TestMotionCorrectFileSuite2p:
    @pytest.fixture
    def tif(self, sess_dir) -> str:
        (sess_dir / 'mcorr').mkdir()
        return write_tif(sess_dir / 'conversion' / 'mov.tif', RAW)

    def test_output_saved_like_caiman_results(self, tif, sess_dir, fake_registration):
        fake_registration(YOFF, XOFF, yrange=[2, 4], xrange=[3, 5])
        res = mcorr.motion_correct_file_suite2p(tif, cmp.Suite2pRegistrationParams(nonrigid=False), MotionParams())
        assert re.fullmatch(re.escape(str(sess_dir / 'mcorr' / 'mov_')) + DT + r'_rig__d1_6_d2_8_d3_1_order_F_frames_5\.mmap',
                            res.mmap_path)
        assert mcorr.get_candidate_mcorr_result_files(tif, is_piecewise=False) == [res.mmap_path]
        np.testing.assert_array_equal(load_movie(res.mmap_path), 2 * RAW + 1)  # registered movie in the mmap

    def test_settings_are_suite2p_defaults_updated_with_params(self, tif, fake_registration):
        fake = fake_registration(YOFF, XOFF, yrange=[0, 6], xrange=[0, 8])
        reg = cmp.Suite2pRegistrationParams(nonrigid=False, block_size=(32, 32), maxregshift=0.2)
        mcorr.motion_correct_file_suite2p(tif, reg, MotionParams())
        (call,) = fake.calls
        assert call['settings'] == {**suite2p.default_settings()['registration'], **asdict(reg)}
        np.testing.assert_array_equal(call['raw'], RAW)

    def test_rigid_shifts_and_border(self, tif, fake_registration):
        fake_registration(YOFF, XOFF, yrange=[2, 4], xrange=[3, 5])
        res = mcorr.motion_correct_file_suite2p(tif, cmp.Suite2pRegistrationParams(nonrigid=False), MotionParams())
        np.testing.assert_array_equal(res.shifts_rig, [YOFF, XOFF])
        assert res.shifts_els is None
        assert res.border_asym == BorderSpec(top=2, bottom=2, left=3, right=3)  # valid rows 2-3, columns 3-4
        assert res.border_to_0 == 3

        loaded = MCResult(mmap_files=(res.mmap_path,))  # from the info file
        np.testing.assert_array_equal(loaded.shifts_rig[0], [YOFF, XOFF])
        assert loaded.border_asym == [res.border_asym] and loaded.shifts_els is None

    def test_nonrigid_shifts_include_rigid(self, tif, fake_registration):
        yoff1 = np.arange(10.).reshape(5, 2) / 10   # (frames, blocks)
        xoff1 = -yoff1
        fake_registration(YOFF, XOFF, yrange=[2, 4], xrange=[3, 5], yoff1=yoff1, xoff1=xoff1)
        res = mcorr.motion_correct_file_suite2p(tif, cmp.Suite2pRegistrationParams(nonrigid=True), MotionParams())
        assert '_els__' in res.mmap_path
        assert res.shifts_els is not None
        np.testing.assert_allclose(res.shifts_els[0], yoff1 + np.array(YOFF)[:, None])
        np.testing.assert_allclose(res.shifts_els[1], xoff1 + np.array(XOFF)[:, None])

    def test_strided_indices(self, tif, fake_registration, monkeypatch):
        """Registration runs on the subsampled movie; shifts/borders are scaled and then applied to the full movie"""
        fake = fake_registration(YOFF, XOFF, yrange=[2, 4], xrange=[1, 3])
        applied = []
        monkeypatch.setattr(mcorr, 'apply_mcorr_to_file_suite2p', lambda *args, **kwargs: applied.append((args, kwargs)))
        reg = cmp.Suite2pRegistrationParams(nonrigid=False)
        motion = MotionParams(indices=(slice(None), slice(0, None, 2)))
        res = mcorr.motion_correct_file_suite2p(tif, reg, motion)

        np.testing.assert_array_equal(fake.calls[0]['raw'], RAW[:, :, ::2])
        assert fake.calls[0]['reg_shape'] == (5, 6, 4)
        np.testing.assert_array_equal(res.shifts_rig, [YOFF, np.multiply(XOFF, 2)])
        assert res.border_asym == BorderSpec(top=2, bottom=2, left=2, right=2)
        ((args, kwargs),) = applied
        assert args[0] == tif and args[1] is res and args[2] is motion and args[3] is reg
        assert kwargs == {'output_path': Path(res.mmap_path)}

    def test_creates_mcorr_dir(self, sess_dir, fake_registration):
        tif = write_tif(sess_dir / 'conversion' / 'mov.tif', RAW)
        fake_registration(YOFF, XOFF, yrange=[2, 4], xrange=[3, 5])
        res = mcorr.motion_correct_file_suite2p(tif, cmp.Suite2pRegistrationParams(nonrigid=False), MotionParams())
        assert os.path.isfile(res.mmap_path)

    def test_runs_on_cpu_without_cuda(self, tif, fake_registration, monkeypatch):
        fake = fake_registration(YOFF, XOFF, yrange=[2, 4], xrange=[3, 5])
        monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
        mcorr.motion_correct_file_suite2p(tif, cmp.Suite2pRegistrationParams(nonrigid=False), MotionParams())
        assert suite2p_device(REAL_REGISTRATION_WRAPPER, fake.calls[0]).type == 'cpu'


# ------------------------------------------- applying shifts ------------------------------------------- #

class TestApplyMcorrToFileCaiman:
    @pytest.mark.parametrize('pw_rigid, kind', [(False, 'rig'), (True, 'els')])
    def test_saves_timestamped_result_in_mcorr_dir(self, sess_dir, pw_rigid, kind):
        tif = str(sess_dir / 'conversion' / 'mov.tif')
        calls = []
        def apply_shifts_movie(fname, **kwargs):
            calls.append((fname, kwargs))
            return 'saved.mmap'
        mcorr_obj = SimpleNamespace(pw_rigid=pw_rigid, apply_shifts_movie=apply_shifts_movie)
        assert mcorr.apply_mcorr_to_file_caiman(tif, mcorr_obj) == Path('saved.mmap')  # type: ignore
        ((fname, kwargs),) = calls
        assert fname == tif
        assert kwargs['save_memmap'] and not kwargs['remove_min']
        assert re.fullmatch(re.escape(str(sess_dir / 'mcorr' / 'mov_')) + DT + f'_{kind}_', kwargs['save_base_name'])


@dataclass
class FakeShiftFrames:
    """Stand-in for suite2p's shift_frames_and_write: records its arguments and writes input + 1 to the output"""
    calls: list[dict] = field(default_factory=list)

    def __call__(self, f_alt_in, f_alt_out: np.ndarray, **kwargs):
        self.calls.append(kwargs)
        f_alt_out[:] = np.asarray(f_alt_in) + 1


@pytest.fixture
def fake_shift_frames(monkeypatch) -> FakeShiftFrames:
    fake = FakeShiftFrames()
    monkeypatch.setattr(s2p_register, 'shift_frames_and_write', fake)
    return fake


class TestApplyMcorrToFileSuite2p:
    @pytest.fixture
    def tif(self, sess_dir) -> str:
        (sess_dir / 'mcorr').mkdir()
        return write_tif(sess_dir / 'conversion' / 'mov.tif', RAW)

    @staticmethod
    def plane(shifts_els=None) -> PlaneMcorrResult:
        rig = np.array([YOFF, XOFF], dtype=float)
        return PlaneMcorrResult('unused.mmap', rig, shifts_els, 3, BorderSpec(top=2, bottom=2, left=3, right=3))

    @pytest.mark.parametrize('reg, pw_rigid, kind', [
        (None, False, 'rig'), (None, True, 'els'),
        (cmp.Suite2pRegistrationParams(nonrigid=True), False, 'els'),
        (cmp.Suite2pRegistrationParams(nonrigid=False), True, 'rig')])
    def test_default_output_path(self, tif, sess_dir, fake_shift_frames, reg, pw_rigid, kind):
        """Named like a new motion correction result; suite2p's nonrigid flag takes precedence over CaImAn's"""
        out = mcorr.apply_mcorr_to_file_suite2p(tif, self.plane(), MotionParams(pw_rigid=pw_rigid), reg)
        assert re.fullmatch(re.escape(str(sess_dir / 'mcorr' / 'mov_')) + DT + f'_{kind}__d1_6_d2_8_d3_1_order_F_frames_5\\.mmap',
                            str(out))
        assert mcorr.get_candidate_mcorr_result_files(tif, is_piecewise=kind == 'els') == [str(out)]
        np.testing.assert_array_equal(load_movie(out), RAW + 1)  # written in CaImAn's mmap layout

    def test_given_output_path(self, tif, sess_dir, fake_shift_frames):
        target = sess_dir / 'mcorr' / memmap_frames_filename('chosen_rig_', (6, 8), 5)
        assert mcorr.apply_mcorr_to_file_suite2p(tif, self.plane(), MotionParams(), None, output_path=str(target)) == target
        np.testing.assert_array_equal(load_movie(target), RAW + 1)

    def test_rigid(self, tif, fake_shift_frames):
        mcorr.apply_mcorr_to_file_suite2p(tif, self.plane(), MotionParams(), None)
        (call,) = fake_shift_frames.calls
        np.testing.assert_array_equal(call['yoff'], YOFF)
        np.testing.assert_array_equal(call['xoff'], XOFF)
        assert call['yoff1'] is None and call['xoff1'] is None and call['blocks'] is None

    def test_nonrigid_suite2p_blocks_and_offsets(self, tif, fake_shift_frames):
        """suite2p's nonrigid offsets are relative to the rigid shifts"""
        els = np.arange(2 * 5 * 3, dtype=float).reshape(2, 5, 3)
        reg = cmp.Suite2pRegistrationParams(nonrigid=True, block_size=(4, 4))
        motion = MotionParams(indices=(slice(1, None), slice(None)))
        mcorr.apply_mcorr_to_file_suite2p(tif, self.plane(els), motion, reg)
        (call,) = fake_shift_frames.calls
        assert call['yoff1'].dtype == np.float32
        np.testing.assert_allclose(call['yoff1'], els[0] - np.array(YOFF)[:, None])
        np.testing.assert_allclose(call['xoff1'], els[1] - np.array(XOFF)[:, None])
        expected_blocks = mcorr.get_suite2p_blocks_for_full_movie((4, 4), (6, 8), motion.indices)
        assert repr(call['blocks']) == repr(expected_blocks)

    def test_nonrigid_caiman_blocks_from_patch_centers(self, tif, fake_shift_frames):
        els = np.zeros((2, 5, 4))
        motion = MotionParams(pw_rigid=True, strides=(3, 4), overlaps=(1, 1))  # 2 x 2 patches on 6 x 8 pixels
        mcorr.apply_mcorr_to_file_suite2p(tif, self.plane(els), motion, None)
        (call,) = fake_shift_frames.calls
        centers = mcorr.get_full_movie_patch_centers(motion, None, (6, 8))
        assert len(centers['y']) * len(centers['x']) == 4
        assert repr(call['blocks']) == repr(mcorr.get_suite2p_blocks_from_centers(centers))

    def test_caiman_shifts_applied_like_caiman(self, sess_dir, tmp_path, monkeypatch, fake_cluster):
        """Applying a CaImAn result through suite2p should give the same movie as applying it through CaImAn"""
        monkeypatch.setattr(s2p_register, 'shift_frames_and_write', partial(REAL_SHIFT_FRAMES_AND_WRITE, device=CPU))
        monkeypatch.setenv('CAIMAN_TEMP', str(tmp_path))
        (sess_dir / 'mcorr').mkdir()
        movie = np.random.default_rng(0).integers(0, 1000, size=(4, 16, 20)).astype(np.float32)
        tif = write_tif(sess_dir / 'conversion' / 'mov.tif', movie)

        # integer shifts so that neither method interpolates
        rig = np.array([[-3., 0., 2., 1.], [-2., 1., 0., -1.]])
        plane = PlaneMcorrResult(str(sess_dir / 'mcorr' / 'res.mmap'), rig, None, 3, mcorr.compute_border_asym(rig))
        plane.save(sess_dir / 'mcorr' / 'res.npz')
        mc = MCResult(mmap_files=(plane.mmap_path,), dims=(16, 20), motion_params=MotionParams(pw_rigid=False),
                      _loaded_results=[plane])

        by_caiman = load_movie(mcorr.apply_mcorr_to_file_caiman(tif, mc.get_mcorr_object(0)))
        s2p_path = sess_dir / 'mcorr' / memmap_frames_filename('s2p_rig_', (16, 20), 4)
        assert mc.motion_params is not None
        by_suite2p = load_movie(mcorr.apply_mcorr_to_file_suite2p(
            tif, mc.get_plane_result(0), mc.motion_params, None, output_path=s2p_path))
        interior = (slice(None), slice(3, -3), slice(2, -2))  # unaffected by borders on either side
        np.testing.assert_array_equal(by_suite2p[interior], by_caiman[interior])

    def test_runs_on_cpu_without_cuda(self, tif, fake_shift_frames, monkeypatch):
        monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
        mcorr.apply_mcorr_to_file_suite2p(tif, self.plane(), MotionParams(), None)
        assert suite2p_device(REAL_SHIFT_FRAMES_AND_WRITE, fake_shift_frames.calls[0]).type == 'cpu'
