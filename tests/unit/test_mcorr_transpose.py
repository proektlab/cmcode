"""
Tests for the transposition step in cmcode.mcorr (concatenating motion-corrected planes into one C-order mmap
for CNMF): output naming, blurring, background estimation, transpose_flatten_mc_mmap and do_or_load_transpose
(caching keyed on the params file saved next to the result).

The real mesmerize-core chunked writer is used on tiny mmap files. Its dview argument is given a serial
stand-in for an ipyparallel view, and its memory check (psutil, ~0.4 s per call on Windows) is replaced.
"""
from dataclasses import dataclass, field
import logging
import os
from pathlib import Path
from typing import Optional

import caiman as cm
from caiman.paths import decode_mmap_filename_dict
from caiman.source_extraction.cnmf.params import MotionParams
from mesmerize_core.algorithms import _utils as mescore_utils
import numpy as np
import pytest

# cmcode.mcorr can't be imported before cmcode.caiman_analysis (circular import), so import that first
from cmcode import caiman_analysis as cma, caiman_params as cmp, mcorr  # noqa: F401
from cmcode.caiman_params import AnalysisStage, TranspositionParams
from cmcode.mcorr import MCResult, PlaneMcorrResult
from cmcode.util import paths
from cmcode.util.image import BorderSpec
from cmcode.util.types import NoMatchingResultError

from tests.helpers import load_movie, write_f_order_mmap

METADATA = {'scanning_mode': 'bidirectional'}


# ----------------------------------------------- helpers ----------------------------------------------- #

@pytest.fixture(autouse=True)
def fast_memory_check(monkeypatch):
    """mesmerize-core sizes chunks from available memory; psutil.virtual_memory is slow on Windows"""
    monkeypatch.setattr(mescore_utils, 'avail_bytes_per_process', lambda n_processes: 2 ** 30)


class SerialDView:
    """Minimal stand-in for an ipyparallel DirectView that runs everything in this process"""
    def __len__(self):
        return 1

    def map_sync(self, fn, args):
        return list(map(fn, args))


def read_raw_f_order(path, shape: tuple[int, int, int]) -> np.ndarray:
    """Read a headerless F-order (pixels, frames) float32 file into a (frames, Y, X) array without keeping it open"""
    T, ny, nx = shape
    flat = np.fromfile(path, dtype=np.float32).reshape((T, ny * nx))  # pixels x frames in F order = frames x pixels in C
    return flat.reshape((T, ny, nx), order='F')


def with_border_zeroed(movie: np.ndarray, border: BorderSpec) -> np.ndarray:
    out = np.zeros_like(movie)
    slices = (slice(None),) + border.slices(movie.shape[1:])
    out[slices] = movie[slices]
    return out


# ------------------------------------------- transposed name ------------------------------------------- #

def mc_path(name: str) -> str:
    return os.path.join('data', 'sess', 'mcorr', name)


SINGLE = mc_path('123_004_2025-01-01_00-00-00_els__d1_32_d2_40_d3_1_order_F_frames_100.mmap')


class TestTransposedMmapName:
    def test_single_plane(self):
        assert mcorr.get_transposed_mmap_name([SINGLE], TranspositionParams()) == mc_path(
            '123_004_2025-01-01_00-00-00_els_d1_32_d2_40_d3_1_order_C_frames_100.mmap')

    def test_planes_concatenated_in_x(self):
        """The name comes from the first plane without its _planeN part; X size is multiplied by the # of planes"""
        planes = [mc_path(f'123_004_plane{k}_2025-01-0{k + 1}_00-00-00_rig__d1_32_d2_40_d3_1_order_F_frames_100.mmap')
                  for k in range(3)]
        assert mcorr.get_transposed_mmap_name(planes, TranspositionParams()) == mc_path(
            '123_004_2025-01-01_00-00-00_rig_d1_32_d2_120_d3_1_order_C_frames_100.mmap')

    @pytest.mark.parametrize('changes, extra', [
        ({'blur_kernel_size': 3}, 'blur3_'),
        ({'highpass_cutoff': 0.01}, 'highpass0.01_'),
        ({'highpass_cutoff': 0.5, 'highpass_order': 2}, 'highpass0.5_order2_'),
        ({'highpass_order': 2}, ''),                     # irrelevant without high-pass filter
        ({'add_to_mov': 10.}, 'add10_'),
        ({'remove_bg_mean': True}, 'bgremoved_'),
        ({'remove_bg_mean': True, 'bg_filter_size': 30, 'bg_mean_scale': 0.5}, 'bgremoved_filtersize30_scale0.5_'),
        ({'bg_filter_size': 30, 'bg_mean_scale': 0.5}, ''),   # irrelevant without background removal
        ({'blur_kernel_size': 5, 'highpass_cutoff': 0.01, 'add_to_mov': 1.5, 'remove_bg_mean': True},
         'blur5_highpass0.01_add1.5_bgremoved_'),
    ])
    def test_nondefault_params_in_name(self, changes, extra):
        name = mcorr.get_transposed_mmap_name([SINGLE], TranspositionParams(**changes))
        assert name == mc_path(f'123_004_2025-01-01_00-00-00_els_{extra}d1_32_d2_40_d3_1_order_C_frames_100.mmap')

    def test_name_decodable_by_caiman(self):
        name = mcorr.get_transposed_mmap_name(
            [SINGLE, SINGLE.replace('123_004', '123_004_plane1')],
            TranspositionParams(highpass_cutoff=0.01, add_to_mov=2.5, remove_bg_mean=True))
        decoded = decode_mmap_filename_dict(name)
        assert (decoded['d1'], decoded['d2'], decoded['d3'], decoded['order'], decoded['T']) == (32, 80, 1, 'C', 100)


# ----------------------------------------------- blurring ---------------------------------------------- #

class TestBlurFOrderMovie:
    @pytest.mark.parametrize('ksize', [0, -1, 2, 4])
    def test_ksize_must_be_odd_positive(self, tmp_path, ksize):
        with pytest.raises(ValueError):
            mcorr.blur_forder_movie('in.mmap', str(tmp_path / 'out.mmap'), ksize=ksize)

    def test_ksize_1_links_input(self, tmp_path, caplog):
        movie = np.random.default_rng(0).random((3, 4, 5)).astype(np.float32)
        in_path = write_f_order_mmap(tmp_path, 'in_', movie)
        with caplog.at_level(logging.WARNING):
            mcorr.blur_forder_movie(in_path, str(tmp_path / 'out.mmap'), ksize=1)
        assert os.path.samefile(in_path, tmp_path / 'out.mmap')
        assert 'ksize = 1' in caplog.text

    def test_blurs_each_frame(self, tmp_path):
        movie = np.zeros((3, 7, 9), np.float32)
        movie[0, 3, 4] = 1.     # impulse
        movie[1] = 5.           # constant
        in_path = write_f_order_mmap(tmp_path, 'in_', movie)
        out_path = str(tmp_path / 'out.mmap')
        mcorr.blur_forder_movie(in_path, out_path, ksize=3)
        out = read_raw_f_order(out_path, movie.shape)

        impulse = out[0]
        assert impulse.argmax() == np.ravel_multi_index((3, 4), (7, 9))
        assert impulse.sum() == pytest.approx(1.)
        assert impulse[2, 4] == pytest.approx(impulse[4, 4]) and impulse[3, 3] == pytest.approx(impulse[3, 5])
        assert impulse[2:5, 3:6].sum() == pytest.approx(1.)  # 3x3 kernel
        np.testing.assert_allclose(out[1], 5., rtol=1e-6)  # edges replicated, not zero-padded
        np.testing.assert_array_equal(out[2], 0.)


class TestBlurredMovies:
    def test_ksize_1_yields_inputs(self):
        inputs = ['a.mmap', 'b.mmap']
        with mcorr.blurred_movies(inputs, ksize=1) as outputs:
            assert outputs is inputs

    def test_blurred_temp_files_deleted_after(self, tmp_path):
        rng = np.random.default_rng(0)
        movies = [rng.random((3, 4, 5)).astype(np.float32) for _ in range(2)]
        inputs = [write_f_order_mmap(tmp_path, f'p{k}_', mov) for k, mov in enumerate(movies)]
        for k, path in enumerate(inputs):
            mcorr.blur_forder_movie(path, str(tmp_path / f'expected{k}.mmap'), ksize=3)

        with mcorr.blurred_movies(inputs, ksize=3) as outputs:
            assert len(outputs) == 2 and not set(outputs) & set(inputs)
            for k, path in enumerate(outputs):
                np.testing.assert_array_equal(read_raw_f_order(path, (3, 4, 5)),
                                              read_raw_f_order(tmp_path / f'expected{k}.mmap', (3, 4, 5)))
        assert not any(os.path.exists(path) for path in outputs)


# ------------------------------------------ background estimate ---------------------------------------- #

class TestBackgroundEstimate:
    def test_constant(self, tmp_path):
        path = write_f_order_mmap(tmp_path, 'p_', np.full((4, 8, 10), 5., np.float32))
        border = BorderSpec(top=1, left=2, right=1)
        center = mcorr.get_background_estimate(path, border, filter_size=3)
        assert center.shape == (7, 7)
        np.testing.assert_allclose(center, 5.)

        full = mcorr.get_background_estimate(path, border, filter_size=3, return_center_only=False)
        expected = np.zeros((8, 10))
        expected[1:, 2:9] = 5.
        np.testing.assert_allclose(full, expected)

    def test_mean_over_frames(self, tmp_path):
        movie = np.zeros((4, 8, 10), np.float32)
        movie[::2] = 20.
        path = write_f_order_mmap(tmp_path, 'p_', movie)
        np.testing.assert_allclose(mcorr.get_background_estimate(path, BorderSpec(), filter_size=3), 10.)

    def test_small_bright_features_removed(self, tmp_path):
        """Local minimum filter: features smaller than the filter don't contribute to the background"""
        movie = np.full((2, 12, 12), 10., np.float32)
        movie[:, 5:7, 5:7] = 100.
        path = write_f_order_mmap(tmp_path, 'p_', movie)
        np.testing.assert_allclose(mcorr.get_background_estimate(path, BorderSpec(), filter_size=5), 10.)

    def test_border_excluded(self, tmp_path):
        movie = np.full((2, 8, 8), 10., np.float32)
        movie[:, 0] = 0.   # e.g. dark rows uncovered by motion correction
        path = write_f_order_mmap(tmp_path, 'p_', movie)
        np.testing.assert_allclose(mcorr.get_background_estimate(path, BorderSpec(top=1), filter_size=3), 10.)


# ------------------------------------------- transposition --------------------------------------------- #

T, NY, NX = 6, 5, 4
BORDERS = (BorderSpec(top=1, left=1), BorderSpec(bottom=1.5))   # second one rounds up to 2 rows


@pytest.fixture
def two_planes(tmp_path) -> tuple[MCResult, list[np.ndarray]]:
    """2-plane motion correction result (as F-order mmaps with borders) and the plane movies"""
    rng = np.random.default_rng(0)
    movies = [rng.random((T, NY, NX)).astype(np.float32) + 10 * k for k in range(2)]
    files = [write_f_order_mmap(tmp_path, f'sess_plane{k}_2025-01-01_00-00-00_rig_', mov) for k, mov in enumerate(movies)]
    planes: list[Optional[PlaneMcorrResult]] = [
        PlaneMcorrResult(
            mmap_path=f,
            shifts_rig=np.zeros((2, T)),
            shifts_els=None,
            border_to_0=b.ceil_scalar(), 
            border_asym=b)
         for f, b in zip(files, BORDERS)
    ]
    return MCResult(mmap_files=tuple(files), _loaded_results=planes), movies


class TestTransposeFlattenMcMmap:
    def test_planes_side_by_side_with_borders_zeroed(self, two_planes):
        mc, movies = two_planes
        out = mcorr.transpose_flatten_mc_mmap(mc, TranspositionParams(), fr=10., dview=SerialDView())
        assert out == mcorr.get_transposed_mmap_name(mc.mmap_files, TranspositionParams())

        Yr, dims, n_frames = cm.load_memmap(out)
        assert Yr.shape == (2 * NY * NX, T) and Yr.flags['C_CONTIGUOUS']
        assert (dims, n_frames) == ((NY, 2 * NX), T)
        del Yr
        expected = np.concatenate([with_border_zeroed(mov, b) for mov, b in zip(movies, BORDERS)], axis=2)
        np.testing.assert_allclose(load_movie(out), expected, rtol=1e-6)

    def test_add_to_mov_only_inside_borders(self, two_planes):
        mc, movies = two_planes
        out = mcorr.transpose_flatten_mc_mmap(mc, TranspositionParams(add_to_mov=0.5), fr=10., dview=SerialDView())
        expected = np.concatenate([with_border_zeroed(mov + 0.5, b) for mov, b in zip(movies, BORDERS)], axis=2)
        np.testing.assert_allclose(load_movie(out), expected, rtol=1e-6)

    def test_remove_bg_mean(self, two_planes):
        mc, movies = two_planes
        params = TranspositionParams(remove_bg_mean=True, bg_filter_size=2, bg_mean_scale=0.5, add_to_mov=1.)
        out = mcorr.transpose_flatten_mc_mmap(mc, params, fr=10., dview=SerialDView())
        expected = []
        for path, mov, border in zip(mc.mmap_files, movies, BORDERS):
            bg = mcorr.get_background_estimate(path, border, 2, return_center_only=False)
            expected.append(with_border_zeroed(mov + 1. - 0.5 * bg, border))
        np.testing.assert_allclose(load_movie(out), np.concatenate(expected, axis=2), rtol=1e-5)

    def test_options_passed_to_writer(self, two_planes, monkeypatch):
        """Each plane is written by mesmerize-core into its own section of the output file"""
        mc, _ = two_planes
        calls = []
        monkeypatch.setattr(mcorr, 'save_c_order_mmap_parallel', lambda **kwargs: calls.append(kwargs))
        params = TranspositionParams(highpass_cutoff=0.5, highpass_order=2, highpass_padtype='even',
                                     highpass_padlen=3, add_to_mov=2.)
        out = mcorr.transpose_flatten_mc_mmap(mc, params, fr=15., dview='dview')  # type: ignore
        assert [c['movie_path'] for c in calls] == list(mc.mmap_files)
        assert [c['existing_output_offset'] for c in calls] == [0, NY * NX * 4 * T]  # float32 bytes
        assert [c['border_pixels'] for c in calls] == [b.ceil() for b in BORDERS]
        for c in calls:
            assert (c['existing_output_path'], c['dview'], c['fr'], c['add_to_movie']) == (out, 'dview', 15., 2.)
            assert (c['highpass_cutoff'], c['highpass_order'], c['highpass_padtype'], c['highpass_padlen']) == (
                0.5, 2, 'even', 3)
        assert os.path.getsize(out) == 2 * NY * NX * T * 4  # whole output allocated up front

    def test_planes_must_have_same_length(self, tmp_path):
        files = [write_f_order_mmap(tmp_path, f'p{k}_', np.zeros((T + k, NY, NX), np.float32)) for k in range(2)]
        mc = MCResult(mmap_files=tuple(files), _loaded_results=[
            PlaneMcorrResult(f, np.zeros((2, T)), None, 0, BorderSpec()) for f in files])
        with pytest.raises(RuntimeError, match='same number of frames'):
            mcorr.transpose_flatten_mc_mmap(mc, TranspositionParams(), fr=10., dview=SerialDView())

    def test_blur(self, two_planes):
        mc, _ = two_planes
        out = mcorr.transpose_flatten_mc_mmap(mc, TranspositionParams(blur_kernel_size=3), fr=10., dview=SerialDView())
        assert load_movie(out).shape == (T, NY, 2 * NX)

    def test_without_dview(self, two_planes):
        mc, movies = two_planes
        out = mcorr.transpose_flatten_mc_mmap(mc, TranspositionParams(), fr=10., dview=None)
        expected = np.concatenate([with_border_zeroed(mov, b) for mov, b in zip(movies, BORDERS)], axis=2)
        np.testing.assert_allclose(load_movie(out), expected, rtol=1e-6)


# ----------------------------------------- do_or_load_transpose ---------------------------------------- #

class UpToTransposeAndDff(cmp.UpToTransposeParamStruct, cmp.DffParamStruct):
    """Params including a stage after TRANSPOSE (like the SessionAnalysisParams the pipeline passes in)"""


def transpose_params(**changes) -> UpToTransposeAndDff:
    groups = {
        'conversion': cmp.ConversionParams(), 'motion': MotionParams(), 'mcorr_extra': cmp.McorrParamsExtra(),
        'transposition': TranspositionParams(), 'dff': cmp.DffParams()}
    groups.update(changes)
    return UpToTransposeAndDff(**groups)


@dataclass
class FakeTranspose:
    """Stand-in for transpose_flatten_mc_mmap that just creates the output file"""
    calls: list[TranspositionParams] = field(default_factory=list)

    def __call__(self, mc_result, trans_params, fr, dview=None) -> str:
        self.calls.append(trans_params)
        path = mcorr.get_transposed_mmap_name(mc_result.mmap_files, trans_params)
        Path(path).write_bytes(b'transposed')
        return path


class TestDoOrLoadTranspose:
    @pytest.fixture
    def fake(self, monkeypatch) -> FakeTranspose:
        fake = FakeTranspose()
        monkeypatch.setattr(mcorr, 'transpose_flatten_mc_mmap', fake)
        return fake

    @pytest.fixture
    def mc(self, tmp_path) -> MCResult:
        return MCResult(mmap_files=(str(tmp_path / 'sess_2025-01-01_00-00-00_rig__d1_5_d2_4_d3_1_order_F_frames_6.mmap'),))

    def run(self, mc, params, load=None) -> str:
        return mcorr.do_or_load_transpose(mc, params, fr=10., metadata=METADATA, load=load)

    def test_computes_and_saves_params(self, fake, mc):
        params = transpose_params()
        out = self.run(mc, params)
        assert len(fake.calls) == 1
        assert out == mcorr.get_transposed_mmap_name(mc.mmap_files, params.transposition)
        saved = cmp.UpToTransposeParamStruct.read_from_file(paths.params_file_for_result(out))
        assert saved.do_params_match(params, metadata=METADATA, stage=AnalysisStage.TRANSPOSE)

    @pytest.mark.parametrize('load', [None, True])
    def test_reuses_result_with_matching_params(self, fake, mc, load):
        out = self.run(mc, transpose_params())
        assert self.run(mc, transpose_params(), load=load) == out
        assert len(fake.calls) == 1

    def test_later_stage_params_ignored(self, fake, mc):
        self.run(mc, transpose_params())
        self.run(mc, transpose_params(dff=cmp.DffParams(baseline_pctile=20.)))
        assert len(fake.calls) == 1

    @pytest.mark.parametrize('base, changes', [
        # padtype is not part of the file name (and only matters with the highpass filter on)
        ({'transposition': TranspositionParams(highpass_cutoff=0.01)},
         {'transposition': TranspositionParams(highpass_cutoff=0.01, highpass_padtype='even')}),
        ({}, {'motion': MotionParams(max_shifts=(3, 3))}),  # earlier stage
        ({}, {'conversion': cmp.ConversionParams(channel=1)}),
    ], ids=['transposition', 'motion', 'conversion'])
    def test_recomputes_when_params_differ(self, fake, mc, base, changes):
        first = self.run(mc, transpose_params(**base))
        new_params = transpose_params(**changes)
        with pytest.raises(NoMatchingResultError):
            self.run(mc, new_params, load=True)
        assert self.run(mc, new_params) == first  # same file name, overwritten
        assert len(fake.calls) == 2
        saved = cmp.UpToTransposeParamStruct.read_from_file(paths.params_file_for_result(first))
        assert saved.do_params_match(new_params, metadata=METADATA, stage=AnalysisStage.TRANSPOSE)

    def test_load_false_recomputes(self, fake, mc):
        self.run(mc, transpose_params())
        self.run(mc, transpose_params(), load=False)
        assert len(fake.calls) == 2

    def test_load_true_without_result_raises(self, fake, mc):
        with pytest.raises(NoMatchingResultError):
            self.run(mc, transpose_params(), load=True)
        assert fake.calls == []

    def test_recomputes_if_result_file_deleted(self, fake, mc):
        out = self.run(mc, transpose_params())
        os.remove(out)
        assert self.run(mc, transpose_params()) == out
        assert len(fake.calls) == 2 and os.path.isfile(out)
