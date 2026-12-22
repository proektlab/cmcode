"""
Tests for cmcode.mcorr: MCResult/PlaneMcorrResult and the geometry helpers (borders, adjusted indices,
nonrigid patch centers and suite2p blocks).

Output file naming and the motion_correct_file*/apply_mcorr_to_file* functions are in test_mcorr_files.py;
the transposition step is in test_mcorr_transpose.py.

Sign conventions matter in several places below. Suite2p's yoff/xoff move frame content by -offset (so a positive
offset uncovers rows/columns at the bottom/right), while CaImAn's shifts move content by +shift. The CaImAn side
is checked against real CaImAn runs in test_mcorr_files.py.
"""
from dataclasses import FrozenInstanceError
import logging
import os
from pathlib import Path
import pickle
from types import SimpleNamespace
from typing import Optional

from caiman.motion_correction import get_patch_centers
from caiman.source_extraction.cnmf.params import MotionParams
import numpy as np
import pytest
from suite2p.registration import nonrigid, register as s2p_register
import torch

# cmcode.mcorr can't be imported before cmcode.caiman_analysis (circular import), so import that first
from cmcode import caiman_params as cmp, mcorr
from cmcode.mcorr import MCResult, PlaneMcorrResult
from cmcode.util import paths
from cmcode.util.image import BorderSpec

from tests.helpers import write_f_order_mmap

CPU = torch.device('cpu')


# ----------------------------------------------- helpers ----------------------------------------------- #

def make_plane(mmap_path, shifts_rig, shifts_els=None, border_asym: Optional[BorderSpec] = None) -> PlaneMcorrResult:
    """PlaneMcorrResult with border_to_0 consistent with border_asym (zero border by default)"""
    border_asym = BorderSpec() if border_asym is None else border_asym
    return PlaneMcorrResult(
        mmap_path=str(mmap_path), shifts_rig=np.asarray(shifts_rig, dtype=float),
        shifts_els=None if shifts_els is None else np.asarray(shifts_els, dtype=float),
        border_to_0=border_asym.ceil_scalar(), border_asym=border_asym)


def save_plane(directory: Path, name: str, shifts_rig, shifts_els=None,
               border_asym: Optional[BorderSpec] = None) -> PlaneMcorrResult:
    """Make a plane result for <directory>/<name>.mmap and save its info file (<name>.npz) like the mcorr functions do"""
    plane = make_plane(directory / f'{name}.mmap', shifts_rig, shifts_els, border_asym)
    plane.save(directory / f'{name}.npz')
    return plane


def in_memory(*planes: PlaneMcorrResult, **kwargs) -> MCResult:
    """MCResult with the given plane results already loaded (mmap_files taken from the planes)"""
    loaded: list[Optional[PlaneMcorrResult]] = [*planes]
    return MCResult(mmap_files=tuple(p.mmap_path for p in planes), _loaded_results=loaded, **kwargs)


RIG_A = np.array([[1., -2., 0.5], [0., 3., -1.]])     # (Y/X, frames)
RIG_B = np.array([[2., 2., 2.], [-4., 0., 1.]])
ELS_A = np.arange(2 * 3 * 4, dtype=float).reshape(2, 3, 4) - 10  # (Y/X, frames, patches)


# ------------------------------------------ PlaneMcorrResult ------------------------------------------- #

class TestPlaneMcorrResultSave:
    def test_round_trip_through_info_file(self, tmp_path):
        """MCResult reads back what PlaneMcorrResult.save writes (the info file next to the mmap)"""
        plane = save_plane(tmp_path, 'p0', RIG_A, ELS_A, BorderSpec(top=1.5, right=2))
        mc = MCResult(mmap_files=(plane.mmap_path,))
        np.testing.assert_array_equal(mc.shifts_rig[0], RIG_A)
        assert mc.shifts_els is not None
        np.testing.assert_array_equal(mc.shifts_els[0], ELS_A)
        assert mc.border_asym[0] == BorderSpec(top=1.5, right=2)
        assert mc.border_to_0 == 2

    def test_rigid_round_trip(self, tmp_path):
        plane = save_plane(tmp_path, 'p0', RIG_A)
        mc = MCResult(mmap_files=(plane.mmap_path,))
        assert mc.shifts_els is None
        assert not mc.is_piecewise

    def test_additional_fields_saved(self, tmp_path):
        plane = make_plane(tmp_path / 'p0.mmap', RIG_A)
        plane.save(tmp_path / 'p0.npz', extra=SimpleNamespace(a=1))
        with np.load(tmp_path / 'p0.npz', allow_pickle=True) as info:
            assert info['extra'].item() == SimpleNamespace(a=1)


# ----------------------------------------------- MCResult ---------------------------------------------- #

class TestMCResultInit:
    def test_loaded_results_default_to_none_per_plane(self):
        mc = MCResult(mmap_files=('a.mmap', 'b.mmap'))
        assert mc._loaded_results == [None, None]
        assert mc.n_planes == 2

    def test_loaded_results_length_must_match(self):
        with pytest.raises(TypeError):
            MCResult(mmap_files=('a.mmap', 'b.mmap'), _loaded_results=[None])

    def test_mmap_file_transposed_rejected(self):
        """Deprecated field, only allowed to be set by unpickling old results"""
        with pytest.raises(ValueError):
            MCResult(mmap_files=('a.mmap',), mmap_file_transposed='t.mmap')

    def test_frozen(self):
        mc = MCResult(mmap_files=('a.mmap',))
        with pytest.raises(FrozenInstanceError):
            mc.mmap_files = ('b.mmap',)  # type: ignore

    def test_used_suite2p(self):
        assert not MCResult(mmap_files=('a.mmap',)).used_suite2p
        assert MCResult(mmap_files=('a.mmap',), suite2p_reg_params=cmp.Suite2pRegistrationParams()).used_suite2p

    def test_info_files_replace_extension_only(self):
        mmap = os.path.join('dir.v2', 'x_els__d1_4_d2_5_d3_1_order_F_frames_10.mmap')
        mc = MCResult(mmap_files=(mmap,))
        assert mc.info_files == [os.path.join('dir.v2', 'x_els__d1_4_d2_5_d3_1_order_F_frames_10.npz')]


class TestMCResultLazyFields:
    def test_in_memory_results_need_no_files(self, tmp_path):
        planes = [make_plane(tmp_path / 'p0.mmap', RIG_A, ELS_A, BorderSpec(left=1)),
                  make_plane(tmp_path / 'p1.mmap', RIG_B, ELS_A + 1, BorderSpec(bottom=3.5))]
        mc = in_memory(*planes)
        assert not any(tmp_path.iterdir())
        np.testing.assert_array_equal(mc.shifts_rig[1], RIG_B)
        assert mc.shifts_els is not None
        np.testing.assert_array_equal(mc.shifts_els[1], ELS_A + 1)
        assert mc.is_piecewise
        assert mc.border_asym == [BorderSpec(left=1), BorderSpec(bottom=3.5)]
        assert mc.border_to_0 == 4

    def test_mix_of_memory_and_file_results(self, tmp_path):
        on_disk = save_plane(tmp_path, 'p0', RIG_A, border_asym=BorderSpec(top=2))
        in_memory = make_plane(tmp_path / 'p1.mmap', RIG_B, border_asym=BorderSpec(right=1))
        mc = MCResult(mmap_files=(on_disk.mmap_path, in_memory.mmap_path), _loaded_results=[None, in_memory])
        np.testing.assert_array_equal(mc.shifts_rig[0], RIG_A)
        np.testing.assert_array_equal(mc.shifts_rig[1], RIG_B)
        assert mc.border_asym == [BorderSpec(top=2), BorderSpec(right=1)]
        assert mc.border_to_0 == 2
        assert mc.shifts_els is None

    @pytest.mark.parametrize('piecewise_plane', [0, 1])
    def test_planes_must_agree_on_piecewise(self, tmp_path, piecewise_plane):
        planes = [save_plane(tmp_path, f'p{k}', RIG_A, ELS_A if k == piecewise_plane else None) for k in range(2)]
        mc = MCResult(mmap_files=tuple(p.mmap_path for p in planes))
        with pytest.raises(RuntimeError, match='all or none'):
            _ = mc.shifts_els

    def test_border_asym_from_shifts_if_not_saved(self, tmp_path):
        """Older info files have no border_asym; it is then computed from the shifts (same as border_strict)"""
        np.savez(tmp_path / 'p0.npz', allow_pickle=True, shifts_rig=RIG_A,
                 shifts_els=np.asarray(None), border_to_0=3, _caiman_shifts_saved_as_offsets=np.array(True))
        mc = MCResult(mmap_files=(str(tmp_path / 'p0.mmap'),))
        assert mc.border_asym == mc.border_strict == [mcorr.compute_border_asym(np.array(RIG_A))]
        assert mc.border_to_0 == 3

    def test_shifts_els_from_legacy_piecewise_info(self, tmp_path, caplog):
        np.savez(tmp_path / 'p0.npz', allow_pickle=True, shifts_rig=-RIG_A, border_to_0=3,
                 piecewise_info=np.asarray(mcorr.PiecewiseMCInfo(shifts_els=-ELS_A), dtype=object))  # saved in old format (shifts)
        np.savez(tmp_path / 'p1.npz', allow_pickle=True, shifts_rig=np.array(RIG_A), border_to_0=3,
                 piecewise_info=np.asarray(None))
        with caplog.at_level(logging.WARNING):
            shifts_els = MCResult(mmap_files=(str(tmp_path / 'p0.mmap'),)).shifts_els
        assert shifts_els is not None
        np.testing.assert_array_equal(shifts_els[0], ELS_A)
        assert MCResult(mmap_files=(str(tmp_path / 'p1.mmap'),)).shifts_els is None

    def test_border_strict_uses_piecewise_shifts_if_present(self, tmp_path):
        rig = [[0., 1.], [0., -1.]]
        els = np.zeros((2, 2, 3))
        els[0, 1, 2] = 4.   # one patch in one frame moves much more than the rigid shift
        mc = MCResult(mmap_files=('p0.mmap',), _loaded_results=[make_plane('p0.mmap', rig, els)])
        assert mc.border_strict == [mcorr.compute_border_asym(els)]
        assert mc.border_strict[0].ceil_scalar() == 4


class TestMCResultPickling:
    @pytest.fixture
    def saved(self, tmp_path) -> MCResult:
        """2-plane piecewise result with info files on disk, created with the results already in memory"""
        planes = [save_plane(tmp_path, 'p0', RIG_A, ELS_A, BorderSpec(top=1)),
                  save_plane(tmp_path, 'p1', RIG_B, ELS_A * 2, BorderSpec(left=2))]
        return in_memory(
            *planes, dims=(30, 40), motion_params=MotionParams(pw_rigid=True, max_shifts=(4, 4)),
            suite2p_reg_params=cmp.Suite2pRegistrationParams(block_size=(64, 64)))

    def test_state_excludes_loaded_and_cached_values(self, saved):
        _ = (saved.shifts_rig, saved.shifts_els, saved.border_to_0, saved.border_asym, saved.border_strict)
        assert set(saved.__getstate__()) == {
            'mmap_files', 'dims', 'motion_params', 'suite2p_reg_params', 'mmap_file_transposed'}

    def test_round_trip_reloads_from_info_files(self, saved):
        _ = saved.shifts_rig  # cached value must not travel with the pickle
        loaded = pickle.loads(pickle.dumps(saved))
        assert loaded._loaded_results == [None, None]
        assert loaded.mmap_files == saved.mmap_files
        assert loaded.dims == (30, 40)
        assert loaded.motion_params == saved.motion_params
        assert loaded.suite2p_reg_params == saved.suite2p_reg_params
        np.testing.assert_array_equal(loaded.shifts_rig[1], RIG_B)
        assert loaded.shifts_els is not None
        np.testing.assert_array_equal(loaded.shifts_els[1], ELS_A * 2)
        assert loaded.border_asym == [BorderSpec(top=1), BorderSpec(left=2)]


def unpickle_state(state: dict) -> MCResult:
    """An MCResult as unpickled from the given (possibly old) state dict"""
    mc = MCResult.__new__(MCResult)
    mc.__setstate__(state)
    return mc


class TestMCResultOldStates:
    # test both suite2p saved in offsets format and caiman saved in shifts format
    @pytest.mark.parametrize('shifts,is_suite2p', [
        pytest.param([RIG_A, RIG_B], True, id='suite2p_offsets'),
        pytest.param([-RIG_A, -RIG_B], False, id='caiman_shifts')
    ])
    def test_old_rigid_shifts_field(self, shifts: list[np.ndarray], is_suite2p: bool):
        suite2p_params = cmp.Suite2pRegistrationParams() if is_suite2p else None
        mc = unpickle_state({'mmap_files': ['a.mmap', 'b.mmap'], 'shifts': shifts,
                             'border_to_0': 4, 'suite2p_reg_params': suite2p_params})
        assert mc.mmap_files == ('a.mmap', 'b.mmap')
        assert not mc.is_piecewise
        np.testing.assert_array_equal(mc.shifts_rig[1], RIG_B)
        assert mc.border_to_0 == 4
        assert mc.border_asym == mc.border_strict  # inferred from the shifts

    # test both suite2p saved in offsets format and caiman saved in shifts format
    @pytest.mark.parametrize('shifts,is_suite2p', [
        pytest.param([ELS_A], True, id='suite2p_offsets'),
        pytest.param([-ELS_A], False, id='caiman_shifts')
    ])
    def test_old_piecewise_shifts_field(self, caplog, shifts: list[np.ndarray], is_suite2p: bool):
        suite2p_params = cmp.Suite2pRegistrationParams() if is_suite2p else None
        with caplog.at_level(logging.WARNING):
            mc = unpickle_state({'mmap_files': ['a.mmap'], 'shifts': shifts, 'border_to_0': 4, 'suite2p_reg_params': suite2p_params})
        assert mc.shifts_els is not None
        np.testing.assert_array_equal(mc.shifts_els[0], ELS_A)
        np.testing.assert_allclose(mc.shifts_rig[0], ELS_A.mean(axis=2))  # rigid shifts weren't saved
        assert 'using mean' in caplog.text

    def test_old_piecewise_info_field(self):
        mc = unpickle_state({
            'mmap_files': ['a.mmap'], 'shifts_rig': [-RIG_A], 'border_to_0': 2,
            'piecewise_info': [mcorr.PiecewiseMCInfo(shifts_els=-ELS_A)]})
        assert mc.shifts_els is not None
        np.testing.assert_array_equal(mc.shifts_els[0], ELS_A)
        np.testing.assert_array_equal(mc.shifts_rig[0], RIG_A)

    def test_old_piecewise_info_none_means_rigid(self):
        mc = unpickle_state({'mmap_files': ['a.mmap'], 'shifts_rig': [RIG_A], 'border_to_0': 2,
                             'piecewise_info': None})
        assert not mc.is_piecewise

    @pytest.mark.parametrize('is_suite2p', [True, False])
    def test_saved_border_asym_kept_if_suite2p(self, is_suite2p: bool):
        suite2p_params = cmp.Suite2pRegistrationParams() if is_suite2p else None
        mc = unpickle_state({'mmap_files': ['a.mmap'], 'shifts_rig': [RIG_A], 'shifts_els': None,
                             'border_to_0': 7, 'border_asym': [BorderSpec(top=7)], 'suite2p_reg_params': suite2p_params})
        assert (mc.border_asym == [BorderSpec(top=7)]) == is_suite2p
        assert (mc.get_plane_result(0).border_to_0 == 7) == is_suite2p

    def test_motion_params_dict_converted(self):
        mc = unpickle_state({'mmap_files': ['a.mmap'], 'motion_params': {'pw_rigid': True, 'max_shifts': (3, 3)}})
        assert isinstance(mc.motion_params, MotionParams)
        assert mc.motion_params.pw_rigid and mc.motion_params.max_shifts == (3, 3)

    def test_state_without_shifts_loads_lazily(self, tmp_path):
        save_plane(tmp_path, 'p0', RIG_A)
        mc = unpickle_state({'mmap_files': [str(tmp_path / 'p0.mmap')], 'dims': (5, 6)})
        assert mc._loaded_results == [None]
        np.testing.assert_array_equal(mc.shifts_rig[0], RIG_A)


class TestApplyPathMapper:
    @pytest.fixture(autouse=True)
    def isolated_paths(self, root_data_dir, no_root_mappings):
        pass

    def test_normalize_path_maps_mmap_files(self, root_data_dir):
        planes = [make_plane(f'processed/rt/1/mcorr/p{k}.mmap', shifts) for k, shifts in enumerate((RIG_A, RIG_B))]
        mc = in_memory(*planes, dims=(5, 6), motion_params=MotionParams(pw_rigid=True))
        assert isinstance(mc, paths.CustomPathMappable)
        mapped = paths.normalize_path(mc)
        mcorr_dir = root_data_dir / 'processed' / 'rt' / '1' / 'mcorr'
        assert mapped.mmap_files == (str(mcorr_dir / 'p0.mmap'), str(mcorr_dir / 'p1.mmap'))
        assert (mapped.dims, mapped.motion_params) == ((5, 6), mc.motion_params)
        np.testing.assert_array_equal(mapped.shifts_rig[0], RIG_A)  # in-memory result kept
        assert mc.mmap_files == ('processed/rt/1/mcorr/p0.mmap', 'processed/rt/1/mcorr/p1.mmap')  # original intact

    def test_relativize_round_trip(self, root_data_dir):
        absolute = str(root_data_dir / 'processed' / 'rt' / '1' / 'p0.mmap')
        relative = paths.relativize_path(MCResult(mmap_files=(absolute,)))
        assert relative.mmap_files == ('processed/rt/1/p0.mmap',)
        assert paths.normalize_path(relative).mmap_files == (absolute,)

    def test_info_files_read_from_mapped_location(self, root_data_dir):
        mcorr_dir = root_data_dir / 'processed' / 'rt' / '1' / 'mcorr'
        mcorr_dir.mkdir(parents=True)
        save_plane(mcorr_dir, 'p0', RIG_B)
        mapped = paths.normalize_path(MCResult(mmap_files=('processed/rt/1/mcorr/p0.mmap',)))
        np.testing.assert_array_equal(mapped.shifts_rig[0], RIG_B)


class TestShiftsHv:
    def test_rigid_dataset(self):
        mc = MCResult(mmap_files=('a', 'b'), _loaded_results=[make_plane('a', RIG_A), make_plane('b', RIG_B)])
        ds = mc.shifts_rig_hv
        np.testing.assert_array_equal(ds.select(plane=1, dim='x').dimension_values('shift'), RIG_B[1])
        np.testing.assert_array_equal(ds.select(plane=0, dim='y').dimension_values('shift'), RIG_A[0])

    def test_piecewise_dataset_on_caiman_patch_grid(self):
        """Patches are flattened row-major (Y outer), as in CaImAn's apply_pw_shifts_remap_2d"""
        motion = MotionParams(pw_rigid=True, strides=(16, 16), overlaps=(8, 8))
        dims = (40, 56)  # patch centers: y [11.5, 27.5], x [11.5, 27.5, 43.5]
        els = np.arange(2 * 3 * 6, dtype=float).reshape(2, 3, 6)
        mc = MCResult(mmap_files=('a',), dims=dims, motion_params=motion, _loaded_results=[make_plane('a', RIG_A, els)])
        ds = mc.shifts_els_hv
        assert ds is not None
        # y patch 1, x patch 2 -> flat patch index 1 * 3 + 2 = 5
        assert ds.select(plane=0, dim='x', frame=2, ypatch=27.5, xpatch=43.5) == els[1, 2, 5]
        assert ds.select(plane=0, dim='y', frame=0, ypatch=11.5, xpatch=27.5) == els[0, 0, 1]

    def test_rigid_result_has_no_piecewise_dataset(self):
        assert MCResult(mmap_files=('a',), _loaded_results=[make_plane('a', RIG_A)]).shifts_els_hv is None

    def test_piecewise_dataset_needs_dims_and_params(self):
        mc = MCResult(mmap_files=('a',), _loaded_results=[make_plane('a', RIG_A, ELS_A)])
        with pytest.raises(RuntimeError):
            _ = mc.shifts_els_hv


class TestMinRigidShiftsToAlign:
    def test_rigid(self):
        """
        Each plane's median shift minus the result is the same for all planes,
        and the result is centered so that the largest correction is as small as possible.
        """
        planes = [make_plane('a', [[1., 1., 5.], [0., 0., 0.]]),     # medians y=1, x=0
                  make_plane('b', [[3., 3., 3.], [-2., -2., 9.]]),    # y=3, x=-2
                  make_plane('c', [[7., 6., 8.], [2., 2., 2.]])]     # y=7, x=2
        res = in_memory(*planes).get_min_rigid_shifts_to_align()
        assert list(res.columns) == ['y', 'x'] and list(res.index) == [0, 1, 2]
        np.testing.assert_allclose(res['y'], [-3., -1., 3.])
        np.testing.assert_allclose(res['x'], [0., -2., 2.])

    def test_piecewise_uses_median_over_frames_and_patches(self):
        els_a = np.zeros((2, 3, 4))
        els_b = np.zeros((2, 3, 4))
        els_b[0] = 4.
        els_b[0, 0, 0] = 100.   # outlier doesn't affect the median
        planes = [make_plane('a', [[9., 9., 9.], [0., 0., 0.]], els_a), make_plane('b', np.zeros((2, 3)), els_b)]
        res = in_memory(*planes).get_min_rigid_shifts_to_align()
        np.testing.assert_allclose(res['y'], [-2., 2.])  # rigid shifts are ignored
        np.testing.assert_allclose(res['x'], [0., 0.])


class TestGetPlaneResult:
    def test_values_for_plane(self, tmp_path):
        save_plane(tmp_path, 'p1', RIG_B, ELS_A, BorderSpec(top=1.2, right=0.5))
        mc = MCResult(mmap_files=(str(tmp_path / 'p0.mmap'), str(tmp_path / 'p1.mmap')),
                      _loaded_results=[make_plane(tmp_path / 'p0.mmap', RIG_A, ELS_A, BorderSpec(left=6)), None])
        plane = mc.get_plane_result(1)
        assert plane.mmap_path == str(tmp_path / 'p1.mmap')
        np.testing.assert_array_equal(plane.shifts_rig, RIG_B)
        assert plane.shifts_els is not None
        np.testing.assert_array_equal(plane.shifts_els, ELS_A)
        assert plane.border_asym == BorderSpec(top=1.2, right=0.5)
        assert plane.border_to_0 == 2  # from this plane's border, not the max over planes (6)

    def test_rigid(self):
        mc = MCResult(mmap_files=('a',), _loaded_results=[make_plane('a', RIG_A)])
        assert mc.get_plane_result(0).shifts_els is None

    def test_uses_mapped_path(self):
        mc = MCResult(mmap_files=('old/a.mmap',), _loaded_results=[make_plane('old/a.mmap', RIG_A)])
        mapped = mc.apply_path_mapper(lambda p: [s.replace('old', 'new') for s in p])  # type: ignore
        assert mapped.get_plane_result(0).mmap_path == 'new/a.mmap'


def result_with(*planes_shifts, piecewise=False) -> MCResult:
    """In-memory MCResult with one plane per argument (shifts_rig, or shifts_els if piecewise)"""
    planes = []
    for k, shifts in enumerate(planes_shifts):
        shifts = np.asarray(shifts, dtype=float)
        if piecewise:
            planes.append(make_plane(f'p{k}', shifts.mean(axis=2), shifts))
        else:
            planes.append(make_plane(f'p{k}', shifts))
    return in_memory(*planes)


class TestHasSameShiftsAs:
    def test_identical(self):
        assert result_with(RIG_A, RIG_B).has_same_shifts_as(result_with(RIG_A, RIG_B))

    @pytest.mark.parametrize('longer_first', [True, False])
    def test_extra_frames_allowed(self, longer_first):
        longer = result_with(np.hstack([RIG_A, [[5.], [5.]]]))
        shorter = result_with(RIG_A)
        first, second = (longer, shorter) if longer_first else (shorter, longer)
        assert first.has_same_shifts_as(second)

    def test_different_value(self):
        other = np.array(RIG_A)
        other[1, 2] += 0.1
        assert not result_with(RIG_A).has_same_shifts_as(result_with(other))

    def test_different_number_of_planes(self):
        assert not result_with(RIG_A).has_same_shifts_as(result_with(RIG_A, RIG_A))

    def test_rigid_vs_piecewise(self):
        assert not result_with(RIG_A).has_same_shifts_as(result_with(ELS_A, piecewise=True))

    def test_piecewise_compares_piecewise_shifts(self):
        other = ELS_A.copy()
        other[0, 1, 3] += 1
        assert result_with(ELS_A, piecewise=True).has_same_shifts_as(result_with(ELS_A, piecewise=True))
        assert not result_with(ELS_A, piecewise=True).has_same_shifts_as(result_with(other, piecewise=True))


class TestGetMcorrObject:
    @pytest.fixture(autouse=True)
    def no_cluster(self, monkeypatch, tmp_path, fake_cluster):
        """Don't start a cluster, and keep CaImAn's temp file for the dummy input movie in tmp_path"""
        monkeypatch.setenv('CAIMAN_TEMP', str(tmp_path))

    def test_suite2p_result_rejected(self, tmp_path):
        plane = save_plane(tmp_path, 'p0', RIG_A)
        mc = MCResult(mmap_files=(plane.mmap_path,), motion_params=MotionParams(),
                      suite2p_reg_params=cmp.Suite2pRegistrationParams())
        with pytest.raises(RuntimeError):
            mc.get_mcorr_object(0)

    def test_saved_object_returned(self, tmp_path):
        plane = make_plane(tmp_path / 'p0.mmap', RIG_A)
        plane.save(tmp_path / 'p0.npz', mcorr_obj=SimpleNamespace(saved=True))
        mc = MCResult(mmap_files=(plane.mmap_path,))  # motion params not needed in this case
        assert mc.get_mcorr_object(0) == SimpleNamespace(saved=True)

    def test_needs_motion_params_to_rebuild(self, tmp_path):
        plane = save_plane(tmp_path, 'p0', RIG_A)
        with pytest.raises(RuntimeError):
            MCResult(mmap_files=(plane.mmap_path,)).get_mcorr_object(0)

    def test_rebuild_rigid(self, tmp_path):
        plane = save_plane(tmp_path, 'p0', RIG_A)
        motion = MotionParams(pw_rigid=False, max_shifts=(4, 4), border_nan=True)
        obj = MCResult(mmap_files=(plane.mmap_path,), motion_params=motion).get_mcorr_object(0)
        assert not obj.pw_rigid and obj.max_shifts == (4, 4) and obj.border_nan is True
        # CaImAn stores one (Y, X) pair per frame
        np.testing.assert_array_equal(np.array(obj.shifts_rig), -RIG_A.T)

    def test_rebuild_piecewise_undoes_step_scaling(self, tmp_path):
        """
        Shifts are stored in full-movie pixels; with strided indices CaImAn's object holds them in subsampled
        pixels. CaImAn's x_shifts_els holds the shifts along Y (its naming is swapped; see apply_shifts_movie).
        """
        plane = save_plane(tmp_path, 'p0', RIG_A, ELS_A)
        motion = MotionParams(pw_rigid=True, indices=(slice(None), slice(0, None, 2)))
        mc = MCResult(mmap_files=(plane.mmap_path,), motion_params=motion)
        obj = mc.get_mcorr_object(0)
        # compare shifts by negating offsets (RIG_A/ELS_A)
        np.testing.assert_array_equal(np.array(obj.shifts_rig), -RIG_A.T / [1, 2])
        np.testing.assert_array_equal(np.array(obj.x_shifts_els), -ELS_A[0])
        np.testing.assert_array_equal(np.array(obj.y_shifts_els), -ELS_A[1] / 2)
        assert obj.indices == motion.indices
        np.testing.assert_array_equal(mc.shifts_rig[0], RIG_A)  # stored shifts unchanged
        assert mc.shifts_els is not None
        np.testing.assert_array_equal(mc.shifts_els[0], ELS_A)


class TestGetPcMetrics:
    def test_bad_plane(self):
        with pytest.raises(ValueError):
            MCResult(mmap_files=('a',)).get_pc_metrics(1)

    def test_border_cropped_movie_passed_to_suite2p(self, tmp_path, monkeypatch):
        movie = np.random.default_rng(0).random((5, 6, 7)).astype(np.float32)
        path = write_f_order_mmap(tmp_path, 'p0_rig_', movie)
        plane = make_plane(path, np.zeros((2, 5)), border_asym=BorderSpec(top=1, bottom=2, left=1.5))
        mc = MCResult(mmap_files=(path,), _loaded_results=[plane])

        calls = []
        def fake_get_pc_metrics(mov, device):
            calls.append((np.array(mov), device))
            return 'tPC', 'regPC', 'other outputs'
        monkeypatch.setattr(mcorr, 'get_pc_metrics', fake_get_pc_metrics)
        monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)

        assert mc.get_pc_metrics(0) == ('tPC', 'regPC')
        (mov, device), = calls
        np.testing.assert_array_equal(mov, movie[:, 1:4, 2:])
        assert device.type == 'cpu'


def test_piecewise_info_drops_incomplete_patch_inds():
    """patch_xy_inds contains Nones if shifts_opencv was used; then it is dropped"""
    assert mcorr.PiecewiseMCInfo(ELS_A, patch_xy_inds=[(0, 0), None]).patch_xy_inds is None  # type: ignore
    assert mcorr.PiecewiseMCInfo(ELS_A, patch_xy_inds=[(0, 0), (0, 1)]).patch_xy_inds == [(0, 0), (0, 1)]


# ---------------------------------------------- geometry ----------------------------------------------- #

class TestComputeBorderAsym:
    def test_zero_shifts(self):
        assert mcorr.compute_border_asym(np.zeros((2, 5))) == BorderSpec()

    def test_max_over_frames_on_each_side(self):
        shifts = np.array([[-1., 2., 0.5, -0.25],    # Y
                           [3., -0.5, 0., 1.]])      # X
        border = mcorr.compute_border_asym(shifts)
        assert border == BorderSpec(top=1, bottom=2, left=0.5, right=3)

    def test_one_sided_shifts(self):
        assert mcorr.compute_border_asym(np.array([[1., 2.], [0., 0.]])) == BorderSpec(bottom=2)

    def test_piecewise_shifts_max_over_patches(self):
        els = np.zeros((2, 3, 4))
        els[0, 2, 1] = -5.
        els[1, 0, 3] = 2.5
        assert mcorr.compute_border_asym(els) == BorderSpec(top=5, right=2.5)

    def test_matches_suite2p_shift_direction(self):
        """Suite2p moves frame content by -yoff/-xoff, so positive offsets leave invalid rows/columns at the bottom/right"""
        frame = np.arange(80, dtype=np.float32).reshape(1, 8, 10)
        out = np.zeros_like(frame)
        s2p_register.shift_frames_and_write(frame, out, yoff=np.array([2]), xoff=np.array([3]), device=CPU)
        np.testing.assert_array_equal(out[0, :-2, :-3], frame[0, 2:, 3:])  # wrapped data in last 2 rows, 3 columns
        assert mcorr.compute_border_asym(np.array([[2.], [3.]])) == BorderSpec(bottom=2, right=3)


def mcorr_params(indices=(slice(None), slice(None)), ndead=None, offset=None, crop_left=0) -> cmp.UpToMcorrParamStruct:
    return cmp.UpToMcorrParamStruct(
        conversion=cmp.ConversionParams(odd_row_ndead=ndead, odd_row_offset=offset,
                                        crop=cmp.Border(left=crop_left, right=0, top=0, bottom=0)),
        motion=MotionParams(indices=indices), mcorr_extra=cmp.McorrParamsExtra())


class TestComputeAdjustedIndices:
    @pytest.mark.parametrize('ndead, offset, crop_left, x_inds, expected_x', [
        ([3, 5], None, 0, slice(None), slice(5, None)),         # max ndead over files
        (None, 3, 0, slice(None), slice(2, None)),              # ceil(|offset| / 2)
        ([4], -3, 0, slice(None), slice(6, None)),              # both add up
        ([5], None, 2, slice(None), slice(3, None)),            # crop already removed 2 dead columns
        ([5], None, 0, slice(2, 30), slice(5, 30)),             # existing start counts, stop kept
        ([5], None, 0, slice(0, None, 2), slice(6, None, 2)),   # step: keep the same phase (even columns)
        ([4], None, 0, slice(1, None, 2), slice(5, None, 2)),   # odd phase
    ])
    def test_x_start_moved_past_dead_pixels(self, ndead, offset, crop_left, x_inds, expected_x):
        y_inds = slice(1, 20)
        res = mcorr.compute_adjusted_indices(mcorr_params((y_inds, x_inds), ndead, offset, crop_left))
        assert res == (y_inds, expected_x)

    @pytest.mark.parametrize('ndead, offset, crop_left, x_inds', [
        (None, None, 0, slice(None)),
        ([0, 0], 0, 0, slice(None)),
        ([5], None, 5, slice(None)),
        ([5], None, 2, slice(3, None)),
        ([3], 4, 0, slice(6, None, 3)),
    ])
    def test_none_if_nothing_to_exclude(self, ndead, offset, crop_left, x_inds):
        assert mcorr.compute_adjusted_indices(mcorr_params((slice(None), x_inds), ndead, offset, crop_left)) is None


class TestFullMoviePatchCenters:
    def test_caiman_full_movie(self):
        motion = MotionParams(pw_rigid=True, strides=(16, 16), overlaps=(8, 8))
        centers = mcorr.get_full_movie_patch_centers(motion, None, (64, 80))
        # patches are 24 wide, starting every 16 pixels, with the last one flush with the edge
        assert centers == {'y': [11.5, 27.5, 43.5, 51.5], 'x': [11.5, 27.5, 43.5, 59.5, 67.5]}

    def test_caiman_with_indices(self):
        """Centers on the sub-region (56 x 40 pixels) are offset and stretched to full-movie coordinates"""
        motion = MotionParams(pw_rigid=True, strides=(16, 16), overlaps=(8, 8),
                              indices=(slice(4, 60), slice(None, None, 2)))
        centers = mcorr.get_full_movie_patch_centers(motion, None, (64, 80))
        assert centers == {'y': [15.5, 31.5, 47.5], 'x': [23.0, 55.0]}

    def test_caiman_upsampling_params_passed_through(self):
        motion = MotionParams(pw_rigid=True, strides=(16, 16), overlaps=(8, 8), shifts_opencv=False,
                              upsample_factor_grid=4)
        centers = mcorr.get_full_movie_patch_centers(motion, None, (64, 80))
        y, x = get_patch_centers((64, 80), overlaps=(8, 8), strides=(16, 16), shifts_opencv=False,
                                 upsample_factor_grid=4)
        assert centers == {'y': y, 'x': x}
        assert len(y) > 4  # check that the case is not trivial

    def test_suite2p_full_movie(self):
        """Suite2p's block centers are the means of [start, end) of each block"""
        reg = cmp.Suite2pRegistrationParams(block_size=(32, 32))
        centers = mcorr.get_full_movie_patch_centers(MotionParams(), reg, (64, 96))
        assert centers == {'y': [16., 32., 48.], 'x': [16., 32., 48., 64., 80.]}

    def test_suite2p_with_offset(self):
        reg = cmp.Suite2pRegistrationParams(block_size=(32, 32))
        centers = mcorr.get_full_movie_patch_centers(MotionParams(indices=(slice(8, None), slice(None))), reg, (64, 96))
        assert centers['y'] == [24., 36., 48.]  # blocks of the 56-row region start at 0, 12, 24
        assert centers['x'] == [16., 32., 48., 64., 80.]


def first_four(blocks) -> tuple:
    """make_blocks returns more outputs than the functions under test; keep (yblocks, xblocks, nblocks, block_size)"""
    yblocks, xblocks, nblocks, block_size = blocks[:4]
    return [list(b) for b in yblocks], [list(b) for b in xblocks], list(nblocks), tuple(block_size)


class TestSuite2pBlocksForFullMovie:
    def test_no_indices_same_as_suite2p(self):
        res = mcorr.get_suite2p_blocks_for_full_movie(block_size=(32, 32), dims=(64, 96))
        assert first_four(res) == first_four(nonrigid.make_blocks(64, 96, (32, 32)))

    def test_offset_indices_shift_blocks(self):
        res = mcorr.get_suite2p_blocks_for_full_movie(
            block_size=(32, 32), dims=(64, 96), indices=(slice(8, None), slice(5, 90)))
        yblocks, xblocks, nblocks, block_size = first_four(nonrigid.make_blocks(56, 85, (32, 32)))
        assert first_four(res) == (
            [[s + 8, e + 8] for s, e in yblocks], [[s + 5, e + 5] for s, e in xblocks], nblocks, block_size)

    def test_strided_indices(self):
        """Blocks of the subsampled movie are mapped to the full-movie pixels they span (end exclusive)"""
        yblocks, xblocks, nblocks, block_size = first_four(mcorr.get_suite2p_blocks_for_full_movie(
            block_size=(32, 32), dims=(64, 96), indices=(slice(None), slice(None, None, 2))))
        # the subsampled movie is 48 columns wide, giving blocks [0, 32), [8, 40) and [16, 48)
        assert nblocks == [3, 3]
        assert xblocks[:3] == [[0, 63], [16, 79], [32, 95]]
        assert yblocks[::3] == [[0, 32], [16, 48], [32, 64]]
        assert block_size == (32, 64)


class TestSuite2pBlocksFromCenters:
    def test_row_major_grid(self):
        yblocks, xblocks, nblocks, block_size = first_four(
            mcorr.get_suite2p_blocks_from_centers({'y': [10., 30.], 'x': [5., 15., 25.]}, block_size=(4, 6)))
        assert nblocks == [2, 3] and block_size == (4, 6)
        assert yblocks == [[8, 12]] * 3 + [[28, 32]] * 3
        assert xblocks == [[2, 8], [12, 18], [22, 28]] * 2

    def test_zero_block_size_by_default(self):
        _, xblocks, _, block_size = mcorr.get_suite2p_blocks_from_centers({'y': [1.], 'x': [2.5]})
        assert block_size == (0, 0)
        assert list(xblocks[0]) == [2.5, 2.5]

    def test_round_trip_with_suite2p_blocks(self):
        """Centers taken from suite2p's blocks (as get_full_movie_patch_centers does) give back the same centers"""
        reg = cmp.Suite2pRegistrationParams(block_size=(32, 32))
        centers = mcorr.get_full_movie_patch_centers(MotionParams(), reg, (64, 96))
        yblocks, xblocks, nblocks, _ = mcorr.get_suite2p_blocks_from_centers(centers)
        # same expressions as suite2p's nonrigid.transform_data uses to find block centers
        np.testing.assert_array_equal(np.array(yblocks[::nblocks[1]]).mean(axis=1), centers['y'])
        np.testing.assert_array_equal(np.array(xblocks[:nblocks[1]]).mean(axis=1), centers['x'])
