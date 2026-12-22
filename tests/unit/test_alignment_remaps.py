"""
Tests for the bookkeeping of nonrigid session-to-session remaps in cmcode.alignment: saved mapping files
(get_indices_of_matching_remaps, load_remaps_with_indices, load_remaps_allpairs,
load_or_compute_remaps_for_sessions), computing remaps from (faked) session templates, and the
PlanePosition helpers. Sessions are faked with FakeSessions (cma.load_latest).

Remap arrays have shape (from_session, to_session, (x, y), Y, X) with self-mappings left out:
remaps[i, j] maps i -> j if j < i and i -> j+1 otherwise. Test arrays encode each pair as 100 * from + to.
"""
from collections.abc import Sequence
import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Optional

from caiman.source_extraction.cnmf import params as cm_params
import numpy as np
import pytest

from cmcode import alignment, caiman_params as cmp
from cmcode.util.image import BorderSpec
from cmcode.util.scaled import make_um_df
from tests.helpers import translation_maps
from tests.unit.alignment_helpers import (MOUSE, FakeSessions, blob_image, random_centers)

METADATA = {'scanning_mode': 'unidirectional'}
SHAPE = (40, 40)
RIGID_SHAPE = (3, 4)  # remap shape for bookkeeping tests (content doesn't matter)


def mcorr_params(max_shift=6) -> cmp.UpToMcorrParamStruct:
    return cmp.UpToMcorrParamStruct(conversion=cmp.ConversionParams(), mcorr_extra=cmp.McorrParamsExtra(),
                                    motion=cm_params.MotionParams(max_shifts=(max_shift, max_shift)))


def serialize(p: cmp.UpToMcorrParamStruct) -> bytes:
    return p.serialize_params(stage=cmp.AnalysisStage.MCORR, pretty=False)


def encoded_remaps(n: int, labels: Optional[Sequence[int]] = None, shape=RIGID_SHAPE) -> np.ndarray:
    """remaps[i, k] filled with 100 * labels[i] + labels[j] for the k-th other session j"""
    labels = list(range(n)) if labels is None else list(labels)
    remaps = np.zeros((n, n - 1, 2) + shape)
    for i in range(n):
        for k, j in enumerate([j for j in range(n) if j != i]):
            remaps[i, k] = 100 * labels[i] + labels[j]
    return remaps


def pair_values(remaps: np.ndarray) -> list[list[float]]:
    return [[float(remaps[i, k, 0, 0, 0]) for k in range(remaps.shape[1])] for i in range(remaps.shape[0])]


def write_mapping_file(path: Path, sess_names: Sequence[str], remaps: Optional[np.ndarray] = None,
                       params: Optional[Sequence[cmp.UpToMcorrParamStruct]] = None, after_realign: Optional[bool] = True):
    data: dict[str, Any] = {'xy_remaps': encoded_remaps(len(sess_names)) if remaps is None else remaps,
                            'sess_names': np.array(sess_names)}
    if params is not None:
        data['params'] = np.array([serialize(p) for p in params])
    if after_realign is not None:
        data['after_realign'] = np.array(after_realign)
    np.savez(path, **data)


def matching_info(name: str, p: Optional[cmp.UpToMcorrParamStruct] = None) -> alignment.RemapMatchingInfo:
    return alignment.RemapMatchingInfo(sess_name=name, metadata=METADATA, params=p or mcorr_params())


# ---------- reading mapping files ---------- #

class TestGetIndicesOfMatchingRemaps:
    def test_finds_sessions_with_matching_params(self, tmp_path):
        path = tmp_path / 'm.npz'
        write_mapping_file(path, ['3', '4', '5'], params=[mcorr_params()] * 3)
        infos = [matching_info('5'), matching_info('7'), matching_info('3')]
        np.testing.assert_array_equal(alignment.get_indices_of_matching_remaps(str(path), infos, True), [2, -1, 0])

    def test_params_must_match(self, tmp_path):
        path = tmp_path / 'm.npz'
        write_mapping_file(path, ['3', '4'], params=[mcorr_params(), mcorr_params(max_shift=3)])
        infos = [matching_info('3'), matching_info('4')]
        np.testing.assert_array_equal(alignment.get_indices_of_matching_remaps(str(path), infos, True), [0, -1])

    def test_duplicate_names_resolved_by_params(self, tmp_path):
        path = tmp_path / 'm.npz'
        write_mapping_file(path, ['3', '3'], params=[mcorr_params(max_shift=3), mcorr_params()])
        np.testing.assert_array_equal(alignment.get_indices_of_matching_remaps(str(path), [matching_info('3')], True), [1])

    def test_file_without_params(self, tmp_path):
        path = tmp_path / 'm.npz'
        write_mapping_file(path, ['3'], params=None)
        np.testing.assert_array_equal(alignment.get_indices_of_matching_remaps(str(path), [matching_info('3')], True), [-1])

    def test_after_realign_must_match(self, tmp_path):
        path = tmp_path / 'm.npz'
        write_mapping_file(path, ['3'], params=[mcorr_params()], after_realign=True)
        np.testing.assert_array_equal(alignment.get_indices_of_matching_remaps(str(path), [matching_info('3')], False), [-1])

        # files from before the flag was saved count as not realigned
        write_mapping_file(path, ['3'], params=[mcorr_params()], after_realign=None)
        np.testing.assert_array_equal(alignment.get_indices_of_matching_remaps(str(path), [matching_info('3')], False), [0])
        np.testing.assert_array_equal(alignment.get_indices_of_matching_remaps(str(path), [matching_info('3')], True), [-1])


class TestLoadRemaps:
    def test_with_indices(self, tmp_path):
        path = tmp_path / 'm.npz'
        write_mapping_file(path, ['a', 'b', 'c', 'd'])
        res = alignment.load_remaps_with_indices(str(path), [3, 1])
        assert res.shape == (2, 1, 2) + RIGID_SHAPE
        assert pair_values(res) == [[301], [103]]
        assert pair_values(alignment.load_remaps_with_indices(str(path), np.array([0, 2, 3]))) == [
            [2, 3], [200, 203], [300, 302]]

    def test_allpairs_same_sessions(self, tmp_path):
        path = tmp_path / 'm.npz'
        write_mapping_file(path, ['a', 'b', 'c'])
        b_found, remaps = alignment.load_remaps_allpairs(str(path), ['a', 'b', 'c'])
        assert list(b_found) == [True, True, True]
        np.testing.assert_array_equal(remaps, encoded_remaps(3))

    def test_allpairs_reordered(self, tmp_path):
        path = tmp_path / 'm.npz'
        write_mapping_file(path, ['a', 'b', 'c'])
        b_found, remaps = alignment.load_remaps_allpairs(str(path), ['c', 'a'])
        assert list(b_found) == [True, True]
        assert pair_values(remaps) == [[200], [2]]

    def test_allpairs_missing_session(self, tmp_path):
        path = tmp_path / 'm.npz'
        write_mapping_file(path, ['a', 'b', 'c'])
        b_found, remaps = alignment.load_remaps_allpairs(str(path), ['a', 'x', 'c'])
        assert list(b_found) == [True, False, True]
        assert pair_values(remaps) == [[2], [200]]


# ---------- load_or_compute_remaps_for_sessions ---------- #

class ComputeSpy:
    """
    Replaces compute_planewise/flat_remaps_for_sessions (which are passed session names);
    returns encoded remaps labeled by the session id part of each name
    """
    def __init__(self):
        self.calls: list[dict[str, Any]] = []

    def __call__(self, mouse_id, sess_names, **kwargs):
        self.calls.append({'sess_names': list(sess_names), **kwargs})
        return encoded_remaps(len(sess_names), labels=[int(name.split('_')[0]) for name in sess_names])


@pytest.fixture
def remap_env(monkeypatch, root_data_dir) -> SimpleNamespace:
    """Fake sessions 3, 4, 5 (and 4_b) with default mcorr params; compute functions replaced by spies"""
    sessions = FakeSessions.install(monkeypatch)
    for name in ['3', '4', '5', '4_b']:
        sessions.add(name, params=mcorr_params())
    planewise, flat = ComputeSpy(), ComputeSpy()
    monkeypatch.setattr(alignment, 'compute_planewise_remaps_for_sessions', planewise)
    monkeypatch.setattr(alignment, 'compute_flat_remaps_for_sessions', flat)
    processed = root_data_dir / 'processed' / 'learning_ppc' / str(MOUSE)
    processed.mkdir(parents=True)
    return SimpleNamespace(sessions=sessions, planewise=planewise, flat=flat, alignment_dir=processed / 'alignment')


def saved_file(alignment_dir: Path, prefix: str, ts='2025-01-01_00-00-00', planewise=True) -> Path:
    """Path of a mapping file named like the ones load_or_compute_remaps_for_sessions saves"""
    alignment_dir.mkdir(exist_ok=True)
    return alignment_dir / f'{prefix}_session_mappings_{"planewise_" if planewise else ""}{ts}.npz'


class TestLoadOrComputeRemaps:
    def test_computes_and_saves(self, remap_env):
        remaps, path = alignment.load_or_compute_remaps_for_sessions(MOUSE, [3, 4, 5])
        assert len(remap_env.planewise.calls) == 1 and not remap_env.flat.calls
        assert remap_env.planewise.calls[0]['sess_names'] == ['3', '4', '5']
        assert os.path.dirname(path) == str(remap_env.alignment_dir)
        assert os.path.basename(path).startswith(f'{MOUSE}_session_mappings_planewise_')
        with np.load(path) as f:
            assert list(f['sess_names']) == ['3', '4', '5']
            assert bool(f['after_realign'])
            np.testing.assert_array_equal(f['xy_remaps'], remaps)
            saved_params = cmp.UpToMcorrParamStruct.model_validate_json(f['params'][1])
        assert saved_params.do_params_match(mcorr_params(), METADATA)

    def test_loads_saved_remaps(self, remap_env):
        _, saved_path = alignment.load_or_compute_remaps_for_sessions(MOUSE, [3, 4, 5])
        remaps, path = alignment.load_or_compute_remaps_for_sessions(MOUSE, ['5', '3'], use_saved_mappings=True)
        assert path == saved_path
        assert len(remap_env.planewise.calls) == 1
        assert pair_values(remaps) == [[503], [305]]

    def test_use_saved_only(self, remap_env):
        with pytest.raises(RuntimeError, match='use_saved_mappings is true'):
            alignment.load_or_compute_remaps_for_sessions(MOUSE, [3, 4], use_saved_mappings=True)
        assert not remap_env.planewise.calls

    def test_after_realign_must_match(self, remap_env):
        write_mapping_file(saved_file(remap_env.alignment_dir, str(MOUSE)), ['3', '4'], params=[mcorr_params()] * 2)
        with pytest.raises(RuntimeError):
            alignment.load_or_compute_remaps_for_sessions(
                MOUSE, [3, 4], use_saved_mappings=True, after_realigning_planes=False)

    def test_only_missing_sessions_are_computed(self, remap_env):
        """Session 4's saved params differ from the current ones, so its mappings are recomputed"""
        path = saved_file(remap_env.alignment_dir, str(MOUSE))
        write_mapping_file(path, ['3', '4', '5'], params=[mcorr_params(), mcorr_params(max_shift=3), mcorr_params()])
        alignment.load_or_compute_remaps_for_sessions(MOUSE, [3, 4, 5], rigid_offsets=None, max_deviation_rigid=2)
        call = remap_env.planewise.calls[0]
        assert list(call['precomputed_mask']) == [True, False, True]
        assert pair_values(call['precomputed_remaps']) == [[2], [200]]  # file pairs 0 -> 2 and 2 -> 0
        assert call['max_deviation_rigid'] == 2

    def test_best_file_is_used(self, remap_env):
        partial = saved_file(remap_env.alignment_dir, str(MOUSE), ts='2025-02-01_00-00-00')
        write_mapping_file(partial, ['3'], params=[mcorr_params()])
        complete = saved_file(remap_env.alignment_dir, str(MOUSE), ts='2025-01-01_00-00-00')
        write_mapping_file(complete, ['3', '4'], params=[mcorr_params()] * 2)
        _, path = alignment.load_or_compute_remaps_for_sessions(MOUSE, [3, 4])
        assert path == str(complete)
        assert not remap_env.planewise.calls

    def test_tags_and_uuids(self, remap_env):
        alignment.load_or_compute_remaps_for_sessions(MOUSE, [3, 4], tags=[None, 'b'], uuids=[None, 'run-2'])
        assert remap_env.planewise.calls[0]['sess_names'] == ['3', '4_b']  # tags are part of the names
        assert 'tags' not in remap_env.planewise.calls[0]
        assert remap_env.sessions.sessions['4_b'].selected_uuids == ['run-2']
        assert remap_env.sessions.sessions['3'].selected_uuids == []

    def test_flat_mappings(self, remap_env):
        rigid = make_um_df({'x': [0., 1.], 'y': [0., 2.], 'z': [0., 3.]}, pixel_size=1., index=['3', '4'])
        _, path = alignment.load_or_compute_remaps_for_sessions(MOUSE, [3, 4], planewise=False, rigid_offsets=rigid)
        assert os.path.basename(path).startswith(f'{MOUSE}_session_mappings_2')
        assert remap_env.flat.calls[0]['rigid_offsets'] is None  # only passed on with use_rigid_offsets_for_yx_guess
        alignment.load_or_compute_remaps_for_sessions(
            MOUSE, [3, 4], planewise=False, rigid_offsets=rigid, use_rigid_offsets_for_yx_guess=True, use_saved_mappings=False)
        assert remap_env.flat.calls[1]['rigid_offsets'] is rigid
        assert not remap_env.planewise.calls

    def test_tagged_files_preferred(self, remap_env):
        untagged = saved_file(remap_env.alignment_dir, str(MOUSE), ts='2025-02-01_00-00-00')
        tagged = saved_file(remap_env.alignment_dir, f'{MOUSE}_g')
        for path in (untagged, tagged):
            write_mapping_file(path, ['3', '4'], params=[mcorr_params()] * 2)
        _, path = alignment.load_or_compute_remaps_for_sessions(MOUSE, [3, 4], grouptag='g')
        assert path == str(tagged)
        _, path = alignment.load_or_compute_remaps_for_sessions(MOUSE, [3, 4])
        assert path == str(untagged)

    def test_save_with_grouptag(self, remap_env):
        _, path = alignment.load_or_compute_remaps_for_sessions(MOUSE, [3, 4], grouptag='g', save_mappings_with_grouptag=True)
        assert os.path.basename(path).startswith(f'{MOUSE}_g_session_mappings_planewise_')

    def test_new_mappings_saved_untagged_by_default(self, remap_env):
        _, path = alignment.load_or_compute_remaps_for_sessions(MOUSE, [3, 4], grouptag='g')
        assert os.path.basename(path).startswith(f'{MOUSE}_session_mappings_')

    def test_compute_only_creates_alignment_dir(self, remap_env):
        _, path = alignment.load_or_compute_remaps_for_sessions(MOUSE, [3, 4], use_saved_mappings=False)
        assert os.path.exists(path)


# ---------- computing remaps from session templates ---------- #

CENTERS = [random_centers(seed, 12, SHAPE, margin=10) for seed in range(2)]


def plane_img(plane: int, offset=(0., 0.)) -> np.ndarray:
    return blob_image(SHAPE, CENTERS[plane], offset=offset)


# content displacement of each plane for sessions 3 and 4
PLANE_OFFSETS = {3: [(0, 0), (0, 0)], 4: [(2, -3), (-1, 2)]}


class TestComputeRemapsForSessions:
    @pytest.fixture
    def loaders(self, monkeypatch) -> SimpleNamespace:
        state = SimpleNamespace(z_offsets=None)

        # the loaders are passed session names
        def fake_z_mapping(mouse_id, sess_names, z_offsets_um, **kwargs):
            state.z_offsets = list(z_offsets_um)
            templates = [{z + 0.: plane_img(0, PLANE_OFFSETS[int(s)][0]), z + 10.: plane_img(1, PLANE_OFFSETS[int(s)][1])}
                         for s, z in zip(sess_names, z_offsets_um)]
            return templates, [[BorderSpec(), BorderSpec()] for _ in sess_names]

        def fake_zmax(mouse_id, sess_names, **kwargs):
            return [plane_img(0, PLANE_OFFSETS[int(s)][0]) for s in sess_names], [BorderSpec(1) for _ in sess_names]

        monkeypatch.setattr(alignment, 'get_z_mapping_templates_and_borders_multisession', fake_z_mapping)
        monkeypatch.setattr(alignment, 'get_zmax_templates_and_borders_multisession', fake_zmax)
        return state

    def assert_offset(self, x_remap, y_remap, expected, x_origin=0):
        y, x = np.indices(x_remap.shape)
        np.testing.assert_allclose(y_remap - y, expected[0], atol=1e-4)
        np.testing.assert_allclose(x_remap - x - x_origin, expected[1], atol=1e-4)

    def test_planewise(self, loaders):
        remaps = alignment.compute_planewise_remaps_for_sessions(MOUSE, [3, 4], max_deviation_rigid=0)
        assert loaders.z_offsets == [0, 0]
        assert remaps.shape == (2, 1, 2, 40, 80)
        self.assert_offset(remaps[1, 0, 0][:, :40], remaps[1, 0, 1][:, :40], (2, -3))
        self.assert_offset(remaps[1, 0, 0][:, 40:], remaps[1, 0, 1][:, 40:], (-1, 2), x_origin=40)
        self.assert_offset(remaps[0, 0, 0][:, :40], remaps[0, 0, 1][:, :40], (-2, 3))

    def test_planewise_uses_z_offsets(self, loaders):
        rigid = make_um_df({'x': [0., 0.], 'y': [0., 0.], 'z': [1., -4.]}, pixel_size=1., index=['4', '3'])
        alignment.compute_planewise_remaps_for_sessions(MOUSE, [3, 4], rigid_offsets=rigid, max_deviation_rigid=0)
        assert loaders.z_offsets == [-4., 1.]

    def test_planewise_with_maxproj_guess(self, loaders):
        remaps = alignment.compute_planewise_remaps_for_sessions(
            MOUSE, [3, 4], max_deviation_rigid=0, use_maxproj_for_yx_guess=True)
        self.assert_offset(remaps[1, 0, 0][:, :40], remaps[1, 0, 1][:, :40], (2, -3))

    def test_rigid_offsets_as_position_guesses(self, loaders, monkeypatch):
        captured = {}
        monkeypatch.setattr(alignment, 'align_templates_allpairs',
                            lambda templates, borders, **kwargs: captured.update(kwargs))
        rigid = make_um_df({'x': [0., 3.], 'y': [0., 4.], 'z': [0., 0.]}, pixel_size={'x': 1.5, 'y': 2.0, 'z': None},
                           index=['3', '4'])
        alignment.compute_planewise_remaps_for_sessions(MOUSE, [3, 4], rigid_offsets=rigid, use_rigid_offsets_for_yx_guess=True)
        np.testing.assert_allclose(captured['yx_position_guesses'], [[0, 0], [2, 2]])  # (y, x) in pixels

        alignment.compute_flat_remaps_for_sessions(MOUSE, [3, 4], rigid_offsets=rigid)
        np.testing.assert_allclose(captured['yx_position_guesses'], [[0, 0], [2, 2]])

    def test_flat(self, loaders):
        remaps = alignment.compute_flat_remaps_for_sessions(MOUSE, [3, 4], max_deviation_rigid=0)
        assert remaps.shape == (2, 1, 2) + SHAPE
        self.assert_offset(remaps[1, 0, 0], remaps[1, 0, 1], (2, -3))


class TestTemplateLoaders:
    @pytest.fixture
    def sessions(self, monkeypatch) -> FakeSessions:
        fake = FakeSessions.install(monkeypatch)
        for name in ['3', '4']:
            sess_id = int(name)
            fake.add(
                name, mc_result=object(), crop=BorderSpec(left=2),
                params=SimpleNamespace(conversion=SimpleNamespace(odd_row_ndead=[3, 5], odd_row_offset=-3)),
                get_zmax_projection=lambda projection_params, realigned_from_mcorr, s=sess_id: np.full(SHAPE, float(s)),
                get_borders=lambda strict, realigned_from_mcorr: [BorderSpec(4, 1, 1, 1), BorderSpec(1, 1, 3, 1)],
                get_relative_depths=lambda: np.array([0., -10.]),
                get_plane_projections_used_for_seed=lambda exclude_border, realigned_from_mcorr: ['seed0', 'seed1'],
                get_plane_projections=lambda projection_params, exclude_border, realigned_from_mcorr: [
                    f'{projection_params}0', f'{projection_params}1'],
            )
        return fake

    def test_zmax_templates_and_borders(self, sessions):
        templates, borders = alignment.get_zmax_templates_and_borders_multisession(MOUSE, [3, 4])
        assert [t[0, 0] for t in templates] == [3., 4.]
        assert borders == [BorderSpec(4, 1, 3, 1)] * 2  # max over planes

    def test_zmax_dead_pixel_border(self, sessions):
        """
        max(ndead) + ceil(|offset| / 2) - crop.left = 5 + 2 - 2 = 5 columns on the left are dead; since motion
        correction moves the dead columns with the content, they are added to the motion correction border (4)
        """
        _, borders = alignment.get_zmax_templates_and_borders_multisession(MOUSE, [3], include_dead_pixel_border=True)
        assert borders == [BorderSpec(9, 1, 3, 1)]

    def test_zmax_without_dead_pixel_info(self, sessions):
        sessions.sessions['3'].params.conversion = SimpleNamespace(odd_row_ndead=None, odd_row_offset=None)
        _, borders = alignment.get_zmax_templates_and_borders_multisession(MOUSE, [3], include_dead_pixel_border=True)
        assert borders == [BorderSpec(4, 1, 3, 1)]

    def test_requires_mcorr(self, sessions):
        sessions.sessions['4'].mc_result = None
        with pytest.raises(RuntimeError, match='Motion correction'):
            alignment.get_zmax_templates_and_borders_multisession(MOUSE, [3, 4])
        with pytest.raises(RuntimeError, match='Motion correction'):
            alignment.get_z_mapping_templates_and_borders_multisession(MOUSE, [3, 4], np.zeros(2))

    def test_z_mapping_templates(self, sessions):
        templates, borders = alignment.get_z_mapping_templates_and_borders_multisession(MOUSE, [3, 4], np.array([0., 2.]))
        assert templates == [{0.: 'seed0', -10.: 'seed1'}, {2.: 'seed0', -8.: 'seed1'}]
        assert borders[0] == [BorderSpec(4, 1, 1, 1), BorderSpec(1, 1, 3, 1)]

        templates, _ = alignment.get_z_mapping_templates_and_borders_multisession(
            MOUSE, [3], np.array([0.]), projection_params='max')
        assert templates == [{0.: 'max0', -10.: 'max1'}]

    def test_z_mapping_dead_pixel_border_is_added(self, sessions):
        _, borders = alignment.get_z_mapping_templates_and_borders_multisession(
            MOUSE, [3], np.array([0.]), include_dead_pixel_border=True)
        assert borders == [[BorderSpec(9, 1, 1, 1), BorderSpec(6, 1, 3, 1)]]


# ---------- plane positions ---------- #

def test_plane_position_z():
    pos = alignment.PlanePosition(mouse_id=MOUSE, sess_name='3', rec_type='learning_ppc', z_planes_relative=np.array([0., -10.]))
    assert pos.z_planes_um is None
    pos.z_offset_um = 2.
    np.testing.assert_array_equal(pos.z_planes_um, [2., -8.])


class TestGetPlanePositions:
    @pytest.fixture
    def env(self, monkeypatch) -> SimpleNamespace:
        state = SimpleNamespace(remap_kwargs=None, offsets_missing=False)
        sessions = FakeSessions.install(monkeypatch)
        for name, depths in [('3', [0., -10.]), ('4', [0., -12.]), ('5', [0., -8.])]:
            sessions.add(name, get_relative_depths=lambda d=depths: np.array(d))

        def fake_remaps(mouse_id, sess_names, **kwargs):
            state.remap_kwargs = {'sess_names': sess_names, **kwargs}
            return encoded_remaps(len(sess_names), labels=[int(n) for n in sess_names]), 'path'

        def fake_offsets(mouse_id, sess_ids, **kwargs):
            if state.offsets_missing:
                raise FileNotFoundError()
            return make_um_df({'x': [0.] * 3, 'y': [0.] * 3, 'z': [0., 5., -5.]}, pixel_size=1., index=['3', '4', '5'])

        monkeypatch.setattr(alignment, 'load_or_compute_remaps_for_sessions', fake_remaps)
        monkeypatch.setattr(alignment, 'load_offsets_for_sessions', fake_offsets)
        return state

    def test_positions_and_mappings(self, env):
        positions = alignment.get_plane_positions(MOUSE, ['003', '4', '5'])
        assert env.remap_kwargs['sess_names'] == ['3', '4', '5']
        assert env.remap_kwargs['use_saved_mappings'] is True
        assert [p.sess_name for p in positions] == ['3', '4', '5']
        assert {name: float(m[0, 0, 0]) for name, m in positions[1].xy_mappings_to_others.items()} == {'3': 403, '5': 405}
        assert [p.z_offset_um for p in positions] == [0., 5., -5.]
        np.testing.assert_array_equal(positions[1].z_planes_um, [5., -7.])
        assert all(p.after_realigning_planes for p in positions)

    def test_without_offsets_file(self, env):
        env.offsets_missing = True
        positions = alignment.get_plane_positions(MOUSE, ['3', '4'])
        assert [p.z_planes_um for p in positions] == [None, None]


class TestGetMappedProjectionsAndZs:
    @pytest.fixture
    def positions(self, monkeypatch) -> list[alignment.PlanePosition]:
        """Session 3's content is displaced by (2, -3) relative to session 4; one plane each"""
        sessions = FakeSessions.install(monkeypatch)
        sessions.add('3', get_plane_projections=lambda projection_params, **kwargs: [plane_img(0, (2, -3))])
        for name in ['4', '4_b']:
            sessions.add(name, get_plane_projections=lambda projection_params, **kwargs: [plane_img(0)])
        to_4 = np.stack(translation_maps(SHAPE, dy=2, dx=-3))
        to_3 = np.stack(translation_maps(SHAPE, dy=-2, dx=3))
        return [
            alignment.PlanePosition(MOUSE, '3', 'learning_ppc', np.array([0.]), {'4': to_4}, z_offset_um=1.),
            alignment.PlanePosition(MOUSE, '4', 'learning_ppc', np.array([0.]), {'3': to_3}, z_offset_um=-1.),
        ]

    def test_maps_other_sessions(self, positions):
        planes, zs = alignment.get_mapped_projections_and_zs(positions, 'mean', map_to_session=4)
        assert planes.shape == (2,) + SHAPE
        np.testing.assert_array_equal(zs, [1., -1.])
        np.testing.assert_array_equal(planes[1], plane_img(0))  # the target session is not remapped
        np.testing.assert_allclose(planes[0][8:-8, 8:-8], plane_img(0)[8:-8, 8:-8], atol=1e-3)

    def test_session_name_with_tag(self, positions):
        positions[1].sess_name = '4_b'
        planes, _ = alignment.get_mapped_projections_and_zs(positions[1:], 'mean', map_to_session=4, map_to_tag='b')
        np.testing.assert_array_equal(planes[0], plane_img(0))
        with pytest.raises(ValueError):
            alignment.get_mapped_projections_and_zs(positions, 'mean', map_to_session='4', map_to_tag='b')

    def test_errors(self, positions):
        with pytest.raises(RuntimeError, match='No mapping'):
            alignment.get_mapped_projections_and_zs(positions, 'mean', map_to_session='5')
        positions[0].z_offset_um = None
        with pytest.raises(RuntimeError, match='Z offset'):
            alignment.get_mapped_projections_and_zs(positions, 'mean', map_to_session='4')
