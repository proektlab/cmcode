"""
Tests for ROI registration and multisession results in cmcode.alignment: compute_ROI_distance,
register_ROIs, register_ROIs_multiple, register_ROIs_multisession / align_templates_multisession (with
faked sessions), the multisession tables and their files, and save_matched_thumbnails.

Footprints are binary disks of radius 3 on a 30 x 30 plane at the positions in CELLS, which are far
enough apart that different cells never overlap.
"""
from datetime import date
import os
import pickle
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from cmcode import alignment, caiman_analysis as cma
from cmcode.util.image import BorderSpec
from cmcode.util.types import NoMultisessionResults
from tests.helpers import translation_maps
from tests.unit.alignment_helpers import (CELLS, DIMS, MOUSE, cells, FakeSessions, blob_image, disk, footprints_from_images)

RIGID: alignment.AlignOptions = {'max_deviation_rigid': 0}


def jaccard_distance(a: np.ndarray, b: np.ndarray) -> float:
    a, b = a > 0, b > 0
    return 1 - np.sum(a & b) / np.sum(a | b)


# ---------- compute_ROI_distance ---------- #

class TestComputeROIDistance:
    def test_identical_and_disjoint(self):
        d = alignment.compute_ROI_distance(cells(0, 1, 4), cells(0, 1, 4), DIMS)
        np.testing.assert_allclose(d, 1 - np.eye(3))

    def test_partial_overlap_is_jaccard_distance(self):
        d = alignment.compute_ROI_distance(cells(4), cells(4, offset=(1, 1)), DIMS)
        expected = jaccard_distance(disk(DIMS, CELLS[4], 3), disk(DIMS, (15, 15), 3))
        assert d[0, 0] == pytest.approx(expected)

    def test_far_pairs_cost_distance_when_requested(self):
        """Cells farther apart than max_dist are not compared; their cost can be distance / max_dist"""
        d = alignment.compute_ROI_distance(cells(0), cells(1), DIMS, max_dist=10, include_distance_in_cost=True)
        assert d[0, 0] == pytest.approx(16 / 10)
        d = alignment.compute_ROI_distance(cells(0), cells(1), DIMS, max_dist=10)
        assert d[0, 0] == 1

    def test_max_threshold(self):
        """Pixels below thr * max are dropped before comparing, so a dim halo doesn't count"""
        core = disk(DIMS, CELLS[4], 2)
        with_halo = core + 0.1 * (disk(DIMS, CELLS[4], 4) - core)
        d = alignment.compute_ROI_distance(footprints_from_images(core), footprints_from_images(with_halo), DIMS,
                                           thr_method='max', thr=0.5)
        assert d[0, 0] == pytest.approx(0)

    def test_only_planes_of_A1_cell(self):
        """With A1_has_comp_per_plane, pixels of A2 in planes where the A1 cell is absent are ignored"""
        cell1 = np.stack([disk(DIMS, CELLS[4], 3), np.zeros(DIMS)])
        cell2 = np.stack([disk(DIMS, CELLS[4], 3), disk(DIMS, CELLS[4], 3)])
        A1 = sparse.csc_matrix(np.concatenate([p.ravel(order='F') for p in cell1])[:, np.newaxis])
        A2 = sparse.csc_matrix(np.concatenate([p.ravel(order='F') for p in cell2])[:, np.newaxis])
        dims3d = DIMS + (2,)
        assert alignment.compute_ROI_distance(A1.copy(), A2.copy(), dims3d)[0, 0] == pytest.approx(0.5)
        d = alignment.compute_ROI_distance(A1, A2, dims3d, A1_has_comp_per_plane=np.array([[True], [False]]))
        assert d[0, 0] == pytest.approx(0)


# ---------- register_ROIs ---------- #

class TestRegisterROIs:
    def test_matches_permuted_cells(self):
        res = alignment.register_ROIs(cells(0, 1, 2, 3, 4), cells(2, 0, 4, 5), DIMS, align_flag=False)
        assert sorted(zip(res.matched1, res.matched2)) == [(0, 1), (2, 0), (4, 2)]
        assert res.unmatched1 == [1, 3]
        assert res.unmatched2 == [3]
        np.testing.assert_allclose(res.costs, 0)
        assert res.performance['recall'] == pytest.approx(3 / 5)
        assert res.performance['precision'] == pytest.approx(3 / 4)
        assert res.performance['f1_score'] == pytest.approx(6 / 9)
        assert res.x_remap is None and res.y_remap is None

    def test_cost_threshold(self):
        """A 2-pixel offset gives a Jaccard distance of ~0.6 with radius-3 disks"""
        A1, A2 = cells(4), cells(4, offset=(0, 2))
        cost = jaccard_distance(A1.toarray(), A2.toarray())
        assert alignment.register_ROIs(A1, A2, DIMS, align_flag=False, thresh_cost=cost + 0.01).matched1 == [0]
        assert alignment.register_ROIs(A1, A2, DIMS, align_flag=False, thresh_cost=cost - 0.01).matched1 == []

    def test_given_remap_is_applied_to_A2(self):
        A1, A2 = cells(0, 3, 4), cells(4, 0, 3, offset=(2, -3))
        assert alignment.register_ROIs(A1, A2, DIMS, align_flag=False).matched1 == []
        xy_remap = translation_maps(DIMS, dy=2, dx=-3)
        res = alignment.register_ROIs(A1, A2, DIMS, xy_remap=xy_remap)
        assert sorted(zip(res.matched1, res.matched2)) == [(0, 1), (1, 2), (2, 0)]
        np.testing.assert_allclose(res.costs, 0)
        assert res.x_remap is xy_remap[0] and res.y_remap is xy_remap[1]
        np.testing.assert_array_equal(res.A2.toarray() > 0, cells(4, 0, 3).toarray() > 0)
        assert res.A2_orig is not None
        np.testing.assert_array_equal(res.A2_orig.toarray(), A2.toarray())

    def test_aligns_templates(self):
        template1 = blob_image(DIMS, list(CELLS.values()))
        template2 = blob_image(DIMS, list(CELLS.values()), offset=(2, -3))
        res = alignment.register_ROIs(cells(0, 3, 4), cells(4, 0, 3, offset=(2, -3)), DIMS, template1=template1,
                                      template2=template2, align_options=RIGID)
        assert sorted(zip(res.matched1, res.matched2)) == [(0, 1), (1, 2), (2, 0)]
        assert isinstance(res.x_remap, np.ndarray) and res.x_remap.shape == DIMS

    def test_inputs_not_modified(self):
        A1 = sparse.csc_matrix(cells(0, 4) * 0.5 + cells(0, 4, radius=4.) * 0.1)
        A2 = A1.copy()
        A1_before, A2_before = A1.toarray(), A2.toarray()
        alignment.register_ROIs(A1, A2, DIMS, align_flag=False, thr_method='max', thr=0.5)
        np.testing.assert_array_equal(A1.toarray(), A1_before)
        np.testing.assert_array_equal(A2.toarray(), A2_before)

    def test_precomputed_distance_and_power(self):
        D = [np.array([[0.8, 1.], [1., 0.9]])]
        res = alignment.register_ROIs(cells(0, 1), cells(0, 1), DIMS, D=D, align_flag=False)
        assert res.matched1 == []  # the given distances are used, not the (zero) Jaccard distances
        res = alignment.register_ROIs(cells(0, 1), cells(0, 1), DIMS, D=D, D_pow=np.array([3., 3.]), align_flag=False)
        assert res.matched1 == [0]  # 0.8 ** 3 = 0.51 < 0.7 < 0.9 ** 3


# ---------- register_ROIs_multiple ---------- #

# session 0 has cells 0, 1, 2; session 1 has 1, 3 (new), 0; session 2 has 3, 4 (new), 2
SESSION_CELLS = [(0, 1, 2), (1, 3, 0), (3, 4, 2)]


class TestRegisterROIsMultiple:
    def test_union_and_assignments(self):
        A = [cells(*ids) for ids in SESSION_CELLS]
        A_union, assignments, matchings, performance, remaps, costs = alignment.register_ROIs_multiple(A, DIMS)
        assert A_union.shape == (DIMS[0] * DIMS[1], 5)
        assert [list(m) for m in matchings] == [[0, 1, 2], [1, 3, 0], [3, 4, 2]]
        nan = np.nan
        np.testing.assert_array_equal(assignments, [[0, 2, nan], [1, 0, nan], [2, nan, 2], [nan, 1, 0], [nan, nan, 1]])
        # each union footprint is the one from the last session that had the cell
        np.testing.assert_array_equal(sparse.csc_matrix(A_union).toarray()[:, [0, 3, 4]] > 0, cells(0, 3, 4).toarray() > 0)
        assert len(performance) == 2
        assert remaps == [(None, None), (None, None)]
        # matching costs of the last session's cells (nan for new cells)
        np.testing.assert_array_equal(costs[-1], [0, nan, 0])

    def test_precomputed_remaps(self):
        """Session 1's content is displaced by (2, -3); remap k maps session k onto session k+1"""
        A = [cells(0, 1, 2), cells(1, 3, 0, offset=(2, -3))]
        to_1 = translation_maps(DIMS, dy=-2, dx=3)
        _, _, matchings, _, remaps, _ = alignment.register_ROIs_multiple(A, DIMS, xy_remaps=[to_1])
        assert [list(m) for m in matchings] == [[0, 1, 2], [1, 3, 0]]
        assert remaps[0][0] is to_1[0]

    def test_aligns_templates(self):
        A = [cells(0, 1, 2), cells(1, 3, 0, offset=(2, -3))]
        templates = [blob_image(DIMS, list(CELLS.values())), blob_image(DIMS, list(CELLS.values()), offset=(2, -3))]
        _, _, matchings, _, remaps, _ = alignment.register_ROIs_multiple(A, DIMS, templates=templates, align_options=RIGID)
        assert [list(m) for m in matchings] == [[0, 1, 2], [1, 3, 0]]
        assert remaps[0][0] is not None

    def test_errors(self):
        A = [cells(0), cells(0)]
        with pytest.raises(ValueError, match='greater than 1'):
            alignment.register_ROIs_multiple(A[:1], DIMS)
        with pytest.raises(ValueError, match='xy_remaps'):
            alignment.register_ROIs_multiple(A, DIMS, xy_remaps=[])
        with pytest.raises(ValueError, match='templates'):
            alignment.register_ROIs_multiple(A, DIMS, templates=[np.zeros(DIMS)])
        with pytest.raises(ValueError, match='use_opt_flow'):
            alignment.register_ROIs_multiple(A, DIMS, align_options={'use_opt_flow': True})  # type: ignore


# ---------- multisession tables ---------- #

def multisession_inputs(**overrides) -> dict[str, Any]:
    """Inputs for tabularize_multisession_data matching SESSION_CELLS; session '4_b' includes cells 0, 2, 5 only"""
    nan = np.nan
    assignments = np.array([[0, 2, nan], [1, 0, nan], [2, nan, 2], [nan, 1, 0], [nan, nan, 1]])
    data: dict[str, Any] = {
        'mouse_id': MOUSE, 'rec_type': 'learning_ppc', 'grouptag': '',
        'processed_sess_ids': [3, 4, 5], 'processed_tags': ['', 'b', ''],
        'included_rois': [np.arange(3), np.array([0, 2, 5]), np.arange(3)],
        'accepted': np.array(
            [[True, True, False], [True, False, False], [False, False, True],
             [False, True, True], [False, False, True]]),
        'cnmf_uuids': ['u3', 'u4', 'u5'],
        'assignments': assignments,
        'matchings': [np.array([0, 1, 2]), np.array([1, 3, 0]), np.array([3, 4, 2])],
        'costs': [np.full(3, nan), np.array([0.1, nan, 0.2]), np.array([0.3, nan, 0.4])],
        'center_of_mass': np.arange(10.).reshape(5, 2),
        'dates': [date(2024, 1, 3), date(2024, 1, 4), date(2024, 1, 5)]
    }
    data.update(overrides)
    return data


class TestTabularizeMultisessionData:
    def test_union_table(self):
        res = alignment.tabularize_multisession_data(**multisession_inputs())
        cells_table = res['all_cells']
        assert list(cells_table.union_cell_id) == [0, 1, 2, 3, 4]
        assert list(cells_table.n_sessions) == [2, 2, 2, 2, 1]
        assert list(cells_table.n_sessions_accepting) == [2, 1, 1, 2, 1]
        np.testing.assert_allclose(cells_table.frac_sessions, [2 / 3] * 4 + [1 / 3])
        np.testing.assert_allclose(cells_table.frac_sessions_accepting_of_matched, [1, 0.5, 0.5, 1, 1])
        np.testing.assert_array_equal(cells_table.com_y, [0, 2, 4, 6, 8])
        np.testing.assert_array_equal(cells_table.com_xz, [1, 3, 5, 7, 9])

    def test_sessions_table(self):
        sessions = alignment.tabularize_multisession_data(**multisession_inputs())['sessions']
        assert list(sessions.sess_name) == ['3', '4_b', '5']
        assert list(sessions.sess_id) == [3, 4, 5]
        assert list(sessions.cnmf_uuid) == ['u3', 'u4', 'u5']
        assert list(sessions.date) == [date(2024, 1, 3), date(2024, 1, 4), date(2024, 1, 5)]
        assert (sessions.mouse_id == MOUSE).all()

    def test_matchings_table(self):
        matchings = alignment.tabularize_multisession_data(**multisession_inputs())['matchings']
        sess4 = matchings[matchings.sess_name == '4_b']
        assert list(sess4.union_cell_id) == [1, 3, 0]
        assert list(sess4.session_cell_id) == [0, 2, 5]  # original session cell IDs
        assert list(sess4.accepted) == [False, True, True]
        np.testing.assert_array_equal(sess4.cost, [0.1, np.nan, 0.2])
        assert len(matchings) == 9

    def test_other_data_passed_through(self):
        res = alignment.tabularize_multisession_data(**multisession_inputs(), xy_remap_file='remaps.npz')
        assert res['xy_remap_file'] == 'remaps.npz'
        assert res['mouse_id'] == MOUSE

    def test_without_center_of_mass(self):
        res = alignment.tabularize_multisession_data(**multisession_inputs(center_of_mass=None))
        assert 'com_y' not in res['all_cells']


def test_populate_accepted_column(monkeypatch):
    tables = alignment.tabularize_multisession_data(**multisession_inputs())
    matchings = tables['matchings'].drop(columns='accepted')
    calls = []

    def fake_cell_metadata(mouse_id, sess_id, uuid, tag, rec_type):
        calls.append((sess_id, uuid, tag, rec_type))
        return {'cells': pd.DataFrame({'accepted': [True, False, False, False, False, True]})}

    monkeypatch.setattr(cma, 'load_cell_metadata', fake_cell_metadata)
    alignment.populate_accepted_column(matchings, tables['sessions'].iloc[1], rec_type='learning_ppc')
    assert list(matchings.columns[:4]) == ['sess_name', 'union_cell_id', 'session_cell_id', 'accepted']
    assert calls == [(4, 'u4', 'b', 'learning_ppc')]
    assert list(matchings.loc[matchings.sess_name == '4_b', 'accepted']) == [True, False, True]  # cells 0, 2, 5
    assert not matchings.loc[matchings.sess_name != '4_b', 'accepted'].any()


# ---------- multisession files ---------- #

@pytest.fixture
def export_dir(root_data_dir: Path) -> Path:
    path = root_data_dir / 'processed' / 'learning_ppc' / str(MOUSE) / 'export'
    path.mkdir(parents=True)
    return path


class TestMultisessionFiles:
    def test_file_pattern(self):
        assert alignment.get_multisession_file_pattern(5) == '5_multisession_%dt.pkl'
        assert alignment.get_multisession_file_pattern(5, grouptag='g') == '5_multisession_g_%dt.pkl'

    def test_save_and_load_latest(self, export_dir):
        data = alignment.tabularize_multisession_data(**multisession_inputs(grouptag='g'))
        path = alignment.save_multisession(data)
        assert os.path.dirname(path) == str(export_dir)
        assert os.path.basename(path).startswith(f'{MOUSE}_multisession_g_')
        loaded = alignment.load_latest_multisession(MOUSE, grouptag='g')
        pd.testing.assert_frame_equal(loaded['matchings'], data['matchings'])
        pd.testing.assert_frame_equal(loaded['sessions'], data['sessions'])
        with pytest.raises(NoMultisessionResults):
            alignment.load_latest_multisession(MOUSE)  # untagged

    def test_latest_by_timestamp(self, export_dir):
        for ts, value in [('2025-01-02_00-00-00', 'newer'), ('2025-01-01_00-00-00', 'older')]:
            data = alignment.tabularize_multisession_data(**multisession_inputs(), label=value)
            with open(export_dir / f'{MOUSE}_multisession_{ts}.pkl', 'wb') as f:
                pickle.dump(data, f)
        assert alignment.load_latest_multisession(MOUSE)['label'] == 'newer'

    def test_missing(self, export_dir):
        with pytest.raises(NoMultisessionResults):
            alignment.load_latest_multisession(MOUSE)


class TestLoadMultisessionCompat:
    def save(self, export_dir: Path, data: dict) -> str:
        path = export_dir / 'old.pkl'
        with open(path, 'wb') as f:
            pickle.dump(data, f)
        return str(path)

    def old_format(self, use_accepted_only=False) -> dict[str, Any]:
        """Results saved before tabularization: tabularize inputs plus the raw arrays, without included_rois"""
        data = multisession_inputs()
        data['use_accepted_only'] = use_accepted_only
        data['spatial_union'] = cells(0, 1, 2, 3, 4)
        data['xy_remappings'] = [translation_maps(DIMS)] * 2
        for key in ['included_rois', 'center_of_mass', 'dates']:
            del data[key]
        return data

    def test_old_format_is_tabularized(self, export_dir, monkeypatch):
        sessions = FakeSessions.install(monkeypatch)
        for name in ['3', '4_b', '5']:
            sessions.add(name)
        loaded = alignment.load_multisession(self.save(export_dir, self.old_format()))
        assert loaded['cell_subset_name'] == ''
        assert 'use_accepted_only' not in loaded
        assert list(loaded['sessions'].date) == [date(2024, 1, 3), date(2024, 1, 4), date(2024, 1, 5)]
        # all cells were included, so session cell IDs are 0..n-1
        assert list(loaded['matchings'].session_cell_id) == [0, 1, 2] * 3
        np.testing.assert_allclose(loaded['all_cells'].com_y, [CELLS[c][0] for c in range(5)], atol=1e-6)

    def test_old_format_accepted_only_loads_accepted_ids(self, export_dir, monkeypatch):
        sessions = FakeSessions.install(monkeypatch)
        for name, accepted in [('3', [0, 1, 2]), ('4_b', [1, 4, 6]), ('5', [0, 1, 2])]:
            sessions.add(name, cnmf_fit=SimpleNamespace(estimates=SimpleNamespace(idx_components=np.array(accepted))))
        loaded = alignment.load_multisession(self.save(export_dir, self.old_format(use_accepted_only=True)))
        assert loaded['cell_subset_name'] == 'accepted'
        assert list(loaded['matchings'].query('sess_name == "4_b"').session_cell_id) == [1, 4, 6]
        assert sessions.sessions['4_b'].selected_uuids == ['u4']

    def test_missing_uuids(self, export_dir):
        data = self.old_format()
        del data['cnmf_uuids']
        with pytest.raises(RuntimeError, match='UUIDs are missing'):
            alignment.load_multisession(self.save(export_dir, data))

        tables = alignment.tabularize_multisession_data(**multisession_inputs())
        tables['sessions'] = tables['sessions'].drop(columns='cnmf_uuid')
        with pytest.raises(RuntimeError, match='UUIDs are missing'):
            alignment.load_multisession(self.save(export_dir, tables))

    def test_tabular_format_without_included_rois(self, export_dir):
        tables = alignment.tabularize_multisession_data(**multisession_inputs(), use_accepted_only=False)
        loaded = alignment.load_multisession(self.save(export_dir, tables))
        assert 'use_accepted_only' not in loaded and loaded['cell_subset_name'] == ''

        tables['use_accepted_only'] = True
        with pytest.raises(RuntimeError, match='incorrect session ids'):
            alignment.load_multisession(self.save(export_dir, tables))

    def test_old_format_without_costs(self, export_dir, monkeypatch):
        sessions = FakeSessions.install(monkeypatch)
        for name in ['3', '4_b', '5']:
            sessions.add(name)
        data = self.old_format()
        del data['costs']
        loaded = alignment.load_multisession(self.save(export_dir, data))
        assert loaded['matchings'].cost.isna().all()


# ---------- register_ROIs_multisession / align_templates_multisession (sessions faked) ---------- #

@pytest.fixture
def cnmf_sessions(monkeypatch) -> FakeSessions:
    """Sessions 3, 4, 5 (also tagged 'b') with the footprints in SESSION_CELLS; cell 1 is rejected in each"""
    sessions = FakeSessions.install(monkeypatch)
    for sess_id, ids in zip([3, 4, 5], SESSION_CELLS):
        for name in [str(sess_id), f'{sess_id}_b']:
            sessions.add(
                name,
                cnmf_fit=SimpleNamespace(estimates=SimpleNamespace(A=cells(*ids), dims=DIMS, idx_components=np.array([0, 2]))),
                mc_result=SimpleNamespace(border_asym=[BorderSpec(1, 2, 1, 1)]),
                get_projection_for_seed=lambda s=sess_id, **kwargs: (blob_image(DIMS, list(CELLS.values()),
                                                                                offset=(s - 3, 0)), None))
    return sessions


class TestRegisterROIsMultisession:
    def run(self, sess_ids=(3, 4, 5), **kwargs) -> dict:
        return alignment.register_ROIs_multisession(MOUSE, list(sess_ids), align_flag=False, force=True, **kwargs)

    def test_results_saved(self, cnmf_sessions, export_dir):
        res = self.run()
        assert list(res['sessions'].sess_name) == ['3', '4', '5']
        assert list(res['sessions'].cnmf_uuid) == ['uuid-3', 'uuid-4', 'uuid-5']
        assert list(res['all_cells'].n_sessions) == [2, 2, 2, 2, 1]
        assert res['cell_subset_name'] == ''
        saved = alignment.load_latest_multisession(MOUSE)
        pd.testing.assert_frame_equal(saved['all_cells'], res['all_cells'])

    def test_existing_results_reused(self, cnmf_sessions, export_dir):
        self.run()
        cnmf_sessions.calls.clear()
        res = alignment.register_ROIs_multisession(MOUSE, [3, 4, 5], align_flag=False)
        assert cnmf_sessions.calls == []
        assert list(res['sessions'].sess_name) == ['3', '4', '5']

    def test_accepted_only(self, cnmf_sessions, export_dir):
        res = self.run(use_accepted_only=True)
        assert res['cell_subset_name'] == 'accepted'
        # only the accepted cells (0 and 2) of each session are included, with their original IDs
        assert set(res['matchings'].session_cell_id) == {0, 2}

    def test_gaps(self, cnmf_sessions, export_dir):
        res = self.run(sess_ids=(3, 4, 6), allow_gaps=True)
        assert list(res['sessions'].sess_id) == [3, 4]
        with pytest.raises(RuntimeError, match=cma.NO_FILES_MSG):
            self.run(sess_ids=(3, 4, 6))

    def test_requires_cnmf(self, cnmf_sessions, export_dir):
        cnmf_sessions.sessions['4'].cnmf_fit = None
        with pytest.raises(RuntimeError, match='CNMF not run'):
            self.run()

    def test_alignment_uses_template_rec_type(self, cnmf_sessions, export_dir, monkeypatch):
        captured = {}

        def fake_align(mouse_id, sess_ids, rec_type, tags, **kwargs):
            captured.update(sess_ids=sess_ids, rec_type=rec_type, tags=tags)
            return [translation_maps(DIMS)] * (len(sess_ids) - 1)

        monkeypatch.setattr(alignment, 'align_templates_multisession', fake_align)
        alignment.register_ROIs_multisession(MOUSE, [3, 4], force=True, template_rec_type='structural')
        assert captured == {'sess_ids': [3, 4], 'rec_type': 'structural', 'tags': [None, None]}

    def test_matchings_table_has_all_sessions(self, cnmf_sessions, export_dir):
        res = self.run()
        matchings = res['matchings']
        assert list(matchings.sess_name.unique()) == ['3', '4', '5']
        assert matchings.loc[matchings.sess_name == '3', 'cost'].isna().all()

    def test_scalar_tag(self, cnmf_sessions, export_dir):
        res = self.run(sess_ids=(3, 4), tags='b')
        assert list(res['sessions'].sess_name) == ['3_b', '4_b']


class TestAlignTemplatesMultisession:
    def test_aligns_session_templates(self, cnmf_sessions):
        """Session s's template is displaced by (s - 3, 0), so each remap shifts by -1 row"""
        remaps = alignment.align_templates_multisession(MOUSE, [3, 4, 5], align_options=RIGID)
        assert len(remaps) == 2
        y, _ = np.indices(DIMS)
        np.testing.assert_allclose(remaps[0][1] - y, -1, atol=0.15)

    def test_errors(self, cnmf_sessions):
        with pytest.raises(ValueError, match='use_opt_flow'):
            alignment.align_templates_multisession(MOUSE, [3, 4], align_options={'use_opt_flow': True})  # type: ignore
        cnmf_sessions.sessions['4'].metadata = {**cnmf_sessions.sessions['4'].metadata, 'num_planes': 2}
        with pytest.raises(RuntimeError, match='number of planes'):
            alignment.align_templates_multisession(MOUSE, [3, 4])
        cnmf_sessions.sessions['3'].mc_result = None
        with pytest.raises(RuntimeError, match='Motion correction'):
            alignment.align_templates_multisession(MOUSE, [3])

    def test_scalar_tag(self, cnmf_sessions):
        remaps = alignment.align_templates_multisession(MOUSE, [3, 4], tags='b', align_options=RIGID)
        assert len(remaps) == 1


# ---------- save_matched_thumbnails ---------- #

def test_save_matched_thumbnails(monkeypatch):
    sessions = FakeSessions.install(monkeypatch)
    for name in ['3', '4_b', '5']:
        sessions.add(name, save_roi_thumbnails=lambda cell_ids, n=name, **opts: [f'{n}_cell{c}.png' for c in cell_ids])
    res = alignment.tabularize_multisession_data(**multisession_inputs())
    paths = alignment.save_matched_thumbnails(res, [0, 4, 3], session_names=['3', '4_b'])
    assert paths == [('3_cell0.png', '4_b_cell5.png'), (None, None), (None, '4_b_cell2.png')]
    assert sessions.sessions['4_b'].selected_uuids == ['u4']
    with pytest.raises(ValueError, match='no session called'):
        alignment.save_matched_thumbnails(res, [0], session_names=['7'])
