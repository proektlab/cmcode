"""
Tests for the 3D session-matching classes in cmcode.alignment: KAPSettings, the SessionMappingData classes
(loading from faked sessions) and SessionMatcher / FootprintFlatteningMatcher matching logic, which runs on
lightweight fake session data (all sessions in the same space, so mapping between sessions is the identity).

Footprints are disks of radius 3 on a 30 x 30 plane at the positions in CELLS; centers of mass are in um
with 1 um per pixel.
"""
from collections.abc import Sequence
from dataclasses import FrozenInstanceError, dataclass, field
import logging
from types import SimpleNamespace
from typing import Any, Optional

import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from cmcode import alignment
from cmcode.util.scaled import ScaledDataFrame, make_um_df
from tests.helpers import translation_maps
from tests.unit.alignment_helpers import (CELLS, DIMS, MOUSE, FakeSessions, coms_um, disk, footprints_from_images)

# ---------- KAPSettings ---------- #

class TestKAPSettings:
    def test_defaults(self):
        settings = alignment.KAPSettings()
        assert (settings.algo, settings.thresh_type, settings.time_limit) == ('ils', 'anypair', 600)

    def test_time_limit_only_for_ils_and_memetic(self, caplog):
        with caplog.at_level(logging.WARNING):
            assert alignment.KAPSettings(algo='Am').time_limit is None
        assert 'time_limit only applies' in caplog.text
        assert alignment.KAPSettings(algo='memetic', time_limit=5).time_limit == 5


# ---------- SessionMappingData classes (sessions faked) ---------- #

# session '3': 3 cells on 2 planes; cell k is a disk of radius 2 + k in plane k % 2 at CELLS[k]
N_CELLS = 3
RADII = [2., 3., 4.]
PLANE_DEPTHS = np.array([0., -10.])


def cell_3d(k: int, offset=(0., 0.)) -> np.ndarray:
    planes = np.zeros((2,) + DIMS)
    planes[k % 2] = disk(DIMS, (CELLS[k][0] + offset[0], CELLS[k][1] + offset[1]), RADII[k])
    return planes


def footprints_3d(offset=(0., 0.)) -> sparse.csc_matrix:
    return sparse.csc_matrix(np.column_stack([np.concatenate([p.ravel(order='F') for p in cell_3d(k, offset)])
                                              for k in range(N_CELLS)]))


def disk_area(radius: float) -> int:
    return int(disk(DIMS, (15, 15), radius).sum())


@pytest.fixture
def sessions(monkeypatch) -> FakeSessions:
    fake = FakeSessions.install(monkeypatch)
    A3d = footprints_3d()
    xy = sparse.csc_matrix(A3d[:900] + A3d[900:])  # collapse the 2 planes (900 pixels each)
    fake.add(
        '3', plane_size=DIMS,
        cnmf_fit=SimpleNamespace(estimates=SimpleNamespace(A=A3d, idx_components=np.array([0, 2]),
                                                           SNR_comp=np.array([2., -1., 4.]))),
        get_coms_3d=lambda unit, realigned_from_mcorr: coms_um([CELLS[k] for k in range(N_CELLS)], plane=[0., -10., 0.]),
        get_xy_footprints=lambda normalize, realigned_from_mcorr: xy,
        get_footprints=lambda realigned_from_mcorr, cell_indexer: A3d if cell_indexer is None else A3d[:, cell_indexer],
        get_relative_depths=lambda: PLANE_DEPTHS,
    )
    return fake


def weighted(**kwargs) -> alignment.SessionMappingDataWithWeightedFootprints:
    args: dict[str, Any] = {'mouse_id': MOUSE, 'sess_name': '3', 'xy_mappings_to_others': {}, 'pixel_thr_method': 'max'}
    args.update(kwargs)
    return alignment.SessionMappingDataWithWeightedFootprints(**args)


class TestSessionMappingData:
    def test_loaded_fields(self, sessions):
        data = weighted()
        assert data.uuid == 'uuid-3'
        assert data.dims == DIMS and data.n_plane_pixels == 900
        assert data.scan_date == sessions.sessions['3'].scan_day
        np.testing.assert_array_equal(data.accepted, [0, 2])
        np.testing.assert_array_equal(data.session_cell_ids, [0, 1, 2])
        assert data.n_cells == 3
        np.testing.assert_array_equal(data.snr, [2., -1., 4.])
        # without a session z offset, Z is ignored
        np.testing.assert_array_equal(data.com.plane, 0)
        np.testing.assert_array_equal(data.com.y, [6., 6., 22.])

    def test_requested_uuid(self, sessions):
        data = weighted(req_uuid='other-run')
        assert data.uuid == 'other-run'
        assert sessions.sessions['3'].selected_uuids[0] == 'other-run'

    def test_session_z_offset(self, sessions):
        data = weighted(session_z_offset_um=5.)
        np.testing.assert_array_equal(data.com.plane, [5., -5., 5.])

    def test_cell_subset(self, sessions):
        data = weighted(cell_id_subset=np.array([2, 0]))
        np.testing.assert_array_equal(data.session_cell_ids, [2, 0])
        assert data.n_cells == 2
        np.testing.assert_array_equal(data.snr, [4., 2.])  # per included cell, like com and weights
        np.testing.assert_array_equal(data.com.y, [22., 6.])
        np.testing.assert_array_equal(data.weights, [disk_area(4.), disk_area(2.)])
        assert data.footprints.shape == (900, 2)

    @pytest.mark.parametrize('method, thr, expected', [('nrg', None, 0.9), ('max', None, 0.2), ('nrg', 0.5, 0.5)])
    def test_binarize_thr(self, sessions, method, thr, expected):
        assert weighted(pixel_thr_method=method, pixel_thr=thr).binarize_thr == expected

    def test_weights_are_pixel_counts(self, sessions):
        data = weighted()
        np.testing.assert_array_equal(data.weights, [disk_area(r) for r in RADII])
        assert data.footprint_dims == DIMS

    def test_snr_in_weights(self, sessions):
        data = weighted(include_snr_in_weights=True)
        np.testing.assert_array_equal(data.weights, [disk_area(2.) * 2, 0, disk_area(4.) * 4])  # negative SNR -> 0

    def test_snr_in_weights_with_subset(self, sessions):
        data = weighted(include_snr_in_weights=True, cell_id_subset=np.array([2, 0]))
        np.testing.assert_array_equal(data.weights, [disk_area(4.) * 4, disk_area(2.) * 2])

    def test_missing_results(self, sessions):
        est = sessions.sessions['3'].cnmf_fit.estimates
        est.idx_components = None
        with pytest.raises(RuntimeError, match='evaluation'):
            weighted()
        est.A = None
        with pytest.raises(RuntimeError, match='CNMF'):
            weighted()
        sessions.sessions['3'].cnmf_fit = None
        with pytest.raises(RuntimeError, match='CNMF not run'):
            weighted()

    def test_mapping_to_other_session(self, sessions):
        """Session '4' content is displaced by (2, -3), so mapped footprints and COMs move by (2, -3)"""
        to_4 = np.stack(translation_maps(DIMS, dy=-2, dx=3))
        data = weighted(xy_mappings_to_others={'4': to_4})
        mapped = data.get_flat_footprints_mapped_to_session('4', which_cells=np.array([1]))
        expected = disk(DIMS, (CELLS[1][0] + 2, CELLS[1][1] - 3), RADII[1]).ravel(order='F')
        np.testing.assert_array_equal(mapped.toarray()[:, 0] > 0, expected > 0)

        fps, coms = data.get_flat_footprints_and_coms_mapped_to_session(SimpleNamespace(sess_name='4'), np.array([0, 2]))  # type: ignore
        assert fps.shape == (900, 2)
        np.testing.assert_allclose(coms.y, [CELLS[0][0] + 2, CELLS[2][0] + 2], atol=0.05)
        np.testing.assert_allclose(coms.x, [CELLS[0][1] - 3, CELLS[2][1] - 3], atol=0.05)

        with pytest.raises(ValueError, match='No mapping'):
            data.get_flat_footprints_mapped_to_session('5')


class TestSessionMappingData3D:
    def make(self, **kwargs) -> alignment.SessionMappingDataWithWeighted3DFootprints:
        args: dict[str, Any] = {
            'mouse_id': MOUSE, 'sess_name': '3', 'xy_mappings_to_others': {}, 'pixel_thr_method': 'max',
            'session_z_offset_um': 5.}
        args.update(kwargs)
        return alignment.SessionMappingDataWithWeighted3DFootprints(**args)

    def test_3d_footprints(self, sessions):
        data = self.make()
        np.testing.assert_array_equal(data.depths, PLANE_DEPTHS + 5.)
        assert data.n_planes == 2
        assert data.footprints.shape == (1800, 3)
        assert data.footprint_dims == DIMS + (2,)
        assert (data.um_per_pixel_x, data.um_per_pixel_y) == (1.5, 2.0)

    def test_flat_footprints_option(self, sessions):
        data = self.make(match_using_3d_footprints=False)
        assert data.footprints.shape == (900, 3)
        assert data.footprint_dims == DIMS

    def test_planewise_mapping(self, sessions):
        """A planewise remap moves plane 0 by (2, -3) and plane 1 by (-1, 1); footprints are flattened afterwards"""
        x0, y0 = translation_maps(DIMS, dy=-2, dx=3)
        x1, y1 = translation_maps(DIMS, dy=1, dx=-1)
        remap = np.stack([np.hstack([x0, x1 + 30]), np.hstack([y0, y1])])
        data = self.make(xy_mappings_to_others={'4': remap})
        mapped = data.get_flat_footprints_mapped_to_session('4')
        assert mapped.shape == (900, 3)
        expected_0 = disk(DIMS, (CELLS[0][0] + 2, CELLS[0][1] - 3), RADII[0])  # cell 0 is in plane 0
        expected_1 = disk(DIMS, (CELLS[1][0] - 1, CELLS[1][1] + 1), RADII[1])  # cell 1 is in plane 1
        np.testing.assert_array_equal(mapped.toarray()[:, 0] > 0, expected_0.ravel(order='F') > 0)
        np.testing.assert_array_equal(mapped.toarray()[:, 1] > 0, expected_1.ravel(order='F') > 0)
        assert np.linalg.norm(mapped.toarray(), axis=0) == pytest.approx([1., 1., 1.])


# ---------- SessionMatcher / FootprintFlatteningMatcher with fake session data ---------- #

@dataclass
class FakeSessionData:
    """Duck-typed SessionMappingDataWithWeightedFootprints; mapping to other sessions is the identity"""
    sess_name: str
    xy_footprints: sparse.csc_matrix
    com: ScaledDataFrame
    weights: np.ndarray
    accepted: np.ndarray
    dims: tuple[int, int] = DIMS
    session_cell_ids: np.ndarray = field(init=False)

    def __post_init__(self):
        self.session_cell_ids = np.arange(self.xy_footprints.shape[1])

    @property
    def n_cells(self) -> int:
        return self.session_cell_ids.size

    @property
    def footprints(self) -> sparse.csc_matrix:
        return self.xy_footprints

    @property
    def footprint_dims(self) -> tuple[int, ...]:
        return self.dims

    def get_flat_footprints_and_coms_mapped_to_session(self, to_sess, which_cells):
        return sparse.csc_matrix(self.xy_footprints[:, which_cells]), self.com.iloc[which_cells]


def fake_session(name: str, cell_ids: Sequence[int], offsets: Optional[Sequence[tuple[float, float]]] = None,
                 weights: Optional[Sequence[float]] = None, accepted: Sequence[int] = (), blobs=False) -> FakeSessionData:
    offsets = offsets or [(0., 0.)] * len(cell_ids)
    centers = [(CELLS[c][0] + dy, CELLS[c][1] + dx) for c, (dy, dx) in zip(cell_ids, offsets)]
    if blobs:  # graded footprints, so that energy thresholding removes pixels
        y, x = np.indices(DIMS)
        images = [np.exp(-((y - cy) ** 2 + (x - cx) ** 2) / 8) * ((y - cy) ** 2 + (x - cx) ** 2 <= 16) for cy, cx in centers]
    else:
        images = [disk(DIMS, center, 3.) for center in centers]
    return FakeSessionData(
        sess_name=name, xy_footprints=footprints_from_images(*images), com=coms_um(centers),
        weights=np.array(weights if weights is not None else [29.] * len(cell_ids)), accepted=np.array(accepted, dtype=int))


@dataclass(kw_only=True)
class FakeMatcher(alignment.FootprintFlatteningMatcher):
    by_name: dict[str, FakeSessionData]
    received: dict[str, tuple] = field(default_factory=dict)        

    def construct_session_mapping_data(self, sess_name, remaps_to_others, session_z_offset_um):
        self.received[sess_name] = (remaps_to_others, session_z_offset_um)
        return self.by_name[sess_name]

def make_matcher(session_data: Sequence[FakeSessionData], daily_offsets_um: Optional[ScaledDataFrame] = None,
                 footprint_weight_method='mean', **kwargs) -> tuple[alignment.FootprintFlatteningMatcher, dict]:
    """FootprintFlatteningMatcher using the given fake data; also returns what construct_session_mapping_data received"""
    by_name = {data.sess_name: data for data in session_data}

    n = len(session_data)
    remaps = np.zeros((n, max(n - 1, 0), 2, 1, 1))
    for i in range(n):
        for k, j in enumerate([j for j in range(n) if j != i]):
            remaps[i, k] = 10 * i + j

    matcher = FakeMatcher(
        mouse_id=MOUSE, sess_names=list(by_name), xy_remaps=remaps, daily_offsets_um=daily_offsets_um,
        planewise_mappings=False, footprint_weight_method=footprint_weight_method,
        pixel_thr_method='max', by_name=by_name, **kwargs)

    return matcher, matcher.received


# session '3' has cells 0, 1, 2; '4' has 1, 3 (new), 0; '5' has 3, 4 (new), 2
def three_sessions(**kwargs) -> list[FakeSessionData]:
    return [fake_session('3', [0, 1, 2], accepted=[0, 1], **kwargs), fake_session('4', [1, 3, 0], accepted=[1], **kwargs),
            fake_session('5', [3, 4, 2], accepted=[0, 1, 2], **kwargs)]


def union_groups(matching_res: alignment.MatchingResults) -> dict[int, set[tuple[str, int]]]:
    """union id -> {(session, cell id in CELLS)} for the three_sessions layout"""
    layout = {'3': [0, 1, 2], '4': [1, 3, 0], '5': [3, 4, 2]}
    groups: dict[int, set[tuple[str, int]]] = {}
    for sess_name, matchings in zip(matching_res.sess_names, matching_res.matchings):
        for k, union_id in enumerate(matchings):
            groups.setdefault(int(union_id), set()).add((sess_name, layout[sess_name][k]))
    return groups


def cell_of_group(group: set[tuple[str, int]]) -> set[int]:
    return {cell for _, cell in group}


class TestSessionMatcherSetup:
    def test_session_data_and_remaps(self):
        # offsets are looked up by session name (as returned by load_offsets_for_sessions)
        offsets = make_um_df({'x': [0.] * 3, 'y': [0.] * 3, 'z': [1., 2., 3.]}, pixel_size=1., index=['3', '4', '5'])
        matcher, received = make_matcher(three_sessions(), daily_offsets_um=offsets)
        assert matcher.n_sessions == 3
        assert [d.sess_name for d in matcher.session_data] == ['3', '4', '5']
        assert matcher.dims == DIMS and matcher.n_plane_pixels == 900
        remaps, z_offset = received['4']
        assert {name: float(r[0, 0, 0]) for name, r in remaps.items()} == {'3': 10, '5': 12}
        assert z_offset == 2.

    def test_without_offsets(self):
        _, received = make_matcher(three_sessions())
        assert received['3'][1] is None

    def test_dims_must_match(self):
        data = three_sessions()
        data[1].dims = (30, 31)
        with pytest.raises(RuntimeError, match='dimensions'):
            make_matcher(data)

    def test_needs_sessions(self):
        with pytest.raises(ValueError, match='at least one session'):
            make_matcher([])

    @pytest.mark.parametrize('cls, kwargs', [
        (alignment.FootprintFlatteningMatcher, {'planewise_mappings': True, 'footprint_weight_method': 'mean'}),
        (alignment.FootprintInterpolatingMatcher, {}),
    ])
    def test_3d_methods_need_z_offsets(self, cls, kwargs):
        with pytest.raises(ValueError, match='session_z_offset_um is required'):
            cls(mouse_id=MOUSE, sess_names=['3'], xy_remaps=np.zeros((1, 0, 2, 1, 1)), **kwargs)


class TestFlatteningMap:
    def test_mean_weighting(self):
        """Footprints are summed with weights; COMs are the weighted mean"""
        s0 = fake_session('3', [4], weights=[1.])
        s1 = fake_session('4', [4], offsets=[(2., 0.)], weights=[3.])
        target = fake_session('5', [0])
        matcher, _ = make_matcher([s0, s1, target])
        index_map = {0: np.array([[0, 0]]), 1: np.array([[0, 0]])}
        A_union, com_union = matcher.map_footprints_and_coms_from_sessions(2, 1, index_map)
        np.testing.assert_allclose(A_union.toarray()[:, 0], s0.xy_footprints.toarray()[:, 0] + 3 * s1.xy_footprints.toarray()[:, 0])
        np.testing.assert_allclose(com_union, [[14. + 2 * 3 / 4, 14., 0.]])

    def test_max_weighting(self):
        """With the 'max' method only the session with the largest weight for the union cell sets its COM"""
        s0 = fake_session('3', [4], weights=[1.])
        s1 = fake_session('4', [4], offsets=[(2., 0.)], weights=[3.])
        matcher, _ = make_matcher([s0, s1, fake_session('5', [0])], footprint_weight_method='max')
        matcher.init_sequential_matching()
        matcher.max_weights_union = np.array([3.])
        _, com_union = matcher.map_footprints_and_coms_from_sessions(2, 1, {0: np.array([[0, 0]]), 1: np.array([[0, 0]])})
        np.testing.assert_allclose(com_union, [[16., 14., 0.]])

    def test_index_map_must_have_two_columns(self):
        matcher, _ = make_matcher(three_sessions())
        with pytest.raises(ValueError, match='2-column'):
            matcher.map_footprints_and_coms_from_sessions(0, 1, {1: np.array([[0, 0, 0]])})


class TestSequentialMatching:
    def test_matches_same_cells(self):
        matcher, _ = make_matcher(three_sessions())
        matching_res = matcher.do_sequential_matching()
        assert matching_res.n_cells_union == matcher.n_cells_union == 5
        assert matching_res.sess_names == ['3', '4', '5']
        assert matching_res.pairwise_match_costs is None  # only for KAP
        groups = union_groups(matching_res)
        assert sorted(map(sorted, map(cell_of_group, groups.values()))) == [[0], [1], [2], [3], [4]]
        assert sorted(len(g) for g in groups.values()) == [1, 2, 2, 2, 2]
        np.testing.assert_array_equal(matching_res.matchings[0], [0, 1, 2])  # first session defines the IDs
        np.testing.assert_array_equal(matching_res.matchings[1], [1, 3, 0])
        np.testing.assert_array_equal(matching_res.matchings[2], [3, 4, 2])

    def test_costs_and_counts(self):
        matcher, _ = make_matcher(three_sessions())
        matching_res = matcher.do_sequential_matching()
        assert np.isnan(matching_res.costs[0]).all()
        np.testing.assert_array_equal(matching_res.costs[1], [0, np.nan, 0])
        np.testing.assert_array_equal(matcher.n_matched, [2, 2, 2, 2, 1])
        # accepted: '3' cells 0, 1 -> union 0, 1; '4' cell 1 -> union 3; '5' all -> union 3, 4, 2
        np.testing.assert_array_equal(matcher.n_matched_and_accepted, [1, 1, 1, 2, 1])

    def test_max_weight_bookkeeping(self):
        data = three_sessions()
        data[1].weights = np.array([10., 20., 30.])
        matcher, _ = make_matcher(data, footprint_weight_method='max')
        matching_res = matcher.do_sequential_matching()
        np.testing.assert_array_equal(matcher.max_weights_union, [30., 29., 29., 29., 29.])
        np.testing.assert_array_equal(matching_res.matchings[2], [3, 4, 2])

    def test_unmatched_when_far_apart(self):
        matcher, _ = make_matcher([fake_session('3', [0]), fake_session('4', [0], offsets=[(0., 4.)])])
        assert matcher.do_sequential_matching().n_cells_union == 2

    def test_rerun_gives_same_result(self):
        matcher, _ = make_matcher(three_sessions())
        first = matcher.do_sequential_matching()
        second = matcher.do_sequential_matching()
        assert second.n_cells_union == first.n_cells_union
        for before, after in zip(first.matchings, second.matchings):
            np.testing.assert_array_equal(after, before)

    def test_rerun_does_not_change_earlier_results(self):
        """Matching state is reset with new arrays, so a returned result is not changed by later runs"""
        matcher, _ = make_matcher(three_sessions())
        first = matcher.do_sequential_matching()
        first_matchings = [m.copy() for m in first.matchings]
        matcher.do_sequential_matching()
        for before, after in zip(first_matchings, first.matchings):
            np.testing.assert_array_equal(after, before)

    def test_session_data_not_modified(self):
        """Matching state lives on the matcher and in the results, not in the session data"""
        data = three_sessions()
        matcher, _ = make_matcher(data)
        matcher.do_sequential_matching()
        for sess in data:
            assert not hasattr(sess, 'matchings') and not hasattr(sess, 'costs')
            np.testing.assert_array_equal(sess.session_cell_ids, np.arange(3))

    def test_results_are_frozen(self):
        matcher, _ = make_matcher(three_sessions())
        matching_res = matcher.do_sequential_matching()
        with pytest.raises(FrozenInstanceError):
            matching_res.n_cells_union = 0  # type: ignore


class TestKAssignmentMatching:
    def run(self, data, thresh_type='anypair', thresh_cost=0.5, **kwargs) -> alignment.MatchingResults:
        matcher, _ = make_matcher(data, thresh_cost=thresh_cost, **kwargs)
        return matcher.do_k_assignment_matching(alignment.KAPSettings(algo='Am', thresh_type=thresh_type, time_limit=None))

    @pytest.mark.parametrize('thresh_type', ['anypair', 'allpairs', 'mean'])
    def test_matches_same_cells(self, thresh_type):
        matching_res = self.run(three_sessions(), thresh_type=thresh_type)
        assert matching_res.n_cells_union == 5
        groups = union_groups(matching_res)
        assert sorted(sorted(cell_of_group(g)) for g in groups.values()) == [[0], [1], [2], [3], [4]]
        assert sorted(len(g) for g in groups.values()) == [1, 2, 2, 2, 2]

    def test_costs_and_pairwise_costs(self):
        matching_res = self.run(three_sessions())
        assert matching_res.pairwise_match_costs is not None and len(matching_res.pairwise_match_costs) == 5
        cell4_union_id = matching_res.matchings[2][1]
        assert matching_res.pairwise_match_costs[cell4_union_id] is None
        assert np.isnan(matching_res.costs[2][1])
        cell3_union_id = matching_res.matchings[1][1]
        pair_costs = matching_res.pairwise_match_costs[cell3_union_id]
        assert isinstance(pair_costs, pd.DataFrame)
        assert list(pair_costs.columns) == ['4', '5']
        np.testing.assert_allclose(pair_costs.to_numpy(), 0)
        assert matching_res.costs[1][1] == 0

    def test_anypair_splits_clique_above_threshold(self):
        """Cell 4 moved by 2 pixels (cost ~0.6) is grouped by the initial threshold of 1 but then split at 0.5"""
        data = [fake_session('3', [4]), fake_session('4', [4], offsets=[(0., 2.)])]
        matching_res = self.run(data, thresh_cost=0.5)
        assert matching_res.n_cells_union == 2
        assert matching_res.pairwise_match_costs == [None, None]
        matching_res = self.run(data, thresh_cost=0.7)
        assert matching_res.n_cells_union == 1

    def test_max_footprint_weighting_not_allowed(self):
        matcher, _ = make_matcher(three_sessions(), footprint_weight_method='max')
        with pytest.raises(RuntimeError, match="'max'"):
            matcher.do_k_assignment_matching(alignment.KAPSettings(algo='Am'))

    def test_needs_two_sessions(self):
        matcher, _ = make_matcher([fake_session('3', [0])])
        with pytest.raises(ValueError, match='at least 2'):
            matcher.do_k_assignment_matching(alignment.KAPSettings(algo='Am'))

    def test_unknown_thresh_type(self):
        matcher, _ = make_matcher(three_sessions())
        with pytest.raises(ValueError, match='thresh_type'):
            matcher.do_k_assignment_matching(alignment.KAPSettings(algo='Am', thresh_type='bogus'))  # type: ignore

    def test_session_footprints_not_modified(self):
        data = three_sessions(blobs=True)
        before = data[0].xy_footprints.toarray()
        matcher, _ = make_matcher(data, thresh_cost=0.5)
        matcher.pixel_thr_method = 'nrg'
        matcher.do_k_assignment_matching(alignment.KAPSettings(algo='Am', time_limit=None))
        np.testing.assert_array_equal(data[0].xy_footprints.toarray(), before)

    def test_max_weight_method_raises(self):
        with pytest.raises(RuntimeError, match='cannot be used'):
            self.run(three_sessions(), footprint_weight_method='max')
