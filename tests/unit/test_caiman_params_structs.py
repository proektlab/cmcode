"""
Tests for the param structs in cmcode.caiman_params that combine the params of several analysis stages
(ParamStruct and its subclasses): which groups of params belong to which stage, JSON serialization, comparison,
and migration of params saved by older versions.

Params are saved to JSON next to each result file (for that stage and all earlier ones), and a result is only
reloaded if the saved params match the current ones, so the round-trip tests check that saving and loading
gives params that compare equal to the originals.

SessionAnalysisParams-specific methods (construction, changing params, loading from CNMF results) are tested in
test_caiman_params_session.py; the per-stage param classes in test_caiman_params.py.
"""
import copy
from itertools import pairwise
import json
from pathlib import Path
import pickle
from typing import Any

from caiman.source_extraction.cnmf.params import CNMFParams
import numpy as np
import pytest

from cmcode import caiman_params as cmp
from cmcode.caiman_params import AnalysisStage
from cmcode.util.image import BorderSpec

from tests.unit.caiman_params_helpers import METADATA, changed, diffs

# fields moved from cnmf_extra to cnmf_post, with non-default values
MOVED_FIELDS: dict[str, Any] = {'crossplane_merge_thr': 0.3, 'post_merge_within_planes': True, 'post_merge_dilation': 2}


def default_params() -> cmp.SessionAnalysisParams:
    """Current default params (seeded CNMF, Suite2p registration). Shared by the module, so don't modify it."""
    return cmp.SessionAnalysisParams.defaults(METADATA, ndim=2)


def field_names(struct_type: type[cmp.ParamStruct]) -> set[str]:
    """Names of the param groups (as saved and compared, e.g. mcorr_extra rather than the field mcorr_extra_raw)"""
    return set(struct_type.group_names())


def saved_dict(params: cmp.ParamStruct, stage: AnalysisStage | None = None) -> dict[str, Any]:
    """The params as saved to JSON, loaded as a dict"""
    return json.loads(params.serialize_params(stage=stage))


def round_trip(params: cmp.SessionAnalysisParams, tmp_path: Path) -> cmp.SessionAnalysisParams:
    path = tmp_path / 'params.json'
    params.write_params(path)
    return cmp.SessionAnalysisParams.read_from_file(path)


# group of params -> stage that produces the first result depending on them
GROUP_STAGES = {
    'conversion': AnalysisStage.CONVERT,
    'motion': AnalysisStage.MCORR,
    'suite2p_register': AnalysisStage.MCORR,
    'mcorr_extra': AnalysisStage.MCORR,
    'transposition': AnalysisStage.TRANSPOSE,
    **dict.fromkeys(
        ['data', 'patch', 'preprocess', 'init', 'spatial', 'temporal', 'merging', 'online', 'ring_CNN', 'cnmf_extra'],
        AnalysisStage.CNMF),
    'cnmf_post': AnalysisStage.CNMF_POST,
    'dff': AnalysisStage.DFF,
    'quality': AnalysisStage.EVAL,
    'eval_extra': AnalysisStage.EVAL,
}


class TestStageGroups:
    def test_every_stage_has_structs(self):
        assert set(cmp.stage_only_params) == set(cmp.stage_cumulative_params) == set(AnalysisStage)

    @pytest.mark.parametrize('stage', list(AnalysisStage))
    def test_groups_of_stage(self, stage):
        expected = {group for group, group_stage in GROUP_STAGES.items() if group_stage == stage}
        assert field_names(cmp.stage_only_params[stage]) == expected

    @pytest.mark.parametrize('stage', list(AnalysisStage))
    def test_cumulative_groups(self, stage):
        expected = {group for group, group_stage in GROUP_STAGES.items() if group_stage <= stage}
        assert field_names(cmp.stage_cumulative_params[stage]) == expected

    def test_every_caiman_group_has_a_stage(self):
        assert set(CNMFParams.get_group_types()) <= GROUP_STAGES.keys()

    def test_session_params_have_all_groups(self):
        assert field_names(cmp.SessionAnalysisParams) == GROUP_STAGES.keys()

    def test_cumulative_structs_extend_previous_stage(self):
        """So params for a later stage can be saved and compared as params for an earlier stage"""
        for prev, curr in pairwise(AnalysisStage):
            assert issubclass(cmp.stage_cumulative_params[curr], cmp.stage_cumulative_params[prev])


class TestSerialization:
    def test_json_bytes(self, default_params):
        data = default_params.serialize_params()
        assert isinstance(data, bytes)
        assert set(json.loads(data)) == GROUP_STAGES.keys()

    def test_pretty(self, default_params):
        assert b'\n' in default_params.serialize_params(pretty=True)
        assert b'\n' not in default_params.serialize_params(pretty=False)

    @pytest.mark.parametrize('stage', list(AnalysisStage))
    def test_stage_saves_groups_up_to_stage(self, default_params, stage):
        assert set(saved_dict(default_params, stage)) == field_names(cmp.stage_cumulative_params[stage])

    def test_write_params(self, default_params, tmp_path):
        path = tmp_path / 'params.json'
        default_params.write_params(str(path), pretty=False)
        assert path.read_bytes() == default_params.serialize_params(pretty=False)

    def test_round_trip(self, default_params, tmp_path):
        loaded = round_trip(default_params, tmp_path)
        assert diffs(default_params, loaded) == []
        assert default_params.get_first_nonmatching_stage(loaded, METADATA) == AnalysisStage.FINAL

    def test_read_str_path(self, default_params, tmp_path):
        path = tmp_path / 'params.json'
        default_params.write_params(path)
        assert diffs(default_params, cmp.SessionAnalysisParams.read_from_file(str(path))) == []


@pytest.fixture(scope='module')
def nondefault(default_params) -> cmp.SessionAnalysisParams:
    """Params with non-default values of many types (tuples, slices, dicts, arrays, borders, None, nested params)"""
    return changed(default_params, {
        'conversion': {'crop': BorderSpec(left=1.5, top=2), 'odd_row_offset': -1, 'odd_row_ndead': [2, 3],
                       'dead_pix_mode': False, 'downsample_factor': 2},
        'motion': {'pw_rigid': False, 'max_shifts': (10, 12), 'indices': (slice(2, -2), slice(None))},
        'suite2p_register': {'block_size': (64, 64), 'smooth_sigma': 2.},
        'mcorr_extra': {'indices_exclude_fringe': False},
        'transposition': {'highpass_padlen': None, 'remove_bg_mean': True, 'bg_mean_scale': 0.5},
        'init': {'gSig': [4, 4], 'K': 7},
        'temporal': {'p': 2},
        'merging': {'merge_thr': 0.7},
        'cnmf_extra': {'seed_params': {
            'gSig': (5, 7), 'selem': np.ones((3, 3), dtype=bool), 'borders': [BorderSpec(right=3)],
            'use_cellpose': False, 'cellpose_params': {'normalize': {'percentile': [1., 99.]}, 'diameter': [10., 12.]}}},
        'cnmf_post': {'crossplane_merge_thr': None, 'post_merge_sigma_s': 0.5},
        'dff': {'baseline_window': None, 'auto_pctile': True},
        'quality': {'min_SNR': 3.},
        'eval_extra': {'snr_type': 'normal'},
    })


class TestNondefaultRoundTrip:
    def test_matches_after_round_trip(self, nondefault, tmp_path):
        loaded = round_trip(nondefault, tmp_path)
        assert diffs(nondefault, loaded) == []
        assert nondefault.get_first_nonmatching_stage(loaded, METADATA) == AnalysisStage.FINAL

    def test_saved_again_identically(self, nondefault, tmp_path):
        assert round_trip(nondefault, tmp_path).serialize_params() == nondefault.serialize_params()

    def test_types_restored(self, nondefault, tmp_path):
        loaded = round_trip(nondefault, tmp_path)
        assert loaded.conversion.crop == {'left': 2, 'right': 0, 'top': 2, 'bottom': 0}
        assert loaded.conversion.dead_pix_mode is False
        assert loaded.motion.indices == (slice(2, -2), slice(None))
        assert loaded.suite2p_register.block_size == (64, 64)
        seed = loaded.cnmf_extra.seed_params
        assert seed.selem.dtype == bool
        assert seed.borders == [{'left': 0, 'right': 3, 'top': 0, 'bottom': 0}]
        assert seed.cellpose_params.normalize == {'percentile': [1., 99.]}

    def test_automatic_indices_exclude_fringe_stays_automatic(self, default_params, tmp_path):
        loaded = round_trip(default_params, tmp_path)
        assert changed(loaded, {'motion': {'pw_rigid': False}}).mcorr_extra.indices_exclude_fringe is True

    def test_inf_and_nan(self, default_params, tmp_path):
        params = changed(default_params, {'transposition': {'add_to_mov': float('inf')},
                                'cnmf_post': {'post_merge_sigma_s': float('nan')},
                                'quality': {'min_SNR': float('inf')}})
        loaded = round_trip(params, tmp_path)
        assert loaded.transposition.add_to_mov == float('inf')
        assert np.isnan(loaded.cnmf_post.post_merge_sigma_s)
        assert diffs(params, loaded) == []


class TestParamsFiles:
    @pytest.mark.parametrize('stage', list(AnalysisStage)[1:])
    def test_file_for_stage_matches(self, default_params, tmp_path, stage):
        path = tmp_path / 'params.json'
        default_params.write_params(path, stage=stage)
        assert default_params.does_params_file_match(path, METADATA, stage=stage)

    def test_full_file_matches(self, default_params, tmp_path):
        path = tmp_path / 'params.json'
        default_params.write_params(path)
        assert default_params.does_params_file_match(path, METADATA)

    @pytest.mark.parametrize('changes, stage, expected', [
        ({'conversion': {'channel': 1}}, AnalysisStage.CONVERT, 'conversion.channel'),
        ({'conversion': {'channel': 1}}, AnalysisStage.EVAL, 'conversion.channel'),
        ({'motion': {'max_shifts': (5, 5)}}, AnalysisStage.MCORR, 'motion.max_shifts'),
        ({'merging': {'merge_thr': 0.5}}, AnalysisStage.CNMF, 'merging.merge_thr'),
        ({'cnmf_extra': {'seed_params': {'norm_medw': 11}}}, AnalysisStage.CNMF, 'cnmf_extra.seed_params.norm_medw'),
        ({'dff': {'auto_pctile': True}}, None, 'dff.auto_pctile'),
    ])
    def test_mismatch_detected(self, default_params, tmp_path, changes, stage, expected):
        path = tmp_path / 'params.json'
        default_params.write_params(path, stage=stage)
        new = changed(default_params, changes)
        assert not new.does_params_file_match(path, METADATA, stage=stage)
        assert list(new.get_differing_params_from_file(path, METADATA, stage=stage)) == [expected]

    def test_later_stage_file_checked_for_earlier_stage(self, default_params, tmp_path):
        """E.g. the params saved with CNMF results (EVAL stage) are checked for the CNMF_POST stage"""
        path = tmp_path / 'params.json'
        default_params.write_params(path, stage=AnalysisStage.EVAL)
        assert default_params.does_params_file_match(path, METADATA, stage=AnalysisStage.CNMF_POST)
        later_change = changed(default_params, {'dff': {'baseline_window': 100}})
        assert later_change.does_params_file_match(path, METADATA, stage=AnalysisStage.CNMF_POST)

    def test_missing_file(self, default_params, tmp_path):
        """Callers rely on FileNotFoundError to tell that no params were saved for a result"""
        with pytest.raises(FileNotFoundError):
            default_params.does_params_file_match(tmp_path / 'missing.json', METADATA, stage=AnalysisStage.CONVERT)

    def test_eval_stage_file_read_as_session_params(self, default_params, tmp_path):
        """The params saved with CNMF results (EVAL stage) are also loaded as full SessionAnalysisParams"""
        path = tmp_path / 'params.json'
        default_params.write_params(path, stage=AnalysisStage.EVAL)
        assert diffs(default_params, cmp.SessionAnalysisParams.read_from_file(path)) == []

    def test_old_file_without_newer_groups(self, default_params, tmp_path):
        """Groups added later get their defaults (which reproduce the behavior from before they were added)"""
        old = saved_dict(default_params)
        del old['suite2p_register'], old['dff']
        path = tmp_path / 'params.json'
        path.write_text(json.dumps(old))
        loaded = cmp.SessionAnalysisParams.read_from_file(path)
        assert loaded.suite2p_register == cmp.Suite2pRegistrationParams()
        assert loaded.dff == cmp.DffParams()


class TestDifferingParams:
    def test_copy_matches(self, default_params):
        assert diffs(default_params, copy.deepcopy(default_params)) == []
        assert default_params.do_params_match(copy.deepcopy(default_params), METADATA)

    def test_flattened_names(self, default_params):
        new = changed(default_params, {'merging': {'merge_thr': 0.5}, 'conversion': {'channel': 1},
                             'cnmf_extra': {'seed_params': {'cellpose_params': {'diameter': 9.}}}})
        assert diffs(default_params, new) == ['cnmf_extra.seed_params.cellpose_params.diameter', 'conversion.channel',
                                    'merging.merge_thr']
        assert not default_params.do_params_match(new, METADATA)

    @pytest.mark.parametrize('group, param, value', [
        ('data', 'fnames', ['other.tif']), ('patch', 'n_processes', 7), ('spatial', 'n_pixels_per_process', 100),
        ('online', 'init_batch', 50)])
    def test_environment_specific_params_ignored(self, default_params, group, param, value):
        new = changed(default_params, {group: {param: value}})
        assert diffs(default_params, new) == []
        assert diffs(default_params, new, params_to_exclude=()) == [f'{group}.{param}']

    def test_extra_params_to_exclude(self, default_params):
        new = changed(default_params, {'merging': {'merge_thr': 0.5}, 'init': {'K': 5}, 'patch': {'n_processes': 7}})
        assert diffs(default_params, new, extra_params_to_exclude=['merging.merge_thr']) == ['init.K']
        assert diffs(default_params, new, extra_params_to_exclude=['merging', 'init']) == []

    def test_quality_params_compared(self, default_params):
        new = changed(default_params, {'quality': {'min_SNR': 5.}})
        assert diffs(default_params, new) == ['quality.min_SNR']

    @pytest.mark.parametrize('param, value', [('rf', 30), ('only_init', False)])
    def test_patch_settings_ignored_for_seeded_cnmf(self, default_params, param, value):
        """Seeded CNMF runs without patches (see read_cnmf_params)"""
        assert diffs(default_params, changed(default_params, {'patch': {param: value}})) == []

    def test_patch_settings_compared_for_unseeded_cnmf(self, default_params):
        unseeded = changed(default_params, {'cnmf_extra': {'seed_params': {'type': 'none'}}})
        assert diffs(unseeded, changed(unseeded, {'patch': {'rf': 30}})) == ['patch.rf']

    def test_patch_settings_compared_if_only_one_seeded(self, default_params):
        unseeded = changed(default_params, {'cnmf_extra': {'seed_params': {'type': 'none'}}, 'patch': {'rf': 30}})
        assert 'patch.rf' in diffs(default_params, unseeded)

    def test_stage_includes_earlier_stages(self, default_params):
        new = changed(default_params, {'conversion': {'channel': 1}, 'merging': {'merge_thr': 0.5}, 'dff': {'auto_pctile': True}})
        assert diffs(default_params, new, stage=AnalysisStage.MCORR) == ['conversion.channel']
        assert diffs(default_params, new, stage=AnalysisStage.CNMF) == ['conversion.channel', 'merging.merge_thr']

    def test_ignore_prereq_stages(self, default_params):
        new = changed(default_params, {'conversion': {'channel': 1}, 'merging': {'merge_thr': 0.5}})
        assert diffs(default_params, new, stage=AnalysisStage.CNMF, ignore_prereq_stages=True) == ['merging.merge_thr']
        assert diffs(default_params, new, stage=AnalysisStage.MCORR, ignore_prereq_stages=True) == []

    def test_compare_with_cnmf_params(self, default_params):
        """With a plain CNMFParams (e.g. loaded from a CNMF result), only the CaImAn groups are compared"""
        unseeded = changed(default_params, {'cnmf_extra': {'seed_params': {'type': 'none'}}})
        cnmf = changed(unseeded, {'conversion': {'channel': 1}, 'merging': {'merge_thr': 0.5}}).read_cnmf_params()
        assert diffs(unseeded, cnmf) == ['merging.merge_thr']

    def test_missing_groups_only_listed_on_request(self, default_params):
        mcorr_only = cmp.UpToMcorrParamStruct.model_validate_json(default_params.serialize_params(stage=AnalysisStage.MCORR))
        assert diffs(default_params, mcorr_only) == []
        assert 'dff' in diffs(default_params, mcorr_only, include_different_toplevel=True)


def without_cnmf_post_kwargs(params: cmp.SessionAnalysisParams) -> dict[str, Any]:
    """Constructor kwargs for (a copy of) params, without cnmf_post and with cnmf_extra carrying the moved fields"""
    params = copy.deepcopy(params)  # don't share the (mutable) CaImAn groups with the original
    kwargs = {name: getattr(params, field) for name, field in cmp.SessionAnalysisParams.group_names().items()
              if name != 'cnmf_post'}
    kwargs['cnmf_extra'] = cmp.CNMFParamsExtra(seed_params=params.cnmf_extra.seed_params, **MOVED_FIELDS)
    return kwargs


class TestMovedCnmfExtraFields:
    """crossplane_merge_thr, post_merge_within_planes and post_merge_dilation moved from cnmf_extra to cnmf_post"""

    def test_old_file(self, default_params):
        old = saved_dict(default_params)
        del old['cnmf_post']
        old['cnmf_extra'].update(MOVED_FIELDS)
        loaded = cmp.SessionAnalysisParams.model_validate_json(json.dumps(old))
        assert loaded.cnmf_post == cmp.CNMFPostprocessParams(**MOVED_FIELDS)
        assert diffs(default_params, loaded, stage=AnalysisStage.CNMF) == []

    def test_merged_into_existing_cnmf_post(self, default_params):
        old = saved_dict(default_params)
        old['cnmf_post'] = {'post_merge_sigma_s': 2.}
        old['cnmf_extra'].update(MOVED_FIELDS)
        loaded = cmp.SessionAnalysisParams.model_validate_json(json.dumps(old))
        assert loaded.cnmf_post == cmp.CNMFPostprocessParams(post_merge_sigma_s=2., **MOVED_FIELDS)

    def test_conflicting_values(self, default_params):
        both = saved_dict(default_params)  # cnmf_post already has crossplane_merge_thr
        both['cnmf_extra']['crossplane_merge_thr'] = 0.3
        with pytest.raises(ValueError, match='Conflicting'):
            cmp.SessionAnalysisParams.model_validate_json(json.dumps(both))

    def test_cnmf_stage_file(self, default_params):
        """Before CNMF_POST there's no cnmf_post group, so the fields are just dropped"""
        old = saved_dict(default_params, AnalysisStage.CNMF)
        old['cnmf_extra'].update(MOVED_FIELDS)
        loaded = cmp.UpToCNMFParamStruct.model_validate_json(json.dumps(old))
        assert diffs(default_params, loaded, stage=AnalysisStage.CNMF) == []

    def test_dict_overrides_cnmf_post_object(self, default_params):
        data: dict[str, Any] = {**saved_dict(default_params), 'cnmf_post': cmp.CNMFPostprocessParams(post_merge_sigma_s=2.)}
        data['cnmf_extra'].update(MOVED_FIELDS)
        loaded = cmp.SessionAnalysisParams.model_validate(data)
        assert loaded.cnmf_post == cmp.CNMFPostprocessParams(post_merge_sigma_s=2., **MOVED_FIELDS)

    def test_old_cnmf_extra_object(self, default_params):
        params = cmp.SessionAnalysisParams(**without_cnmf_post_kwargs(default_params))
        assert params.cnmf_post == cmp.CNMFPostprocessParams(**MOVED_FIELDS)

    def test_cnmf_post_object_not_overridden_by_old_cnmf_extra_object(self, default_params):
        kwargs = without_cnmf_post_kwargs(default_params)
        params = cmp.SessionAnalysisParams(**kwargs, cnmf_post=cmp.CNMFPostprocessParams(post_merge_dilation=5))
        assert params.cnmf_post == cmp.CNMFPostprocessParams(post_merge_dilation=5)

    def test_old_pickle(self, default_params):
        """Simulates unpickling a SessionAnalysisParams saved before cnmf_post existed"""
        old = copy.deepcopy(default_params)
        del old.__dict__['cnmf_post']
        old.__dict__['cnmf_extra'] = cmp.CNMFParamsExtra(seed_params=default_params.cnmf_extra.seed_params, **MOVED_FIELDS)
        loaded = pickle.loads(pickle.dumps(old))
        assert loaded.cnmf_post == cmp.CNMFPostprocessParams(**MOVED_FIELDS)


class TestPickle:
    def test_round_trip(self, default_params):
        assert diffs(default_params, pickle.loads(pickle.dumps(default_params))) == []

    def test_unpickled_params_can_be_changed(self, default_params):
        """The internal CNMFParams survives pickling, and the automatic indices_exclude_fringe stays automatic"""
        loaded = pickle.loads(pickle.dumps(default_params))
        new = changed(loaded, {'merging': {'merge_thr': 0.5}, 'motion': {'pw_rigid': False}})
        assert new.read_cnmf_params().merging.merge_thr == 0.5
        assert new.mcorr_extra.indices_exclude_fringe is True

    def test_from_before_mcorr_extra_raw(self, default_params):
        """Pickles from when the mcorr_extra field was called mcorr_extra"""
        state = copy.deepcopy(default_params.__getstate__())
        state['__dict__']['mcorr_extra'] = state['__dict__'].pop('mcorr_extra_raw')
        state['__pydantic_fields_set__'] = set(state['__pydantic_fields_set__']) - {'mcorr_extra_raw'} | {'mcorr_extra'}
        loaded = cmp.SessionAnalysisParams.__new__(cmp.SessionAnalysisParams)
        loaded.__setstate__(state)
        assert loaded.mcorr_extra_raw.indices_exclude_fringe is None
        assert 'mcorr_extra_raw' in loaded.model_fields_set
        assert diffs(default_params, loaded) == []
