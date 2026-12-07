"""
Tests for the per-stage param classes (StageParams subclasses), AnalysisStage and the helper functions in
cmcode.caiman_params.

The structs that combine the params of several stages are tested in test_caiman_params_structs.py
(stage membership, serialization, comparison, migration of old saved params) and test_caiman_params_session.py
(SessionAnalysisParams construction and changes, loading params saved with CNMF results).

get_differing_params decides whether a saved result can be reused with the current params, so the tests for it
check both directions: params that affect the result must be reported, and params that don't (with the given
settings) must be ignored so results aren't recomputed needlessly.
"""
from dataclasses import FrozenInstanceError
from datetime import datetime
import json
import os
from pathlib import Path
from typing import Any

from caiman.source_extraction.cnmf.params import MotionParams
import numpy as np
import pytest
from pydantic import ValidationError, computed_field
from pydantic.dataclasses import dataclass

from cmcode import caiman_params as cmp
from cmcode.util.image import BorderSpec

from tests.unit.caiman_params_helpers import diffs

BIDIRECTIONAL: dict[str, Any] = {'scanning_mode': 'bidirectional'}
UNIDIRECTIONAL: dict[str, Any] = {'scanning_mode': 'unidirectional'}


class TestRoundToOdd:
    @pytest.mark.parametrize('x, expected', [(9, 9), (9.4, 9), (9.9, 9), (10.1, 11), (2.9, 3), (0.2, 1), (17., 17)])
    def test_rounds_to_nearest_odd_int(self, x, expected):
        result = cmp.round_to_odd(x)
        assert result == expected
        assert isinstance(result, int)

    @pytest.mark.parametrize('x, expected', [(2, 3), (4, 5)])
    def even_int_rounds_up(self, x, expected):
        result = cmp.round_to_odd(x)
        assert result == expected
        assert isinstance(result, int)

    def test_array_rounded_elementwise(self):
        result = cmp.round_to_odd(np.array([[2.9, 9.4], [10.1, 11.]]))
        np.testing.assert_array_equal(result, [[3, 9], [11, 11]])
        assert np.issubdtype(result.dtype, np.integer)


class TestGetDxyAndScale:
    def test_reference_pixel_size_if_not_in_metadata(self):
        """Older metadata doesn't have the pixel size; assume the reference magnification (1.2x)"""
        dxy, scale = cmp.get_dxy_and_scale({})
        assert dxy == (1.0825, 1.1394)
        assert scale == 1

    def test_pixel_size_from_metadata(self):
        dxy, _ = cmp.get_dxy_and_scale({'um_per_pixel_x': 0.5, 'um_per_pixel_y': 0.6})
        assert dxy == (0.5, 0.6)

    def test_scale_is_mean_of_x_and_y_zoom(self):
        """Half-size pixels in x only: zoom is 2 in x and 1 in y"""
        _, scale = cmp.get_dxy_and_scale({'um_per_pixel_x': 1.0825 / 2, 'um_per_pixel_y': 1.1394})
        assert scale == pytest.approx(1.5)


class TestValidationHelpers:
    def test_list_from_ndarray(self):
        result = cmp.list_from_ndarray(np.array([[1, 2], [3, 4]]))
        assert result == [[1, 2], [3, 4]]
        assert isinstance(result, list)

    @pytest.mark.parametrize('obj', [[1, 2], (1, 2), 5, None, 'abc'])
    def test_list_from_ndarray_passes_other_objects_through(self, obj):
        assert cmp.list_from_ndarray(obj) is obj

    def test_border_from_spec_rounds_up(self):
        border = cmp.border_from_spec(BorderSpec(left=1.2, right=0, top=2.5, bottom=3))
        assert border == {'left': 2, 'right': 0, 'top': 3, 'bottom': 3}

    def test_border_from_spec_passes_dict_through(self):
        border = {'left': 1, 'right': 2, 'top': 3, 'bottom': 4}
        assert cmp.border_from_spec(border) is border

    def test_crop_accepts_border_spec(self):
        crop = cmp.ConversionParams(crop=BorderSpec(left=1.2, top=2.5)).crop  # type: ignore  # converted by validator
        assert crop == {'left': 2, 'right': 0, 'top': 3, 'bottom': 0}

    def test_seed_borders_accept_border_specs(self):
        seed = cmp.SeedParams(borders=[BorderSpec(left=0.5), BorderSpec(bottom=2)])  # type: ignore  # converted by validator
        assert seed.borders == [{'left': 1, 'right': 0, 'top': 0, 'bottom': 0},
                                {'left': 0, 'right': 0, 'top': 0, 'bottom': 2}]

    def test_seed_gSig_array_stored_as_list(self):
        """So that it can be saved to JSON"""
        gSig = cmp.SeedParams(gSig=np.array([5, 7])).gSig  # type: ignore  # converted by validator
        assert gSig == [5, 7]
        assert isinstance(gSig, list)


class TestStageParamsBasics:
    def test_unknown_param_rejected(self):
        with pytest.raises(ValidationError):
            cmp.ConversionParams(not_a_param=1)  # type: ignore  # intentionally wrong

    def test_values_validated(self):
        with pytest.raises(ValidationError):
            cmp.TranspositionParams(bg_filter_size=1)  # must be > 1

    def test_immutable(self):
        conv = cmp.ConversionParams()
        with pytest.raises(FrozenInstanceError):
            conv.channel = 1  # type: ignore  # intentionally wrong

    def test_params_and_input_params(self):
        """params() lists the params that can be read (and are saved); input_params() those that can be passed in"""
        assert cmp.McorrParamsExtra.params() == {'indices_exclude_fringe', 'use_suite2p'}
        assert cmp.McorrParamsExtra.input_params() == {'indices_exclude_fringe', 'use_suite2p', '_indices_are_adjusted'}

    def test_moved_cnmf_extra_fields_are_input_only(self):
        """Fields that moved to CNMFPostprocessParams are still accepted (for old pickles) but not saved"""
        assert cmp.CNMFParamsExtra.params() == {'seed_params'}
        moved = {'crossplane_merge_thr', 'post_merge_within_planes', 'post_merge_dilation'}
        assert moved <= cmp.CNMFParamsExtra.input_params()

    def test_matches(self):
        assert cmp.DffParams().matches(cmp.DffParams(), BIDIRECTIONAL)
        assert not cmp.DffParams().matches(cmp.DffParams(baseline_window=100), BIDIRECTIONAL)

    def test_nested_params_differences_are_prefixed(self):
        first = cmp.CNMFParamsExtra(seed_params=cmp.SeedParams(type='mean', use_cellpose=True))
        second = first.replace(seed_params={'norm_medw': 11, 'cellpose_params': {'diameter': 12.}})
        assert diffs(first, second) == ['seed_params.cellpose_params.diameter', 'seed_params.norm_medw']


@dataclass(kw_only=True, frozen=True)
class _ParamsWithComputedField(cmp.StageParams):
    """StageParams subclass with a purely computed field (none of the real ones have one)"""
    x: int = 1

    @computed_field
    @property
    def double_x(self) -> int:
        return 2 * self.x


class TestReplace:
    def test_returns_modified_copy(self):
        orig = cmp.ConversionParams(channel=0, downsample_factor=2)
        new = orig.replace(channel=1)
        assert (new.channel, new.downsample_factor) == (1, 2)
        assert orig.channel == 0

    def test_replacement_validated(self):
        assert isinstance(cmp.TranspositionParams().replace(highpass_cutoff=1).highpass_cutoff, float)
        with pytest.raises(ValidationError):
            cmp.TranspositionParams().replace(bg_filter_size=1)

    def test_unknown_key(self):
        with pytest.raises(KeyError, match='unknown'):
            cmp.ConversionParams().replace(not_a_param=1)

    def test_computed_key(self):
        with pytest.raises(KeyError, match='computed'):
            _ParamsWithComputedField().replace(double_x=4)

    def test_dict_for_nested_params_changes_only_given_subparams(self):
        seed = cmp.SeedParams(cellpose_params=cmp.CellposeParams(diameter=10.))
        new = seed.replace(cellpose_params={'min_size': 3})
        assert (new.cellpose_params.diameter, new.cellpose_params.min_size) == (10., 3)

    def test_object_for_nested_params_replaces_all_subparams(self):
        seed = cmp.SeedParams(cellpose_params=cmp.CellposeParams(diameter=10.))
        new = seed.replace(cellpose_params=cmp.CellposeParams(min_size=3))
        assert new.cellpose_params == cmp.CellposeParams(min_size=3)

    def test_recurses_through_two_levels(self):
        extra = cmp.CNMFParamsExtra(seed_params=cmp.SeedParams(type='mean', norm_medw=25))
        new = extra.replace(seed_params={'cellpose_params': {'diameter': 12.}})
        assert new.seed_params.cellpose_params.diameter == 12.
        assert (new.seed_params.type, new.seed_params.norm_medw) == ('mean', 25)

    def test_mcorr_extra_outside_struct(self):
        """replace works on a McorrParamsExtra that isn't part of a struct, and an explicit value is used as is"""
        new = cmp.McorrParamsExtra().replace(indices_exclude_fringe=True)
        struct = cmp.McorrParamStruct(motion=MotionParams(pw_rigid=True), mcorr_extra=new)
        assert struct.mcorr_extra.indices_exclude_fringe is True


class TestConversionDifferingParams:
    ZERO_CORRECTION = (pytest.param({'odd_row_offset': 0}, id='offset'),
                       pytest.param({'odd_row_ndead': [0, 0]}, id='ndead'))

    @pytest.mark.parametrize('zero', ZERO_CORRECTION)
    def test_unidirectional_none_same_as_zero(self, zero):
        """With unidirectional scanning, an unset offset or ndead means no correction"""
        assert diffs(cmp.ConversionParams(), cmp.ConversionParams(**zero), UNIDIRECTIONAL) == []

    @pytest.mark.parametrize('zero', ZERO_CORRECTION)
    def test_bidirectional_none_differs_from_zero(self, zero):
        """With bidirectional scanning, an unset offset or ndead is estimated from the data"""
        assert diffs(cmp.ConversionParams(), cmp.ConversionParams(**zero), BIDIRECTIONAL) == list(zero)

    @pytest.mark.parametrize('zero', ZERO_CORRECTION)
    def test_forced_estimation_none_differs_from_zero(self, zero):
        forced = cmp.ConversionParams(force_estim_ndead_offset=True)
        assert diffs(forced, forced.replace(**zero), UNIDIRECTIONAL) == list(zero)

    def test_ndead_compared_by_max(self):
        """Only the largest number of dead pixels over files matters"""
        ndead_1_3 = cmp.ConversionParams(odd_row_ndead=[1, 3])
        assert diffs(ndead_1_3, cmp.ConversionParams(odd_row_ndead=[3, 0])) == []
        assert diffs(ndead_1_3, cmp.ConversionParams(odd_row_ndead=[1, 2])) == ['odd_row_ndead']

    @pytest.mark.parametrize('kwargs', [{'chunk_size': 10}, {'force_estim_ndead_offset': True}])
    def test_settings_not_affecting_output_ignored(self, kwargs):
        conv = cmp.ConversionParams(odd_row_offset=2, odd_row_ndead=[1])
        assert diffs(conv, conv.replace(**kwargs)) == []

    @pytest.mark.parametrize('kwargs', [{'interp': False}, {'dead_pix_mode': 'min'}])
    def test_dead_pixel_settings_ignored_without_correction(self, kwargs):
        assert diffs(cmp.ConversionParams(), cmp.ConversionParams(**kwargs), UNIDIRECTIONAL) == []

    @pytest.mark.parametrize('kwargs', [{'interp': False}, {'dead_pix_mode': 'min'}])
    def test_dead_pixel_settings_compared_with_correction(self, kwargs):
        conv = cmp.ConversionParams(odd_row_offset=2, odd_row_ndead=[1])
        assert diffs(conv, conv.replace(**kwargs), UNIDIRECTIONAL) == list(kwargs)

    @pytest.mark.parametrize('kwargs', [
        {'channel': 1}, {'downsample_factor': 2}, {'keep_3d': True}, {'dtype': 'int16'},
        {'crop': {'left': 1, 'right': 0, 'top': 0, 'bottom': 0}}])
    def test_output_settings_compared(self, kwargs):
        assert diffs(cmp.ConversionParams(), cmp.ConversionParams(**kwargs)) == list(kwargs)

    def test_ignore(self):
        conv = cmp.ConversionParams()
        assert diffs(conv, conv.replace(channel=1, odd_row_offset=2), ignore=['channel', 'odd_row_offset']) == []


class TestTranspositionDifferingParams:
    def test_filter_order_ignored_without_highpass(self):
        assert diffs(cmp.TranspositionParams(), cmp.TranspositionParams(highpass_order=2)) == []

    def test_filter_order_compared_with_highpass(self):
        highpass = cmp.TranspositionParams(highpass_cutoff=0.01)
        assert diffs(highpass, highpass.replace(highpass_order=2)) == ['highpass_order']

    def test_filter_padding_ignored_without_highpass(self):
        no_filter = cmp.TranspositionParams()
        assert diffs(no_filter, no_filter.replace(highpass_padtype='even', highpass_padlen=2000)) == []

    def test_filter_padding_compared_with_highpass(self):
        highpass = cmp.TranspositionParams(highpass_cutoff=0.01)
        assert (diffs(highpass, highpass.replace(highpass_padtype='even', highpass_padlen=2000))
                == ['highpass_padlen', 'highpass_padtype'])

    def test_background_settings_ignored_without_background_removal(self):
        no_removal = cmp.TranspositionParams()
        assert diffs(no_removal, no_removal.replace(bg_filter_size=10, bg_mean_scale=0.5)) == []

    def test_background_settings_compared_with_background_removal(self):
        removal = cmp.TranspositionParams(remove_bg_mean=True)
        assert diffs(removal, removal.replace(bg_filter_size=10, bg_mean_scale=0.5)) == ['bg_filter_size', 'bg_mean_scale']

    @pytest.mark.parametrize('kwargs', [{'highpass_cutoff': 0.01}, {'add_to_mov': 10.}, {'blur_kernel_size': 3},
                                        {'remove_bg_mean': True}])
    def test_output_settings_compared(self, kwargs):
        assert diffs(cmp.TranspositionParams(), cmp.TranspositionParams(**kwargs)) == list(kwargs)


class TestDffDifferingParams:
    def test_fixed_percentile_ignored_with_auto_percentile(self):
        auto = cmp.DffParams(auto_pctile=True)
        assert diffs(auto, auto.replace(baseline_pctile=20.)) == []

    def test_fixed_percentile_compared_without_auto_percentile(self):
        assert diffs(cmp.DffParams(), cmp.DffParams(baseline_pctile=20.)) == ['baseline_pctile']


class TestSeedDifferingParams:
    def test_nothing_compared_without_seed(self):
        """type 'none' means no seed is used, so the other seed params don't matter"""
        assert diffs(cmp.SeedParams(type='none', gSig=5), cmp.SeedParams(type='none', gSig=9, use_cellpose=True)) == []

    def test_seed_vs_no_seed(self):
        assert 'type' in diffs(cmp.SeedParams(type='none'), cmp.SeedParams(type='mean'))

    def test_caiman_mask_params_ignored_with_cellpose(self):
        cellpose = cmp.SeedParams(type='mean', use_cellpose=True)
        other = cellpose.replace(gSig=9, blur_type='box', blur_gSig_multiple=0.5, min_area_size=1, min_hole_size=1,
                                 expand_method='dilation', selem=np.ones((5, 5)))
        assert diffs(cellpose, other) == []

    def test_cellpose_params_compared_with_cellpose(self):
        cellpose = cmp.SeedParams(type='mean', use_cellpose=True)
        assert diffs(cellpose, cellpose.replace(cellpose_params={'diameter': 12.})) == ['cellpose_params.diameter']

    def test_cellpose_params_ignored_without_cellpose(self):
        no_cellpose = cmp.SeedParams(type='mean')
        assert diffs(no_cellpose, no_cellpose.replace(cellpose_params={'diameter': 12.})) == []

    @pytest.mark.parametrize('gSig1, gSig2', [(5, [5]), (5, (5,)), ([5, 7], (5, 7)), ([5, 7], np.array([5, 7]))])
    def test_equivalent_gSig(self, gSig1, gSig2):
        """Any sequence type works, and 1-element sequences are the same as scalars"""
        assert diffs(cmp.SeedParams(type='mean', gSig=gSig1), cmp.SeedParams(type='mean', gSig=gSig2)) == []

    @pytest.mark.parametrize('gSig1, gSig2', [(5, 7), (5, [5, 7]), (5, None)])
    def test_different_gSig(self, gSig1, gSig2):
        assert diffs(cmp.SeedParams(type='mean', gSig=gSig1), cmp.SeedParams(type='mean', gSig=gSig2)) == ['gSig']

    def test_selem_compared_by_value(self):
        seed = cmp.SeedParams(type='mean', selem=np.ones((3, 3)))
        assert diffs(seed, seed.replace(selem=np.ones((3, 3)))) == []
        assert diffs(seed, seed.replace(selem=np.eye(3))) == ['selem']


class TestSeedParamsHelpers:
    def test_to_proj_for_seed_params(self):
        seed = cmp.SeedParams(type='mean', norm_medw=25, blur_size=3, borders=[{'left': 1, 'right': 0, 'top': 0, 'bottom': 0}],
                              gSig=9, use_cellpose=True)
        proj = seed.to_proj_for_seed_params()
        assert type(proj) is cmp.ProjForSeedParams
        assert proj == cmp.ProjForSeedParams(
            type='mean', norm_medw=25, blur_size=3, borders=[{'left': 1, 'right': 0, 'top': 0, 'bottom': 0}])

    def test_to_caiman_mask_extract_args(self):
        seed = cmp.SeedParams(type='mean', gSig=9, blur_type='box', min_area_size=10, selem=np.ones((5, 5)))
        args = seed.to_caiman_mask_extract_args(default_gSig=7)
        assert type(args) is cmp.CaimanMaskExtractArgs
        assert (args.gSig, args.blur_type, args.min_area_size) == (9, 'box', 10)
        np.testing.assert_array_equal(args.selem, np.ones((5, 5)))

    def test_mask_extract_args_default_gSig(self):
        """gSig=None means use the CNMF gSig, which the caller passes as default_gSig"""
        assert cmp.SeedParams(gSig=None).to_caiman_mask_extract_args(default_gSig=7).gSig == 7


class TestDefaultSeedParams:
    def test_reference_magnification(self):
        seed = cmp.SeedParams.default({})
        assert (seed.type, seed.norm_medw, seed.gSig) == ('mean', 25, [5, 7, 9])
        assert seed.use_cellpose
        assert (seed.cellpose_params.diameter, seed.cellpose_params.flow_threshold) == (None, None)

    def test_without_cellpose(self):
        assert not cmp.SeedParams.default({}, use_cellpose=False).use_cellpose

    def test_gSig_scaled_rounded_to_odd_and_deduplicated(self):
        """With 2x larger pixels, gSig [5, 7, 9] scales to [2.5, 3.5, 4.5], which rounds to [3, 3, 5]"""
        seed = cmp.SeedParams.default({'um_per_pixel_x': 1.0825 * 2, 'um_per_pixel_y': 1.1394 * 2})
        assert seed.gSig == [3, 5]


def make_seed_file(directory: Path, name: str, modified: datetime | None = None) -> Path:
    """Create an empty seed file with the given modification time"""
    path = directory / name
    path.touch()
    if modified is not None:
        timestamp = modified.timestamp()
        os.utime(path, (timestamp, timestamp))
    return path


class TestProjectionAndSeedNames:
    def test_projection_name_plain(self):
        assert cmp.SeedParams(type='mean').get_projection_name() == 'mean'

    def test_projection_name_with_blur_and_medw(self):
        assert cmp.SeedParams(type='max', blur_size=3, norm_medw=25).get_projection_name() == 'max_blur_3_medw_25'

    def test_projection_name_ignores_seed_extraction_params(self):
        """Only projection params are encoded; gSig etc. only affect identifying neurons"""
        assert cmp.SeedParams(type='mean', gSig=9, blur_gSig_multiple=2.).get_projection_name() == 'mean'

    @pytest.mark.parametrize('kwargs, expected', [
        ({'gSig': 5}, 'Ain_caiman_from_mean_gSig_5'),
        ({'gSig': [5, 7]}, 'Ain_caiman_from_mean_gSig_5,7'),
        ({'gSig': None}, 'Ain_caiman_from_mean'),
        ({'gSig': 5, 'blur_gSig_multiple': 1.5}, 'Ain_caiman_from_mean_gSig_5_blurmult_1.50'),
        ({'gSig': 5, 'use_cellpose': True}, 'Ain_caiman_from_mean_cellpose'),
        ({'gSig': 5, 'norm_medw': 25, 'blur_size': 3}, 'Ain_caiman_from_mean_blur_3_medw_25_gSig_5'),
    ], ids=['int_gSig', 'list_gSig', 'no_gSig', 'blurmult', 'cellpose', 'with_projection_params'])
    def test_spatial_seed_name(self, kwargs, expected):
        assert cmp.SeedParams(type='mean', **kwargs).get_spatial_seed_name() == expected


class TestInferSeedParamsFromPath:
    def test_all_encoded_params(self, tmp_path):
        path = make_seed_file(tmp_path, 'Ain_caiman_from_mean_blur_3_medw_25_gSig_5,7_blurmult_0.50.npy')
        seed = cmp.SeedParams.infer_from_seed_path(path)
        assert (seed.type, seed.blur_size, seed.norm_medw, seed.blur_gSig_multiple) == ('mean', 3, 25, 0.5)
        assert seed.gSig is not None and list(np.atleast_1d(seed.gSig)) == [5, 7]

    def test_params_not_in_name_are_defaults(self, tmp_path):
        seed = cmp.SeedParams.infer_from_seed_path(make_seed_file(tmp_path, 'Ain_caiman_from_max.npy'))
        assert (seed.type, seed.norm_medw, seed.blur_size, seed.blur_gSig_multiple) == ('max', None, 1, None)
        assert not seed.use_cellpose

    def test_str_path(self, tmp_path):
        seed = cmp.SeedParams.infer_from_seed_path(str(make_seed_file(tmp_path, 'Ain_caiman_from_max.npy')))
        assert seed.type == 'max'

    def test_single_gSig(self, tmp_path):
        seed = cmp.SeedParams.infer_from_seed_path(make_seed_file(tmp_path, 'Ain_caiman_from_mean_gSig_5.npy'))
        assert diffs(seed, seed.replace(gSig=5)) == []

    @pytest.mark.parametrize('modified, blur_type', [(datetime(2025, 4, 30, 12), 'box'),
                                                     (datetime(2025, 5, 1, 12), 'gaussian')])
    def test_blur_type_from_modification_date(self, tmp_path, modified, blur_type):
        """The blur type wasn't saved in the name; the default changed from box to gaussian on 2025-05-01"""
        path = make_seed_file(tmp_path, 'Ain_caiman_from_mean.npy', modified=modified)
        assert cmp.SeedParams.infer_from_seed_path(path).blur_type == blur_type

    def test_wrong_name(self, tmp_path):
        with pytest.raises(RuntimeError, match='expected format'):
            cmp.SeedParams.infer_from_seed_path(make_seed_file(tmp_path, 'projection_for_seed.npy'))

    def test_gSig_not_in_name_means_cnmf_gSig(self, tmp_path):
        seed = cmp.SeedParams.infer_from_seed_path(make_seed_file(tmp_path, 'Ain_caiman_from_mean_medw_25.npy'))
        assert seed.gSig is None

    def test_infer_from_cellpose_file_raises(self, tmp_path):
        """Inferring params from cellpose seed file is not supported"""
        path = make_seed_file(tmp_path, 'Ain_caiman_from_mean_cellpose.npy')
        with pytest.raises(NotImplementedError, match='not supported with cellpose'):
            cmp.SeedParams.infer_from_seed_path(path)

    @pytest.mark.parametrize('seed', [
        pytest.param(cmp.SeedParams(type='mean', gSig=[5, 7]), id='gSig_list'),
        pytest.param(cmp.SeedParams(type='max', norm_medw=25, blur_size=3, gSig=9, blur_gSig_multiple=0.5), id='all'),
    ])
    def test_inverts_get_spatial_seed_name(self, tmp_path, seed: cmp.SeedParams):
        """Decoding the name made by caiman_analysis.get_spatial_seed_name gives back the same params"""
        path = make_seed_file(tmp_path, seed.get_spatial_seed_name() + '.npy')
        assert diffs(cmp.SeedParams.infer_from_seed_path(path), seed) == []


class TestCellposeParams:
    def test_constructor_and_eval_params(self):
        """The params are split between the CellposeModel constructor and its eval method"""
        cellpose = cmp.CellposeParams(diameter=12.)
        constructor, eval_params = cellpose.get_constructor_params(), cellpose.get_eval_params()
        assert constructor == {'pretrained_model': 'cpsam', 'diam_mean': None}
        assert eval_params['diameter'] == 12.
        assert constructor.keys() | eval_params.keys() == cellpose.params()
        assert not constructor.keys() & eval_params.keys()


def mcorr_struct(pw_rigid: bool, **extra_kwargs) -> cmp.McorrParamStruct:
    return cmp.McorrParamStruct(motion=MotionParams(pw_rigid=pw_rigid), mcorr_extra=cmp.McorrParamsExtra(**extra_kwargs))


class TestIndicesExcludeFringe:
    @pytest.mark.parametrize('pw_rigid', [True, False])
    def test_default_only_for_rigid(self, pw_rigid):
        assert mcorr_struct(pw_rigid).mcorr_extra.indices_exclude_fringe is (not pw_rigid)

    @pytest.mark.parametrize('pw_rigid', [True, False])
    def test_explicit_value_used(self, pw_rigid):
        assert mcorr_struct(pw_rigid, indices_exclude_fringe=pw_rigid).mcorr_extra.indices_exclude_fringe is pw_rigid

    def test_unresolved_outside_struct(self):
        assert cmp.McorrParamsExtra().indices_exclude_fringe is None

    def test_stored_value_kept(self):
        struct = mcorr_struct(pw_rigid=False)
        assert struct.mcorr_extra_raw.indices_exclude_fringe is None
        assert struct.mcorr_extra.indices_exclude_fringe is True

    def test_resolved_after_assignment(self):
        struct = mcorr_struct(pw_rigid=False)
        struct.mcorr_extra = cmp.McorrParamsExtra(use_suite2p=True)
        assert struct.mcorr_extra_raw == cmp.McorrParamsExtra(use_suite2p=True)
        assert struct.mcorr_extra.indices_exclude_fringe is True

    def test_saved_as_given(self):
        """Saving the computed value would turn the default into a fixed setting when the params are loaded"""
        saved = json.loads(mcorr_struct(pw_rigid=False).serialize_params())
        assert saved['mcorr_extra'] == {'indices_exclude_fringe': None, 'use_suite2p': False}

    def test_compared_by_effective_value(self):
        default = mcorr_struct(pw_rigid=True).mcorr_extra
        assert diffs(default, mcorr_struct(pw_rigid=True, indices_exclude_fringe=False).mcorr_extra) == []
        assert (diffs(default, mcorr_struct(pw_rigid=True, indices_exclude_fringe=True).mcorr_extra)
                == ['indices_exclude_fringe'])

    def test_structs_compared_by_effective_value(self):
        assert diffs(mcorr_struct(pw_rigid=True), mcorr_struct(pw_rigid=True, indices_exclude_fringe=False)) == []
        assert diffs(mcorr_struct(pw_rigid=True), mcorr_struct(pw_rigid=False)) == [
            'mcorr_extra.indices_exclude_fringe', 'motion.pw_rigid']

    def test_from_pickle_with_reference(self):
        """Pickles from when indices_exclude_fringe was computed through a reference to the McorrParamStruct"""
        extra = cmp.McorrParamsExtra.__new__(cmp.McorrParamsExtra)
        extra.__setstate__({'_mcorr_params': mcorr_struct(pw_rigid=True), '_indices_exclude_fringe': True,
                            '_indices_are_adjusted': False, 'use_suite2p': True})
        assert extra == cmp.McorrParamsExtra(indices_exclude_fringe=True, use_suite2p=True)
        assert '_mcorr_params' not in vars(extra)

    def test_deprecated_indices_are_adjusted_accepted_but_not_saved(self):
        struct = mcorr_struct(pw_rigid=True, _indices_are_adjusted=True)
        assert '_indices_are_adjusted' not in json.loads(struct.serialize_params())['mcorr_extra']


class TestAnalysisStage:
    def test_pipeline_order(self):
        S = cmp.AnalysisStage
        assert S.START == 0
        assert S.START < S.CONVERT < S.MCORR < S.TRANSPOSE < S.CNMF < S.CNMF_POST < S.DFF < S.EVAL < S.FINAL

    def test_readable_names(self):
        assert cmp.AnalysisStage.MCORR.name == 'motion correction'
        assert cmp.AnalysisStage.TRANSPOSE.name == 'transposition/plane concatenation'
        assert len({stage.name for stage in cmp.AnalysisStage}) == len(cmp.AnalysisStage)

    def test_lookup_by_identifier(self):
        assert cmp.AnalysisStage['MCORR'] is cmp.AnalysisStage.MCORR
