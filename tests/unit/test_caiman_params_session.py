"""
Tests for SessionAnalysisParams in cmcode.caiman_params: construction (make_cnmf_params, defaults,
from_cnmf_params), changing params and finding the first analysis stage whose results must be invalidated,
and loading params saved with CNMF results (HDF5 files, mesmerize-core batch items).

Stage invalidation invariant: changing a param must invalidate the first stage whose results depend on it
(SessionAnalysis.update_params clears that stage and all later ones), and unchanged or irrelevant params
must not invalidate anything.
"""
import copy
from pathlib import Path
from typing import Any

from caiman.source_extraction.cnmf.params import CNMFParams
import pandas as pd
import pytest

from cmcode import caiman_params as cmp
from cmcode.caiman_params import AnalysisStage
from cmcode.util import paths

from tests.unit.caiman_params_helpers import METADATA, change, changed, diffs, save_cnmf_h5

# pixel size for 1.6x the reference zoom, chosen so that no scaled size is halfway between two integers
ZOOM_1_6 = {'um_per_pixel_x': 1.0825 / 1.6, 'um_per_pixel_y': 1.1394 / 1.6}

CAIMAN_GROUPS = list(CNMFParams.get_group_types())  # groups of CNMFParams, which are saved with CNMF results


def default_params() -> cmp.SessionAnalysisParams:
    """Current default params (seeded CNMF, Suite2p registration). Shared by the module, so don't modify it."""
    return cmp.SessionAnalysisParams.defaults(METADATA, ndim=2)


# A change to each group of params that isn't part of CNMFParams, and the first stage whose results depend on it
STAGE_PARAMS_CHANGES = [
    pytest.param({'conversion': {'channel': 1}}, AnalysisStage.CONVERT, id='conversion'),
    pytest.param({'suite2p_register': {'nimg_init': 100}}, AnalysisStage.MCORR, id='suite2p_register'),
    pytest.param({'mcorr_extra': {'indices_exclude_fringe': True}}, AnalysisStage.MCORR, id='mcorr_extra'),
    pytest.param({'transposition': {'add_to_mov': 10.}}, AnalysisStage.TRANSPOSE, id='transposition'),
    pytest.param({'cnmf_extra': {'seed_params': {'norm_medw': 11}}}, AnalysisStage.CNMF, id='cnmf_extra'),
    pytest.param({'cnmf_post': {'post_merge_dilation': 3}}, AnalysisStage.CNMF_POST, id='cnmf_post'),
    pytest.param({'dff': {'baseline_window': 100}}, AnalysisStage.DFF, id='dff'),
    pytest.param({'eval_extra': {'snr_type': 'normal'}}, AnalysisStage.EVAL, id='eval_extra'),
]

# Same for groups of CNMFParams
CAIMAN_GROUP_CHANGES = [
    pytest.param({'motion': {'max_shifts': (5, 5)}}, AnalysisStage.MCORR, id='motion'),
    pytest.param({'data': {'decay_time': 0.5}}, AnalysisStage.CNMF, id='data'),
    pytest.param({'init': {'K': 5}}, AnalysisStage.CNMF, id='init'),
    pytest.param({'merging': {'merge_thr': 0.5}}, AnalysisStage.CNMF, id='merging'),
    pytest.param({'quality': {'min_SNR': 4.}}, AnalysisStage.EVAL, id='quality'),
]


class TestMakeCnmfParams:
    def test_data_params(self):
        cnmf = cmp.make_cnmf_params({**METADATA, 'frame_rate': 30., 'um_per_pixel_x': 0.5, 'um_per_pixel_y': 0.6},
                                    ndim=2, downsample_factor=2)
        assert cnmf.data.fr == 15.
        assert cnmf.data.dxy == (0.5, 0.6)
        assert cnmf.data.fnames is None

    def test_tif_file(self):
        assert cmp.make_cnmf_params(METADATA, ndim=2, tif_file='plane0.tif').data.fnames == ['plane0.tif']

    def test_2d_motion(self):
        motion = cmp.make_cnmf_params({**METADATA, 'num_planes': 3}, ndim=2).motion
        assert (motion.strides, motion.overlaps, motion.max_shifts) == ((48, 48), (24, 24), (15, 15))
        assert motion.indices == (slice(None), slice(None))
        assert not motion.is3D
        assert motion.pw_rigid

    def test_3d_motion(self):
        """No overlap or shifts in z; the patch spans all planes"""
        motion = cmp.make_cnmf_params({**METADATA, 'num_planes': 3}, ndim=3).motion
        assert (motion.strides, motion.overlaps, motion.max_shifts) == ((48, 48, 3), (24, 24, 0), (15, 15, 0))
        assert motion.indices == (slice(None),) * 3
        assert motion.is3D

    def test_neuron_size(self):
        cnmf = cmp.make_cnmf_params(METADATA, ndim=2)
        assert (cnmf.init.gSig, cnmf.init.gSiz) == ([9, 9], [19, 19])

    def test_sizes_scale_with_zoom(self):
        cnmf = cmp.make_cnmf_params({**METADATA, **ZOOM_1_6}, ndim=2)
        assert cnmf.motion.max_shifts == (24, 24)
        assert cnmf.motion.max_deviation_rigid == 16
        assert cnmf.init.gSig == [15, 15]  # 9 * 1.6 = 14.4, rounded to odd
        assert cnmf.init.gSiz == [31, 31]

    @pytest.mark.parametrize('snr_type', ['normal', 'gamma'])
    def test_quality_params_for_snr_type(self, snr_type):
        quality = cmp.make_cnmf_params(METADATA, ndim=2, snr_type=snr_type).quality
        expected = cmp.quality_params[snr_type]
        assert (quality.min_SNR, quality.SNR_lowest, quality.rval_thr) == (
            expected['min_SNR'], expected['SNR_lowest'], expected['rval_thr'])

    def test_default_snr_type_is_gamma(self):
        assert cmp.make_cnmf_params(METADATA, ndim=2).quality.min_SNR == cmp.quality_params['gamma']['min_SNR']


class TestDefaults:
    def test_gamma_snr_by_default(self, default_params):
        assert default_params.eval_extra.snr_type == 'gamma'
        assert default_params.quality.min_SNR == cmp.quality_params['gamma']['min_SNR']

    def test_normal_snr(self):
        params = cmp.SessionAnalysisParams.defaults(METADATA, ndim=2, snr_type='normal')
        assert params.eval_extra.snr_type == 'normal'
        assert params.quality.min_SNR == cmp.quality_params['normal']['min_SNR']

    def test_suite2p_registration_with_int16(self, default_params):
        """Suite2p registration requires conversion to int16"""
        assert default_params.mcorr_extra.use_suite2p
        assert default_params.conversion.dtype == 'int16'

    def test_downsample_factor(self):
        params = cmp.SessionAnalysisParams.defaults(METADATA, ndim=2, downsample_factor=2)
        assert params.conversion.downsample_factor == 2
        assert params.data.fr == METADATA['frame_rate'] / 2

    def test_seeded_cnmf(self, default_params):
        assert default_params.cnmf_extra.seed_params.type == 'mean'

    def test_cnmf_params_for_running_match_fields(self, default_params):
        """read_cnmf_params is built from the same values (except settings for running without patches)"""
        assert diffs(default_params, default_params.read_cnmf_params(),
                     extra_params_to_exclude=['patch.rf', 'patch.only_init']) == []


class TestFromCnmfParams:
    def test_caiman_groups_from_cnmf_params(self):
        cnmf = CNMFParams(params_dict={'merging': {'merge_thr': 0.5}, 'motion': {'max_shifts': (5, 5)},
                                       'quality': {'min_SNR': 4.}})
        params = cmp.SessionAnalysisParams.from_cnmf_params(cnmf, mcorr_extra=cmp.McorrParamsExtra())
        assert (params.merging.merge_thr, params.motion.max_shifts, params.quality.min_SNR) == (0.5, (5, 5), 4.)
        assert params.read_cnmf_params().merging.merge_thr == 0.5

    def test_other_groups_default(self):
        params = cmp.SessionAnalysisParams.from_cnmf_params(CNMFParams())
        assert params.conversion == cmp.ConversionParams()
        assert params.suite2p_register == cmp.Suite2pRegistrationParams()
        assert params.mcorr_extra_raw == cmp.McorrParamsExtra()
        assert params.transposition == cmp.TranspositionParams()
        assert params.cnmf_extra == cmp.CNMFParamsExtra()
        assert params.cnmf_post == cmp.CNMFPostprocessParams()
        assert params.dff == cmp.DffParams()
        assert params.eval_extra == cmp.EvalParamsExtra()

    def test_given_groups_used(self):
        params = cmp.SessionAnalysisParams.from_cnmf_params(
            CNMFParams(), conversion=cmp.ConversionParams(channel=1), mcorr_extra=cmp.McorrParamsExtra(use_suite2p=True),
            dff=cmp.DffParams(auto_pctile=True))
        assert (params.conversion.channel, params.mcorr_extra.use_suite2p, params.dff.auto_pctile) == (1, True, True)

    def test_default_mcorr_extra_not_shared(self):
        rigid = cmp.SessionAnalysisParams.from_cnmf_params(CNMFParams(params_dict={'motion': {'pw_rigid': False}}))
        piecewise = cmp.SessionAnalysisParams.from_cnmf_params(CNMFParams(params_dict={'motion': {'pw_rigid': True}}))
        assert rigid.mcorr_extra.indices_exclude_fringe is True
        assert piecewise.mcorr_extra.indices_exclude_fringe is False


class TestFirstNonmatchingStage:
    def test_all_match(self, default_params):
        assert default_params.get_first_nonmatching_stage(copy.deepcopy(default_params), METADATA) == AnalysisStage.FINAL

    @pytest.mark.parametrize('changes, stage', STAGE_PARAMS_CHANGES + CAIMAN_GROUP_CHANGES)
    def test_changed_group(self, default_params, changes, stage):
        assert default_params.get_first_nonmatching_stage(changed(default_params, changes), METADATA) == stage

    def test_earliest_change(self, default_params):
        new = changed(default_params, {'dff': {'baseline_window': 100}, 'motion': {'max_shifts': (5, 5)}})
        assert default_params.get_first_nonmatching_stage(new, METADATA) == AnalysisStage.MCORR


class TestChangeParams:
    def test_returns_changed_copy(self, default_params):
        new, _ = change(default_params, {'conversion': {'channel': 1}, 'merging': {'merge_thr': 0.5}})
        assert (new.conversion.channel, new.merging.merge_thr) == (1, 0.5)
        assert (default_params.conversion.channel, default_params.merging.merge_thr) == (0, 0.8)

    def test_only_given_params_changed(self, default_params):
        new = changed(default_params, {'conversion': {'channel': 1}, 'merging': {'merge_thr': 0.5}})
        assert diffs(default_params, new) == ['conversion.channel', 'merging.merge_thr']

    @pytest.mark.parametrize('changes, stage', STAGE_PARAMS_CHANGES)
    def test_stage_to_invalidate(self, default_params, changes, stage):
        assert change(default_params, changes)[1] == stage

    @pytest.mark.parametrize('changes, stage', CAIMAN_GROUP_CHANGES)
    def test_stage_to_invalidate_for_caiman_groups(self, default_params, changes, stage):
        assert change(default_params, changes)[1] == stage

    def test_earliest_stage_invalidated(self, default_params):
        changes = {'eval_extra': {'snr_type': 'normal'}, 'transposition': {'add_to_mov': 10.}, 'dff': {'auto_pctile': True}}
        assert change(default_params, changes)[1] == AnalysisStage.TRANSPOSE

    def test_unchanged_value(self, default_params):
        assert change(default_params, {'conversion': {'channel': default_params.conversion.channel}})[1] is None

    def test_change_not_affecting_results(self, default_params):
        new, invalid = change(default_params, {'conversion': {'chunk_size': 10}})
        assert invalid is None
        assert new.conversion.chunk_size == 10

    def test_caiman_change_used_for_running(self, default_params):
        assert changed(default_params, {'merging': {'merge_thr': 0.5}}).read_cnmf_params().merging.merge_thr == 0.5

    def test_nested_change(self, default_params):
        new = changed(default_params, {'cnmf_extra': {'seed_params': {'norm_medw': 11}}})
        assert diffs(default_params, new) == ['cnmf_extra.seed_params.norm_medw']

    def test_indices_exclude_fringe_follows_motion_change(self, default_params):
        new = changed(default_params, {'motion': {'pw_rigid': False}})
        assert new.mcorr_extra.indices_exclude_fringe is True
        assert default_params.mcorr_extra.indices_exclude_fringe is False

    def test_changing_mcorr_extra_keeps_automatic_indices(self, default_params):
        """Changes apply to the stored mcorr_extra, so they don't fix the resolved indices_exclude_fringe"""
        new = changed(default_params, {'mcorr_extra': {'use_suite2p': False}})
        assert new.mcorr_extra_raw.indices_exclude_fringe is None
        assert changed(new, {'motion': {'pw_rigid': False}}).mcorr_extra.indices_exclude_fringe is True

    def test_unknown_group(self, default_params):
        with pytest.raises(RuntimeError, match='not_a_group'):
            change(default_params, {'not_a_group': {'x': 1}})

    def test_change_must_be_dict(self, default_params):
        with pytest.raises(TypeError):
            change(default_params, {'conversion': cmp.ConversionParams()})  # type: ignore  # intentionally wrong


@pytest.fixture(scope='module')
def no_suite2p(default_params) -> cmp.SessionAnalysisParams:
    """Params without Suite2p registration, converting to uint16. Shared by the module, so don't modify it."""
    return changed(changed(default_params, {'mcorr_extra': {'use_suite2p': False}}), {'conversion': {'dtype': 'uint16'}})


class TestSuite2pRequiresInt16:
    def test_turning_on_suite2p_sets_int16(self, no_suite2p):
        assert changed(no_suite2p, {'mcorr_extra': {'use_suite2p': True}}).conversion.dtype == 'int16'

    def test_turning_on_suite2p_with_int16(self, no_suite2p):
        new = changed(no_suite2p, {'mcorr_extra': {'use_suite2p': True}, 'conversion': {'dtype': 'int16'}})
        assert new.conversion.dtype == 'int16'

    def test_turning_on_suite2p_with_other_dtype(self, no_suite2p):
        with pytest.raises(ValueError, match='int16'):
            change(no_suite2p, {'mcorr_extra': {'use_suite2p': True}, 'conversion': {'dtype': 'float32'}})

    def test_changing_dtype_while_using_suite2p(self, default_params):
        with pytest.raises(ValueError, match='Suite2p'):
            change(default_params, {'conversion': {'dtype': 'float32'}})

    def test_changing_dtype_without_suite2p(self, no_suite2p):
        assert changed(no_suite2p, {'conversion': {'dtype': 'float32'}}).conversion.dtype == 'float32'

    def test_turning_off_suite2p_and_changing_dtype(self, default_params):
        new = changed(default_params, {'mcorr_extra': {'use_suite2p': False}, 'conversion': {'dtype': 'float32'}})
        assert (new.mcorr_extra.use_suite2p, new.conversion.dtype) == (False, 'float32')


class TestReadCnmfParams:
    def test_returns_copy(self, default_params):
        cnmf = default_params.read_cnmf_params()
        cnmf.change_params({'merging': {'merge_thr': 0.1}})
        assert default_params.read_cnmf_params().merging.merge_thr == default_params.merging.merge_thr

    def test_environment_specific_params_reset(self, default_params):
        cnmf = changed(default_params, {'patch': {'n_processes': 7}, 'online': {'init_batch': 50}}).read_cnmf_params()
        default = CNMFParams()
        assert cnmf.patch.n_processes == default.patch.n_processes
        assert cnmf.online.init_batch == default.online.init_batch

    def test_seeded_cnmf_runs_without_patches(self, default_params):
        cnmf = default_params.read_cnmf_params()
        assert (cnmf.patch.rf, cnmf.patch.only_init) == (None, False)

    def test_unseeded_cnmf_keeps_patch_settings(self, default_params):
        unseeded = changed(default_params, {'cnmf_extra': {'seed_params': {'type': 'none'}}, 'patch': {'only_init': False}})
        cnmf = unseeded.read_cnmf_params()
        assert (cnmf.patch.rf, cnmf.patch.only_init) == (60, False)


class TestCopyWithMesmerizeRunDifferences:
    def test_differences(self, default_params):
        """mesmerize-core runs CNMF without the crossplane merge and evaluates with normal SNR"""
        run_params = default_params.copy_with_mesmerize_run_differences()
        assert run_params.cnmf_post.crossplane_merge_thr is None
        assert run_params.eval_extra.snr_type == 'normal'
        assert diffs(default_params, run_params) == ['cnmf_post.crossplane_merge_thr', 'eval_extra.snr_type']

    def test_original_unchanged(self, default_params):
        default_params.copy_with_mesmerize_run_differences()
        assert (default_params.cnmf_post.crossplane_merge_thr, default_params.eval_extra.snr_type) == (0.6, 'gamma')


class TestLoadParamsFromCnmfH5:
    def test_load(self, default_params, tmp_path):
        saved = changed(default_params, {'merging': {'merge_thr': 0.5}, 'motion': {'max_shifts': (5, 5)}}).read_cnmf_params()
        loaded = cmp.load_params_from_cnmf_h5(save_cnmf_h5(tmp_path / 'cnmf.hdf5', saved))
        assert isinstance(loaded, CNMFParams)
        assert (loaded.merging.merge_thr, loaded.motion.max_shifts) == (0.5, (5, 5))

    def test_str_path(self, default_params, tmp_path):
        path = save_cnmf_h5(tmp_path / 'cnmf.hdf5', default_params.read_cnmf_params())
        assert isinstance(cmp.load_params_from_cnmf_h5(str(path)), CNMFParams)

    def test_movie_paths_cleared(self, default_params, tmp_path):
        """The movie the CNMF was run on may not exist on this machine"""
        saved = changed(default_params, {'data': {'fnames': [str(tmp_path / 'missing.tif')]}}).read_cnmf_params()
        loaded = cmp.load_params_from_cnmf_h5(save_cnmf_h5(tmp_path / 'cnmf.hdf5', saved))
        assert loaded.data.fnames is None

    def test_not_hdf5(self, tmp_path):
        path = tmp_path / 'cnmf.hdf5'
        path.write_text('not an HDF5 file')
        with pytest.raises(ValueError, match='not a valid HDF5'):
            cmp.load_params_from_cnmf_h5(path)

    def test_missing_file(self, tmp_path):
        """load_params_from_batch_item relies on FileNotFoundError to fall back to the batch table"""
        with pytest.raises(FileNotFoundError):
            cmp.load_params_from_cnmf_h5(tmp_path / 'missing.hdf5')


class TestChangeFromCnmfH5:
    def test_params_applied(self, default_params, tmp_path):
        run = changed(default_params, {'merging': {'merge_thr': 0.5}, 'motion': {'max_shifts': (5, 5)}})
        path = save_cnmf_h5(tmp_path / 'cnmf.hdf5', run.read_cnmf_params())
        new, _ = default_params.change_from_cnmf_h5_and_get_stage_to_invalidate(path, METADATA)
        assert (new.merging.merge_thr, new.motion.max_shifts) == (0.5, (5, 5))
        assert new.read_cnmf_params().merging.merge_thr == 0.5

    def test_other_groups_kept(self, default_params, tmp_path):
        """Only CNMFParams are saved in the HDF5 file, so the other groups stay as they were"""
        run = changed(default_params, {'conversion': {'channel': 1}, 'dff': {'auto_pctile': True}, 'merging': {'merge_thr': 0.5}})
        new, _ = default_params.change_from_cnmf_h5_and_get_stage_to_invalidate(
            save_cnmf_h5(tmp_path / 'cnmf.hdf5', run.read_cnmf_params()), METADATA)
        assert diffs(default_params, new, extra_params_to_exclude=CAIMAN_GROUPS) == []

    def test_stage_to_invalidate(self, default_params, tmp_path):
        run = changed(default_params, {'merging': {'merge_thr': 0.5}})
        _, invalid = default_params.change_from_cnmf_h5_and_get_stage_to_invalidate(
            save_cnmf_h5(tmp_path / 'cnmf.hdf5', run.read_cnmf_params()), METADATA)
        assert invalid == AnalysisStage.CNMF

    def test_same_params_match(self, default_params, tmp_path):
        path = save_cnmf_h5(tmp_path / 'cnmf.hdf5', default_params.read_cnmf_params())
        new, invalid = default_params.change_from_cnmf_h5_and_get_stage_to_invalidate(path, METADATA)
        assert invalid is None
        assert diffs(default_params, new) == []


def make_batch_item(batch_path: Path, uuid: str, main_params: dict[str, dict[str, Any]]) -> pd.Series:
    """Minimal mesmerize-core batch row: the batch path, the uuid and the CNMF params the run was given"""
    item = pd.Series({'uuid': uuid, 'params': {'main': main_params}})
    item.attrs['batch_path'] = batch_path
    return item


class TestLoadParamsFromBatchItem:
    UUID = '1234abcd'

    @pytest.fixture
    def item(self, tmp_path) -> pd.Series:
        return make_batch_item(tmp_path / 'batch.pickle', self.UUID, {'merging': {'merge_thr': 0.3}})

    @pytest.fixture
    def cnmf_path(self, tmp_path) -> Path:
        """Where mesmerize-core saves the CNMF results of the item"""
        output_dir = tmp_path / self.UUID
        output_dir.mkdir()
        return output_dir / f'{self.UUID}.hdf5'

    def test_params_json(self, default_params, item, cnmf_path):
        """The full params JSON saved next to the results is preferred"""
        changed(default_params, {'merging': {'merge_thr': 0.5}}).write_params(paths.params_file_for_result(cnmf_path))
        save_cnmf_h5(cnmf_path, changed(default_params, {'merging': {'merge_thr': 0.4}}).read_cnmf_params())
        loaded = cmp.load_params_from_batch_item(item)
        assert isinstance(loaded, cmp.SessionAnalysisParams)
        assert loaded.merging.merge_thr == 0.5

    def test_cnmf_h5(self, default_params, item, cnmf_path):
        save_cnmf_h5(cnmf_path, changed(default_params, {'merging': {'merge_thr': 0.4}}).read_cnmf_params())
        loaded = cmp.load_params_from_batch_item(item)
        assert isinstance(loaded, CNMFParams)
        assert loaded.merging.merge_thr == 0.4

    def test_batch_table(self, item):
        """If the run didn't save any results, use the params from the batch table"""
        loaded = cmp.load_params_from_batch_item(item)
        assert isinstance(loaded, CNMFParams)
        assert loaded.merging.merge_thr == 0.3
