"""
Tests for cmcode.cnmf_ext: EstimatesExt (wrapper around CaImAn's Estimates with extra fields and
curation-aware component indices), CNMFExt (CNMF that saves/loads those extra fields) and the cached loader.

Estimates objects are built by hand from tiny synthetic data (3 components on a 6x8 plane).
Saving/loading uses CaImAn's real HDF5 functions in tmp_path.
"""
import logging
from pathlib import Path
from typing import Any, Optional

from caiman import components_evaluation
from caiman.source_extraction.cnmf import cnmf
from caiman.source_extraction.cnmf.estimates import Estimates
from caiman.source_extraction.cnmf.params import CNMFParams
from caiman.utils.utils import save_dict_to_hdf5
import numpy as np
import pytest
from scipy import sparse

from cmcode import alignment, caiman_params as cmp, cnmf_ext
from cmcode.cnmf_ext import CNMFExt, EstimatesExt
from cmcode.util import paths
from tests.conftest import FootprintBuilder

DIMS = (6, 8)
N_PIX = DIMS[0] * DIMS[1]
T = 60


def present[X](x: Optional[X]) -> X:
    """Assert that an Estimates field is set (and tell the type checker)"""
    assert x is not None
    return x


def rect(ys: slice, xs: slice) -> np.ndarray:
    img = np.zeros(DIMS)
    img[ys, xs] = 1.
    return img


@pytest.fixture
def base_est(make_footprints: FootprintBuilder) -> Estimates:
    """
    CaImAn Estimates with 3 components: 0 and 1 are neighbors with nearly identical activity (so they can be merged),
    2 is separate. Has A, b, f, C, YrA (= R), S and dims.
    """
    rng = np.random.default_rng(0)
    A = make_footprints(rect(slice(0, 3), slice(0, 3)), rect(slice(0, 3), slice(3, 6)), rect(slice(3, 6), slice(4, 8)))
    spikes = (rng.random((3, T)) < 0.1).astype(float)
    C = np.stack([np.convolve(s, 0.8 ** np.arange(20))[:T] for s in spikes])
    C[1] = 0.9 * C[0]
    YrA = 0.05 * rng.normal(size=(3, T))
    est = Estimates(A=A, b=np.ones((N_PIX, 1)), C=C, f=np.full((1, T), 2.), R=YrA, dims=DIMS)
    est.YrA = YrA
    est.S = spikes
    return est


@pytest.fixture
def ext(base_est: Estimates) -> EstimatesExt:
    return EstimatesExt(base_est)


def data_params(fr: float, decay_time: float) -> CNMFParams:
    params = CNMFParams()
    params.change_params({'data': {'fr': fr, 'decay_time': decay_time}})
    return params


def quality_params(**quality: Any) -> CNMFParams:
    """CNMFParams with the given quality params (CNN off and simple thresholds by default)"""
    params = CNMFParams()
    params.change_params({'quality': {
        'use_cnn': False, 'min_SNR': 2., 'SNR_lowest': 0.5, 'rval_thr': 0.8, 'rval_lowest': -1.,
        'min_cnn_thr': 0.9, 'cnn_lowest': 0.1, **quality}})
    return params


def make_reg_results(matched1: list[int], unmatched1: list[int],
                     components_used: Optional[np.ndarray] = None) -> alignment.RegisterROIsResults:
    A = sparse.csc_matrix(np.ones((N_PIX, 1)))
    return alignment.RegisterROIsResults(
        matched1=matched1, unmatched1=unmatched1, matched2=list(range(len(matched1))), unmatched2=[],
        performance={'recall': 0.5}, costs=np.full(len(matched1), 0.25), A1=A, A2=A,
        components_used=components_used)


# ----------------------------------------------------------------------------------------- EstimatesExt basics

class TestDelegation:
    def test_reads_base_fields(self, ext: EstimatesExt, base_est: Estimates):
        assert ext.A is base_est.A
        assert ext.YrA is base_est.YrA
        assert ext.dims == DIMS

    def test_writes_base_fields(self, ext: EstimatesExt, base_est: Estimates):
        new_C = np.zeros((3, T))
        ext.C = new_C
        assert base_est.C is new_C
        ext.some_new_field = 5
        assert vars(base_est)['some_new_field'] == 5

    def test_extension_fields_stay_on_wrapper(self, ext: EstimatesExt, base_est: Estimates):
        ext.accepted_list = np.array([1])
        ext.snr_type = 'gamma'
        assert not hasattr(base_est, 'accepted_list')
        assert not hasattr(base_est, 'snr_type')
        np.testing.assert_array_equal(ext.accepted_list, [1])

    def test_defaults(self, ext: EstimatesExt):
        assert ext.accepted_list.size == 0 and ext.accepted_list.dtype.kind == 'i'
        assert ext.rejected_list.size == 0 and ext.rejected_list.dtype.kind == 'i'
        assert ext.snr_type == 'normal'
        assert ext.structural_reg_res is None
        assert ext.F_dff_denoised is None
        assert ext.snr_gamma_vals is None
        assert ext.crossplane_merge_thr_used is None
        assert ext.have_post_merged_within_planes is False
        assert ext.dilation_used == 0
        assert ext.sigma_used == 0.

    def test_copies_extension_fields_found_on_base(self, base_est: Estimates):
        """Older saves stored the extra fields directly on Estimates"""
        for name, val in {'accepted_list': np.array([2]), 'snr_type': 'gamma', 'dilation_used': 1}.items():
            setattr(base_est, name, val)
        ext = EstimatesExt(base_est)
        np.testing.assert_array_equal(ext.accepted_list, [2])
        assert ext.snr_type == 'gamma'
        assert ext.dilation_used == 1


class TestComponentIndices:
    def test_none_before_evaluation(self, ext: EstimatesExt):
        assert ext.idx_components is None
        assert ext.idx_components_bad is None

    def test_manual_curation_overrides_evaluation(self, ext: EstimatesExt, base_est: Estimates):
        base_est.idx_components = np.array([0, 1])
        base_est.idx_components_bad = np.array([2, 3])
        ext.accepted_list = np.array([2])
        ext.rejected_list = np.array([1])
        np.testing.assert_array_equal(ext.idx_components, [0, 2])
        np.testing.assert_array_equal(ext.idx_components_bad, [1, 3])
        # evaluation results are untouched
        np.testing.assert_array_equal(ext.idx_components_eval, [0, 1])
        np.testing.assert_array_equal(ext.idx_components_bad_eval, [2, 3])

    def test_combined_indices_are_read_only(self, ext: EstimatesExt):
        with pytest.raises(NotImplementedError):
            ext.idx_components = np.array([0])
        with pytest.raises(NotImplementedError):
            ext.idx_components_bad = np.array([0])

    def test_eval_setters_write_base(self, ext: EstimatesExt, base_est: Estimates):
        ext.idx_components_eval = np.array([1])
        ext.idx_components_bad_eval = np.array([0, 2])
        np.testing.assert_array_equal(base_est.idx_components, [1])
        np.testing.assert_array_equal(base_est.idx_components_bad, [0, 2])


class TestStructuralRegistration:
    def test_none_without_registration(self, ext: EstimatesExt):
        assert ext.structural_reg_idx_used is None
        assert ext.idx_components_marked is None
        assert ext.idx_components_unmarked is None

    def test_all_components_used_by_default(self, ext: EstimatesExt):
        ext.structural_reg_res = make_reg_results(matched1=[2], unmatched1=[0, 1])
        np.testing.assert_array_equal(ext.structural_reg_idx_used, [0, 1, 2])
        np.testing.assert_array_equal(ext.idx_components_marked, [2])
        np.testing.assert_array_equal(ext.idx_components_unmarked, [0, 1])

    def test_matches_index_into_components_used(self, ext: EstimatesExt):
        """matched1/unmatched1 are indices into the subset of components that was registered"""
        ext.structural_reg_res = make_reg_results(matched1=[1], unmatched1=[0], components_used=np.array([0, 2]))
        np.testing.assert_array_equal(ext.idx_components_marked, [2])
        np.testing.assert_array_equal(ext.idx_components_unmarked, [0])


class TestMetrics:
    def test_snr_comp_follows_snr_type(self, ext: EstimatesExt, base_est: Estimates):
        base_est.SNR_comp = np.array([1., 2., 3.])
        ext.snr_gamma_vals = np.array([4., 5., 6.])
        np.testing.assert_array_equal(ext.SNR_comp, [1., 2., 3.])
        np.testing.assert_array_equal(ext.snr.vals, [1., 2., 3.])
        ext.snr_type = 'gamma'
        np.testing.assert_array_equal(ext.SNR_comp, [4., 5., 6.])
        assert ext.snr.name == 'SNR (gamma)'

    def test_metric_values(self, ext: EstimatesExt, base_est: Estimates):
        base_est.r_values = np.array([0.1, 0.2, 0.3])
        base_est.cnn_preds = [0.5, 0.6, 0.7]
        np.testing.assert_array_equal(ext.spatial_corr.vals, [0.1, 0.2, 0.3])
        cnn_vals = ext.cnn_score.vals
        assert isinstance(cnn_vals, np.ndarray)
        np.testing.assert_array_equal(cnn_vals, [0.5, 0.6, 0.7])

    def test_empty_cnn_preds_means_no_cnn(self, ext: EstimatesExt, base_est: Estimates):
        base_est.cnn_preds = []  # what CaImAn stores when use_cnn is False
        assert ext.cnn_score.vals is None

    @pytest.mark.parametrize('metric', ['snr', 'spatial_corr', 'cnn_score'])
    def test_threshold_names_are_quality_params(self, ext: EstimatesExt, base_est: Estimates, metric: str):
        base_est.r_values = np.zeros(3)
        info: cnmf_ext.MetricInfo = getattr(ext, metric)
        quality = CNMFParams().quality
        # both thresholds must exist in params.quality (filter_components looks them up by name)
        assert isinstance(quality[info.accept_thresh_name], float)
        assert isinstance(quality[info.min_thresh_name], float)
        assert quality[info.min_thresh_name] < quality[info.accept_thresh_name]


# ------------------------------------------------------------------------------------------ evaluation

class TestPopulateSNRGamma:
    def test_n_events_from_frame_rate_and_decay_time(self, ext: EstimatesExt, monkeypatch: pytest.MonkeyPatch):
        calls = []
        def fake_snr(C, YrA, use_loggamma, N, dview):
            calls.append(N)
            return np.arange(C.shape[0], dtype=float)
        monkeypatch.setattr(cnmf_ext, 'compute_snr_gamma', fake_snr)

        ext.populate_snr_gamma(data_params(fr=10., decay_time=0.33))
        assert calls == [4]  # ceil(10 * 0.33)
        np.testing.assert_array_equal(ext.snr_gamma_vals, [0., 1., 2.])

    def test_recalc_false_keeps_existing_values(self, ext: EstimatesExt, monkeypatch: pytest.MonkeyPatch):
        monkeypatch.setattr(cnmf_ext, 'compute_snr_gamma', lambda *args, **kwargs: pytest.fail('should not recompute'))
        ext.snr_gamma_vals = np.array([1., 2., 3.])
        ext.populate_snr_gamma(CNMFParams(), recalc=False)
        np.testing.assert_array_equal(ext.snr_gamma_vals, [1., 2., 3.])

    def test_real_values(self, ext: EstimatesExt):
        ext.populate_snr_gamma(data_params(fr=10., decay_time=0.3))
        assert ext.snr_gamma_vals is not None
        assert ext.snr_gamma_vals.shape == (3,)
        assert np.all(np.isfinite(ext.snr_gamma_vals))

    def test_requires_cnmf_results(self, ext: EstimatesExt):
        ext.YrA = None
        with pytest.raises(RuntimeError):
            ext.populate_snr_gamma(CNMFParams())


IMGS = np.zeros((2,) + DIMS)  # filter_components only uses the shape of the movie


class TestFilterComponents:
    @pytest.fixture
    def with_metrics(self, ext: EstimatesExt, base_est: Estimates) -> EstimatesExt:
        """
        Component 0 passes on spatial correlation but fails SNR_lowest, 1 passes on (normal) SNR,
        2 fails everything unless its gamma SNR is used
        """
        base_est.r_values = np.array([0.9, 0.1, 0.1])
        base_est.SNR_comp = np.array([0.1, 3., 0.1])
        base_est.cnn_preds = []
        ext.snr_gamma_vals = np.array([0.1, 0.1, 3.])
        return ext

    def test_normal_snr(self, with_metrics: EstimatesExt):
        with_metrics.filter_components(IMGS, quality_params())
        np.testing.assert_array_equal(with_metrics.idx_components_eval, [1])
        np.testing.assert_array_equal(with_metrics.idx_components_bad_eval, [0, 2])

    def test_gamma_snr(self, with_metrics: EstimatesExt):
        with_metrics.snr_type = 'gamma'
        with_metrics.filter_components(IMGS, quality_params())
        np.testing.assert_array_equal(with_metrics.idx_components_eval, [2])
        np.testing.assert_array_equal(with_metrics.idx_components_bad_eval, [0, 1])

    def test_gamma_snr_computed_if_missing(self, with_metrics: EstimatesExt, monkeypatch: pytest.MonkeyPatch):
        monkeypatch.setattr(cnmf_ext, 'compute_snr_gamma', lambda C, YrA, **kwargs: np.array([3., 0.1, 0.1]))
        with_metrics.snr_type = 'gamma'
        with_metrics.snr_gamma_vals = None
        with_metrics.filter_components(IMGS, quality_params())
        np.testing.assert_array_equal(with_metrics.idx_components_eval, [0])

    @pytest.fixture
    def with_cnn_preds(self, ext: EstimatesExt, base_est: Estimates, monkeypatch: pytest.MonkeyPatch) -> EstimatesExt:
        """Only component 0 passes on SNR; 1 would be accepted by the CNN. Running the CNN again is an error."""
        base_est.r_values = np.array([0.1, 0.1, 0.1])
        base_est.SNR_comp = np.array([3., 1., 1.])
        base_est.cnn_preds = np.array([0.5, 0.95, 0.05])
        monkeypatch.setattr(components_evaluation, 'evaluate_components_CNN',
                            lambda *args, **kwargs: pytest.fail('CNN should not be re-run'))
        return ext

    def test_existing_cnn_preds_reused(self, with_cnn_preds: EstimatesExt):
        params = quality_params(use_cnn=True)
        with_cnn_preds.filter_components(IMGS, params)
        np.testing.assert_array_equal(with_cnn_preds.idx_components_eval, [0, 1])
        np.testing.assert_array_equal(with_cnn_preds.idx_components_bad_eval, [2])
        np.testing.assert_array_equal(with_cnn_preds.cnn_preds, [0.5, 0.95, 0.05])
        assert params.quality['use_cnn']

    def test_cnn_preds_kept_when_cnn_turned_off(self, with_cnn_preds: EstimatesExt):
        params = quality_params(use_cnn=True)
        with_cnn_preds.filter_components(IMGS, params, new_dict={'use_cnn': False})
        np.testing.assert_array_equal(with_cnn_preds.idx_components_eval, [0])
        np.testing.assert_array_equal(with_cnn_preds.cnn_preds, [0.5, 0.95, 0.05])
        assert not params.quality['use_cnn']

    def test_only_select_mode_all_supported(self, with_metrics: EstimatesExt):
        with pytest.raises(ValueError):
            with_metrics.filter_components(IMGS, quality_params(), select_mode='Accepted')


class TestEvaluateComponents:
    @pytest.fixture(autouse=True)
    def fake_base_evaluation(self, monkeypatch: pytest.MonkeyPatch):
        """Replace CaImAn's evaluation (which needs the movie) with fixed metrics; normal SNR accepts only component 1"""
        def fake_evaluate(self: Estimates, imgs, params, dview=None):
            self.r_values = np.array([0.1, 0.1, 0.1])
            self.SNR_comp = np.array([0.1, 3., 0.1])
            self.cnn_preds = []
            self.idx_components = np.array([1])
            self.idx_components_bad = np.array([0, 2])
        monkeypatch.setattr(Estimates, 'evaluate_components', fake_evaluate)
        monkeypatch.setattr(cnmf_ext, 'compute_snr_gamma', lambda C, YrA, **kwargs: np.array([0.1, 0.1, 3.]))

    def test_normal_snr_uses_base_evaluation(self, ext: EstimatesExt):
        ext.evaluate_components(IMGS, quality_params())
        np.testing.assert_array_equal(ext.idx_components_eval, [1])
        assert ext.snr_gamma_vals is None

    def test_gamma_snr_recomputed_and_used(self, ext: EstimatesExt):
        ext.snr_type = 'gamma'
        ext.snr_gamma_vals = np.array([3., 3., 3.])  # stale
        ext.evaluate_components(IMGS, quality_params())
        np.testing.assert_array_equal(ext.snr_gamma_vals, [0.1, 0.1, 3.])
        np.testing.assert_array_equal(ext.idx_components_eval, [2])


# --------------------------------------------------------------------------------------- interpolate_t

class TestInterpolateT:
    @pytest.fixture
    def short_est(self, ext: EstimatesExt) -> EstimatesExt:
        """
        Two trials of 4 and 5 frames downsampled by 2 (2 + 3 = 5 frames).
        The trace of component 0 jumps between trials.
        """
        ext.C = np.stack([[0., 1., 10., 11., 12.], np.arange(5.), np.ones(5)])
        ext.f = np.arange(5.)[np.newaxis, :]
        ext.YrA = np.ones((3, 5))
        ext.S = np.ones((3, 5))
        ext.F_dff = np.ones((3, 5))
        ext.F_dff_denoised = np.ones((3, 5))
        return ext

    def test_linear_interpolation_within_each_trial(self, short_est: EstimatesExt):
        short_est.interpolate_t(2, np.array([4, 5]), method='linear')
        assert short_est.C is not None
        # trial 1: samples at frames 0 and 2, frame 3 extrapolated; trial 2 starts fresh at frame 4
        np.testing.assert_allclose(short_est.C[0], [0., 0.5, 1., 1.5, 10., 10.5, 11., 11.5, 12.])
        np.testing.assert_allclose(present(short_est.f), [[0., 0.5, 1., 1.5, 2., 2.5, 3., 3.5, 4.]])

    def test_pchip_keeps_original_samples(self, short_est: EstimatesExt):
        C_before = short_est.C
        assert C_before is not None
        short_est.interpolate_t(2, np.array([4, 5]))
        assert short_est.C is not None and short_est.C.shape == (3, 9)
        np.testing.assert_allclose(short_est.C[:, [0, 2, 4, 6, 8]], C_before)

    def test_spikes_zero_filled(self, short_est: EstimatesExt):
        short_est.interpolate_t(2, np.array([4, 5]))
        np.testing.assert_array_equal(present(short_est.S)[0], [1, 0, 1, 0, 1, 0, 1, 0, 1])

    def test_residuals_and_dff_interpolated(self, short_est: EstimatesExt):
        short_est.interpolate_t(2, np.array([4, 5]))
        assert present(short_est.YrA).shape == (3, 9)
        assert short_est.R is short_est.YrA
        assert present(short_est.F_dff).shape == (3, 9)
        assert short_est.F_dff_denoised is not None and short_est.F_dff_denoised.shape == (3, 9)

    def test_already_interpolated_is_noop(self, short_est: EstimatesExt):
        C_before = short_est.C
        short_est.interpolate_t(2, np.array([2, 3]))
        assert short_est.C is C_before

    def test_inconsistent_frame_counts_raise(self, short_est: EstimatesExt):
        with pytest.raises(RuntimeError):
            short_est.interpolate_t(2, np.array([4, 7]))  # would be 2 + 4 frames after downsampling

    def test_requires_C(self, ext: EstimatesExt):
        ext.C = None
        with pytest.raises(RuntimeError):
            ext.interpolate_t(2, np.array([4, 5]))


# ---------------------------------------------------------------------------------------------- dF/F

class TestDff:
    def test_subset_matches_rows_of_full_computation(self, ext: EstimatesExt):
        full = ext.calc_df_over_f()
        assert full.shape == (3, T)
        np.testing.assert_allclose(ext.calc_df_over_f(roi_subset=[2, 0]), full[[2, 0]])

    def test_params_passed_to_caiman(self, ext: EstimatesExt, base_est: Estimates, monkeypatch: pytest.MonkeyPatch):
        calls = []
        def fake_detrend(A, b, C, f, YrA, **kwargs):
            calls.append({'YrA': YrA, 'n_comps': A.shape[1], **kwargs})
            return np.zeros_like(C)
        monkeypatch.setattr(cnmf_ext, 'detrend_df_f', fake_detrend)

        dff_params = cmp.DffParams(baseline_pctile=20., auto_pctile=False, baseline_window=100)
        ext.calc_df_over_f(use_residuals=True, roi_subset=[1], dff_params=dff_params)
        ext.calc_df_over_f(use_residuals=False, dff_params=dff_params)

        np.testing.assert_array_equal(calls[0]['YrA'], present(base_est.YrA)[[1]])
        assert calls[0]['n_comps'] == 1
        assert calls[1]['YrA'] is None
        assert calls[1]['n_comps'] == 3
        for call in calls:
            assert (call['flag_auto'], call['quantileMin'], call['frames_window']) == (False, 20., 100)

    def test_fill_raw_and_denoised(self, ext: EstimatesExt):
        ext.fill_dff_raw()
        ext.fill_dff_denoised()
        F_dff, F_dff_denoised = present(ext.F_dff), present(ext.F_dff_denoised)
        np.testing.assert_allclose(F_dff, ext.calc_df_over_f(use_residuals=True))
        np.testing.assert_allclose(F_dff_denoised, ext.calc_df_over_f(use_residuals=False))
        assert not np.allclose(F_dff, F_dff_denoised)

    def test_requires_background(self, ext: EstimatesExt):
        ext.b = None
        with pytest.raises(RuntimeError):
            ext.calc_df_over_f()


# ----------------------------------------------------------------------------------------- manual_merge

class TestManualMerge:
    @pytest.fixture
    def merge_params(self) -> CNMFParams:
        params = data_params(fr=10., decay_time=0.4)
        params.change_params({'temporal': {'p': 1}})
        return params

    def test_merge_two_components(self, ext: EstimatesExt, base_est: Estimates, merge_params: CNMFParams):
        """Merging 0 and 1: component 2 becomes 0 and the merged component is 1"""
        ext.fill_dff_raw()
        ext.fill_dff_denoised()
        F_dff_before = present(ext.F_dff).copy()
        F_dff_denoised_before = present(ext.F_dff_denoised).copy()
        base_est.SNR_comp = np.ones(3)
        base_est.r_values = np.ones(3)
        base_est.idx_components = np.array([0, 2])
        base_est.idx_components_bad = np.array([1])
        ext.snr_gamma_vals = np.ones(3)
        ext.accepted_list = np.array([0])
        ext.rejected_list = np.array([1, 2])

        ext.manual_merge([np.array([0, 1])], merge_params)

        assert present(ext.A).shape == (N_PIX, 2)
        assert present(ext.C).shape == (2, T)

        # dF/F of the kept component is moved; the merged component's is recomputed
        F_dff, F_dff_denoised = present(ext.F_dff), present(ext.F_dff_denoised)
        np.testing.assert_allclose(F_dff[0], F_dff_before[2])
        np.testing.assert_allclose(F_dff[1], ext.calc_df_over_f(use_residuals=True, roi_subset=[1])[0])
        np.testing.assert_allclose(F_dff_denoised[0], F_dff_denoised_before[2])
        np.testing.assert_allclose(F_dff_denoised[1], ext.calc_df_over_f(use_residuals=False, roi_subset=[1])[0])

        # an accepted constituent makes the merged component accepted; the merged component is no longer rejected
        np.testing.assert_array_equal(ext.accepted_list, [1])
        np.testing.assert_array_equal(ext.rejected_list, [0])

        # evaluation must be redone
        for field in ['SNR_comp', 'r_values', 'cnn_preds', 'idx_components', 'idx_components_bad']:
            assert getattr(base_est, field) is None, field
        assert ext.snr_gamma_vals is None

    def test_dropped_components_removed_from_curation(self, ext: EstimatesExt, monkeypatch: pytest.MonkeyPatch):
        """If the merged component would be empty, CaImAn drops the constituents (index -1)"""
        def fake_base_merge(self: Estimates, components, params):
            self.A = present(self.A)[:, [2]]
            self.C = present(self.C)[[2]]
            self.YrA = present(self.YrA)[[2]]
            return np.array([-1, -1, 0])
        monkeypatch.setattr(Estimates, 'manual_merge', fake_base_merge)
        ext.F_dff = np.arange(3. * T).reshape(3, T)
        ext.accepted_list = np.array([0, 2])
        ext.rejected_list = np.array([1])

        ext.manual_merge([np.array([0, 1])], CNMFParams())

        np.testing.assert_array_equal(ext.F_dff, np.arange(2. * T, 3. * T)[np.newaxis, :])
        assert ext.F_dff_denoised is None
        np.testing.assert_array_equal(ext.accepted_list, [0])
        assert ext.rejected_list.size == 0

    def test_requires_cnmf_results(self, ext: EstimatesExt):
        ext.A = None
        with pytest.raises(RuntimeError):
            ext.manual_merge([np.array([0, 1])], CNMFParams())


# ------------------------------------------------------------------------------------------------ CNMFExt

@pytest.fixture
def cnmf_obj(base_est: Estimates) -> CNMFExt:
    obj = CNMFExt(n_processes=1, params=CNMFParams())
    obj.estimates_base = base_est
    obj.estimates = EstimatesExt(base_est)
    return obj


class TestCNMFExt:
    def test_estimates_wraps_base(self):
        obj = CNMFExt(n_processes=1, params=CNMFParams())
        assert isinstance(obj.estimates, EstimatesExt)
        assert type(obj.estimates_base) is Estimates
        assert obj.estimates.estimates is obj.estimates_base

    def test_to_base_cnmf_proxy(self, cnmf_obj: CNMFExt):
        """
        The proxy calls base CNMF methods (so that e.g. CNMFExt.refit doesn't call itself) on a copy whose
        estimates are the base Estimates
        """
        proxy = cnmf_obj._to_base_CNMF()
        target = proxy.__self__  # type: ignore  # (a super() proxy) the copy that base methods are bound to
        assert target is not cnmf_obj
        assert target.estimates is cnmf_obj.estimates_base
        assert not hasattr(target, 'estimates_base')
        assert proxy.refit.__func__ is cnmf.CNMF.refit
        # original unchanged
        assert isinstance(cnmf_obj.estimates, EstimatesExt)
        assert hasattr(cnmf_obj, 'estimates_base')

    def test_create_fit_runs_caiman_fit_on_base_estimates(self, base_est: Estimates, monkeypatch: pytest.MonkeyPatch):
        calls = []
        def fake_fit(self: cnmf.CNMF, images, indices=(slice(None), slice(None))):
            calls.append((images, indices))
            assert type(self.estimates) is Estimates  # CaImAn needs to be able to assign idx_components etc.
            self.estimates = base_est
            return self
        monkeypatch.setattr(cnmf.CNMF, 'fit', fake_fit)

        images = np.zeros((2,) + DIMS)
        res = CNMFExt.create_fit(images, n_processes=1, params=CNMFParams())
        assert isinstance(res, CNMFExt)
        assert calls == [(images, (slice(None), slice(None)))]
        assert isinstance(res.estimates, EstimatesExt)
        assert res.estimates_base is base_est
        assert res.estimates.A is base_est.A

    def test_refit_returns_new_ext_object(self, cnmf_obj: CNMFExt, monkeypatch: pytest.MonkeyPatch):
        def fake_refit(self: cnmf.CNMF, images, dview=None):
            assert type(self.estimates) is Estimates
            new = cnmf.CNMF(n_processes=1, params=self.params)
            new.estimates = Estimates(A=present(self.estimates.A)[:, :1], dims=DIMS)
            return new
        monkeypatch.setattr(cnmf.CNMF, 'refit', fake_refit)

        res = cnmf_obj.refit(np.zeros((2,) + DIMS))
        assert isinstance(res, CNMFExt) and res is not cnmf_obj
        assert isinstance(res.estimates, EstimatesExt)
        assert present(res.estimates.A).shape == (N_PIX, 1)
        assert present(cnmf_obj.estimates.A).shape == (N_PIX, 3)


class TestSaveLoad:
    @pytest.fixture(autouse=True)
    def fresh_cache(self):
        cnmf_ext.clear_cnmf_cache()
        yield
        cnmf_ext.clear_cnmf_cache()

    def test_requires_hdf5_extension(self, cnmf_obj: CNMFExt, tmp_path: Path):
        with pytest.raises(ValueError):
            cnmf_obj.save(str(tmp_path / 'fit.pkl'))

    def test_roundtrip_with_extension_fields(self, cnmf_obj: CNMFExt, tmp_path: Path):
        est = cnmf_obj.estimates
        est.accepted_list = np.array([1, 2])
        est.rejected_list = np.array([0])
        est.snr_type = 'gamma'
        est.snr_gamma_vals = np.array([1., 2., 3.])
        est.crossplane_merge_thr_used = 0.6
        est.have_post_merged_within_planes = True
        est.dilation_used = 1
        est.sigma_used = 2.5
        est.structural_reg_res = make_reg_results(matched1=[1], unmatched1=[0], components_used=np.array([0, 2]))

        filename = str(tmp_path / 'fit.hdf5')
        cnmf_obj.save(filename)
        loaded = cnmf_ext.load_CNMFExt(filename)

        assert isinstance(loaded, CNMFExt)
        assert not hasattr(loaded, 'estimates_ext')
        lest = loaded.estimates
        assert isinstance(lest, EstimatesExt)
        assert lest.estimates is loaded.estimates_base
        np.testing.assert_allclose(sparse.csc_matrix(present(lest.A)).toarray(), sparse.csc_matrix(present(est.A)).toarray())
        np.testing.assert_allclose(present(lest.C), present(est.C))
        np.testing.assert_array_equal(lest.accepted_list, [1, 2])
        np.testing.assert_array_equal(lest.rejected_list, [0])
        assert lest.snr_type == 'gamma'
        np.testing.assert_array_equal(lest.snr_gamma_vals, [1., 2., 3.])
        assert lest.crossplane_merge_thr_used == 0.6
        assert lest.have_post_merged_within_planes is True
        assert lest.dilation_used == 1
        assert lest.sigma_used == 2.5
        assert lest.F_dff_denoised is None

        srr = lest.structural_reg_res
        assert isinstance(srr, alignment.RegisterROIsResults)
        assert sparse.issparse(srr.A1) and srr.A1.shape == (N_PIX, 1)
        np.testing.assert_array_equal(srr.matched1, [1])
        np.testing.assert_array_equal(lest.idx_components_marked, [2])
        np.testing.assert_array_equal(lest.idx_components_unmarked, [0])

    def test_overwrite_without_safe(self, cnmf_obj: CNMFExt, tmp_path: Path):
        filename = str(tmp_path / 'fit.hdf5')
        cnmf_obj.save(filename, safe=False)
        cnmf_obj.estimates.accepted_list = np.array([2])
        cnmf_obj.save(filename, safe=False)
        np.testing.assert_array_equal(cnmf_ext.load_CNMFExt(filename).estimates.accepted_list, [2])

    def test_overwrite_safe(self, cnmf_obj: CNMFExt, tmp_path: Path):
        filename = str(tmp_path / 'fit.hdf5')
        cnmf_obj.save(filename)
        cnmf_obj.estimates.accepted_list = np.array([2])
        cnmf_obj.save(filename)
        assert [p.name for p in tmp_path.iterdir()] == ['fit.hdf5']
        np.testing.assert_array_equal(cnmf_ext.load_CNMFExt(filename).estimates.accepted_list, [2])

    def test_loads_plain_caiman_file(self, base_est: Estimates, tmp_path: Path):
        base = cnmf.CNMF(n_processes=1, params=CNMFParams())
        base.estimates = base_est
        filename = str(tmp_path / 'plain.hdf5')
        base.save(filename)
        loaded = cnmf_ext.load_CNMFExt(filename)
        assert isinstance(loaded.estimates, EstimatesExt)
        assert loaded.estimates.accepted_list.size == 0
        assert loaded.estimates.snr_type == 'normal'
        assert loaded.estimates.crossplane_merge_thr_used is None


def save_old_style(tmp_path: Path, base_est: Estimates, name='old.hdf5') -> str:
    """Save a CNMF file with an estimates_ext dict from before crossplane_merge_thr_used existed"""
    base = cnmf.CNMF(n_processes=1, params=CNMFParams())
    base.estimates = base_est
    obj_dict = base.__dict__.copy()
    obj_dict['estimates_ext'] = {'accepted_list': np.array([0]), 'snr_type': 'normal'}
    filename = str(tmp_path / name)
    save_dict_to_hdf5(obj_dict, filename)
    return filename


class TestLoadCNMFExt:
    @pytest.fixture(autouse=True)
    def fresh_cache(self):
        cnmf_ext.clear_cnmf_cache()
        yield
        cnmf_ext.clear_cnmf_cache()

    @pytest.fixture
    def caiman_logger_level(self):
        """Set the caiman logger to DEBUG for the test and restore its level afterwards"""
        logger = logging.getLogger('caiman')
        old_level = logger.level
        logger.setLevel(logging.DEBUG)
        yield logger
        logger.setLevel(old_level)

    @pytest.fixture
    def saved_file(self, cnmf_obj: CNMFExt, tmp_path: Path) -> Path:
        filename = tmp_path / 'fit.hdf5'
        cnmf_obj.save(str(filename))
        return filename

    def test_cached_until_cleared(self, saved_file: Path):
        first = cnmf_ext.load_CNMFExt(saved_file)
        assert cnmf_ext.load_CNMFExt(str(saved_file)) is first
        cnmf_ext.clear_cnmf_cache()
        assert cnmf_ext.load_CNMFExt(saved_file) is not first

    def test_sets_dview(self, saved_file: Path):
        dview = object()
        assert cnmf_ext.load_CNMFExt(saved_file, dview=dview).dview is dview

    def test_quiet_restores_log_level(self, saved_file: Path, caiman_logger_level: logging.Logger):
        cnmf_ext.load_CNMFExt(saved_file, quiet=True)
        assert caiman_logger_level.level == logging.DEBUG

    def test_quiet_restores_log_level_after_error(self, tmp_path: Path, caiman_logger_level: logging.Logger):
        with pytest.raises(FileNotFoundError):
            cnmf_ext.load_CNMFExt(tmp_path / 'missing.hdf5', quiet=True)
        assert caiman_logger_level.level == logging.DEBUG

    def test_old_file_without_params_file(self, base_est: Estimates, tmp_path: Path):
        loaded = cnmf_ext.load_CNMFExt(save_old_style(tmp_path, base_est))
        np.testing.assert_array_equal(loaded.estimates.accepted_list, [0])
        assert loaded.estimates.crossplane_merge_thr_used is None

    def test_old_file_gets_crossplane_thr_from_params_file(self, base_est: Estimates, tmp_path: Path):
        filename = save_old_style(tmp_path, base_est)
        params = cmp.SessionAnalysisParams.from_cnmf_params(
            CNMFParams(), cnmf_post=cmp.CNMFPostprocessParams(crossplane_merge_thr=0.7))
        params.write_params(paths.params_file_for_result(filename), stage=cmp.AnalysisStage.EVAL)

        loaded = cnmf_ext.load_CNMFExt(filename)
        assert loaded.estimates.crossplane_merge_thr_used == 0.7
