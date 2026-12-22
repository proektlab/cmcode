"""
Tests for cmcode.gridsearch_analysis: expanding a CNMF parameter grid into runs, CPU allocation for SLURM runs,
GridsearchError messages and the contour PDF helper.

do_cnmf_gridsearch only talks to the SessionAnalysis through a few methods, so it runs on a FakeSession that
records what happens; mesmerize-core's accessors are monkeypatched for make_contour_pdf.
"""
from collections.abc import Mapping
from copy import deepcopy
import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Optional, cast

from caiman.source_extraction.cnmf.estimates import Estimates
import matplotlib.pyplot as plt
from mesmerize_core.caiman_extensions.cnmf import CNMFExtensions
from mesmerize_core.caiman_extensions.common import CaimanSeriesExtensions
import numpy as np
import pandas as pd
import pytest

from cmcode import caiman_analysis as cma, caiman_params as cmp, gridsearch_analysis as gsa
from cmcode.util import types as cmtypes

N_PROCS_VAR = 'MESMERIZE_N_PROCESSES'
BASE_PARAMS = {'init': {'K': 1, 'gSig': (1, 1)}, 'temporal': {'p': 1}}


class FakeProc:
    def __init__(self, log: list):
        self.log = log

    def wait(self):
        self.log.append(('wait', self))


class FakeSession:
    """
    Stands in for SessionAnalysis. Params are a nested dict; update_params merges changes into it like the real one
    (changes are applied on top of the current params). Records the params in effect when each CNMF run is started.
    """
    def __init__(self, last_valid_stage=cmp.AnalysisStage.TRANSPOSE):
        self.params: dict[str, dict[str, Any]] = deepcopy(BASE_PARAMS)
        self.last_valid_stage = last_valid_stage
        self.log: list = []
        self.run_params: list[dict[str, dict[str, Any]]] = []
        self.run_args: list[dict[str, Any]] = []
        self.batch = pd.DataFrame({'uuid': []})

    def update_params(self, param_changes: Mapping[str, dict[str, Any]]):
        self.log.append(('update_params', deepcopy(dict(param_changes))))
        self.params = deepcopy(self.params)
        for group, changes in param_changes.items():
            self.params[group].update(changes)

    def convert_to_tif(self):
        self.log.append('convert_to_tif')
        self.last_valid_stage = cmp.AnalysisStage.CONVERT

    def do_motion_correction(self):
        self.log.append('do_motion_correction')
        self.last_valid_stage = cmp.AnalysisStage.TRANSPOSE

    def start_cnmf_with_mescore(self, **run_args) -> tuple[str, FakeProc]:
        uuid = f'uuid{len(self.run_params)}'
        self.log.append(('start', uuid))
        self.run_params.append(deepcopy(self.params))
        self.run_args.append(run_args)
        return uuid, FakeProc(self.log)

    def get_gridsearch_results(self) -> pd.DataFrame:
        self.log.append('get_gridsearch_results')
        return self.batch


@pytest.fixture
def n_procs_env(monkeypatch: pytest.MonkeyPatch) -> pytest.MonkeyPatch:
    """
    Start with a stale value in MESMERIZE_N_PROCESSES; monkeypatch restores the original environment afterwards
    (do_cnmf_gridsearch sets or deletes it directly in os.environ)
    """
    monkeypatch.setenv(N_PROCS_VAR, 'stale')
    return monkeypatch


def run_gridsearch(sess: FakeSession, grid, backend='local', **kwargs) -> list:
    return gsa.do_cnmf_gridsearch(sess, grid, backend=backend, **kwargs)  # type: ignore  # FakeSession


# ------------------------------------------------------------------------------------- do_cnmf_gridsearch

class TestGridExpansion:
    def test_one_run_per_combination(self, n_procs_env):
        sess = FakeSession()
        grid = {('init', 'K'): [5, 10], ('init', 'gSig'): [(3, 3), (5, 5)]}
        procs = run_gridsearch(sess, grid)

        assert len(procs) == 4
        combos = {(p['init']['K'], p['init']['gSig']) for p in sess.run_params}
        assert combos == {(5, (3, 3)), (5, (5, 5)), (10, (3, 3)), (10, (5, 5))}

    def test_changes_grouped_by_param_group(self, n_procs_env):
        sess = FakeSession()
        run_gridsearch(sess, {('init', 'K'): [5], ('temporal', 'p'): [2], ('init', 'gSig'): [(4, 4)]})
        assert sess.log[0] == ('update_params', {'init': {'K': 5, 'gSig': (4, 4)}, 'temporal': {'p': 2}})

    def test_single_value_sets_param_for_all_runs(self, n_procs_env):
        sess = FakeSession()
        run_gridsearch(sess, {('init', 'K'): [5, 10], ('temporal', 'p'): [2]})
        assert [p['temporal']['p'] for p in sess.run_params] == [2, 2]

    def test_sequence_of_grids(self, n_procs_env):
        sess = FakeSession()
        run_gridsearch(sess, [{('init', 'K'): [5, 10]}, {('init', 'gSig'): [(3, 3), (5, 5), (7, 7)]}])
        assert len(sess.run_params) == 5
        assert [p['init']['K'] for p in sess.run_params[:2]] == [5, 10]
        assert [p['init']['gSig'] for p in sess.run_params[2:]] == [(3, 3), (5, 5), (7, 7)]

    def test_each_grid_applied_on_top_of_base_params(self, n_procs_env):
        sess = FakeSession()
        run_gridsearch(sess, [{('init', 'K'): [5, 10]}, {('init', 'gSig'): [(3, 3)]}])
        assert sess.run_params[2] == {**BASE_PARAMS, 'init': {'K': 1, 'gSig': (3, 3)}}

    def test_returns_processes_in_run_order(self, n_procs_env):
        sess = FakeSession()
        procs = run_gridsearch(sess, {('init', 'K'): [5, 10, 15]}, backend='slurm', partition='gpu')
        assert all(isinstance(proc, FakeProc) for proc in procs)
        assert [entry for entry in sess.log if entry[0] == 'start'] == [('start', 'uuid0'), ('start', 'uuid1'), ('start', 'uuid2')]
        # runs are started in the background on the requested backend
        assert sess.run_args == [{'backend': 'slurm', 'wait': False, 'partition': 'gpu'}] * 3


class TestEarlierStages:
    def test_converts_and_motion_corrects_if_needed(self, n_procs_env):
        sess = FakeSession(last_valid_stage=cmp.AnalysisStage.START)
        run_gridsearch(sess, {('init', 'K'): [5, 10]})
        assert [e for e in sess.log if isinstance(e, str) or e[0] == 'start'] == [
            'convert_to_tif', 'do_motion_correction', ('start', 'uuid0'), ('start', 'uuid1')]

    def test_only_motion_correction_after_conversion(self, n_procs_env):
        sess = FakeSession(last_valid_stage=cmp.AnalysisStage.CONVERT)
        run_gridsearch(sess, {('init', 'K'): [5]})
        assert 'convert_to_tif' not in sess.log
        assert 'do_motion_correction' in sess.log

    @pytest.mark.parametrize('stage', [cmp.AnalysisStage.TRANSPOSE, cmp.AnalysisStage.EVAL])
    def test_nothing_redone_when_ready_for_cnmf(self, n_procs_env, stage):
        sess = FakeSession(last_valid_stage=stage)
        run_gridsearch(sess, {('init', 'K'): [5]})
        assert 'convert_to_tif' not in sess.log
        assert 'do_motion_correction' not in sess.log


class TestCPUAllocation:
    @pytest.mark.parametrize(('cpus_available', 'max_cpus_per_job', 'n_jobs'), [
        (32, None, 4),
        (32, 4, 4),
        (64, 6, 2),
        (2, None, 4),  # fewer CPUs than jobs
    ])
    def test_slurm_jobs_share_available_cpus(self, n_procs_env, cpus_available, max_cpus_per_job, n_jobs):
        sess = FakeSession()
        run_gridsearch(sess, {('init', 'K'): list(range(n_jobs))}, backend='slurm',
                       cpus_available=cpus_available, max_cpus_per_job=max_cpus_per_job)
        n_procs = int(os.environ[N_PROCS_VAR])
        assert n_procs >= 1
        assert n_procs <= max(1, cpus_available // n_jobs)
        if max_cpus_per_job is not None:
            assert n_procs <= max_cpus_per_job

    @pytest.mark.parametrize(('backend', 'cpus_available'), [('local', 32), ('slurm', None)])
    def test_variable_cleared_otherwise(self, n_procs_env, backend: str, cpus_available: Optional[int]):
        run_gridsearch(FakeSession(), {('init', 'K'): [5]}, backend=backend, cpus_available=cpus_available)
        assert N_PROCS_VAR not in os.environ


class TestContourPdfs:
    def test_made_after_all_runs_finish(self, n_procs_env, monkeypatch: pytest.MonkeyPatch):
        sess = FakeSession()
        monkeypatch.setattr(gsa, 'make_contour_pdf', lambda batch, uuid: sess.log.append(('pdf', batch, uuid)))
        procs = run_gridsearch(sess, {('init', 'K'): [5, 10]}, make_contour_pdfs=True)

        after_starts = sess.log[sess.log.index(('start', 'uuid1')) + 1:]
        assert after_starts == [('wait', procs[0]), ('wait', procs[1]), 'get_gridsearch_results',
                                ('pdf', sess.batch, 'uuid0'), ('pdf', sess.batch, 'uuid1')]

    def test_not_made_by_default(self, n_procs_env, monkeypatch: pytest.MonkeyPatch):
        monkeypatch.setattr(gsa, 'make_contour_pdf', lambda batch, uuid: pytest.fail('should not make PDFs'))
        sess = FakeSession()
        run_gridsearch(sess, {('init', 'K'): [5]})
        assert not any(entry[0] == 'wait' for entry in sess.log if isinstance(entry, tuple))


# ---------------------------------------------------------------------------------------- GridsearchError

def as_batch(df: pd.DataFrame) -> 'cmtypes.MescoreBatch':
    """MescoreBatch only exists for type checking"""
    return cast('cmtypes.MescoreBatch', df)


def make_batch(*outputs: Optional[dict]) -> 'cmtypes.MescoreBatch':
    return as_batch(pd.DataFrame({'uuid': [f'uuid{i}' for i in range(len(outputs))], 'outputs': list(outputs)}))


def failed(traceback: str) -> dict:
    return {'success': False, 'traceback': traceback}


SUCCESS = {'success': True, 'traceback': None}


class TestGridsearchError:
    def test_is_runtime_error(self):
        assert issubclass(gsa.GridsearchError, RuntimeError)

    def test_reports_first_failed_new_run(self):
        batch = make_batch(failed('old failure'), SUCCESS, None, failed('first new failure'), failed('second new failure'))
        msg = str(gsa.GridsearchError(batch, orig_nruns=1))
        assert 'uuid3' in msg
        assert 'first new failure' in msg
        assert 'old failure' not in msg
        assert 'second new failure' not in msg

    def test_all_new_runs_succeeded(self):
        msg = str(gsa.GridsearchError(make_batch(failed('old failure'), SUCCESS, SUCCESS), orig_nruns=1))
        assert 'CNMF succeeded' in msg

    def test_runs_without_outputs_and_no_saved_error(self):
        msg = str(gsa.GridsearchError(make_batch(SUCCESS, None), orig_nruns=0))
        assert 'no error is saved' in msg


# --------------------------------------------------------------------------------------- make_contour_pdf

class TestMakeContourPdf:
    @pytest.fixture
    def fake_mescore_outputs(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
        """Make the mesmerize-core accessors return a small CNMF result; returns the output dir"""
        dims = (10, 12)
        A = np.zeros((dims[0] * dims[1], 2))
        A[[13, 14, 23, 24], 0] = 1.
        A[[65, 66, 75, 76], 1] = 1.
        est = Estimates(A=A, C=np.zeros((2, 5)), dims=dims)
        est.idx_components = np.array([1])
        out_dir = tmp_path / 'uuid1'
        out_dir.mkdir()

        monkeypatch.setattr(CaimanSeriesExtensions, 'get_corr_image', lambda self: np.ones(dims))
        monkeypatch.setattr(CNMFExtensions, 'get_output', lambda self, **kwargs: SimpleNamespace(estimates=est))
        monkeypatch.setattr(CNMFExtensions, 'get_output_path', lambda self: out_dir / f'{self._series.uuid}.hdf5')
        return out_dir

    def test_saves_pdf_next_to_output_and_closes_figure(self, fake_mescore_outputs: Path, monkeypatch: pytest.MonkeyPatch):
        saved = []
        def fake_save(fig, filename):
            saved.append((fig, filename))
        monkeypatch.setattr(cma, 'save_contour_plot_as_pdf', fake_save)
        batch = as_batch(pd.DataFrame({'uuid': ['uuid0', 'uuid1']}))

        gsa.make_contour_pdf(batch, 'uuid1')

        [(fig, filename)] = saved
        assert Path(filename) == fake_mescore_outputs / 'uuid1_contours.pdf'
        ax = fig.axes[0]
        assert len(ax.lines) == 2
        assert sorted(t.get_text() for t in ax.texts) == ['0', '1']
        assert not plt.fignum_exists(fig.number)
