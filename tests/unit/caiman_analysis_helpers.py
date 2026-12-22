"""
Shared fakes and builders for the tests of cmcode.caiman_analysis (tests/unit/test_caiman_analysis*.py).

This module is registered as a plugin in tests/conftest.py, so its fixtures are available to all tests
without importing them; import the plain helpers as usual.
Everything that touches the file system expects the conftest `root_data_dir` fixture to be active.
"""
from collections.abc import Iterable, Mapping
import copy
from datetime import datetime
import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Optional, Protocol

import numpy as np
import pandas as pd
import pytest

from cmcode import caiman_analysis as cma
from cmcode.caiman_params import AnalysisStage
from cmcode.mcorr import MCResult

from tests.helpers import get_raw_dir, touch_trials

MOUSE = 123
REC_TYPE = 'learning_ppc'


def fake_metadata(num_planes=1, frame_size=(30, 40), scanning_mode='unidirectional', **overrides) -> dict[str, Any]:
    """Metadata in the format of caiman.utils.sbx_utils.sbx_meta_data (frame_size has a small int type, as in .mat files)"""
    meta: dict[str, Any] = {
        'frame_rate': 30. / num_planes,
        'um_per_pixel_x': 1.0825,
        'um_per_pixel_y': 1.1394,
        'etl_pos': [] if num_planes == 1 else [100 - 30 * k for k in range(num_planes)],
        'scanning_mode': scanning_mode,
        'num_frames': 10,
        'num_channels': 1,
        'num_planes': num_planes,
        'frame_size': np.array(frame_size, dtype=np.uint16),
        'ended_time': datetime(2025, 3, 4, 15, 30),
    }
    meta.update(overrides)
    return meta


class FakeScanbox:
    """
    In-memory stand-in for the caiman.utils.sbx_utils functions that caiman_analysis calls.
    Every file has the metadata in self.metadata; the number of frames can be set per file
    (keyed by basename without extension) in self.frames (default 10).
    sbx_chain_to_tif records its arguments and writes a placeholder output file.
    """
    def __init__(self):
        self.metadata = fake_metadata()
        self.frames: dict[str, int] = {}
        self.ndead = 3
        self.meta_calls: list[str] = []
        self.ndead_calls: list[str] = []
        self.convert_calls: list[dict[str, Any]] = []

    def sbx_meta_data(self, filename: str) -> dict[str, Any]:
        self.meta_calls.append(filename)
        meta = copy.deepcopy(self.metadata)
        meta['filename'] = os.path.basename(filename) + '.sbx'
        return meta

    def sbx_shape(self, filename: str, info=None) -> tuple[int, int, int, int, int]:
        y, x = (int(sz) for sz in self.metadata['frame_size'])
        n_frames = self.frames.get(os.path.basename(filename), 10)
        return (1, x, y, self.metadata['num_planes'], n_frames)  # (chans, X, Y, Z, frames)

    def get_odd_row_ndead(self, filename: str) -> int:
        self.ndead_calls.append(filename)
        return self.ndead

    def sbx_chain_to_tif(self, filenames, fileout: str, **kwargs):
        self.convert_calls.append({'filenames': list(filenames), 'fileout': fileout, **kwargs})
        Path(fileout).write_bytes(b'tif')


@pytest.fixture
def fake_scanbox(monkeypatch) -> FakeScanbox:
    fake = FakeScanbox()
    for name in ('sbx_meta_data', 'sbx_shape', 'get_odd_row_ndead', 'sbx_chain_to_tif'):
        monkeypatch.setattr(cma.sbx_utils, name, getattr(fake, name))
    return fake


def fake_cluster(monkeypatch):
    """The global cluster starts a real one on first access; replace it with a stub that has no dview"""
    monkeypatch.setattr(cma, 'cluster', SimpleNamespace(dview=None, ncores=1))


def processed_dir(root: Path, mouse=MOUSE, rec_type=REC_TYPE) -> Path:
    return root / 'processed' / rec_type / str(mouse)


class SessionFactory(Protocol):
    def __call__(self, sess_id: int = 4, trials: Iterable[int] = (0, 1, 2), **kwargs) -> cma.SessionAnalysis:
        ...


@pytest.fixture
def make_sess(root_data_dir, fake_scanbox, fake_cluster) -> SessionFactory:
    """Touch raw .sbx files for the given trials of a session of MOUSE and construct a SessionAnalysis for it"""
    def make(sess_id: int = 4, trials: Iterable[int] = (0, 1, 2), **kwargs) -> cma.SessionAnalysis:
        touch_trials(get_raw_dir(root_data_dir), sess_id, trials)
        return cma.SessionAnalysis(MOUSE, sess_id, **kwargs)
    return make


@pytest.fixture
def sess(make_sess: SessionFactory) -> cma.SessionAnalysis:
    """Session 4 of MOUSE with trials 0-2 (see make_sess)"""
    return make_sess()


# ----------------------- CNMF runs / mesmerize batch ------------------------- #

def batch_path_for(data_dir: str, sess_id=4, tag: Optional[str] = None) -> Path:
    tagstr = '_' + tag if tag else ''
    return Path(data_dir) / 'cnmf' / f'{MOUSE}_{sess_id:03d}{tagstr}_batch.pickle'


def write_batch(data_dir: str, runs: Mapping[str, bool], sess_id=4, tag: Optional[str] = None,
                input_movie_path='mcorr/movie.mmap') -> Path:
    """
    Write a mesmerize batch file for the session with one CNMF item per uuid in runs.
    Finished runs (value True) have outputs pointing to <uuid>/<uuid>.hdf5 in the batch dir, and that file is touched.
    Returns the batch path.
    """
    batch_path = batch_path_for(data_dir, sess_id=sess_id, tag=tag)
    batch_path.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for uuid, finished in runs.items():
        outputs = None
        if finished:
            (batch_path.parent / uuid).mkdir(exist_ok=True)
            (batch_path.parent / uuid / f'{uuid}.hdf5').touch()
            outputs = {'success': True, 'traceback': None, 'cnmf-hdf5-path': f'{uuid}/{uuid}.hdf5'}
        rows.append({'algo': 'cnmf', 'item_name': batch_path.stem, 'input_movie_path': input_movie_path,
                     'params': {'main': {}}, 'outputs': outputs, 'added_time': None, 'ran_time': None,
                     'algo_duration': None, 'comments': None, 'uuid': uuid})
    pd.DataFrame(rows, columns=pd.Index(cma.mc.batch_utils.DATAFRAME_COLUMNS)).to_pickle(batch_path)
    return batch_path


def fit_path(data_dir: str, uuid: str) -> str:
    """Path of the CNMF result of a run written by write_batch"""
    return str(Path(data_dir) / 'cnmf' / uuid / f'{uuid}.hdf5')


def fake_cnmf_fit(n_comps=3, n_frames=20, dff=True, evaluated=True) -> Any:
    """Minimal stand-in for a CNMFExt object (only the estimates fields that SessionAnalysis inspects)"""
    rng = np.random.default_rng(0)
    est = SimpleNamespace(
        F_dff=rng.random((n_comps, n_frames)) if dff else None,
        F_dff_denoised=rng.random((n_comps, n_frames)) if dff else None,
        idx_components_eval=np.arange(n_comps - 1) if evaluated else None,
        idx_components_bad_eval=np.array([n_comps - 1]) if evaluated else None,
    )
    fit = SimpleNamespace(estimates=est, saved_to=[])
    fit.save = fit.saved_to.append
    return fit


def mc_result_for(sess: cma.SessionAnalysis, name='mc') -> MCResult:
    """MCResult with one (nonexistent) mmap file per plane in the session's mcorr dir"""
    mcorr_dir = os.path.join(sess.data_dir, 'mcorr')
    return MCResult(mmap_files=tuple(os.path.join(mcorr_dir, f'{name}_plane{k}.mmap')
                                     for k in range(sess.metadata['num_planes'])))


def fill_results(sess: cma.SessionAnalysis, stage: AnalysisStage, uuid='run1') -> Any:
    """
    Set the result fields of sess as if the pipeline had been run up to and including the given stage
    (paths are placeholders; the CNMF run is written to a real batch file). Returns the fake CNMF fit (None before CNMF_POST).
    """
    if stage >= AnalysisStage.CONVERT:
        sess.plane_tifs = [sess.get_tif_file_path(plane=k) for k in range(sess.metadata['num_planes'])]
    if stage >= AnalysisStage.MCORR:
        sess.mc_result = mc_result_for(sess)
    if stage >= AnalysisStage.TRANSPOSE:
        sess.mmap_file_transposed = os.path.join(sess.data_dir, 'mcorr', 'transposed.mmap')
    if stage >= AnalysisStage.CNMF:
        write_batch(sess.data_dir, {uuid: True}, sess_id=sess.sess_id, tag=sess.tag)
        sess._cnmf_uuid = uuid
    if stage >= AnalysisStage.CNMF_POST:
        fit = fake_cnmf_fit(dff=stage >= AnalysisStage.DFF, evaluated=stage >= AnalysisStage.EVAL)
        sess.cnmf_fit_filename = fit_path(sess.data_dir, uuid)
        sess._cnmf_fit = fit
        return fit
    return None
