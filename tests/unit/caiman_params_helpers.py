"""
Shared helpers for the tests of cmcode.caiman_params (tests/unit/test_caiman_params*.py) and other tests that
change params. This module is registered as a plugin in tests/conftest.py, so its fixtures are available to
all tests without importing them; import the plain helpers and constants as usual.
"""
from pathlib import Path
from typing import Any

from caiman.source_extraction.cnmf.params import CNMFParams
from caiman.utils.utils import save_dict_to_hdf5
import pytest

from cmcode import caiman_params as cmp
from cmcode.caiman_params import AnalysisStage

METADATA: dict[str, Any] = {'frame_rate': 15.5, 'num_planes': 1, 'scanning_mode': 'bidirectional'}


@pytest.fixture(scope='module')
def default_params() -> cmp.SessionAnalysisParams:
    """Current default params (seeded CNMF, Suite2p registration). Shared by the module, so don't modify it."""
    return cmp.SessionAnalysisParams.defaults(METADATA, ndim=2)


def change(params: cmp.SessionAnalysisParams, changes: dict[str, dict[str, Any]], metadata: dict[str, Any] = METADATA
           ) -> tuple[cmp.SessionAnalysisParams, AnalysisStage | None]:
    """Copy of params with changes applied, and the first stage to invalidate"""
    return params.change_params_and_get_stage_to_invalidate(changes, metadata)


def changed(params: cmp.SessionAnalysisParams, changes: dict[str, dict[str, Any]],
            metadata: dict[str, Any] = METADATA) -> cmp.SessionAnalysisParams:
    """Copy of params with changes applied"""
    return change(params, changes, metadata)[0]


def diffs(first: Any, second: Any, metadata: dict[str, Any] = METADATA, **kwargs) -> list[str]:
    """
    Sorted names of params that differ between first and second, which are both StageParams of the same type
    or both ParamStructs (second may also be CNMFParams)
    """
    return sorted(first.get_differing_params(second, metadata, **kwargs))


def save_cnmf_h5(path: Path, cnmf_params: CNMFParams) -> Path:
    """Save params in an HDF5 file the way CNMF.save does (as the 'params' entry of the object's __dict__)"""
    save_dict_to_hdf5({'params': cnmf_params}, str(path))
    return path
