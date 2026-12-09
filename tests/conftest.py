"""
Shared fixtures for the cmcode test suite.

Importing cmcode applies cmcode/private/local_environment.py (if it exists), which sets module-level
globals such as the root data dir, root path mappings and network hosts. Tests that depend on those
globals should use the fixtures below, which replace them for the duration of one test (monkeypatch
restores the originals afterwards). That way results don't depend on the machine running the tests.

Convention for suspected bugs: a test that encodes the behavior we believe is intended, but that the
current code does not satisfy, is marked with
    @pytest.mark.xfail(strict=True, reason='Suspected bug: ...')
so the suite stays green while the issue is documented. Because xfail_strict is on, the test will
start failing (XPASS) once the code is fixed, as a reminder to remove the marker.
"""
import os

# use a non-interactive matplotlib backend; must be set before anything imports pyplot
os.environ.setdefault('MPLBACKEND', 'Agg')

from collections.abc import Sequence
from pathlib import Path
from socket import gethostname
import sys
from types import SimpleNamespace
from typing import Protocol

import numpy as np
from numpy.typing import DTypeLike
import pytest
from scipy import sparse

from cmcode import caiman_analysis as cma
from cmcode.remote import host_info
from cmcode.remote.host_info import HostInfo, NetworkInfo
from cmcode.util import paths

# Helper modules whose fixtures are shared by several test modules. Registering them here makes their
# fixtures available everywhere without importing them (importing fixtures trips ruff's redefinition check).
# Plain helpers from these modules (and from tests/helpers.py) are imported as usual.
pytest_plugins = [
    'tests.unit.caiman_analysis_helpers',
    'tests.unit.caiman_params_helpers',
]

IS_WINDOWS = sys.platform == 'win32'


@pytest.fixture
def root_data_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """
    A temporary root data dir (containing empty 'raw' and 'processed' folders) that is installed
    as cmcode's root data dir for the duration of the test.
    Sets the global directly rather than through set_root_data_dir to avoid touching mesmerize-core.
    """
    root = tmp_path / 'root_data'
    (root / 'raw').mkdir(parents=True)
    (root / 'processed').mkdir()
    monkeypatch.setattr(paths, '_root_data_dir', root)
    return root


@pytest.fixture
def no_root_data_dir(monkeypatch: pytest.MonkeyPatch):
    """Make sure the root data dir is unset for the duration of the test"""
    monkeypatch.setattr(paths, '_root_data_dir', None)


@pytest.fixture
def no_root_mappings(monkeypatch: pytest.MonkeyPatch):
    """Clear root mappings for the duration of the test"""
    monkeypatch.setattr(paths, '_root_mappings', ())


@pytest.fixture
def fake_cluster(monkeypatch: pytest.MonkeyPatch):
    """The global cluster (cma.cluster) starts a real one on first access; replace it with a stub that has no dview"""
    monkeypatch.setattr(cma, 'cluster', SimpleNamespace(dview=None, ncores=1))


@pytest.fixture
def windows_host() -> HostInfo:
    return HostInfo(name='winbox', self_name='WINBOX', is_pc=True, n_cores=8)


@pytest.fixture
def posix_host() -> HostInfo:
    return HostInfo(name='linbox', self_name='linbox.example', is_pc=False, n_cores=16)


@pytest.fixture
def local_host() -> HostInfo:
    """HostInfo that matches the machine running the tests"""
    return HostInfo(name='testlocal', self_name=gethostname(), is_pc=IS_WINDOWS, n_cores=4)


@pytest.fixture
def network(monkeypatch: pytest.MonkeyPatch, local_host: HostInfo, windows_host: HostInfo,
            posix_host: HostInfo) -> NetworkInfo:
    """
    Fresh NetworkInfo with a Windows host, a POSIX host and an entry for the local machine
    (also aliased as 'localhost'), installed as the global network hosts for the test.
    """
    net = NetworkInfo(local_host, windows_host, posix_host)
    net.hosts['localhost'] = local_host
    monkeypatch.setattr(host_info, '_network_hosts', net)
    return net


class FootprintBuilder(Protocol):
    def __call__(
        self, *images: Sequence[np.ndarray] | np.ndarray, dtype: DTypeLike = float) -> sparse.csc_matrix:
        ...


@pytest.fixture
def make_footprints() -> FootprintBuilder:
    """
    Returns a function that stacks images into a footprint matrix (pixels x components),
    flattening each image in F order like CaImAn's A matrix. Accepts 2D images (single plane)
    or 3D images (planes, Y, X), where planes are stacked along the pixel axis.
    """
    def build(*images: Sequence[np.ndarray] | np.ndarray, dtype: DTypeLike = float) -> sparse.csc_matrix:
        cols = []
        for img in images:
            img = np.asarray(img, dtype=dtype)
            if img.ndim == 3:
                cols.append(np.concatenate([plane.ravel(order='F') for plane in img]))
            else:
                cols.append(img.ravel(order='F'))
        return sparse.csc_matrix(np.column_stack(cols))
    return build
