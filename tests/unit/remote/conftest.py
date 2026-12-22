"""Fixtures shared by the tests of cmcode.remote (plain fakes are in remote_helpers.py)"""
import asyncssh
import pytest

from cmcode.remote.host_info import HostInfo, NetworkInfo
from tests.unit.remote.remote_helpers import FakeSSH, add_slurm_cluster


@pytest.fixture
def anyio_backend():
    """Run async tests (marked with pytest.mark.anyio) on asyncio only"""
    return 'asyncio'


@pytest.fixture
def fake_ssh(monkeypatch: pytest.MonkeyPatch) -> FakeSSH:
    """Replace asyncssh.connect; by default every command succeeds without output"""
    fake = FakeSSH()
    monkeypatch.setattr(asyncssh, 'connect', fake.connect)
    return fake


@pytest.fixture
def cluster_host(network: NetworkInfo) -> HostInfo:
    """SLURM login host 'login' (POSIX, ssh user 'sally') with partitions 'main' (default) and 'gpu', added to the network fixture"""
    return add_slurm_cluster(network)
