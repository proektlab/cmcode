"""
Tests for starting and stopping an ipyparallel cluster across the network with cmcode.remote.remoteops.
ipyparallel.Cluster is replaced by FakeIppCluster and asyncssh.connect by FakeSSH (see remote_helpers),
so no controller, engine or SSH connection is started.
"""
import asyncio
import logging
import os
from pathlib import Path
import socket
import stat
from typing import Any, ClassVar

import asyncssh
import ipyparallel as ipp
import pytest

from cmcode.remote import remoteops
from cmcode.remote.host_info import HostInfo, NetworkInfo
from cmcode.util import paths
from tests.unit.remote.remote_helpers import FakeSSH, add_slurm_cluster, asyncio_with, respond_with, unwrap_bash

# run async tests with anyio's pytest plugin (the marker doesn't affect the sync tests)
pytestmark = pytest.mark.anyio


def anyio_backend():
    return 'asyncio'


def fake_ssh(monkeypatch: pytest.MonkeyPatch) -> FakeSSH:
    """Replace asyncssh.connect; by default every command succeeds without output"""
    fake = FakeSSH()
    monkeypatch.setattr(asyncssh, 'connect', fake.connect)
    return fake


def cluster_host(network: NetworkInfo) -> HostInfo:
    """SLURM login host 'login' (POSIX, ssh user 'sally') with partitions 'main' (default) and 'gpu'"""
    return add_slurm_cluster(network)


@pytest.fixture
def instant_sleep(monkeypatch: pytest.MonkeyPatch):
    """Make asyncio.sleep return (almost) immediately in remoteops"""
    real_sleep = asyncio.sleep

    async def no_sleep(delay, result=None):
        await real_sleep(0)
        return result
    monkeypatch.setattr(remoteops, 'asyncio', asyncio_with(sleep=no_sleep))


def test_get_slurm_partition(monkeypatch):
    """Engines report their partition with this, so that they can be matched to the requested partitions"""
    monkeypatch.setenv('SLURM_JOB_PARTITION', 'gpu')
    assert remoteops.get_slurm_partition() == 'gpu'
    monkeypatch.delenv('SLURM_JOB_PARTITION')
    assert remoteops.get_slurm_partition() is None


# ------------------------- fakes for ipyparallel ------------------------- #

class FakeEngineView:
    def __init__(self, engines: list[tuple[str, str | None]]):
        self.engines = engines

    def apply_sync(self, fn):
        if fn is socket.gethostname:
            return [hostname for hostname, _ in self.engines]
        if fn is remoteops.get_slurm_partition:
            return [partition for _, partition in self.engines]
        raise AssertionError(f'unexpected function {fn}')


class FakeEngineClient:
    """ipyparallel Client whose engines report the given (hostname, SLURM partition) pairs"""
    def __init__(self, engines: list[tuple[str, str | None]], ids: list[int] | None = None, times_out: bool = False):
        self.engines = engines
        self.ids = ids if ids is not None else list(range(len(engines)))
        self.times_out = times_out
        self.waited_for: list[tuple[int, int]] = []
        self.dask_calls: list[tuple[list[int], int]] = []

    def wait_for_engines(self, n: int, timeout: int):
        self.waited_for.append((n, timeout))
        if self.times_out:
            raise TimeoutError

    def __getitem__(self, key) -> FakeEngineView:
        return FakeEngineView(self.engines[key])

    def become_dask(self, ids, nthreads: int):
        self.dask_calls.append((list(ids), nthreads))


class FakeIppCluster:
    """Stand-in for ipyparallel.Cluster. connect_client returns FakeIppCluster.client, which the test sets."""
    instances: ClassVar[list['FakeIppCluster']] = []
    client: ClassVar[FakeEngineClient]

    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.cluster_id = 'cid123'
        self.engine_launcher_class: str | None = None
        self.engine_starts: list[dict[str, Any]] = []
        self.controller_started = False
        self.from_file_kwargs: dict[str, Any] | None = None
        self.stopped = False
        FakeIppCluster.instances.append(self)

    async def start_controller(self):
        self.controller_started = True

    def start_engines_sync(self, n: int, **kwargs):
        self.engine_starts.append({'launcher': self.engine_launcher_class, 'n': n, **kwargs})

    async def connect_client(self) -> FakeEngineClient:
        return self.client

    @classmethod
    def from_file(cls, **kwargs) -> 'FakeIppCluster':
        cluster = cls()
        cluster.from_file_kwargs = kwargs
        return cluster

    async def stop_cluster(self):
        self.stopped = True


@pytest.fixture
def fake_ipp(monkeypatch: pytest.MonkeyPatch) -> type[FakeIppCluster]:
    FakeIppCluster.instances = []
    monkeypatch.setattr(ipp, 'Cluster', FakeIppCluster)
    return FakeIppCluster


@pytest.fixture
def shared_profile(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Shared ipyparallel profile dir (with a space in its path) in which the controller's connection files exist"""
    profile = tmp_path / 'ipython profile'
    (profile / 'security').mkdir(parents=True)
    for kind in ['client', 'engine']:
        (profile / 'security' / f'ipcontroller-cid123-{kind}.json').write_text('{}')
    monkeypatch.setattr(paths, '_ipyprofile_dir', str(profile))
    return profile


@pytest.fixture
def chmod_calls(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, int]]:
    calls = []
    monkeypatch.setattr(os, 'chmod', lambda path, mode: calls.append((path, mode)))
    return calls


@pytest.fixture
def posix_network(network: NetworkInfo, local_host: HostInfo, fake_ssh: FakeSSH) -> NetworkInfo:
    """
    The network fixture with every host on POSIX (the local entry is switched), since a cluster
    can't mix platforms; remote engines print 'IPEngine' as soon as they start.
    """
    local_host.is_pc = False
    fake_ssh.respond = respond_with('IPEngine\n')
    return network


def engines_on(hostname: str, n: int, partition: str | None = None) -> list[tuple[str, str | None]]:
    """(hostname, partition) reported by each of n engines"""
    return [(hostname, partition)] * n


# ------------------------- start/stop ------------------------- #

class TestStartLocalCluster:
    async def test_threaded_engine(self, network, local_host, fake_ipp, fake_ssh):
        """4 cores, 1 excluded: one engine with 3 threads"""
        fake_ipp.client = FakeEngineClient(engines_on(local_host.self_name, 1))
        rc, cluster_id, n_threads, profile_dir = await remoteops.start_network_cluster_async(
            ['localhost'], max_threads_per_worker=20, n_cores_to_exclude=1)

        (cluster,) = fake_ipp.instances
        assert cluster.kwargs == {}
        assert cluster.controller_started
        assert cluster.engine_starts == [{'launcher': 'local', 'n': 1, 'log_level': logging.INFO}]
        assert rc is fake_ipp.client
        assert rc.waited_for == [(1, 90)]
        assert rc.dask_calls == [([0], 3)]
        assert (cluster_id, n_threads, profile_dir) == ('cid123', 3, None)
        assert fake_ssh.connections == []

    async def test_single_threaded_engines(self, network, local_host, fake_ipp):
        fake_ipp.client = FakeEngineClient(engines_on(local_host.self_name, 3))
        _, _, n_threads, _ = await remoteops.start_network_cluster_async(['localhost'], max_threads_per_worker=1)
        assert fake_ipp.instances[0].engine_starts[0]['n'] == 3
        assert fake_ipp.client.dask_calls == []
        assert n_threads == 3

    async def test_threads_split_between_engines(self, network, local_host, fake_ipp):
        """6 usable cores, at most 3 threads per engine: 2 engines with 3 threads (engine ids come from the client)"""
        local_host.n_cores = 7
        fake_ipp.client = FakeEngineClient(engines_on(local_host.self_name, 2), ids=[5, 7])
        _, _, n_threads, _ = await remoteops.start_network_cluster_async(['localhost'], max_threads_per_worker=3)
        assert fake_ipp.instances[0].engine_starts[0]['n'] == 2
        assert fake_ipp.client.dask_calls == [([5, 7], 3)]
        assert n_threads == 6

    async def test_uses_engines_connected_in_time(self, network, local_host, fake_ipp, caplog):
        fake_ipp.client = FakeEngineClient(engines_on(local_host.self_name, 2), times_out=True)
        _, _, n_threads, _ = await remoteops.start_network_cluster_async(['localhost'], max_threads_per_worker=1,
                                                                        connect_timeout=5)
        assert fake_ipp.client.waited_for == [(3, 5)]
        assert n_threads == 2
        assert 'Not all requested engines connected' in caplog.text

    async def test_debug_log_level(self, network, local_host, fake_ipp):
        fake_ipp.client = FakeEngineClient(engines_on(local_host.self_name, 1))
        await remoteops.start_network_cluster_async(['localhost'], debug=True)
        assert fake_ipp.instances[0].engine_starts[0]['log_level'] == logging.DEBUG

    async def test_local_partition_uses_slurm_launcher(self, network, fake_ipp):
        """One single-threaded engine per usable core of the partition"""
        network.add_partition('testlocal', 'short', {'nodeA': 2, 'nodeB': 3})
        fake_ipp.client = FakeEngineClient(engines_on('nodeA', 2, 'short') + engines_on('nodeB', 2, 'short'))
        _, _, n_threads, _ = await remoteops.start_network_cluster_async(['testlocal/short'], n_cores_to_exclude=1)
        assert fake_ipp.instances[0].engine_starts == [
            {'launcher': 'slurm', 'n': 4, 'queue': 'short', 'log_level': logging.INFO}]
        assert fake_ipp.client.dask_calls == []
        assert n_threads == 4

    async def test_mixed_platforms_rejected(self, network, local_host, fake_ipp):
        other = 'linbox' if local_host.is_pc else 'winbox'
        with pytest.raises(ValueError, match='mix of Windows and UNIX'):
            await remoteops.start_network_cluster_async(['localhost', other])
        assert fake_ipp.instances == []

    def test_sync_version(self, network, local_host, fake_ipp):
        fake_ipp.client = FakeEngineClient(engines_on(local_host.self_name, 1))
        rc, cluster_id, n_threads, profile_dir = remoteops.start_network_cluster(['localhost'])
        assert (rc, cluster_id, n_threads, profile_dir) == (fake_ipp.client, 'cid123', 3, None)


class TestStartSharedProfileCluster:
    async def test_engines_started_over_ssh(self, posix_network, local_host, fake_ipp, fake_ssh, shared_profile,
                                            chmod_calls):
        """3 local engines and 15 remote engines (posix_host has 16 cores), started over SSH 10 at most per connection"""
        fake_ipp.client = FakeEngineClient(engines_on(local_host.self_name, 3) + engines_on('linbox.example', 15))
        _, cluster_id, n_threads, profile_dir = await remoteops.start_network_cluster_async(
            ['localhost', 'linbox'], max_threads_per_worker=1, n_cores_to_exclude=1)

        (cluster,) = fake_ipp.instances
        assert cluster.kwargs == {'profile_dir': str(shared_profile), 'controller_ip': '*',
                                  'controller_args': ['--location=' + local_host.ssh_name]}
        assert cluster.engine_starts == [{'launcher': 'local', 'n': 3, 'log_level': logging.INFO}]

        assert [conn.ssh_host for conn in fake_ssh.connections] == ['linbox.example'] * 2
        assert sorted(len(conn.commands) for conn in fake_ssh.connections) == [7, 8]
        assert all(conn.closed for conn in fake_ssh.connections)
        for command in fake_ssh.commands:
            assert unwrap_bash(command) == (
                ['nohup'],
                ['echo', 'IPEngine', '&&', 'ipengine', f'--profile-dir={shared_profile}', '--cluster-id=cid123'])

        assert fake_ipp.client.waited_for == [(18, 90)]
        assert (cluster_id, n_threads, profile_dir) == ('cid123', 18, str(shared_profile))

    async def test_connection_files_made_group_writable(self, posix_network, local_host, fake_ipp, shared_profile,
                                                        chmod_calls):
        fake_ipp.client = FakeEngineClient(engines_on(local_host.self_name, 1))
        await remoteops.start_network_cluster_async(['localhost'], shared_profile_dir=True)
        security = shared_profile / 'security'
        rw_user_group = stat.S_IRUSR | stat.S_IWUSR | stat.S_IRGRP | stat.S_IWGRP
        assert sorted(chmod_calls) == [(str(security / 'ipcontroller-cid123-client.json'), rw_user_group),
                                       (str(security / 'ipcontroller-cid123-engine.json'), rw_user_group)]

    async def test_shared_profile_for_local_cluster_on_request(self, network, local_host, fake_ipp, shared_profile,
                                                               chmod_calls):
        fake_ipp.client = FakeEngineClient(engines_on(local_host.self_name, 1))
        _, _, _, profile_dir = await remoteops.start_network_cluster_async(['localhost'], shared_profile_dir=True)
        assert fake_ipp.instances[0].kwargs['profile_dir'] == str(shared_profile)
        assert profile_dir == str(shared_profile)

    async def test_warns_if_localhost_autogenerated(self, network, local_host, fake_ipp, shared_profile, chmod_calls,
                                                    caplog):
        local_host.autogenerated = True
        fake_ipp.client = FakeEngineClient(engines_on(local_host.self_name, 1))
        await remoteops.start_network_cluster_async(['localhost'], shared_profile_dir=True)
        assert 'auto-generated' in caplog.text

    async def test_missing_connection_files(self, network, local_host, fake_ipp, shared_profile, instant_sleep,
                                            monkeypatch):
        """Gives up when the controller's files don't appear within 30 s (the clock jumps 5 s on each reading here)"""
        for file in (shared_profile / 'security').iterdir():
            file.unlink()

        class SteppingClock:
            now = 0.

            def time(self):
                self.now += 5.
                return self.now
        monkeypatch.setattr(remoteops, 'time', SteppingClock())

        with pytest.raises(RuntimeError, match='client file not created'):
            await remoteops.start_network_cluster_async(['localhost'], shared_profile_dir=True)

    async def test_engines_on_remote_partition(self, posix_network, cluster_host, fake_ipp, fake_ssh, shared_profile,
                                               chmod_calls):
        """The gpu partition has 64 cores; with 52 excluded, 12 single-threaded engines run through srun"""
        fake_ipp.client = FakeEngineClient(engines_on('gpu01', 12, 'gpu'))
        _, _, n_threads, _ = await remoteops.start_network_cluster_async(['login/gpu'], n_cores_to_exclude=52)

        assert fake_ipp.instances[0].engine_starts == []
        assert [(conn.ssh_host, conn.username) for conn in fake_ssh.connections] == [('login.cluster', 'sally')] * 2
        assert len(fake_ssh.commands) == 12
        prefix, payload = unwrap_bash(fake_ssh.commands[0])
        assert prefix == ['nohup', 'srun', '--pty', '--partition=gpu']
        assert payload[:4] == ['echo', 'IPEngine', '&&', 'ipengine']
        assert fake_ipp.client.dask_calls == []
        assert n_threads == 12

    async def test_debug_saves_output_of_first_remote_engine(self, posix_network, fake_ipp, fake_ssh, shared_profile,
                                                             chmod_calls, instant_sleep, monkeypatch, tmp_path):
        home = tmp_path / 'home'
        monkeypatch.setenv('HOME', str(home))
        monkeypatch.setenv('USERPROFILE', str(home))
        fake_ipp.client = FakeEngineClient(engines_on('linbox.example', 3))
        await remoteops.start_network_cluster_async(['linbox'], max_threads_per_worker=5, debug=True)

        assert len(fake_ssh.commands) == 3  # 15 usable cores, 5 threads each
        assert all(unwrap_bash(command)[1][-1] == '--debug' for command in fake_ssh.commands)
        redirects = [proc.redirects for proc in fake_ssh.connections[0].processes]
        log_file = os.path.join(str(home), 'linbox.example_ipengine.log')
        assert redirects == [[{'stdout': log_file, 'stderr': asyncssh.STDOUT}], [], []]


class TestStopNetworkCluster:
    async def test_stops_cluster_from_file(self, fake_ipp):
        await remoteops.stop_network_cluster_async('cid', shared_profile_dir='/profile')
        (cluster,) = fake_ipp.instances
        assert cluster.from_file_kwargs == {'profile_dir': '/profile', 'cluster_id': 'cid'}
        assert cluster.stopped

    def test_sync_version(self, fake_ipp):
        remoteops.stop_network_cluster('cid')
        (cluster,) = fake_ipp.instances
        assert cluster.from_file_kwargs == {'profile_dir': None, 'cluster_id': 'cid'}
        assert cluster.stopped
