"""Tests for cmcode.util.cluster. Process pools and ipyparallel are faked except for one smoke test."""
from concurrent.futures.process import BrokenProcessPool

from ipyparallel import Client
import pytest
from typing import cast

from cmcode.remote import host_info, remoteops
from cmcode.remote.host_info import HostInfo
from cmcode.util import cluster
from cmcode.util.cluster import Cluster, ClusterInfo, FuturesDviewAdapter, IppClusterInfo


class FakeExecutor:
    """Stand-in for ProcessPoolExecutor that runs synchronously"""
    instances: list['FakeExecutor'] = []

    def __init__(self, max_workers: int):
        self.max_workers = max_workers
        self.broken = False
        self.is_shutdown = False
        FakeExecutor.instances.append(self)

    def map(self, fn, args):
        if self.broken:
            raise BrokenProcessPool('worker died')
        return map(fn, args)

    def shutdown(self):
        self.is_shutdown = True


@pytest.fixture
def fake_executor(monkeypatch):
    FakeExecutor.instances = []
    monkeypatch.setattr(cluster, 'ProcessPoolExecutor', FakeExecutor)
    return FakeExecutor


class FakeClient(Client):
    """ipyparallel Client that doesn't connect to anything"""
    ids = [0, 1, 2]

    def __init__(self):
        pass

    def __getitem__(self, key):
        return ('view', key)

    def close(self, *args, **kwargs):
        pass

    def __del__(self):
        pass


class TestFuturesDviewAdapter:
    def test_real_process_pool(self):
        adapter = FuturesDviewAdapter(max_workers=1)
        try:
            assert adapter.map_sync(abs, [-1, -2, 3]) == [1, 2, 3]
        finally:
            adapter.executor.shutdown()

    def test_dview_interface(self, fake_executor):
        adapter = FuturesDviewAdapter(max_workers=3)
        assert len(adapter) == 3
        assert adapter.client.profile == 'default'
        assert adapter.map(abs, [-1, 2]) == [1, 2]
        async_res = adapter.map_async(abs, [-4, -5])
        assert async_res.get() == [4, 5]
        assert list(async_res) == [4, 5]
        adapter.results.clear()
        adapter.clear()

    def test_restarts_broken_pool(self, fake_executor):
        adapter = FuturesDviewAdapter(max_workers=2)
        first = cast(FakeExecutor, adapter.executor)
        first.broken = True
        assert adapter.map_sync(abs, [-1, -2]) == [1, 2]
        assert first.is_shutdown
        assert adapter.executor is not first
        assert cast(FakeExecutor, adapter.executor).max_workers == 2


class TestClusterInfo:
    def test_single(self):
        info = ClusterInfo(None)
        assert info.dview is None and info.ncores == 1

    def test_pool_like(self, fake_executor):
        adapter = FuturesDviewAdapter(max_workers=3)
        info = ClusterInfo(adapter, ncores=3)
        assert info.dview is adapter and info.ncores == 3

    def test_ipyparallel_client(self):
        info = ClusterInfo(FakeClient(), ipp_info=IppClusterInfo('cid', None))
        assert info.ncores == 3  # number of engines, not the ncores argument
        assert info.dview == ('view', slice(None))


@pytest.fixture
def four_core_localhost(monkeypatch):
    monkeypatch.setattr(host_info, 'get_localhost_info',
                        lambda: HostInfo(name='me', self_name='me', is_pc=False, n_cores=4))


class TestCluster:
    def test_auto_starts_with_default_params(self):
        c = Cluster(backend='single')
        assert c.info is None
        assert c.dview is None
        assert c.info is not None
        assert c.ncores == 1

    def test_futures_backend(self, fake_executor, four_core_localhost):
        c = Cluster()
        c.start(backend='futures', n_cores_to_exclude=1)
        assert isinstance(c.dview, FuturesDviewAdapter)
        assert c.ncores == 3
        assert c.dview.executor.max_workers == 3

        executor = c.dview.executor
        c.shutdown()
        assert executor.is_shutdown
        assert c.info is None

    def test_restart_shuts_down_previous(self, fake_executor, four_core_localhost):
        c = Cluster()
        c.start(backend='futures')
        first = c.dview.executor
        c.start(backend='single')
        assert first.is_shutdown
        assert c.dview is None

    @pytest.mark.parametrize('kwargs', [{'threaded': True}, {'host_specs': ['other']}])
    def test_ipyparallel_only_features(self, four_core_localhost, kwargs):
        with pytest.raises(Exception, match='ipyparallel'):
            Cluster().start(backend='futures', **kwargs)

    def test_other_backend_uses_caiman(self, monkeypatch, four_core_localhost):
        setup_calls, stop_calls = [], []
        def fake_setup(**kwargs):
            setup_calls.append(kwargs)
            return None, 'dview', 3
        monkeypatch.setattr(cluster, 'setup_cluster', fake_setup)
        monkeypatch.setattr(cluster, 'stop_server', lambda dview: stop_calls.append(dview))

        c = Cluster()
        c.start(backend='multiprocessing', n_cores_to_exclude=2)
        assert setup_calls == [{'backend': 'multiprocessing', 'n_processes': 2, 'ignore_preexisting': True}]
        assert c.dview == 'dview' and c.ncores == 3
        c.shutdown()
        assert stop_calls == ['dview']

    @pytest.fixture
    def fake_network_cluster(self, monkeypatch):
        calls = {'start': [], 'stop': []}
        def start(**kwargs):
            calls['start'].append(kwargs)
            return FakeClient(), 'cid', 3, '/profile'
        monkeypatch.setattr(remoteops, 'start_network_cluster', start)
        monkeypatch.setattr(remoteops, 'stop_network_cluster', lambda **kwargs: calls['stop'].append(kwargs))
        return calls

    def test_ipyparallel_local(self, fake_network_cluster):
        c = Cluster()
        c.start(backend='ipyparallel', n_cores_to_exclude=2)
        (args,) = fake_network_cluster['start']
        assert args == {'host_specs': ['localhost'], 'debug': False, 'shared_profile_dir': False,
                        'n_cores_to_exclude': 2, 'max_threads_per_worker': 1}
        assert c.ncores == 3
        assert c.ipp_info == IppClusterInfo(cluster_id='cid', shared_profile_dir='/profile')

        c.shutdown()
        assert fake_network_cluster['stop'] == [{'cluster_id': 'cid', 'shared_profile_dir': '/profile'}]
        assert c.info is None

    def test_ipyparallel_remote_threaded(self, fake_network_cluster):
        Cluster().start(backend='ipyparallel', host_specs=['a', 'b'], threaded=None, ipp_cluster_args={'debug': True})
        (args,) = fake_network_cluster['start']
        assert args['host_specs'] == ['a', 'b']
        assert args['shared_profile_dir'] is True
        assert args['debug'] is True
        assert 'max_threads_per_worker' not in args  # threaded=None means threaded for ipyparallel
