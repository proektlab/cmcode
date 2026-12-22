"""
Tests for cmcode.remote.caimanlab, the `caimanlab <host>` console script that finds or starts JupyterLab on a host
and opens it in a local browser. The remoteops functions it calls are replaced by FakeRemote, asyncssh.connect by
FakeSSH and the browser by a list of opened URLs. The `clock` fixture makes waiting instantaneous.
"""
import asyncio
import inspect
import logging
from pathlib import Path, PurePosixPath, PureWindowsPath
import shlex
import sys
import tempfile
from urllib.parse import urlparse
import webbrowser

import asyncssh
import mslex
import pytest

from cmcode.remote import caimanlab, remoteops
from cmcode.remote.host_info import HostInfo
from cmcode.util import paths
from tests.unit.remote.remote_helpers import (
    FakeConnection, FakeListener, FakeSSH, add_slurm_cluster, asyncio_with, completed_process)

# run async tests with anyio's pytest plugin (the marker doesn't affect the sync tests)
pytestmark = pytest.mark.anyio

IS_WINDOWS = sys.platform == 'win32'

URL_A = 'http://localhost:8888/lab?token=aaa'
URL_B = 'http://localhost:8889/lab?token=bbb'
URL_C = 'http://localhost:8890/lab?token=ccc'
URL_D = 'http://localhost:8891/lab?token=ddd'


def anyio_backend():
    return 'asyncio'


def jupyter_list_output(servers: list[tuple[str, str]]) -> str:
    """Output of 'jupyter-lab list' for servers given as (url, notebook dir)"""
    return ''.join(['Currently running servers:\n'] + [f'{url} :: {path}\n' for url, path in servers])


class FakeRemote:
    """
    Replaces the remoteops functions that caimanlab calls:
    - get_output_from_command answers 'jupyter-lab list' with the next entry of `listings` (the last one repeats),
      and any other command with `command_output`.
    - start_command_on_host 'starts' Jupyter: it returns a task that runs until cancelled or until finish() is
      called. If exit_code is set beforehand, the task finishes at once with that code.
    - forward_remote_port calls the callback with a listener on local port 50000.
    """
    def __init__(self):
        self.listings: list[list[tuple[str, str]]] = [[]]
        self.command_output = ''
        self.exit_code: int | None = None
        self.output_calls: list[dict] = []
        self.start_calls: list[dict] = []
        self.forward_calls: list[tuple[int, object]] = []
        self.tasks: list[asyncio.Task] = []
        self._finished = asyncio.Event()

    async def get_output_from_command(self, command: str, host_spec, **kwargs) -> str:
        self.output_calls.append({'command': command, 'host_spec': host_spec, **kwargs})
        if command != 'jupyter-lab list':
            return self.command_output
        listing = self.listings.pop(0) if len(self.listings) > 1 else self.listings[0]
        return jupyter_list_output(listing)

    async def start_command_on_host(self, command: str, **kwargs) -> asyncio.Task[asyncssh.SSHCompletedProcess]:
        self.start_calls.append({'command': command, **kwargs})
        task = asyncio.create_task(self._run_jupyter())
        self.tasks.append(task)
        return task

    async def _run_jupyter(self) -> asyncssh.SSHCompletedProcess:
        if self.exit_code is None:
            await self._finished.wait()
        return completed_process('', returncode=self.exit_code)

    def finish(self, exit_code: int = 0):
        """Make the running Jupyter processes exit"""
        self.exit_code = exit_code
        self._finished.set()

    async def forward_remote_port(self, port: int, host_spec, callback):
        self.forward_calls.append((port, host_spec))
        await callback(FakeListener(50000))


@pytest.fixture
def remote(monkeypatch: pytest.MonkeyPatch) -> FakeRemote:
    fake = FakeRemote()
    monkeypatch.setattr(remoteops, 'get_output_from_command', fake.get_output_from_command)
    monkeypatch.setattr(remoteops, 'start_command_on_host', fake.start_command_on_host)
    monkeypatch.setattr(remoteops, 'forward_remote_port', fake.forward_remote_port)
    return fake


def fake_ssh(monkeypatch: pytest.MonkeyPatch) -> FakeSSH:
    fake = FakeSSH()
    monkeypatch.setattr(asyncssh, 'connect', fake.connect)
    return fake


@pytest.fixture
def browser(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """URLs opened in the (fake) web browser"""
    urls: list[str] = []
    monkeypatch.setattr(webbrowser, 'open_new_tab', urls.append)
    return urls


@pytest.fixture(autouse=True)
def log_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """New servers log to a temp file; keep those in the test's tmp dir"""
    path = tmp_path / 'logs'
    path.mkdir()
    monkeypatch.setattr(tempfile, 'tempdir', str(path))
    return path


class FakeClock:
    """Stands in for caimanlab's time module; only advances when the (fake) asyncio.sleep is called"""
    def __init__(self):
        self.now = 1000.

    def time(self) -> float:
        return self.now


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> FakeClock:
    """
    Make caimanlab's waiting instantaneous: its asyncio.sleep advances a fake clock instead of sleeping, and its
    asyncio.wait_for gives up after at most 10 ms, so check_for_exit returns at once while Jupyter is still running.
    """
    fake_clock = FakeClock()
    real_sleep, real_wait_for = asyncio.sleep, asyncio.wait_for

    async def fake_sleep(delay, result=None):
        fake_clock.now += delay
        await real_sleep(0)
        return result

    async def quick_wait_for(aw, timeout):
        return await real_wait_for(aw, timeout=None if timeout is None else min(timeout, 0.01))

    monkeypatch.setattr(caimanlab, 'asyncio', asyncio_with(sleep=fake_sleep, wait_for=quick_wait_for))
    monkeypatch.setattr(caimanlab, 'time', fake_clock)
    return fake_clock


def cluster_host(network) -> HostInfo:
    """SLURM login host 'login' (POSIX, ssh user 'sally') with partitions 'main' (default) and 'gpu'"""
    return add_slurm_cluster(network)


async def finished_task(res: asyncssh.SSHCompletedProcess) -> asyncio.Task[asyncssh.SSHCompletedProcess]:
    """A task that has already finished with the given result"""
    async def finish():
        return res
    task = asyncio.create_task(finish())
    await asyncio.sleep(0)
    return task


# ------------------------- get_path_from_host ------------------------- #

CODE = 'import caiman, os; print(os.path.dirname(caiman.__file__))'


class TestGetPathFromHost:
    async def test_posix(self, network, posix_host, remote):
        remote.command_output = 'bash: no job control in this shell\n/home/me/caiman_data\n\n'
        path = await caimanlab.get_path_from_host('linbox', CODE)
        assert isinstance(path, PurePosixPath)
        assert path == PurePosixPath('/home/me/caiman_data')
        (call,) = remote.output_calls
        assert shlex.split(call['command']) == ['python', '-c', CODE]
        assert call['host_spec'] is posix_host

    async def test_windows(self, network, remote):
        remote.command_output = 'C:\\Users\\me\\caiman_data\r\n'
        path = await caimanlab.get_path_from_host('winbox', CODE)
        assert isinstance(path, PureWindowsPath)
        assert path == PureWindowsPath('C:/Users/me/caiman_data')
        assert mslex.split(remote.output_calls[0]['command']) == ['python', '-c', CODE]

    async def test_ignores_srun_messages(self, network, remote):
        remote.command_output = ('srun: job 12 queued and waiting for resources\n/home/me/caiman_data\n'
                                 'srun: job 12 has finished\n')
        assert await caimanlab.get_path_from_host('linbox', CODE) == PurePosixPath('/home/me/caiman_data')

    async def test_no_output(self, network, remote):
        remote.command_output = 'srun: error: something\n\n'
        with pytest.raises(RuntimeError, match='did not return an output'):
            await caimanlab.get_path_from_host('linbox', CODE)

    async def test_options(self, cluster_host, remote):
        """Never runs through SLURM"""
        remote.command_output = '/x\n'
        conn = FakeConnection()
        await caimanlab.get_path_from_host('login', CODE, timeout=10, connection=conn)
        (call,) = remote.output_calls
        assert (call['host_spec'], call['timeout'], call['no_slurm'], call['connection']) == (cluster_host, 10, True, conn)


# ------------------------- get_jupyterlab_servers ------------------------- #

class TestGetJupyterlabServers:
    async def test_filters_by_notebook_dir(self, posix_host, remote):
        remote.listings = [[(URL_A, '/data'), (URL_B, '/other'), (URL_C, '/data/sub')]]
        servers = await caimanlab.get_jupyterlab_servers(posix_host, PurePosixPath('/data'))
        assert servers == {urlparse(URL_A)}

    async def test_parsed_urls(self, posix_host, remote):
        remote.listings = [[(URL_A, '/data')]]
        (server,) = await caimanlab.get_jupyterlab_servers(posix_host, PurePosixPath('/data'))
        assert (server.hostname, server.port, server.query) == ('localhost', 8888, 'token=aaa')

    async def test_windows_paths_compared_as_windows_paths(self, windows_host, remote):
        remote.listings = [[(URL_A, 'd:/DATA'), (URL_B, 'D:\\data'), (URL_C, 'D:\\other')]]
        servers = await caimanlab.get_jupyterlab_servers(windows_host, PureWindowsPath('D:\\data'))
        assert servers == {urlparse(URL_A), urlparse(URL_B)}

    async def test_ignores_malformed_lines(self, posix_host, monkeypatch):
        output = ('Currently running servers:\n'
                  'http://localhost:1/ :: /data :: extra\n'
                  'no separator /data\n'
                  f'{URL_A} :: /data\n')

        async def get_output(*args, **kwargs):
            return output
        monkeypatch.setattr(remoteops, 'get_output_from_command', get_output)
        assert await caimanlab.get_jupyterlab_servers(posix_host, PurePosixPath('/data')) == {urlparse(URL_A)}

    async def test_no_servers(self, posix_host, remote):
        assert await caimanlab.get_jupyterlab_servers(posix_host, PurePosixPath('/data')) == set()

    async def test_runs_jupyter_lab_list(self, network, posix_host, remote):
        conn = FakeConnection()
        await caimanlab.get_jupyterlab_servers('linbox', PurePosixPath('/data'), timeout=12, no_slurm=False,
                                               slurm_args='--mem=1G', connection=conn)
        assert remote.output_calls == [{'command': 'jupyter-lab list', 'host_spec': posix_host, 'timeout': 12,
                                        'no_slurm': False, 'slurm_args': '--mem=1G', 'connection': conn}]


# ------------------------- check_for_exit ------------------------- #

class TestCheckForExit:
    async def test_exited_normally(self):
        assert await caimanlab.check_for_exit(await finished_task(completed_process('', returncode=0)))

    async def test_still_running(self, clock):
        task = asyncio.create_task(asyncio.Event().wait())
        assert not await caimanlab.check_for_exit(task)  # type: ignore
        assert not task.done()  # the check must not cancel the process
        task.cancel()

    async def test_failed(self):
        task = await finished_task(completed_process('Traceback\nError: boom\n', returncode=2))
        with pytest.raises(RuntimeError, match=r'code 2\)\nOutput:\nTraceback\nError: boom'):
            await caimanlab.check_for_exit(task)

    async def test_failed_without_output_reports_code(self):
        task = await finished_task(completed_process(None, returncode=2))
        with pytest.raises(RuntimeError, match='code 2'):
            await caimanlab.check_for_exit(task)


# ------------------------- launch_new_server ------------------------- #

async def launch_new(host: HostInfo, notebook_dir: str, **kwargs):
    """Call launch_new_server on a host (not a partition)"""
    path = PureWindowsPath(notebook_dir) if host.is_pc else PurePosixPath(notebook_dir)
    return await caimanlab.launch_new_server(host, host, path, **kwargs)


class TestLaunchNewServer:
    async def test_returns_new_server_and_its_task(self, posix_host, remote, clock, log_dir):
        remote.listings = [[(URL_A, '/data')], [(URL_A, '/data'), (URL_B, '/data')]]
        conn = FakeConnection()
        server, task = await launch_new(posix_host, '/data', no_slurm=False, slurm_args='--mem=4G', show_output=True,
                                        connection=conn)
        assert server == urlparse(URL_B)
        assert task is remote.tasks[0]
        assert not task.done()

        (start,) = remote.start_calls
        log_file = Path(start.pop('output_file'))
        del start['command']  # see test_jupyter_command
        assert start == {'host_spec': posix_host, 'no_slurm': False, 'use_srun': True, 'print_output': True,
                         'connection': conn}
        assert log_file.parent == log_dir
        assert log_file.name.startswith('jupyterlab_') and log_file.suffix == '.log'
        for call in remote.output_calls:
            assert (call['no_slurm'], call['slurm_args'], call['connection']) == (False, '--mem=4G', conn)
        task.cancel()

    @pytest.mark.parametrize('platform', ['posix', 'windows'])
    async def test_jupyter_command(self, posix_host, windows_host, remote, clock, platform):
        if platform == 'posix':
            host, notebook_dir, split = posix_host, '/data/my notebooks', shlex.split
        else:
            host, notebook_dir, split = windows_host, 'D:\\my notebooks', mslex.split
        remote.listings = [[], [(URL_B, notebook_dir)]]
        await launch_new(host, notebook_dir, idle_timeout=600)
        assert split(remote.start_calls[0]['command']) == [
            'jupyter-lab', '--no-browser', f'--notebook-dir={notebook_dir}', '--ServerApp.shutdown_no_activity_timeout=600']

    async def test_no_idle_timeout_by_default(self, posix_host, remote, clock):
        remote.listings = [[], [(URL_B, '/data')]]
        await launch_new(posix_host, '/data')
        assert shlex.split(remote.start_calls[0]['command']) == ['jupyter-lab', '--no-browser', '--notebook-dir=/data']

    async def test_waits_for_server_to_appear(self, posix_host, remote, clock):
        remote.listings = [[], [], [], [(URL_B, '/data')]]
        server, _ = await launch_new(posix_host, '/data')
        assert server == urlparse(URL_B)

    async def test_servers_for_other_dirs_ignored(self, posix_host, remote, clock):
        remote.listings = [[], [(URL_B, '/other')], [(URL_B, '/other'), (URL_C, '/data')]]
        server, _ = await launch_new(posix_host, '/data')
        assert server == urlparse(URL_C)

    async def test_other_server_closing_meanwhile(self, posix_host, remote, clock):
        remote.listings = [[(URL_A, '/data'), (URL_C, '/data')], [(URL_A, '/data')], [(URL_A, '/data'), (URL_B, '/data')]]
        server, _ = await launch_new(posix_host, '/data')
        assert server == urlparse(URL_B)

    async def test_exit_before_server_appears(self, posix_host, remote, clock):
        remote.exit_code = 0
        with pytest.raises(RuntimeError, match='exited before connection'):
            await launch_new(posix_host, '/data')
        assert len(remote.start_calls) == 1  # not retried

    async def test_failure_before_server_appears(self, posix_host, remote, clock):
        remote.exit_code = 1
        with pytest.raises(RuntimeError, match='code 1'):
            await launch_new(posix_host, '/data')

    async def test_gives_up_after_three_timeouts(self, posix_host, remote, clock, caplog):
        with pytest.raises(RuntimeError, match='after 3 tries'):
            await launch_new(posix_host, '/data', launch_timeout=20)
        assert len(remote.start_calls) == 3
        assert all(task.cancelling() for task in remote.tasks)
        assert caplog.text.count('Timed out while waiting for server') == 3

    async def test_retries_when_new_server_ambiguous(self, posix_host, remote, clock, caplog):
        both = [(URL_B, '/data'), (URL_C, '/data')]
        remote.listings = [[], both, both, both + [(URL_D, '/data')]]
        server, task = await launch_new(posix_host, '/data')
        assert server == urlparse(URL_D)
        assert len(remote.start_calls) == 2
        assert remote.tasks[0].cancelling()
        assert task is remote.tasks[1]
        assert 'Could not determine which server' in caplog.text


# ------------------------- launch ------------------------- #

async def run_until_browser_opens(launch_coro, browser: list[str]) -> asyncio.Task:
    """Run caimanlab.launch until it opens the browser and return its (still running) task"""
    task = asyncio.create_task(launch_coro)
    while not browser and not task.done():
        await asyncio.sleep(0)
    if task.done():
        task.result()  # raise its error
    return task


async def interrupt(task: asyncio.Task):
    """Stop a task like Ctrl-C would"""
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task


def local_root(host: HostInfo) -> str:
    return 'C:\\data' if host.is_pc else '/data'


class TestLaunch:
    async def test_reuses_existing_server_through_port_forwarding(self, network, remote, fake_ssh, browser, clock,
                                                                   capsys):
        remote.listings = [[(URL_A, '/data')]]
        task = await run_until_browser_opens(caimanlab.launch('linbox', root_path='/data'), browser)

        assert remote.start_calls == []
        (conn,) = fake_ssh.connections
        assert remote.forward_calls == [(8888, conn)]
        assert browser == ['http://localhost:50000/lab?token=aaa']  # remote port replaced by the local one
        assert 'Access locally at http://localhost:50000/lab?token=aaa' in capsys.readouterr().out

        await interrupt(task)
        assert conn.closed

    async def test_one_ssh_connection_for_everything(self, cluster_host, remote, fake_ssh, browser, clock):
        remote.listings = [[], [], [(URL_B, '/data')]]
        task = await run_until_browser_opens(caimanlab.launch('login', root_path='/data'), browser)
        (conn,) = fake_ssh.connections
        assert (conn.ssh_host, conn.username) == ('login.cluster', 'sally')
        assert all(call['connection'] is conn for call in remote.output_calls + remote.start_calls)
        assert remote.forward_calls == [(8889, conn)]
        await interrupt(task)

    async def test_starts_server_when_none_exists(self, network, remote, fake_ssh, browser, clock):
        remote.listings = [[], [], [(URL_B, '/data')]]
        task = await run_until_browser_opens(caimanlab.launch('linbox', root_path='/data'), browser)
        assert len(remote.start_calls) == 1
        assert browser == ['http://localhost:50000/lab?token=bbb']

        remote.finish()  # e.g. Jupyter's idle timeout: launch returns
        await task

    async def test_force_new_ignores_existing_server(self, network, remote, fake_ssh, browser, clock):
        remote.listings = [[(URL_A, '/data')], [(URL_A, '/data')], [(URL_A, '/data'), (URL_B, '/data')]]
        task = await run_until_browser_opens(caimanlab.launch('linbox', force_new=True, root_path='/data'), browser)
        assert len(remote.start_calls) == 1
        assert browser == ['http://localhost:50000/lab?token=bbb']
        await interrupt(task)

    async def test_stopping_shuts_down_new_server(self, network, remote, fake_ssh, browser, clock, capsys):
        remote.listings = [[], [], [(URL_B, '/data')]]
        task = await run_until_browser_opens(caimanlab.launch('linbox', root_path='/data'), browser)
        await interrupt(task)

        (jupyter_task,) = remote.tasks
        with pytest.raises(asyncio.CancelledError):
            await jupyter_task
        assert 'Shutting down JupyterLab' in capsys.readouterr().out

    async def test_options_for_new_server(self, cluster_host, remote, fake_ssh, browser, clock):
        remote.listings = [[], [], [(URL_B, '/data')]]
        task = await run_until_browser_opens(
            caimanlab.launch('login', idle_timeout=60, slurm_args='--mem=4G', show_output=True, root_path='/data'),
            browser)
        (start,) = remote.start_calls
        assert '--ServerApp.shutdown_no_activity_timeout=60' in shlex.split(start['command'])
        assert start['print_output'] is True
        assert all(call['slurm_args'] == '--mem=4G' for call in remote.output_calls)
        await interrupt(task)

    async def test_local_server_opened_directly(self, network, local_host, remote, fake_ssh, browser, clock):
        root = local_root(local_host)
        remote.listings = [[(URL_A, root)]]
        task = await run_until_browser_opens(caimanlab.launch('localhost', root_path=root), browser)
        assert browser == [URL_A]
        assert remote.forward_calls == []
        await interrupt(task)

    async def test_partition_of_local_host_is_forwarded(self, network, local_host, remote, fake_ssh, browser, clock):
        """A server in a SLURM job is not treated as local even when this machine is the login node"""
        network.add_partition('testlocal', 'short', {'nodeA': 2})
        root = local_root(local_host)
        remote.listings = [[(URL_A, root)]]
        task = await run_until_browser_opens(caimanlab.launch('testlocal/short', root_path=root), browser)
        assert remote.forward_calls == [(8888, fake_ssh.connections[0])]
        assert browser == ['http://localhost:50000/lab?token=aaa']
        await interrupt(task)

    async def test_windows_root_path(self, network, remote, fake_ssh, browser, clock):
        """On a Windows host, root_path is a Windows path, so it matches the listed dir regardless of case and slashes"""
        remote.listings = [[(URL_A, 'd:/DATA/notebooks')]]
        task = await run_until_browser_opens(caimanlab.launch('winbox', root_path='D:\\data\\notebooks'), browser)
        assert remote.start_calls == []
        await interrupt(task)

    @pytest.mark.parametrize('host_name, expected_root, split', [
        ('linbox', '/mnt/data/caiman_data', shlex.split),
        ('winbox', 'Y:\\caiman_data', mslex.split),
    ])
    async def test_default_root_is_caiman_data_dir_on_host(self, network, remote, fake_ssh, browser, clock,
                                                           monkeypatch, host_name, expected_root, split):
        """Without root_path, the local caiman_data dir is translated for the host with the root mappings"""
        mapping = paths.EquivalentPathsByPlatform(windows_paths=['Y:\\'], posix_paths=['/mnt/data'])
        monkeypatch.setattr(paths, '_root_mappings', [mapping])
        monkeypatch.setenv('CAIMAN_DATA', 'Y:\\caiman_data' if IS_WINDOWS else '/mnt/data/caiman_data')
        remote.listings = [[], [], [(URL_B, expected_root)]]

        task = await run_until_browser_opens(caimanlab.launch(host_name), browser)
        (start,) = remote.start_calls
        assert split(start['command'])[-1] == f'--notebook-dir={expected_root}'
        await interrupt(task)

    async def test_jupyter_failing_is_an_error(self, network, remote, fake_ssh, browser, clock):
        remote.exit_code = 1
        with pytest.raises(RuntimeError):
            await caimanlab.launch('linbox', root_path='/data')
        assert browser == []
        assert fake_ssh.connections[0].closed

    async def test_slurm_option_uses_default_partition(self, cluster_host, remote, fake_ssh, browser, clock):
        remote.listings = [[(URL_A, '/data')]]
        task = await run_until_browser_opens(caimanlab.launch('login', no_slurm=False, root_path='/data'), browser)
        await interrupt(task)
        call = remote.output_calls[0]
        context, _ = remoteops.resolve_host(call['host_spec'], no_slurm=call['no_slurm'])
        assert context is cluster_host.partitions['main']


# ------------------------- command line ------------------------- #

class TestHandleArgs:
    def test_defaults(self):
        """Options that aren't given are left out, so that launch's own defaults apply"""
        opts = caimanlab.handle_args(['linbox'])
        assert set(opts) == {'host_spec', 'force_new', 'log_level', 'slurm', 'show_output'}
        assert opts['host_spec'] == 'linbox'
        assert opts['log_level'] == 'WARNING'
        assert opts['slurm'] is False
        assert opts['show_output'] is False

    def test_force_new_flags(self):
        assert caimanlab.handle_args(['linbox', '-f'])['force_new'] is True
        assert caimanlab.handle_args(['linbox', '--force-new'])['force_new'] is True
        assert caimanlab.handle_args(['linbox', '--no-force-new'])['force_new'] is False

    def test_slurm_flags(self):
        assert caimanlab.handle_args(['linbox', '--slurm'])['slurm'] is True
        assert caimanlab.handle_args(['linbox', '--no-slurm'])['slurm'] is False

    def test_values(self):
        opts = caimanlab.handle_args(['login/gpu', '--slurm-args=--mem=4G --time=60', '-l', 'debug',
                                      '-p', '/data/notebooks', '--show-output', '--idle-timeout', '600'])
        assert opts['host_spec'] == 'login/gpu'
        assert opts['slurm_args'] == '--mem=4G --time=60'
        assert opts['log_level'] == 'debug'
        assert opts['root_path'] == '/data/notebooks'
        assert opts['show_output'] is True
        assert int(opts['idle_timeout']) == 600

    def test_host_defaults_to_localhost(self):
        assert caimanlab.handle_args([])['host_spec'] == 'localhost'

    def test_launch_timeout_is_number(self):
        assert caimanlab.handle_args(['linbox', '--launch-timeout', '600'])['launch_timeout'] == 600


class TestMain:
    @pytest.fixture
    def launch_calls(self, monkeypatch: pytest.MonkeyPatch) -> list[dict]:
        """Replace launch (recording its arguments, which must be ones the real launch takes) and setup_logging"""
        calls = []
        launch_params = inspect.signature(caimanlab.launch).parameters

        async def fake_launch(**kwargs):
            assert set(kwargs) <= set(launch_params)
            calls.append(kwargs)
        monkeypatch.setattr(caimanlab, 'launch', fake_launch)
        monkeypatch.setattr(caimanlab, 'setup_logging', lambda level: calls.append({'log_level': level}))
        return calls

    def test_translates_options_for_launch(self, launch_calls):
        caimanlab.main(['linbox', '--slurm', '-l', 'info', '-p', '/data'])
        logging_call, launch_kwargs = launch_calls
        assert logging_call == {'log_level': logging.INFO}
        assert launch_kwargs['host_spec'] == 'linbox'
        assert launch_kwargs['no_slurm'] is False
        assert launch_kwargs['root_path'] == '/data'
        assert launch_kwargs['show_output'] is False

    def test_no_slurm_by_default(self, launch_calls):
        caimanlab.main(['linbox'])
        assert launch_calls[-1]['no_slurm'] is True

    def test_invalid_log_level(self, launch_calls, capsys):
        with pytest.raises(SystemExit) as exc_info:
            caimanlab.main(['linbox', '-l', 'loud'])
        assert exc_info.value.code == 1
        assert 'Invalid logging level loud' in capsys.readouterr().err
        assert launch_calls == []
