"""
Tests for cmcode.remote.remoteops, except the ipyparallel cluster (see test_remoteops_cluster.py).
asyncssh.connect is replaced by FakeSSH (see remote_helpers), so nothing is run and no network is used.
Commands sent over SSH are checked by parsing them as the remote shell would (shlex for POSIX, mslex for Windows).
"""
import asyncio
from dataclasses import replace
import importlib.util
import shlex

import asyncssh
import mslex
import pytest

from cmcode.remote import remoteops
from cmcode.remote.host_info import HostInfo, NetworkInfo, PartitionInfo
from cmcode.util.types import UnknownHostError
from tests.unit.remote.remote_helpers import (
    FakeConnection, FakeProcess, FakeSSH, add_slurm_cluster, asyncio_with, completed_process, respond_with, unwrap_bash)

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


def run_tokens(host: HostInfo, command: str) -> list[str]:
    """Tokens of the command that actually runs: for POSIX hosts, the payload of 'bash -ic' (with nothing before it)"""
    if host.is_pc:
        return mslex.split(command)
    prefix, payload = unwrap_bash(command)
    assert prefix == []
    return payload


# ------------------------- asyncio helpers ------------------------- #

class TestMakeSync:
    def test_returns_result(self):
        async def add(a, b=0):
            await asyncio.sleep(0)
            return a + b
        assert remoteops.make_sync(add)(1, b=2) == 3

    def test_propagates_exception(self):
        async def fail():
            raise ValueError('boom')
        with pytest.raises(ValueError, match='boom'):
            remoteops.make_sync(fail)()


class TestFinishTask:
    def test_waits_for_task_and_returns_its_result(self):
        async def start(x):
            async def work():
                await asyncio.sleep(0)
                return x * 2
            return asyncio.create_task(work())
        assert remoteops.finish_task(start)(21) == 42

    def test_propagates_task_exception(self):
        async def start():
            async def work():
                raise ValueError('boom')
            return asyncio.create_task(work())
        with pytest.raises(ValueError, match='boom'):
            remoteops.finish_task(start)()


# ------------------------- resolve_host ------------------------- #

class TestResolveHost:
    def test_host_name(self, network, posix_host):
        assert remoteops.resolve_host('linbox') == (posix_host, posix_host)

    def test_prefers_default_partition(self, cluster_host):
        context, host = remoteops.resolve_host('login')
        assert context is cluster_host.partitions['main']
        assert host is cluster_host

    def test_no_slurm_gives_host(self, cluster_host):
        assert remoteops.resolve_host('login', no_slurm=True) == (cluster_host, cluster_host)

    def test_explicit_partition(self, cluster_host):
        assert remoteops.resolve_host('login/gpu') == (cluster_host.partitions['gpu'], cluster_host)

    def test_context_passed_through(self, cluster_host):
        gpu = cluster_host.partitions['gpu']
        assert remoteops.resolve_host(gpu, no_slurm=True) == (gpu, cluster_host)

    def test_unknown_host(self, network):
        with pytest.raises(UnknownHostError):
            remoteops.resolve_host('nobody')


# ------------------------- launch_command_on_host ------------------------- #

async def launched_command(fake_ssh: FakeSSH, host_spec: str | HostInfo | PartitionInfo,
                           command: str = 'python -V', **kwargs) -> str:
    """Run launch_command_on_host and return the command line it sent over SSH"""
    await remoteops.launch_command_on_host(command, host_spec, **kwargs)
    return fake_ssh.commands[-1]


ENVIRONMENTS = [
    pytest.param({}, [], id='no-env'),
    pytest.param({'env_name': 'caiman'}, ['conda', 'run', '-n', 'caiman', '--live-stream'], id='conda-name'),
    pytest.param({'env_dir': '/opt/envs/caiman'}, ['conda', 'run', '-p', '/opt/envs/caiman', '--live-stream'],
                 id='conda-prefix'),
    pytest.param({'env_is_pixi': True, 'env_name': 'dev', 'env_dir': '/home/me/code'},
                 ['pixi', 'run', '-m', '/home/me/code/pixi.toml', '-e', 'dev'], id='pixi'),
    pytest.param({'env_is_pixi': True, 'env_name': 'dev'}, ['pixi', 'run', '-e', 'dev'], id='pixi-env-only'),
    pytest.param({'env_is_pixi': True, 'env_dir': '/home/me/code'}, ['pixi', 'run', '-m', '/home/me/code/pixi.toml'],
                 id='pixi-manifest-only'),
    pytest.param({'env_is_pixi': True}, ['pixi', 'run'], id='pixi-defaults'),
]


class TestLaunchCommandEnvironment:
    @pytest.mark.parametrize('platform', ['posix', 'windows'])
    @pytest.mark.parametrize('env, env_prefix', ENVIRONMENTS)
    async def test_runs_in_environment(self, fake_ssh, posix_host, windows_host, platform, env, env_prefix):
        host = replace(posix_host if platform == 'posix' else windows_host, **env)
        command = await launched_command(fake_ssh, host, 'python -V')
        assert run_tokens(host, command) == env_prefix + ['python', '-V']

    async def test_conda_name_and_prefix_conflict(self, fake_ssh, posix_host):
        host = replace(posix_host, env_name='caiman', env_dir='/opt/envs/caiman')
        with pytest.raises(RuntimeError, match='env_name and env_dir'):
            await remoteops.launch_command_on_host('python -V', host)
        assert fake_ssh.connections == []

    @pytest.mark.parametrize('platform, env, expected_arg', [
        pytest.param('posix', {'env_dir': '/opt/my envs/caiman'}, '/opt/my envs/caiman', id='posix-conda-prefix'),
        pytest.param('windows', {'env_is_pixi': True, 'env_dir': 'C:\\Users\\Jane Doe\\code'},
                     'C:\\Users\\Jane Doe\\code/pixi.toml', id='windows-pixi-manifest'),
    ])
    async def test_env_dir_with_space_stays_one_argument(self, fake_ssh, posix_host, windows_host, platform, env,
                                                         expected_arg):
        host = replace(posix_host if platform == 'posix' else windows_host, **env)
        command = await launched_command(fake_ssh, host, 'python -V')
        assert expected_arg in run_tokens(host, command)


class TestLaunchCommandShell:
    async def test_posix_runs_in_interactive_bash(self, network, fake_ssh):
        """bash -i so that .bashrc sets up conda/pixi"""
        command = await launched_command(fake_ssh, 'linbox', 'echo "a b" && ls')
        assert unwrap_bash(command) == ([], ['echo', 'a b', '&&', 'ls'])

    async def test_windows_runs_command_directly(self, network, fake_ssh):
        assert await launched_command(fake_ssh, 'winbox', 'python -V') == 'python -V'

    async def test_nohup_on_posix(self, network, fake_ssh):
        command = await launched_command(fake_ssh, 'linbox', 'python -V', nohup=True)
        assert unwrap_bash(command) == (['nohup'], ['python', '-V'])

    async def test_nohup_with_wait_echoes_string_first(self, network, fake_ssh):
        """The process goes to the background, so the string waited for is echoed before it starts"""
        fake_ssh.respond = respond_with('IPEngine\n')
        command = await launched_command(fake_ssh, 'linbox', 'ipengine', nohup=True, wait_for_str='IPEngine')
        assert unwrap_bash(command) == (['nohup'], ['echo', 'IPEngine', '&&', 'ipengine'])

    async def test_nohup_ignored_on_windows(self, network, fake_ssh):
        fake_ssh.respond = respond_with('IPEngine\n')
        command = await launched_command(fake_ssh, 'winbox', 'ipengine', nohup=True, wait_for_str='IPEngine')
        assert command == 'ipengine'


class TestLaunchCommandSlurm:
    async def test_sbatch_on_default_partition(self, cluster_host, fake_ssh):
        tokens = shlex.split(await launched_command(fake_ssh, 'login', 'python -V'))
        assert tokens[:2] == ['sbatch', '--ntasks=1']
        assert tokens[2].startswith('--wrap=')
        assert unwrap_bash(tokens[2].removeprefix('--wrap=')) == ([], ['python', '-V'])
        assert tokens[3:] == ['--partition=main']

    async def test_srun(self, cluster_host, fake_ssh):
        command = await launched_command(fake_ssh, 'login', 'python -V', use_srun=True)
        assert unwrap_bash(command) == (['srun', '--pty', '--partition=main'], ['python', '-V'])

    async def test_slurm_opts_kept(self, cluster_host, fake_ssh):
        command = await launched_command(fake_ssh, 'login', 'python -V', use_srun=True, slurm_opts='--mem=4G --time=10')
        assert unwrap_bash(command)[0] == ['srun', '--pty', '--mem=4G', '--time=10', '--partition=main']

    async def test_partition_in_slurm_opts_not_overridden(self, cluster_host, fake_ssh):
        command = await launched_command(fake_ssh, 'login', 'python -V', use_srun=True, slurm_opts='--partition=gpu')
        assert unwrap_bash(command)[0] == ['srun', '--pty', '--partition=gpu']

    async def test_explicit_partition(self, cluster_host, fake_ssh):
        command = await launched_command(fake_ssh, 'login/gpu', 'python -V', use_srun=True)
        assert unwrap_bash(command)[0] == ['srun', '--pty', '--partition=gpu']

    async def test_no_slurm(self, cluster_host, fake_ssh):
        command = await launched_command(fake_ssh, 'login', 'python -V', no_slurm=True)
        assert unwrap_bash(command) == ([], ['python', '-V'])

    async def test_nohup_srun_with_wait(self, cluster_host, fake_ssh):
        """How start_network_cluster launches engines on a remote partition"""
        fake_ssh.respond = respond_with('IPEngine\n')
        command = await launched_command(fake_ssh, 'login/gpu', 'ipengine', use_srun=True, nohup=True,
                                         wait_for_str='IPEngine')
        assert unwrap_bash(command) == (['nohup', 'srun', '--pty', '--partition=gpu'],
                                        ['echo', 'IPEngine', '&&', 'ipengine'])


class TestLaunchCommandConnection:
    async def test_connects_with_ssh_name_and_user(self, cluster_host, fake_ssh):
        await remoteops.launch_command_on_host('python -V', 'login', no_slurm=True)
        (conn,) = fake_ssh.connections
        assert (conn.ssh_host, conn.username) == ('login.cluster', 'sally')

    async def test_default_user(self, network, fake_ssh):
        await remoteops.launch_command_on_host('python -V', 'linbox')
        (conn,) = fake_ssh.connections
        assert conn.ssh_host == 'linbox.example'
        assert conn.username == ()  # asyncssh's "not specified"

    async def test_own_connection_closed(self, network, fake_ssh):
        await remoteops.launch_command_on_host('python -V', 'linbox')
        assert fake_ssh.connections[0].closed

    async def test_existing_connection_used_and_left_open(self, network, fake_ssh):
        conn = FakeConnection()
        proc = await remoteops.launch_command_on_host('python -V', 'linbox', existing_connection=conn)
        assert fake_ssh.connections == []
        assert conn.processes == [proc]
        assert not conn.closed

    async def test_process_options(self, network, fake_ssh):
        """No stdin, and stderr merged into stdout"""
        await remoteops.launch_command_on_host('python -V', 'linbox')
        assert fake_ssh.connections[0].process_kwargs == [{'stdin': asyncssh.DEVNULL, 'stderr': asyncssh.STDOUT}]

    async def test_returns_after_string_seen(self, network, fake_ssh):
        fake_ssh.respond = respond_with('loading\nIPEngine started\nmore output\n')
        proc = await remoteops.launch_command_on_host('ipengine', 'linbox', wait_for_str='IPEngine')
        assert isinstance(proc, FakeProcess)
        assert proc.stdout.lines == ['more output\n']  # the rest is left for the caller

    async def test_eof_before_string_seen(self, network, fake_ssh):
        fake_ssh.respond = respond_with('loading\nfailed\n')
        with pytest.raises(RuntimeError, match='EOF'):
            await remoteops.launch_command_on_host('ipengine', 'linbox', wait_for_str='IPEngine')


# ------------------------- monitor_process ------------------------- #

async def monitor(proc: FakeProcess, conn: FakeConnection | None, **kwargs) -> asyncssh.SSHCompletedProcess:
    """monitor_process on a fake process"""
    return await remoteops.monitor_process(proc, conn, **kwargs)  # type: ignore


class TestMonitorProcess:
    async def test_returns_output(self):
        res = await monitor(FakeProcess('cmd', 'line 1\nline 2\n'), conn=None)
        assert res.returncode == 0
        assert res.stdout == 'line 1\nline 2\n'

    async def test_check_raises_on_failure(self):
        with pytest.raises(asyncssh.ProcessError):
            await monitor(FakeProcess('cmd', exit_status=3), conn=None, check=True)

    async def test_failure_returned_without_check(self):
        res = await monitor(FakeProcess('cmd', exit_status=3), conn=None, check=False)
        assert res.returncode == 3

    async def test_print_output(self, capsys):
        res = await monitor(FakeProcess('cmd', 'line 1\nline 2\n'), conn=None, print_output=True)
        assert capsys.readouterr().out == 'line 1\nline 2\n'
        assert res.stdout == ''  # docstring: then the returned object doesn't contain the output

    async def test_output_file(self, tmp_path):
        log_file = tmp_path / 'out.log'
        await monitor(FakeProcess('cmd', 'line 1\nline 2\n'), conn=None, output_file=str(log_file))
        assert log_file.read_text() == 'line 1\nline 2\n'

    async def test_closes_connection(self):
        conn = FakeConnection()
        await monitor(FakeProcess('cmd'), conn=conn)
        assert conn.closed

    async def test_closes_connection_on_error(self):
        conn = FakeConnection()
        with pytest.raises(asyncssh.ProcessError):
            await monitor(FakeProcess('cmd', exit_status=1), conn=conn, check=True)
        assert conn.closed

    async def test_timeout_closes_process(self):
        proc = FakeProcess('cmd', hang=True)
        conn = FakeConnection()
        with pytest.raises(RuntimeError, match='timed out, closed'):
            await monitor(proc, conn=conn, timeout=0.01)
        assert proc.closed
        assert not proc.killed
        assert conn.closed

    async def test_timeout_kills_process_that_does_not_close(self, monkeypatch):
        """The process gets 30 s to close before being killed; that wait is shortened here"""
        real_wait_for = asyncio.wait_for

        async def short_wait_for(aw, timeout):
            return await real_wait_for(aw, timeout=min(timeout, 0.01))
        monkeypatch.setattr(remoteops, 'asyncio', asyncio_with(wait_for=short_wait_for))

        proc = FakeProcess('cmd', hang=True, close_works=False)
        with pytest.raises(RuntimeError, match='timed out, killed'):
            await monitor(proc, conn=None, timeout=0.01)
        assert proc.killed


# ------------------------- start/run command or script ------------------------- #

class TestStartCommandOnHost:
    async def test_runs_command_on_own_connection(self, network, fake_ssh):
        fake_ssh.respond = respond_with('hi\n')
        task = await remoteops.start_command_on_host('echo hi', host_spec='linbox')
        res = await task
        assert res.stdout == 'hi\n'
        (conn,) = fake_ssh.connections
        assert conn.ssh_host == 'linbox.example'
        assert unwrap_bash(conn.commands[0]) == ([], ['echo', 'hi'])
        assert conn.closed  # once the process is done

    async def test_given_connection_left_open(self, network, fake_ssh):
        conn = FakeConnection(respond=respond_with('hi\n'))
        task = await remoteops.start_command_on_host('echo hi', host_spec='linbox', connection=conn)
        assert (await task).stdout == 'hi\n'
        assert fake_ssh.connections == []
        assert not conn.closed

    async def test_sbatch_with_output_file_not_supported(self, cluster_host, fake_ssh, tmp_path):
        with pytest.raises(NotImplementedError):
            await remoteops.start_command_on_host('python -V', host_spec='login', output_file=str(tmp_path / 'log'))
        assert fake_ssh.connections == []

    async def test_srun_on_partition(self, cluster_host, fake_ssh):
        task = await remoteops.start_command_on_host('python -V', host_spec='login', use_srun=True, slurm_opts='--mem=4G')
        await task
        assert unwrap_bash(fake_ssh.commands[0]) == (['srun', '--pty', '--mem=4G', '--partition=main'], ['python', '-V'])
        assert fake_ssh.connections[0].username == 'sally'

    async def test_no_check_by_default(self, network, fake_ssh):
        fake_ssh.respond = respond_with(exit_status=2)
        task = await remoteops.start_command_on_host('false', host_spec='linbox')
        assert (await task).returncode == 2

    async def test_check(self, network, fake_ssh):
        fake_ssh.respond = respond_with(exit_status=2)
        task = await remoteops.start_command_on_host('false', host_spec='linbox', check=True)
        with pytest.raises(asyncssh.ProcessError):
            await task


class TestStartScriptOnHost:
    async def test_runs_python_module_with_args(self, network, posix_host, fake_ssh):
        task = await remoteops.start_script_on_host('cnmf_gridsearch', ['/data/sess.pkl', '--wait'], host_spec='linbox')
        await task
        tokens = run_tokens(posix_host, fake_ssh.commands[0])
        assert tokens[:2] == ['python', '-m']
        assert tokens[2].endswith('.cnmf_gridsearch')
        assert tokens[3:] == ['/data/sess.pkl', '--wait']

    async def test_args_used_as_given(self, network, posix_host, fake_ssh):
        """Arguments aren't quoted here; callers quote them (see SessionAnalysis.do_cnmf_gridsearch_remote)"""
        task = await remoteops.start_script_on_host('cnmf_gridsearch', ["'/my data/sess.pkl'"], host_spec='linbox')
        await task
        assert run_tokens(posix_host, fake_ssh.commands[0])[3:] == ['/my data/sess.pkl']

    async def test_module_is_in_script_package(self, network, posix_host, fake_ssh):
        task = await remoteops.start_script_on_host('cnmf_gridsearch', host_spec='linbox')
        await task
        module = run_tokens(posix_host, fake_ssh.commands[0])[2]
        assert module == 'cmcode.script.cnmf_gridsearch'
        assert importlib.util.find_spec(module) is not None


class TestRunSync:
    def test_run_command_on_host(self, network, fake_ssh):
        fake_ssh.respond = respond_with('hi\n')
        res = remoteops.run_command_on_host('echo hi', host_spec='linbox')
        assert res.stdout == 'hi\n'
        assert fake_ssh.connections[0].closed

    def test_run_script_on_host(self, network, posix_host, fake_ssh):
        remoteops.run_script_on_host('cnmf_gridsearch', ['x'], host_spec='linbox')
        assert run_tokens(posix_host, fake_ssh.commands[0])[-1] == 'x'


# ------------------------- output of commands ------------------------- #

@pytest.mark.parametrize('stdout, expected', [
    pytest.param(b'caf\xc3\xa9\n', 'café\n', id='bytes'),
    pytest.param('text\n', 'text\n', id='str'),
    pytest.param(None, None, id='none'),
])
def test_get_string_output(stdout, expected):
    assert remoteops.get_string_output(completed_process(stdout)) == expected


class TestGetOutputFromCommand:
    async def test_returns_stdout(self, network, fake_ssh):
        fake_ssh.respond = respond_with('/home/me\n')
        assert await remoteops.get_output_from_command('pwd', 'linbox') == '/home/me\n'

    async def test_srun_on_partition(self, cluster_host, fake_ssh):
        fake_ssh.respond = respond_with('out\n')
        await remoteops.get_output_from_command('hostname', 'login', slurm_args='--time=5')
        assert unwrap_bash(fake_ssh.commands[0]) == (['srun', '--pty', '--time=5', '--partition=main'], ['hostname'])

    async def test_no_slurm(self, cluster_host, fake_ssh):
        fake_ssh.respond = respond_with('out\n')
        await remoteops.get_output_from_command('hostname', 'login', no_slurm=True)
        assert unwrap_bash(fake_ssh.commands[0]) == ([], ['hostname'])

    async def test_uses_given_connection(self, network, fake_ssh):
        conn = FakeConnection(respond=respond_with('out\n'))
        assert await remoteops.get_output_from_command('hostname', 'linbox', connection=conn) == 'out\n'
        assert fake_ssh.connections == []
        assert not conn.closed

    async def test_failure_raises(self, network, fake_ssh):
        fake_ssh.respond = respond_with('No such file\n', exit_status=1)
        with pytest.raises(asyncssh.ProcessError):
            await remoteops.get_output_from_command('cat x', 'linbox')

    async def test_killed_process_raises_with_output(self, network, fake_ssh):
        """A signal leaves exit_status unset, so asyncssh's check doesn't raise; the return code is checked instead"""
        fake_ssh.respond = respond_with('partial\n', killed_by_signal=True)
        with pytest.raises(RuntimeError, match=r'code -15\)\nOutput:\npartial'):
            await remoteops.get_output_from_command('long job', 'linbox')

    async def test_no_output_raises(self, network, monkeypatch):
        async def start_command(*args, **kwargs):
            async def finished():
                return completed_process(None)
            return asyncio.create_task(finished())
        monkeypatch.setattr(remoteops, 'start_command_on_host', start_command)
        with pytest.raises(RuntimeError, match='no output'):
            await remoteops.get_output_from_command('cmd', 'linbox')


# ------------------------- port forwarding ------------------------- #

class TestForwardRemotePort:
    async def test_connects_to_host_and_forwards_port(self, cluster_host, fake_ssh):
        seen = []

        async def callback(listener):
            (conn,) = fake_ssh.connections
            seen.append((listener.get_port(), conn.closed))
        await remoteops.forward_remote_port(8888, 'login', callback)

        (conn,) = fake_ssh.connections
        assert (conn.ssh_host, conn.username) == ('login.cluster', 'sally')
        assert conn.forwards == [('localhost', 0, 'localhost', 8888)]  # any free local port
        assert seen == [(conn.local_port, False)]  # callback runs while connected
        assert conn.closed

    async def test_reuses_existing_connection(self, network, fake_ssh):
        conn = FakeConnection(local_port=12345)
        ports = []

        async def callback(listener):
            ports.append(listener.get_port())
        await remoteops.forward_remote_port(8888, conn, callback)
        assert ports == [12345]
        assert conn.forwards == [('localhost', 0, 'localhost', 8888)]
        assert fake_ssh.connections == []
        assert not conn.closed
