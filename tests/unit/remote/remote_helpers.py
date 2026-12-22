"""
Fakes and builders shared by the tests of cmcode.remote (plain helpers, no fixtures).

FakeSSH.connect replaces asyncssh.connect. Each call makes a FakeConnection, which records the commands it
is asked to run and answers each one with a FakeProcess made by a "responder" function (command -> FakeProcess).
Nothing touches the network.
"""
import asyncio
from collections.abc import Callable
import shlex
from types import SimpleNamespace
from typing import Any

import asyncssh

from cmcode.remote.host_info import HostInfo, NetworkInfo


class FakeStdout:
    """Minimal stand-in for an SSHReader: readline() returns '' at EOF, and async iteration yields lines"""
    def __init__(self, text: str):
        self.lines = text.splitlines(keepends=True)

    async def readline(self) -> str:
        return self.lines.pop(0) if self.lines else ''

    def __aiter__(self):
        return self

    async def __anext__(self) -> str:
        line = await self.readline()
        if line == '':
            raise StopAsyncIteration
        return line

    def take_unread(self) -> str:
        """Remove and return everything not read yet (like SSHClientProcess.collect_output)"""
        rest = ''.join(self.lines)
        self.lines = []
        return rest


class FakeProcess:
    """
    Stand-in for asyncssh.SSHClientProcess with canned output and exit status.
    killed_by_signal: the process ends from a signal, so exit_status is None and returncode is negative
        (asyncssh's wait(check=True) only raises for a non-zero exit_status).
    hang: wait() doesn't return until close() is called.
    close_works: if False, close() doesn't end the process (so wait_closed() never returns).
    """
    def __init__(self, command: str, output: str = '', exit_status: int = 0, killed_by_signal: bool = False,
                 hang: bool = False, close_works: bool = True):
        self.command = command
        self.stdout = FakeStdout(output)
        self.exit_status = None if killed_by_signal else exit_status
        self.exit_signal = ('TERM', False, '', '') if killed_by_signal else None
        self.returncode = -15 if killed_by_signal else exit_status
        self.hang = hang
        self.close_works = close_works
        self.closed = False
        self.killed = False
        self.redirects: list[dict[str, Any]] = []
        self._ended = asyncio.Event()

    async def wait(self, check: bool = False, timeout: float | None = None) -> asyncssh.SSHCompletedProcess:
        if self.hang:
            await self._ended.wait()
        stdout = self.stdout.take_unread()
        if check and self.exit_status:
            raise asyncssh.ProcessError(None, self.command, None, self.exit_status, self.exit_signal,
                                        self.returncode, stdout, '')
        return completed_process(stdout, returncode=self.returncode, exit_status=self.exit_status,
                                 command=self.command)

    def close(self):
        self.closed = True
        if self.close_works:
            self._ended.set()

    async def wait_closed(self):
        await self._ended.wait()

    def kill(self):
        self.killed = True

    async def redirect(self, **kwargs):
        self.redirects.append(kwargs)


def completed_process(stdout: str | bytes | None = '', returncode: int | None = 0, exit_status: int | None = None,
                      command: str = 'cmd') -> asyncssh.SSHCompletedProcess:
    """An SSHCompletedProcess as returned by SSHClientProcess.wait()"""
    if exit_status is None and returncode is not None and returncode >= 0:
        exit_status = returncode
    return asyncssh.SSHCompletedProcess(
        env=None, command=command, subsystem=None, exit_status=exit_status, exit_signal=None,
        returncode=returncode, stdout=stdout, stderr='')


type Responder = Callable[[str], FakeProcess]


def succeed(command: str) -> FakeProcess:
    """Default responder: every command succeeds without output"""
    return FakeProcess(command)


def respond_with(output: str = '', **process_kwargs) -> Responder:
    """Responder that gives every command the same output (and other FakeProcess options)"""
    return lambda command: FakeProcess(command, output, **process_kwargs)


class FakeListener:
    """Stand-in for the SSHListener returned by forward_local_port"""
    def __init__(self, port: int):
        self.port = port

    def get_port(self) -> int:
        return self.port


class FakeConnection(asyncssh.SSHClientConnection):
    """
    An SSHClientConnection that runs nothing (it subclasses the real class so that isinstance checks
    in cmcode see a connection). Records commands, the processes it made, and port forwards.
    """
    def __init__(self, ssh_host: str = 'fakehost', username: Any = (), respond: Responder = succeed,
                 local_port: int = 50000):
        # deliberately not calling super().__init__(): there is no real connection
        self.ssh_host = ssh_host
        self.username = username
        self.respond = respond
        self.local_port = local_port  # port reported by listeners from forward_local_port
        self.commands: list[str] = []
        self.process_kwargs: list[dict[str, Any]] = []
        self.processes: list[FakeProcess] = []
        self.forwards: list[tuple[str, int, str, int]] = []
        self.closed = False

    async def create_process(self, command: str, **kwargs) -> FakeProcess:  # type: ignore
        assert not self.closed, 'connection used after being closed'
        self.commands.append(command)
        self.process_kwargs.append(kwargs)
        proc = self.respond(command)
        self.processes.append(proc)
        return proc

    async def forward_local_port(self, listen_host: str, listen_port: int, dest_host: str, dest_port: int  # type: ignore
                                 ) -> FakeListener:
        self.forwards.append((listen_host, listen_port, dest_host, dest_port))
        return FakeListener(self.local_port)

    def close(self):
        self.closed = True


class PendingConnection:
    """Like what asyncssh.connect returns: can be awaited, or used with 'async with' (closing the connection on exit)"""
    def __init__(self, conn: FakeConnection):
        self.conn = conn

    def __await__(self):
        return self._get().__await__()

    async def _get(self) -> FakeConnection:
        return self.conn

    async def __aenter__(self) -> FakeConnection:
        return self.conn

    async def __aexit__(self, *exc_info) -> bool:
        self.conn.close()
        return False


class FakeSSH:
    """Replacement for asyncssh.connect; install with monkeypatch.setattr(asyncssh, 'connect', fake_ssh.connect)"""
    def __init__(self, respond: Responder = succeed):
        self.respond = respond
        self.connections: list[FakeConnection] = []

    def connect(self, host: str, *, username: Any = (), **kwargs) -> PendingConnection:
        conn = FakeConnection(host, username, self._respond)
        self.connections.append(conn)
        return PendingConnection(conn)

    def _respond(self, command: str) -> FakeProcess:
        return self.respond(command)  # looked up on each call, so tests can change self.respond at any time

    @property
    def commands(self) -> list[str]:
        """Every command run, over all connections"""
        return [cmd for conn in self.connections for cmd in conn.commands]


# ---- waiting ---- #

def asyncio_with(**replacements) -> SimpleNamespace:
    """
    A stand-in for the asyncio module with some functions replaced (e.g. sleep), to monkeypatch into the module
    under test only, so that the event loop and the test itself keep using the real functions.
    """
    return SimpleNamespace(**(vars(asyncio) | replacements))


# ---- parsing commands ---- #

def unwrap_bash(command: str) -> tuple[list[str], list[str]]:
    """
    Split a POSIX command of the form "<prefix...> bash -ic '<payload>'" into the prefix tokens
    and the tokens of the payload (as the shell would parse them).
    """
    tokens = shlex.split(command)
    i = tokens.index('bash')
    assert tokens[i + 1] == '-ic' and len(tokens) == i + 3, f'not a bash -ic command: {command}'
    return tokens[:i], shlex.split(tokens[i + 2])


# ---- network builders ---- #

def add_slurm_cluster(network: NetworkInfo) -> HostInfo:
    """
    Add a POSIX SLURM login host 'login' (ssh as 'sally' to 'login.cluster') to the network, with
    partitions 'main' (default; nodes node01 and node02 with 32 + 16 cores) and 'gpu' (gpu01 with 64 cores).
    """
    network.add_host(name='login', self_name='login01.cluster', ssh_name='login.cluster', ssh_user='sally',
                     is_pc=False, n_cores=8)
    network.add_partition('login', 'main', {'node01': 32, 'node02': 16}, set_default=True)
    network.add_partition('login', 'gpu', {'gpu01': 64})
    return network.hosts['login']
