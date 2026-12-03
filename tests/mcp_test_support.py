"""Local process/network fixtures shared by MCP host contract tests."""
import importlib.metadata
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import time


ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / 'tests' / 'mcp_fixture.py'

try:
    HAS_MCP = importlib.metadata.version('mcp').split('.', 1)[0] == '2'
except importlib.metadata.PackageNotFoundError:
    HAS_MCP = False


def wait_for(predicate, timeout=15, description='condition'):
    deadline = time.monotonic() + timeout
    last = None
    while time.monotonic() < deadline:
        last = predicate()
        if last:
            return last
        time.sleep(.025)
    raise AssertionError('Timed out waiting for ' + description + ': ' + repr(last))


def scene(path):
    try:
        return json.loads(Path(path).read_text())
    except FileNotFoundError:
        return {'objects': [], 'effect_count': 0, 'events': []}


def stdio_config(state, **extra):
    return {'name': 'Fixture Blender', 'transport': 'stdio', 'command': sys.executable,
            'args': [str(FIXTURE), '--state', str(state)], 'cwd': str(ROOT),
            'timeout': 10, 'approval': 'auto', **extra}


class HTTPFixture:
    def __init__(self, state, transport='streamable-http', token=None):
        self.state, self.transport, self.token = state, transport, token
        self.process = None
        self.log = None
        self.port = None

    def __enter__(self):
        with socket.socket() as sock:
            sock.bind(('127.0.0.1', 0))
            self.port = sock.getsockname()[1]
        args = [sys.executable, str(FIXTURE), '--state', str(self.state),
                '--transport', self.transport, '--port', str(self.port)]
        if self.token:
            args += ['--required-token', self.token]
        self.log = tempfile.TemporaryFile(mode='w+b')
        self.process = subprocess.Popen(args, cwd=ROOT, stdout=subprocess.DEVNULL, stderr=self.log,
                                       env={**os.environ, 'OTEL_SDK_DISABLED': 'true', 'DO_NOT_TRACK': '1'})
        def listening():
            if self.process.poll() is not None:
                self.log.seek(0)
                raise AssertionError('MCP fixture exited: ' + self.log.read().decode(errors='replace'))
            try:
                with socket.create_connection(('127.0.0.1', self.port), timeout=.2):
                    return True
            except OSError:
                return False
        try:
            wait_for(listening, description=self.transport + ' fixture listener')
        except BaseException:
            self.__exit__(None, None, None)
            raise
        return self

    @property
    def url(self):
        return 'http://127.0.0.1:' + str(self.port) + ('/sse' if self.transport == 'sse' else '/mcp')

    def __exit__(self, *_):
        if self.process and self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait(timeout=5)
        if self.log:
            self.log.close()
