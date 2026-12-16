"""Exercise desktop startup with a recording browser and the actual HTTP server."""
import contextlib
import json
import socket
import subprocess
import tempfile
import time
import unittest
import urllib.request
from pathlib import Path
from support import fixture_python


# A browser launch must be able to fetch the dashboard immediately. Making
# that request synchronously also catches openers that block the serving loop.
RECORD_BROWSER = '''
import json, os, re, sys, urllib.request, webbrowser
from pathlib import Path
record = Path(sys.argv.pop(1))
record.with_suffix('.pid').write_text(str(os.getpid()))
def open_browser(url, *args, **kwargs):
    record.with_suffix('.attempt').touch()
    with urllib.request.urlopen(url, timeout=5) as response:
        is_dashboard = re.search(rb'<title>LazyRig Server(?: v[0-9]+(?:[.][0-9]+)*)?</title>', response.read()) is not None
    with record.open('a', encoding='utf-8') as output:
        output.write(json.dumps([url, is_dashboard]) + '\\n')
    return True
webbrowser.open = open_browser
from lazyrig.server import main
main()
'''


class DashboardLaunchTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.record = self.root / 'opens.jsonl'
        with socket.socket() as sock:
            sock.bind(('127.0.0.1', 0))
            self.port = sock.getsockname()[1]
        self.origin = f'http://127.0.0.1:{self.port}'

    @contextlib.contextmanager
    def server(self, *flags):
        self.record.with_suffix('.pid').unlink(missing_ok=True)
        with (self.root / 'server.log').open('w') as log:
            with fixture_python(RECORD_BROWSER, str(self.record), '--data-dir', str(self.root / 'data'),
                                '--port', str(self.port), *flags, cwd=Path(__file__).resolve().parents[1],
                                stdout=log, stderr=subprocess.STDOUT) as (proc, _):
                yield proc

    def wait_until(self, proc, check):
        deadline = time.monotonic() + 20
        while proc.poll() is None and time.monotonic() < deadline:
            if check():
                return
            time.sleep(.05)
        self.fail((self.root / 'server.log').read_text(errors='replace'))

    def healthy(self):
        try:
            request = urllib.request.Request(self.origin + '/api/health',
                                             headers={'Authorization': 'Bearer local-launch-test-key'})
            with urllib.request.urlopen(request, timeout=1) as response:
                health = json.load(response)
                return health['ok'] and str(health['pid']) == self.record.with_suffix('.pid').read_text()
        except OSError:
            return False

    def test_wildcard_opens_one_ready_local_dashboard_at_custom_port(self):
        data = self.root / 'data'
        data.mkdir()
        (data / 'settings.json').write_text(json.dumps({'mode': 'openvino', 'api_key': 'local-launch-test-key'}))
        with self.server('--open-browser', '--host', '0.0.0.0') as proc:
            self.wait_until(proc, self.record.is_file)
            self.assertTrue(self.healthy())
        self.assertEqual(self.record.read_text().splitlines(), [json.dumps([self.origin + '/', True])])

    def test_cli_and_explicit_headless_launcher_suppress_open(self):
        for flags in [(), ('--open-browser', '--no-open-browser')]:
            with self.subTest(flags=flags), self.server(*flags) as proc:
                self.wait_until(proc, self.healthy)
            self.assertFalse(self.record.with_suffix('.attempt').exists())

    def test_failed_bind_never_opens_an_existing_service(self):
        with socket.socket() as busy:
            busy.bind(('127.0.0.1', self.port))
            busy.listen()
            with self.server('--open-browser') as proc:
                self.assertNotEqual(proc.wait(timeout=15), 0)
            self.assertIn(f'Port {self.port} is already in use', (self.root / 'server.log').read_text())
        self.assertFalse(self.record.with_suffix('.attempt').exists())
