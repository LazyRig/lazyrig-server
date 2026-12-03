"""The default server installation owns the MCP client used by Chat."""
from contextlib import nullcontext, redirect_stdout, redirect_stderr
from importlib import metadata
import io
from pathlib import Path
import subprocess
import sys
import unittest
from unittest.mock import patch

from lazyrig import mcp_runtime as runtime


class MCPRuntimeTests(unittest.TestCase):
    def test_standard_setup_includes_the_client(self):
        root = runtime.ROOT
        self.assertIn('-r requirements-dashboard.txt', (root / 'requirements-openvino.txt').read_text().splitlines())
        self.assertIn('-r requirements-mcp.txt', (root / 'requirements-dashboard.txt').read_text().splitlines())
        self.assertRegex((root / 'requirements-mcp.txt').read_text(), r'(?m)^mcp==2\.\d+\.\d+$')
        for name in ('start-server.bat', 'start-server.sh'):
            script = (root / name).read_text()
            self.assertLess(script.index('-m lazyrig.mcp_runtime'), script.index('-u -m lazyrig '))

    def test_ready_client_never_runs_an_installer(self):
        with patch.object(runtime, 'dependency_error', return_value=None), patch.object(subprocess, 'run') as run:
            self.assertEqual(runtime.ensure_client(), 0)
            run.assert_not_called()

    def test_missing_and_incompatible_clients_have_a_normal_launcher_repair(self):
        with patch.object(metadata, 'version', side_effect=metadata.PackageNotFoundError):
            self.assertIn('normal launcher', runtime.dependency_error())
        with patch.object(metadata, 'version', return_value='1.9.0'):
            self.assertIn('incompatible', runtime.dependency_error())

    def test_check_and_unmanaged_environments_never_install(self):
        with patch.object(runtime, 'dependency_error', return_value='SDK missing'), patch.object(subprocess, 'run') as run, \
             patch('lazyrig.runtime_update.managed_environment', return_value=False), redirect_stderr(io.StringIO()):
            self.assertEqual(runtime.ensure_client(check_only=True), 1)
            self.assertEqual(runtime.ensure_client(), 1)
            run.assert_not_called()

    def test_migration_installs_dashboard_dependencies_and_rechecks_in_a_fresh_interpreter(self):
        with patch.object(runtime, 'dependency_error', return_value='SDK missing'), \
             patch('lazyrig.runtime_update.managed_environment', return_value=True), \
             patch('lazyrig.runtime_update.environment_lock', return_value=nullcontext()) as lock, \
             patch.object(subprocess, 'run') as run, redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            self.assertEqual(runtime.ensure_client(), 0)
            lock.assert_called_once_with(exclusive=True)
            install, verify = [call.args[0] for call in run.call_args_list]
            self.assertEqual(Path(install[-1]), runtime.ROOT / 'requirements-dashboard.txt')
            self.assertEqual(verify, [sys.executable, '-m', 'lazyrig.mcp_runtime', '--check'])
            run.reset_mock()
            run.side_effect = subprocess.CalledProcessError(1, install)
            self.assertEqual(runtime.ensure_client(), 1)
            self.assertEqual(run.call_count, 1)

    def test_missing_activity_dependency_is_detected_with_a_working_chat_client(self):
        with patch.object(runtime, 'dependency_error', return_value=None), patch.dict(sys.modules, psutil=None):
            self.assertIn('monitoring', runtime.launcher_error())
