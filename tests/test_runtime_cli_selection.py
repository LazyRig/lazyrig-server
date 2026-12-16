import contextlib
import io
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from lazyrig import runtime_update as update


class RuntimeSelectionCLITests(unittest.TestCase):
    stable = '2026.4.1.0'
    nightly = '2027.0.0.0.dev20261118'

    def run_cli(self, args, *, installed, saved=None, catalog=None):
        with contextlib.ExitStack() as stack:
            root = Path(stack.enter_context(tempfile.TemporaryDirectory()))
            stack.enter_context(patch.object(sys, 'argv', ['update-runtime', *args]))
            stack.enter_context(patch.object(update, 'ROOT', root))
            stack.enter_context(patch.object(update, 'managed_environment', return_value=True))
            stack.enter_context(patch.object(update, 'installed_versions', return_value=installed))
            stack.enter_context(patch.object(update, 'previous_runtime', return_value=saved))
            stack.enter_context(patch.object(update, 'update_paths', return_value=(root/'status.json', root/'update.log')))
            stack.enter_context(patch.object(update, 'environment_lock', return_value=contextlib.nullcontext()))
            install = stack.enter_context(patch.object(update, 'install_runtime', return_value=('succeeded', 'verified')))
            # Both actions now check through the same entry point. Revert must
            # use only retained wheels and must never consult online indexes.
            if catalog is None:
                catalog = {'installed': installed, 'can_update': False, 'message': 'Offline',
                           'previous_versions': saved, 'can_revert': bool(saved),
                           'previous_version': saved and saved['openvino-genai'],
                           'previous_requires_nightly': bool(saved and 'dev' in saved['openvino-genai'])}
            catalog = dict(catalog, pair=update.pair_update.summary())
            check = stack.enter_context(patch.object(update, 'check_update', return_value=catalog))
            out = stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
            err = stack.enter_context(contextlib.redirect_stderr(io.StringIO()))
            status = update.main()
            return status, out.getvalue() + err.getvalue(), check, install

    def test_local_restore_can_be_checked_and_applied_without_catalog(self):
        installed = dict.fromkeys(update.PACKAGES, self.nightly)
        saved = dict.fromkeys(update.PACKAGES, self.stable)
        for flag in ('--check', '--yes'):
            with self.subTest(flag=flag):
                status, output, check, install = self.run_cli(['--stable', '--revert', flag],
                                                               installed=installed, saved=saved)
                self.assertEqual(status, 0)
                self.assertIn(self.stable, output)
                check.assert_called_once_with(allow_nightly=False, offline=True)
                if flag == '--yes':
                    self.assertEqual(install.call_args.args[0], self.stable)
                    self.assertTrue(install.call_args.kwargs['revert'])
                else:
                    install.assert_not_called()

    def test_saved_nightly_needs_opt_in(self):
        status, output, check, install = self.run_cli(['--stable', '--revert', '--yes'],
            installed=dict.fromkeys(update.PACKAGES, self.stable), saved=dict.fromkeys(update.PACKAGES, self.nightly))
        self.assertEqual(status, 1)
        self.assertIn('--nightly --revert', output)
        check.assert_called_once_with(allow_nightly=False, offline=True)
        install.assert_not_called()

    def test_explicit_stable_can_be_older_than_installed(self):
        installed = dict.fromkeys(update.PACKAGES, self.nightly)
        catalog = {'installed': installed, 'choices': [{'version': self.stable, 'installed': False, 'channel': 'stable'}],
                   'allow_nightly': False, 'can_select': True, 'can_update': False, 'message': 'Select a version.'}
        status, _, _, install = self.run_cli(['--stable', '--version', self.stable, '--yes'],
                                             installed=installed, catalog=catalog)
        self.assertEqual(status, 0)
        self.assertEqual(install.call_args.args[0], self.stable)
        self.assertEqual(install.call_args.kwargs, {'allow_nightly': False, 'explicit_target': True, 'revert': False,
                                                    'pair_plan': {'generation': 0, 'offline': False}})
        status, _, _, install = self.run_cli(['--stable', '--yes'], installed=installed, catalog=catalog)
        self.assertEqual(status, 0)
        install.assert_not_called()
