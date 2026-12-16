"""Exercise manual selection and restore through the real dashboard and update API.

Set CHROMIUM_EXECUTABLE to an existing browser, or install Playwright Chromium.
Only the package indexes, initial installation and external installer are simulated.
"""
import copy
import json
import os
from contextlib import ExitStack
from http.server import ThreadingHTTPServer
from pathlib import Path
import shutil
import sys
import tempfile
import threading
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from packaging.tags import Tag
from playwright.sync_api import expect, sync_playwright

from lazyrig import runtime_update as update
from lazyrig.server import handler
from support import DEFAULT, Service
from test_runtime_update import TAG, release

STABLE = '2026.4.1.0'
FIRST = '2026.5.1.0.dev20261110'
MIDDLE = '2026.5.1.0.dev20261116'
NEWEST = '2027.0.0.0.dev20261118'
INCOMPLETE = '2027.0.0.0.dev20261119'


def packages(version):
    return {name: version for name in update.PACKAGES}


def wheel_index(name):
    versions = (FIRST, MIDDLE, NEWEST) if name == 'openvino-tokenizers' else (FIRST, MIDDLE, NEWEST, INCOMPLETE)
    platform = 'py3-none-win_amd64' if name == 'openvino-tokenizers' else 'cp313-cp313-win_amd64'
    return ''.join(f'<a href="{name.replace("-", "_")}-{version}-{platform}.whl">wheel</a>'
                   for version in versions)


def main():
    with tempfile.TemporaryDirectory() as temporary, ExitStack() as stack:
        root = Path(temporary)
        shutil.copy(update.ROOT / 'requirements-openvino.txt', root)
        current, previous = packages(NEWEST), packages(STABLE)
        stack.enter_context(patch.object(update, 'installed_versions', side_effect=current.copy))
        stack.enter_context(patch.object(update, 'installed_build_versions', side_effect=current.copy))
        stack.enter_context(patch.object(update, 'previous_runtime', side_effect=lambda root: previous.copy()))
        stack.enter_context(patch.object(update, 'managed_environment', return_value=True))
        stack.enter_context(patch.object(update, 'custom_runtime', return_value=False))
        stack.enter_context(patch.object(update._packaging_api(), 'sys_tags',
                                         return_value={TAG, Tag('py3', 'none', 'win_amd64')}))
        stable_index = stack.enter_context(patch.object(update, 'fetch_releases',
                                             return_value={'releases': {STABLE: release(STABLE)}}))
        nightlies = stack.enter_context(patch.object(update, 'fetch_nightly_wheels', side_effect=wheel_index))
        launch = stack.enter_context(patch.object(update, 'launch_helper'))
        config = copy.deepcopy(DEFAULT)
        config['data_dir'] = str(root / 'data')
        service = Service(config)
        stack.callback(service.close)

        def start_updater():
            updater = update.RuntimeUpdater(service, root)
            updater.shutdown = updater.stop_server = lambda: None
            updater.restart = [sys.executable, '-m', 'lazyrig']
            updater.cwd = str(update.ROOT)
            service.runtime_updater = updater

        start_updater()
        http = ThreadingHTTPServer(('127.0.0.1', 0), handler(service))
        thread = threading.Thread(target=http.serve_forever, daemon=True)
        thread.start()
        stack.callback(thread.join, 3)
        stack.callback(http.server_close)
        stack.callback(http.shutdown)
        playwright = stack.enter_context(sync_playwright())
        browser = playwright.chromium.launch(executable_path=os.environ.get('CHROMIUM_EXECUTABLE'),
                                              args=['--no-sandbox'])
        stack.callback(browser.close)
        page = browser.new_page(viewport={'width': 1280, 'height': 900})
        errors, requests = [], []
        page.on('pageerror', lambda error: errors.append(str(error)))
        page.on('request', lambda req: requests.append(req.post_data_json) if
                req.method == 'POST' and req.url.endswith('/api/runtime/update') else None)
        page.goto(f'http://127.0.0.1:{http.server_port}')
        expect(page.locator('#connection')).to_have_text('Server online')
        page.locator('#runtime-update-open').click()
        select = page.locator('#runtime-version-select')
        switch = page.get_by_role('switch', name='Allow nightly builds')
        install = page.locator('#runtime-update-install')
        restore = page.locator('#runtime-update-revert')
        check = page.locator('#runtime-update-check')

        def finish_switch(version, *, reverting):
            """Observe exactly one plan, simulate its installation, then check the refreshed dialog."""
            expect(install).to_be_disabled()
            expect(page.locator('#runtime-update-message')).to_contain_text('reconnect')
            plan = json.loads(launch.call_args.args[0].read_text(encoding='utf-8'))
            assert len(requests) == launch.call_count
            assert requests[-1]['check_id'] == plan['id']
            assert plan['target'] == version and bool(plan.get('revert')) == reverting, plan
            if reverting:
                assert requests[-1]['revert'] is True
                assert plan['pair_plan']['offline'] is True
                assert plan['pair_plan']['versions'] == previous
            else:
                assert requests[-1]['target'] == version
            previous.update(current)
            current.update(packages(version))
            update.write_json(update.update_paths(root)[0], {
                'id': plan['id'], 'status': 'succeeded', 'message': 'Verified the requested version.'})
            service.runtime_maintenance = False
            start_updater()
            expect(page.locator('#runtime-update-last')).to_contain_text('Verified', timeout=12000)
            expect(page.locator('#runtime-previous-version')).to_have_text(previous['openvino-genai'])
            expect(check).to_be_enabled()

        # On an installed nightly, hiding nightlies must not preselect a downgrade.
        expect(select).to_be_enabled()
        expect(select).to_have_value('')
        expect(install).to_be_disabled()
        expect(restore).to_be_enabled()
        nightlies.assert_not_called()
        assert not requests
        switch.check()
        expect(select).to_have_value(NEWEST)
        expect(install).to_be_disabled()
        options = select.locator('option').evaluate_all('(options) => options.map(o => o.value)')
        assert all(version in options for version in (STABLE, FIRST, MIDDLE, NEWEST)), options
        assert INCOMPLETE not in options
        select.select_option(MIDDLE)
        expect(install).to_be_enabled()
        check.click()
        expect(select).to_be_enabled()
        expect(select).to_have_value(MIDDLE)
        switch.uncheck()
        expect(select).to_be_enabled()
        expect(select).to_have_value('')
        expect(install).to_be_disabled()
        switch.check()
        expect(select).to_have_value(NEWEST)
        select.select_option(FIRST)
        expect(install).to_be_enabled()
        expect(page.locator('#runtime-update-message')).to_contain_text('Qwen multi-image editing')
        assert requests == [] and launch.call_count == 0
        # A second dashboard check invalidates the first tab's authorization.
        other = browser.new_page(viewport={'width': 1280, 'height': 900})
        other.goto(page.url)
        other.locator('#runtime-update-open').click()
        expect(other.locator('#runtime-version-select')).to_be_enabled()
        install.click()
        expect(page.locator('#runtime-update-message')).to_contain_text('Check for updates again')
        assert len(requests) == 1 and launch.call_count == 0
        requests.clear()
        other.close()
        check.click()
        expect(select).to_have_value(FIRST)
        expect(install).to_be_enabled()

        # An earlier eligible nightly remains manually installable.
        install.click()
        finish_switch(FIRST, reverting=False)

        # Turning off nightlies still allows the catalog's stable build to be chosen.
        switch.uncheck()
        expect(select).to_be_enabled()
        select.select_option(STABLE)
        expect(install).to_be_enabled()
        install.click()
        finish_switch(STABLE, reverting=False)
        expect(select).to_have_value(STABLE)
        expect(install).to_be_disabled()
        # A saved prior nightly can be deliberately restored offline without
        # enabling its discovery or making it a selectable install target.
        expect(switch).not_to_be_checked()
        expect(select.locator('option[value="' + FIRST + '"]')).to_have_count(0)
        expect(page.locator('#runtime-recovery-note')).to_contain_text('saved nightly runtime offline')
        expect(restore).to_be_enabled()
        switch.check()
        expect(select).to_have_value(STABLE)
        expect(restore).to_be_enabled()

        # Check that narrow screens can still reach all actions without sideways scrolling.
        page.set_viewport_size({'width': 390, 'height': 844})
        dialog = page.locator('#runtime-update-dialog')
        assert dialog.evaluate('(d) => d.scrollWidth <= d.clientWidth + 1')
        for control in (select, switch, install, restore):
            control.scroll_into_view_if_needed()
            expect(control).to_be_in_viewport()
        restore.click()
        finish_switch(FIRST, reverting=True)

        # The previous stable is on disk, and remains reachable with the switch off
        # even when checking the package index fails.
        stable_index.side_effect = OSError('offline test')
        switch.uncheck()
        expect(restore).to_be_enabled()
        restore.click()
        finish_switch(STABLE, reverting=True)
        assert [r.get('target') for r in requests[:2]] == [FIRST, STABLE]
        assert len(requests) == 4 and not errors, (requests, errors)
        print('PASS: compatible version choices, explicit downgrade/switch/revert, offline recovery, mobile layout.')


if __name__ == '__main__':
    main()
