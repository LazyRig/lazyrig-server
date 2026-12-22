"""Exercise MCP bundle import and connection-dialog layout through the dashboard.

Uses tiny local bundle fixtures; importing/installing must never launch them.
Run with the server dependencies and Playwright installed.
"""
import argparse
import io
import json
from pathlib import Path
import sys
import tempfile
import threading
from http.server import ThreadingHTTPServer
from urllib.parse import urlsplit
import zipfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from chat_controls import chat_action
from playwright.sync_api import expect, sync_playwright
from browser_device_placement import fixture_config
from lazyrig.server import handler
from browser_mcp import BrowserService
from test_mcp_bundle import archive_bytes, packed_mcp_fixture

PRIVATE_DEFAULT = 'bundle-private-default-token'
PRIVATE_ARRAY = ['bundle-default-alpha', 'bundle-default-beta']


def configurable_fixture(root, compatible=True):
    """Extend the shared executable fixture with UI field types to round-trip."""
    (root / 'workspace-a').mkdir(exist_ok=True)
    (root / 'workspace-b').mkdir(exist_ok=True)
    with zipfile.ZipFile(io.BytesIO(packed_mcp_fixture())) as archive:
        manifest = json.loads(archive.read('manifest.json'))
        files = {name: archive.read(name) for name in archive.namelist() if name != 'manifest.json'}
    if not compatible:
        manifest['compatibility'] = {'platforms': ['darwin' if sys.platform != 'darwin' else 'linux']}
    manifest['user_config'].update({
        'preview': {'type': 'boolean', 'title': 'Enable preview', 'default': False},
        'limit': {'type': 'number', 'title': 'Item limit', 'min': 1, 'max': 10, 'default': 2},
        'paths': {'type': 'directory', 'title': 'Workspace folders', 'multiple': True,
                  'default': [str(root / 'workspace-a')]},
        'requiredprivateDefault': {'type': 'string', 'title': 'Private bundle token', 'required': True,
                                   'sensitive': True, 'default': PRIVATE_DEFAULT},
        'requiredprivateArray': {'type': 'string', 'title': 'Private bundle values', 'required': True,
                                 'multiple': True, 'sensitive': True, 'default': PRIVATE_ARRAY},
        '__proto__': {'type': 'string', 'title': 'Prototype-like field', 'default': 'prototype-value'},
        'api-key': {'type': 'string', 'title': 'Hyphenated field', 'default': 'api-default'},
        'workspace.path': {'type': 'string', 'title': 'Dotted field', 'default': 'workspace-default'},
    })
    manifest['server']['mcp_config']['env'].update({
        'BUNDLE_PRIVATE_DEFAULT': '${user_config.requiredprivateDefault}',
        'BUNDLE_PROTO': '${user_config.__proto__}',
        'BUNDLE_ODD_API': '${user_config.api-key}',
        'BUNDLE_WORKSPACE': '${user_config.workspace.path}',
    })
    manifest['server']['mcp_config']['args'] += ['--fixture-private-values', '${user_config.requiredprivateArray}']
    # Consume fixture-only arguments before the shared MCP server parses its CLI.
    prefix = ("import sys\n"
              "_private_index = sys.argv.index('--fixture-private-values')\n"
              f"assert sys.argv[_private_index + 1:] == {PRIVATE_ARRAY!r}\n"
              "del sys.argv[_private_index:]\n")
    files['server/main.py'] = prefix + files['server/main.py'].decode('utf-8')
    return archive_bytes(manifest, files)


def assert_dialog_layout(page):
    """Guard the specific disclosure/button clipping reported by the user."""
    details = page.locator('#mcp-advanced-toggle')
    details.click()
    expect(details).to_have_attribute('aria-expanded', 'true')
    expect(page.locator('#mcp-private-command-note')).not_to_be_visible()
    for interaction in ['hover', 'focus']:
        if interaction == 'hover':
            details.hover()
        else:
            page.mouse.move(0, 0)
            details.focus()
        appearance = details.evaluate('''node => {
            const style = getComputedStyle(node);
            return {background: style.backgroundColor, border: style.borderWidth, shadow: style.boxShadow,
                    family: style.fontFamily, appFamily: getComputedStyle(document.body).fontFamily};
        }''')
        assert appearance['background'] == 'rgba(0, 0, 0, 0)', appearance
        assert appearance['border'] == '0px', appearance
        assert appearance['shadow'] == 'none', appearance
        assert appearance['family'] == appearance['appFamily'], appearance
    details.evaluate('node => node.blur()')
    assert_inset_buttons(page, ['#mcp-back', '#mcp-save'])

def assert_inset_buttons(page, selectors):
    for selector in selectors:
        button = page.locator(selector)
        geometry = button.evaluate('''node => {
            const rect = node.getBoundingClientRect(), dialog = node.closest('dialog').getBoundingClientRect();
            return {bottomInset: dialog.bottom - rect.bottom, leftInset: rect.left - dialog.left,
                    rightInset: dialog.right - rect.right, family: getComputedStyle(node).fontFamily,
                    appFamily: getComputedStyle(document.body).fontFamily};
        }''')
        assert geometry['bottomInset'] >= 14, geometry
        assert min(geometry['leftInset'], geometry['rightInset']) >= 14, geometry
        assert geometry['family'] == geometry['appFamily'], geometry
    assert page.evaluate('document.documentElement.scrollWidth <= innerWidth'), 'Page overflows horizontally'


def scenario(browser, width, height, output):
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        service = BrowserService(fixture_config(root))
        http = ThreadingHTTPServer(('127.0.0.1', 0), handler(service))
        thread = threading.Thread(target=http.serve_forever, daemon=True)
        thread.start()
        context = browser.new_context(viewport={'width': width, 'height': height})
        context.route('**/*', lambda route: route.continue_() if urlsplit(route.request.url).hostname in {'127.0.0.1', 'localhost', '::1'} else route.abort())
        page = context.new_page()
        page.set_default_timeout(20000)
        errors, checks, posts = [], [], []
        page.on('pageerror', lambda error: errors.append(str(error)))
        page.on('request', lambda request: posts.append((urlsplit(request.url).path, request.post_data_json))
                if request.method == 'POST' and request.headers.get('content-type', '').startswith('application/json') else None)

        def shot(name):
            assert page.evaluate('document.documentElement.scrollWidth <= innerWidth'), 'Page overflows horizontally'
            page.screenshot(path=str(output / f'{name}-{width}.png'))

        try:
            page.goto(f'http://127.0.0.1:{http.server_port}')
            expect(page.locator('#connection')).to_have_text('Server online')
            page.locator('nav [data-view="server"]').click()
            # Existing help decoration must not alter new connection form controls.
            page.locator('#server-settings-open').click()
            page.keyboard.press('Escape')
            expect(page.locator('#server-settings-dialog')).not_to_be_visible()
            page.locator('#mcp-manage-open').click()
            page.locator('#mcp-add').click()
            assert_dialog_layout(page)
            shot('mcp-editor-polish')
            checks.append('Advanced stays a plain disclosure; footer controls use app typography and remain inset')
            page.locator('#mcp-back').click()
            page.locator('#mcp-import-open').click()
            expect(page.locator('#mcp-import-bundle-tab')).to_have_attribute('aria-selected', 'true')
            bundle_file = page.locator('#mcp-bundle-file')
            with page.expect_response(lambda response: urlsplit(response.url).path == '/api/mcp/bundles/inspect') as invalid:
                bundle_file.set_input_files({'name': 'broken.mcpb', 'mimeType': 'application/octet-stream',
                                             'buffer': b'This is not a ZIP archive.'})
            assert not invalid.value.ok
            expect(page.locator('#mcp-notice')).to_be_visible()
            expect(page.locator('#mcp-bundle-review')).not_to_be_visible()
            assert not service.mcp.snapshot()['servers']
            checks.append('Malformed MCPB files report an error without creating a connection')

            with page.expect_response(lambda response: urlsplit(response.url).path == '/api/mcp/bundles/inspect') as unsupported:
                bundle_file.set_input_files({'name': 'other-platform.mcpb', 'mimeType': 'application/octet-stream',
                                             'buffer': configurable_fixture(root, compatible=False)})
            assert unsupported.value.ok and unsupported.value.json()['can_install'] is False
            expect(page.locator('#mcp-bundle-install')).to_be_disabled()
            expect(page.locator('#mcp-bundle-warnings')).to_contain_text('platform')
            assert not service.mcp.snapshot()['servers']
            checks.append('An incompatible platform remains reviewable but cannot be installed')

            with page.expect_response(lambda response: urlsplit(response.url).path == '/api/mcp/bundles/inspect') as inspected:
                bundle_file.set_input_files({'name': 'local-fixture.mcpb', 'mimeType': 'application/octet-stream',
                                             'buffer': configurable_fixture(root)})
            assert inspected.value.ok, inspected.value.text()
            preview = inspected.value.json()
            for secret in [PRIVATE_DEFAULT, *PRIVATE_ARRAY]:
                assert secret not in json.dumps(preview)
            for field in ['requiredprivateDefault', 'requiredprivateArray']:
                assert preview['user_config'][field]['has_default'] is True
                assert 'default' not in preview['user_config'][field]
            expect(page.locator('#mcp-bundle-review')).to_be_visible()
            expect(page.locator('#mcp-bundle-name')).to_have_value(preview['display_name'])
            expect(page.locator('#mcp-bundle-review')).to_contain_text('1.0.0')
            expect(page.locator('#mcp-bundle-review')).to_contain_text('LazyRig tests')
            expect(page.locator('#mcp-bundle-approval')).to_have_value('ask')
            assert_inset_buttons(page, ['#mcp-back', '#mcp-bundle-install'])
            shot('mcp-bundle-review')
            token = page.locator('[data-mcpb-field="token"]')
            expect(token).to_have_attribute('type', 'password')
            expect(token).to_have_value('')
            for field in ['requiredprivateDefault', 'requiredprivateArray']:
                control = page.locator(f'[data-mcpb-field="{field}"]')
                expect(control).to_have_attribute('type', 'password')
                expect(control).to_have_value('')
                assert control.evaluate('node => node.required') is False
                assert 'Leave blank to use the bundle default.' in control.evaluate(
                    "node => node.closest('.mcp-bundle-field').innerText")
            # Required paths must be entered before an install request is sent.
            page.locator('#mcp-bundle-install').click()
            assert not [body for path, body in posts if path == '/api/mcp/bundles/install']
            assert not service.mcp.snapshot()['servers']
            scene, marker = root / 'scene.json', root / 'bundle-started.txt'
            page.locator('[data-mcpb-field="state_file"]').fill(str(scene))
            page.locator('[data-mcpb-field="marker_file"]').fill(str(marker))
            token.fill('fixture-secret-value')
            page.locator('[data-mcpb-field="preview"]').check()
            page.locator('[data-mcpb-field="limit"]').fill('3')
            paths = page.locator('[data-mcpb-group="paths"]')
            paths.locator('[data-mcpb-add]').click()
            paths.locator('[data-mcpb-field="paths"]').nth(1).fill(str(root / 'workspace-b'))
            page.locator('[data-mcpb-field="api-key"]').fill('api-override')
            page.locator('#mcp-bundle-name').fill('Local bundle tools')
            assert not marker.exists(), 'Inspection must not execute bundled software'
            assert 'fixture-secret-value' not in page.locator('#mcp-dialog').inner_text()
            assert_inset_buttons(page, ['#mcp-back', '#mcp-bundle-install'])
            shot('mcp-bundle-settings')
            page.locator('#mcp-bundle-install').click()
            expect(page.locator('#mcp-server-list')).to_contain_text('Local bundle tools')
            expect(page.locator('#mcp-server-list')).to_contain_text('Disconnected')
            expect(page.locator('#mcp-bundle-review')).not_to_be_visible()
            installs = [body for path, body in posts if path == '/api/mcp/bundles/install']
            assert len(installs) == 1
            config = installs[0]['user_config']
            assert config['preview'] is True and config['limit'] == 3
            assert config['paths'] == [str(root / 'workspace-a'), str(root / 'workspace-b')]
            assert 'requiredprivateDefault' not in config and 'requiredprivateArray' not in config
            assert config['__proto__'] == 'prototype-value'
            assert config['api-key'] == 'api-override' and config['workspace.path'] == 'workspace-default'
            saved = service.mcp.snapshot()['servers']
            assert len(saved) == 1 and saved[0]['status'] == 'disconnected' and saved[0]['approval'] == 'ask'
            assert 'fixture-secret-value' not in json.dumps(saved)
            for secret in [PRIVATE_DEFAULT, *PRIVATE_ARRAY]:
                assert secret not in json.dumps(saved)
            stored = json.loads(service.mcp.config_path.read_text())['servers'][0]
            assert stored['env']['BUNDLE_PRIVATE_DEFAULT'] == PRIVATE_DEFAULT
            assert stored['args'][-len(PRIVATE_ARRAY):] == PRIVATE_ARRAY
            assert stored['env']['BUNDLE_PROTO'] == 'prototype-value'
            assert stored['env']['BUNDLE_ODD_API'] == 'api-override'
            assert stored['env']['BUNDLE_WORKSPACE'] == 'workspace-default'
            checks.append('Private scalar and array defaults remain hidden and apply server-side; unusual configuration keys round-trip')
            installed_directory = Path(saved[0]['cwd'])
            assert (installed_directory / 'server/main.py').is_file()
            assert not marker.exists() and not scene.exists(), 'Installing must not launch the bundle'
            assert not [path for path, _ in posts if path.endswith('/connect')]
            shot('mcp-bundle-installed')
            checks.append('Bundle review collects typed configuration, masks secrets, and installs disconnected with Ask permissions')

            page.locator('[data-mcp-action="connect"]').click()
            expect(page.locator('#mcp-server-list')).to_contain_text('6 tools', timeout=30000)
            assert marker.read_text(encoding='utf-8') == 'started'
            checks.append('Bundled software starts only after explicit Connect and its MCP tools are discovered')

            page.locator('#mcp-done').click()
            page.locator('nav [data-view="chat"]').click()
            chat_action(page, 'chat-mcp-open')
            page.locator('[data-mcp-select]').check()
            page.locator('#mcp-chat-apply').click()
            expect(page.locator('#mcp-chat-dialog')).not_to_be_visible()
            expect(page.locator('#mcp-dialog')).not_to_be_visible()
            page.locator('#chat-prompt').fill('Create BundledCube')
            expect(page.locator('#chat-prompt')).to_have_value('Create BundledCube')
            page.locator('#chat-send').click()
            expect(page.locator('#chat-messages .message.user')).to_have_count(1, timeout=15000)
            expect(page.locator('[data-mcp-decision="approve"]')).to_be_visible()
            assert (json.loads(scene.read_text())['effect_count'] if scene.exists() else 0) == 0
            shot('mcp-bundle-chat-approval')
            page.locator('[data-mcp-decision="approve"]').click()
            expect(page.locator('#chat-stop')).to_be_hidden(timeout=30000)
            expect(page.locator('#chat-messages .message.assistant').last).to_contain_text('MCP result received', timeout=30000)
            assert json.loads(scene.read_text())['effect_count'] == 1
            checks.append('A bundled tool is discovered by Chat, waits for approval, runs once, and returns to the model')

            page.reload()
            expect(page.locator('#connection')).to_have_text('Server online')
            page.locator('nav [data-view="server"]').click()
            page.locator('#mcp-manage-open').click()
            expect(page.locator('#mcp-server-list')).to_contain_text('Local bundle tools')
            expect(page.locator('#mcp-server-list')).to_contain_text('6 tools')
            page.locator('[data-mcp-action="disconnect"]').click()
            expect(page.locator('[data-mcp-action="connect"]')).to_be_visible()
            page.locator('[data-mcp-action="edit"]').click()
            page.locator('#mcp-advanced-toggle').click()
            assert json.loads(page.locator('#mcp-editor-form [name="env"]').input_value())['BUNDLE_TOKEN'] is None
            assert 'fixture-secret-value' not in page.locator('#mcp-dialog').inner_text()
            expect(page.locator('#mcp-private-command-note')).to_be_visible()
            assert json.loads(page.locator('#mcp-args').input_value())[-len(PRIVATE_ARRAY):] == ['[configured]'] * len(PRIVATE_ARRAY)
            for secret in [PRIVATE_DEFAULT, *PRIVATE_ARRAY]:
                assert secret not in page.locator('#mcp-dialog').inner_text()
            # Hold the post-save list refresh so an immediate second import cannot open with stale disabled tabs.
            page.evaluate('''() => {
                const original = window.fetch;
                let release;
                const gate = new Promise(resolve => { release = resolve; });
                window.finishListRefresh = () => { window.fetch = original; release(); };
                window.fetch = async (...args) => {
                    const result = await original.apply(window, args);
                    if (new URL(result.url).pathname === '/api/mcp') await gate;
                    return result;
                };
            }''')
            page.locator('#mcp-save').click()
            expect(page.locator('#mcp-import-open')).to_be_visible()
            expect(page.locator('#mcp-import-open')).to_be_disabled()
            page.evaluate('window.finishListRefresh()')
            expect(page.locator('#mcp-import-open')).to_be_enabled()
            expect(page.locator('#mcp-server-list')).to_contain_text('Disconnected')
            stored = json.loads(service.mcp.config_path.read_text())['servers'][0]
            assert stored['env']['BUNDLE_PRIVATE_DEFAULT'] == PRIVATE_DEFAULT
            assert stored['args'][-len(PRIVATE_ARRAY):] == PRIVATE_ARRAY
            checks.append('Connection persists across browser reload and saved credentials remain redacted')

            page.locator('#mcp-import-open').click()
            page.locator('#mcp-import-json-tab').click()
            expect(page.locator('#mcp-import-json-tab')).to_have_attribute('aria-selected', 'true')
            page.locator('#mcp-import-json').fill(json.dumps({'mcpServers': {
                'Remote tools': {'url': 'http://127.0.0.1:45678/mcp'}
            }}))
            page.locator('#mcp-import-save').click()
            expect(page.locator('.mcp-server-row')).to_have_count(2)
            expect(page.locator('#mcp-add')).to_be_enabled()
            checks.append('Existing mcpServers JSON import remains available alongside MCPB upload')
            page.locator('.mcp-server-row').filter(has_text='Local bundle tools').locator('[data-mcp-action="remove"]').click()
            page.locator('#mcp-remove-confirm').click()
            expect(page.locator('.mcp-server-row')).to_have_count(1)
            expect(page.locator('#mcp-server-list')).to_contain_text('Remote tools')
            assert all(server['id'] != saved[0]['id'] for server in service.mcp.snapshot()['servers'])
            assert not installed_directory.exists(), 'Removing a bundle must clean up its installed files'
            checks.append('Removing the imported connection clears its catalog entry and installed files')
            assert not errors, errors
            return {'viewport': [width, height], 'status': 'PASS', 'checks': checks, 'javascript_errors': errors}
        except Exception:
            page.screenshot(path=str(output / f'failure-{width}.png'), full_page=True)
            (output / f'failure-{width}.txt').write_text(page.locator('body').inner_text(), encoding='utf-8')
            raise
        finally:
            context.close()
            http.shutdown()
            http.server_close()
            thread.join(3)
            service.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=Path('test-results/mcp-bundles'))
    parser.add_argument('--browser-options', type=Path)
    parser.add_argument('--width', type=int, choices=[390, 1440])
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    options = json.loads(args.browser_options.read_text()) if args.browser_options else {}
    results = []
    with sync_playwright() as playwright:
        for width, height in [(1440, 1000), (390, 844)]:
            if args.width and args.width != width:
                continue
            browser = playwright.chromium.launch(headless=True, **options)
            try:
                results.append(scenario(browser, width, height, args.output_dir))
            finally:
                browser.close()
    (args.output_dir / 'results.json').write_text(json.dumps(results, indent=2), encoding='utf-8')
    print(json.dumps(results, indent=2))


if __name__ == '__main__':
    main()
