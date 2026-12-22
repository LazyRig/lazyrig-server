"""Exercise the real update dialog with simulated package operations."""
import argparse
import base64
import copy
import json
from pathlib import Path
import sys
import tempfile
import threading
from http.server import ThreadingHTTPServer
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from playwright.sync_api import sync_playwright, expect
from support import DEFAULT, Service
from lazyrig.server import handler
from lazyrig import runtime_update as update
from test_runtime_update import ready as base_ready, CURRENT
from test_image_edits import export_fixture
from test_chat_image_tools import source_image
from lazyrig import __build__


def ready():
    response = base_ready()
    # Simulate the full selector schema returned by the runtime catalog.
    return dict(response, can_select=True, choices=[
        {'version': response['target'], 'channel': 'stable', 'installed': False},
        {'version': CURRENT['openvino-genai'], 'channel': 'stable', 'installed': True},
    ])


def check_nightly_label_alignment(switch):
    track = switch.bounding_box()
    label = switch.page.get_by_text('Allow nightly builds', exact=True).bounding_box()
    center_offset = (label['y'] + label['height'] / 2) - (track['y'] + track['height'] / 2)
    assert abs(center_offset) <= 1, f'Nightly label center offset is {center_offset}px'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--browser')
    parser.add_argument('--output-dir', type=Path, default=Path('test-results/runtime-update'))
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        config = copy.deepcopy(DEFAULT)
        config['data_dir'] = str(root / 'data')
        config['models'][1].update(runtime_profile='qwen-image-21', path=str(export_fixture(root/'qwen')))
        service = Service(config)
        service.runtime_updater = update.RuntimeUpdater(service, root)
        service.runtime_updater.shutdown = lambda: None
        service.runtime_updater.stop_server = lambda: None
        service.runtime_updater.restart = [sys.executable, '-m', 'lazyrig']
        service.runtime_updater.cwd = str(update.ROOT)
        http = ThreadingHTTPServer(('127.0.0.1', 0), handler(service))
        thread = threading.Thread(target=http.serve_forever, daemon=True)
        thread.start()
        outcomes = []
        stable = {'openvino':'2026.4.1', 'openvino-genai':'2026.4.1.0', 'openvino-tokenizers':'2026.4.1.0'}
        profile = update.qwen_profile_status(stable)
        unknown = update.qwen_profile_status(dict.fromkeys(update.PACKAGES, 'unversioned-dev'))
        try:
            with patch.object(update, 'check_update', return_value=ready()) as check, \
                 patch.object(update, 'qwen_profile_status', side_effect=lambda root: dict(profile)), \
                 patch.object(update, 'prepare_qwen_export_tools') as setup, \
                 patch.object(update, 'managed_environment', return_value=True), \
                 patch.object(update, 'installed_versions', return_value=CURRENT), \
                 patch.object(update, 'installed_build_versions', return_value=CURRENT), \
                 patch.object(update, 'launch_helper') as launch, sync_playwright() as pw:
                browser = pw.chromium.launch(executable_path=args.browser, args=['--no-sandbox'])
                page = browser.new_page(viewport={'width': 1280, 'height': 900})
                errors = []
                page.on('pageerror', lambda error: errors.append(str(error)))
                page.goto(f'http://127.0.0.1:{http.server_port}')
                expect(page.locator('#connection')).to_have_text('Server online')
                check.assert_not_called()
                requested = []
                page.on('request', lambda req: requested.append(req.url) if req.method == 'POST' else None)
                page.locator('nav [data-view="chat"]').click()
                expect(page.locator('#backend-label')).to_have_text('OpenVINO™ + GenAI')
                expect(page.locator('.runtime-version-row p')).to_have_count(1)
                page.locator('#chat-task').select_option('edit')
                expect(page.locator('#chat-qwen-runtime')).to_be_hidden()
                refs = [{'name':color+'.png','mimeType':'image/png','buffer':base64.b64decode(source_image(color=color).split(',')[1])}
                        for color in ('red','blue')]
                page.locator('#chat-files').set_input_files(refs[0])
                expect(page.locator('#chat-attachments img')).to_have_count(1)
                expect(page.locator('#chat-qwen-runtime')).to_be_hidden()
                page.locator('#chat-files').set_input_files(refs[1])
                expect(page.locator('#chat-qwen-runtime')).to_contain_text('2026.5.1.0.dev20261116')
                expect(page.locator('#chat-qwen-runtime')).to_contain_text('Allow nightly builds')
                prompt = 'Put the keyboard from image 1 into the mall in image 2.'
                page.locator('#chat-prompt').fill(prompt)
                page.locator('#chat-send').click()
                expect(page.locator('#chat-qwen-settings')).to_be_focused()
                expect(page.locator('#chat-prompt')).to_have_value(prompt)
                expect(page.locator('#chat-attachments img')).to_have_count(2)
                expect(page.locator('.message.assistant')).to_have_count(0)
                assert not any('/v1/images/' in url or '/api/runtime/' in url for url in requested), requested
                page.reload()
                expect(page.locator('#chat-prompt')).to_have_value(prompt)
                pictures = page.locator('#chat-attachments img')
                expect(pictures).to_have_count(2)
                for index, reference in enumerate(refs):
                    expect(pictures.nth(index)).to_have_attribute('alt', reference['name'])
                page.locator('#chat-qwen-settings').click()
                expect(page.locator('#runtime-update-install')).to_be_enabled()
                expect(page.locator('#runtime-update-versions')).to_contain_text(CURRENT['openvino-genai'])
                expect(page.locator('#runtime-version-select')).to_have_value('2026.4.1.0')
                expect(page.locator('#runtime-build')).to_contain_text(__build__)
                switch = page.get_by_role('switch',name='Allow nightly builds')
                expect(switch).not_to_be_checked()
                check_nightly_label_alignment(switch)
                button=page.locator('#runtime-update-install').bounding_box()
                box=switch.bounding_box()
                assert box['x'] > button['x'] + button['width'] and button['y'] <= box['y'] < button['y'] + button['height']
                launch.assert_not_called()
                page.screenshot(path=str(args.output_dir / 'desktop.png'))
                switch.check()
                expect(page.locator('#runtime-update-install')).to_be_enabled()
                assert check.call_args.kwargs.get('allow_nightly') is True
                launch.assert_not_called()
                setup.assert_not_called()
                page.locator('#runtime-update-dialog .close-dialog').click()
                page.locator('#runtime-update-open').click()
                expect(switch).to_be_checked()
                expect(switch).to_be_enabled()
                expect(page.locator('#runtime-update-install')).to_be_enabled()
                switch.uncheck()
                expect(page.locator('#runtime-update-install')).to_be_enabled()
                outcomes.append('multi-edit warning retains both pictures and prompt; bottom-right channel switch rechecks without installing')

                service.runtime_requests = 1
                page.locator('#runtime-update-install').click()
                expect(page.locator('#runtime-update-message')).to_contain_text('Wait for preparing/active/queued')
                launch.assert_not_called()
                service.runtime_requests = 0
                outcomes.append('busy-server installation rejected')

                page.locator('#runtime-update-check').click()
                expect(page.locator('#runtime-update-install')).to_be_enabled()
                page.locator('#runtime-update-install').click()
                expect(page.locator('#runtime-update-message')).to_contain_text('reconnect')
                launch.assert_called_once()
                expect(page.locator('#runtime-update-install')).to_be_disabled()
                plan = json.loads(launch.call_args.args[0].read_text())
                update.write_json(update.update_paths(root)[0], {
                    'id': plan['id'], 'status': 'succeeded', 'message': 'Stable runtime updated and verified.'})
                service.runtime_maintenance = False
                service.runtime_updater.result = {'status': 'idle', 'installed': CURRENT, 'can_update': False}
                expect(page.locator('#runtime-update-last')).to_contain_text('updated and verified', timeout=10000)
                expect(page.locator('#runtime-update-check')).to_be_enabled()
                outcomes.append('install receipt and simulated restart completion')

                check.return_value = {**ready(), 'can_update': False, 'can_select': False, 'message': 'Experimental/nightly runtime detected.'}
                page.locator('#runtime-update-check').click()
                expect(page.locator('#runtime-update-message')).to_contain_text('Experimental/nightly')
                expect(page.locator('#runtime-update-install')).to_be_disabled()
                outcomes.append('experimental profile preserved')

                check.side_effect = OSError('Connection unavailable')
                page.locator('#runtime-update-check').click()
                expect(page.locator('#runtime-update-message')).to_contain_text('Could not check')
                expect(page.locator('#runtime-update-check')).to_be_enabled()
                outcomes.append('failed check can be retried')

                check.side_effect = None
                check.return_value = ready()
                page.locator('#runtime-update-check').click()
                expect(page.locator('#runtime-update-install')).to_be_enabled()
                page.route('**/api/runtime/update', lambda route: route.abort() if route.request.method == 'POST' else route.continue_())
                page.locator('#runtime-update-install').click()
                expect(page.locator('#runtime-update-message')).to_contain_text('not accepted', timeout=10000)
                expect(page.locator('#runtime-update-check')).to_be_enabled()
                launch.assert_called_once()
                outcomes.append('lost request before acceptance does not retry installation')

                page.set_viewport_size({'width': 390, 'height': 844})
                expect(page.locator('#runtime-update-check')).to_be_in_viewport()
                expect(switch).to_be_in_viewport()
                check_nightly_label_alignment(switch)
                box = page.locator('#runtime-update-dialog').bounding_box()
                assert box['x'] >= 0 and box['x'] + box['width'] <= 390
                page.screenshot(path=str(args.output_dir / 'mobile.png'))
                outcomes.append('mobile dialog fits viewport')
                # A nonstandard build label is not evidence that the image API is absent.
                # Reuse the same two attachments with a disposable worker.
                profile = unknown
                service.runtime_maintenance = False
                page.reload()
                expect(page.locator('#connection')).to_have_text('Server online')
                expect(page.locator('#chat-attachments img')).to_have_count(2)
                expect(page.locator('#chat-qwen-runtime')).to_contain_text('will check this image request')
                expect(page.locator('#chat-send')).to_be_enabled()
                with page.expect_request('**/v1/images/edits'):
                    page.locator('#chat-send').click()
                expect(page.locator('.message.assistant')).to_have_count(1)
                outcomes.append('unknown version warning allows submission')
                assert not errors, errors
                browser.close()
        finally:
            http.shutdown(); http.server_close(); thread.join(3); service.close()
    print(json.dumps({'passed': outcomes, 'javascript_errors': errors}, indent=2))


if __name__ == '__main__':
    main()
