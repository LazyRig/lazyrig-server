"""Exercise the Devices dashboard with deterministic worker readings and real HTTP."""
import copy
from http.server import ThreadingHTTPServer
import os
from pathlib import Path
import sys
import tempfile
import threading
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from playwright.sync_api import expect, sync_playwright
from lazyrig.server import handler
from support import DEFAULT, Service


def exercise(browser, service, origin):
    page = browser.new_page(viewport={'width': 1150, 'height': 850}, locale='en-US')
    errors = []
    page.on('pageerror', lambda error: errors.append(str(error)))
    card = page.locator('[data-device-card="GPU.1"]')
    cpu = page.locator('[data-device-card="CPU"]')
    ring = card.get_by_role('img')
    rows = {'CPU': {'status': 'idle', 'bytes': None}, 'GPU.1': {'status': 'idle', 'bytes': None}}
    sample = {'valid_for_ms': 12000, 'devices': rows}
    with patch.object(service.device_memory, 'snapshot', side_effect=lambda *_: copy.deepcopy(sample)) as sampler:
        assert 'device_memory' not in page.request.get(origin + '/api/state?summary=dashboard').json()
        page.goto(origin)
        expect(page.locator('#connection')).to_have_text('Server online')
        assert not sampler.called
        page.get_by_role('button', name='Devices', exact=True).click()
        expect(page.locator('[data-memory-state=idle]')).to_have_count(2)
        expect(card.locator('.device-numbers span')).to_have_text(
            ['Dedicated VRAM', 'Planning budget', 'Scheduling reservation'])
        expect(card.locator('.device-numbers strong')).to_have_text(['24.0 GiB', '20.0 GiB', '0.0 GiB'])
        rows['GPU.1'] = {'status': 'measured', 'source': 'openvino_gpu', 'bytes': 28 << 30,
                         'host_bytes': 3 << 30, 'shared_bytes': 7 << 30,
                         'models': [{'id': 'qwen-chat', 'bytes': 19 << 30}, {'id': 'qwen-image', 'bytes': 9 << 30}]}
        expect(ring).to_have_text('28.0 GiB', timeout=8000)
        expect(card.get_by_text('Above reported capacity')).to_be_visible()
        expect(card.locator('.memory-segments')).to_contain_text('Shared 7.0 GiB')
        expect(card.locator('li.image-memory')).to_contain_text('9.0 GiB')
        assert '100%' in ring.get_attribute('data-memory-arcs')
        expect(cpu.get_by_role('img')).to_have_text('Idle')
        # A received sample can expire even while the next HTTP poll is in flight.
        sample['valid_for_ms'] = 850
        with page.expect_response(lambda r: 'device_memory=1' in r.url):
            page.evaluate('refresh()')
        expect(ring).to_have_text('Unavailable', timeout=4500)
        expect(card.get_by_text('Waiting for a fresh worker reading.')).to_be_visible()
        rows['GPU.1'] = {'status': 'unavailable', 'bytes': None, 'reason': 'No attributable worker reading.'}
        expect(card.get_by_text('Above reported capacity')).to_have_count(0)
        expect(card.locator('.memory-models')).to_have_count(0)
        sample['valid_for_ms'] = 12000
        expect(card.get_by_text('No attributable worker reading.')).to_be_visible(timeout=8000)
        expect(cpu.get_by_role('img')).to_have_text('Idle')
        page.set_viewport_size({'width': 360, 'height': 740})
        assert page.evaluate('document.documentElement.scrollWidth <= innerWidth')
        page.goto(origin + '/#devices')
        expect(card.get_by_role('img')).to_be_visible()
        card.get_by_role('button', name='Settings for GPU.1').click()
        expect(page.get_by_role('dialog')).to_contain_text('estimate used for model admission')
        assert not errors, errors
        print(f'{browser.version}: passed idle, capacity/budget/reservation order, 28 GiB on 24 GiB, '
              'worker colors, expiry, unsupported, mobile, settings and direct Devices link', flush=True)
    page.close()


def main():
    with tempfile.TemporaryDirectory() as tmp, sync_playwright() as playwright:
        config = copy.deepcopy(DEFAULT)
        config.update(data_dir=tmp, terminal_metrics=False)
        config['devices'] = [
            {'id': 'CPU', 'name': 'Test CPU', 'device_type': 'cpu', 'total_memory_gib': 128, 'budget_gib': 64},
            {'id': 'GPU.1', 'name': 'Test GPU', 'device_type': 'discrete', 'total_memory_gib': 24, 'budget_gib': 20},
        ]
        for device in config['devices']:
            device.update(policy='budget', detected=True)
        for model in config['models']:
            model['device'] = 'GPU.1'
        service = Service(config)
        http = ThreadingHTTPServer(('127.0.0.1', 0), handler(service))
        server_thread = threading.Thread(target=http.serve_forever, daemon=True)
        server_thread.start()
        try:
            browser = playwright.chromium.launch(headless=True, executable_path=os.environ.get('CHROMIUM_EXECUTABLE'))
            try:
                exercise(browser, service, f'http://127.0.0.1:{http.server_port}')
            finally:
                browser.close()
        finally:
            http.shutdown()
            http.server_close()
            server_thread.join()
            service.close()


if __name__ == '__main__':
    main()
