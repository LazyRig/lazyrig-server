"""Exercise a single server's real release checker and badge with two Chromium tabs and a fake feed.

No GitHub request, download or installation. Only the upstream transport, eligibility of the
test checkout and monotonic schedule clock are controlled. The dashboard talks to LazyRig's
ordinary HTTP handlers. The service and the renderer use the repository's test fixtures.
"""
import argparse
import copy
from http.server import ThreadingHTTPServer
import io
import json
import re
from pathlib import Path
import sys
import tempfile
import threading
import time
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from playwright.sync_api import expect, sync_playwright
from lazyrig import __version__, app_archive as archive, app_update as updates
from lazyrig.server import handler
from support import DEFAULT, Service


NEW = '999999.0'


class Feed:
    def __init__(self, case):
        self.case = case
        self.timeouts = []
        self.entered, self.complete = threading.Event(), threading.Event()

    def open(self, request, timeout):
        assert request.full_url == archive.LATEST
        self.timeouts.append(timeout)
        self.entered.set()
        if self.case == 'overlap' and not self.complete.wait(10):
            raise TimeoutError
        if self.case == 'offline' and len(self.timeouts) == 1:
            raise OSError("simulated network failure")
        version = __version__ if self.case == 'current' else NEW
        asset = archive.Asset(version, 29, 'b' * 64)
        item = dict(name=f'LazyRig_Server_v{version}.zip', state='uploaded', size=asset.size,
                    digest='sha256:' + asset.sha256, browser_download_url=asset.url)
        result = dict(tag_name='v' + version, draft=False, prerelease=False, assets=[item])
        response = io.BytesIO(json.dumps(result).encode('utf8'))
        response.status, response.headers = 200, {}
        return response


def scenario(browser, case, output):
    now, feed = [100.0], Feed(case)
    errors, posts, blocked = [], [], []
    with (tempfile.TemporaryDirectory() as root,
          patch.object(updates, 'time', SimpleNamespace(monotonic=lambda: now[0])),
          patch.object(archive, 'build_opener', return_value=feed),
          patch.object(archive, 'download') as downloads, patch.object(updates, 'start_helper') as installer):
        service = Service({**copy.deepcopy(DEFAULT), 'data_dir': root})
        server = ThreadingHTTPServer(('127.0.0.1', 0), handler(service))
        threading.Thread(target=server.serve_forever, daemon=True).start()
        state = service.app_updater
        state.shutdown = server.shutdown
        state._enabled = lambda: True
        url = 'http://127.0.0.1:' + str(server.server_port) + '/'
        pages = []

        def advance(seconds):
            now[0] += seconds
            state.poll_idle()

        def limit(route):
            if route.request.url.startswith(url):
                route.continue_()
            else:
                blocked.append(route.request.url)
                route.abort()

        def wait():
            until = time.monotonic() + 5
            while state._probing or service.runtime_requests:
                assert time.monotonic() < until
                time.sleep(.01)

        try:
            for i in range(2):
                page = browser.new_page(viewport={'width': 1360, 'height': 900})
                pages.append(page)
                page.route('**/*', limit)
                page.on('pageerror', lambda e: errors.append(str(e)))
                page.on('request', lambda r: posts.append(r.url) if r.method == 'POST' else None)
                page.add_init_script("""window.alerts = [];
                    addEventListener('DOMContentLoaded', () => {
                      const toast = document.querySelector('#toast');
                      new MutationObserver(() => {
                        if (!toast.hidden) window.alerts.push(toast.textContent);
                      }).observe(toast, {attributes:true, childList:true});
                    });""")
                page.goto(url)
                expect(page.locator('#connection')).to_have_text('Server online')
                expect(page.locator('header [data-app-release].available')).to_have_count(0)
            primary = pages[0]
            advance(updates.WARMUP_SECONDS)
            # Simulate a live import across the quiet-window threshold, then a fresh idle interval.
            with service.downloads.lock:
                service.downloads.running['test'] = (threading.Event(), threading.current_thread())
            try:
                advance(updates.QUIET_SECONDS + 1)
            finally:
                with service.downloads.lock:
                    service.downloads.running.pop('test')
            advance(1)
            advance(updates.QUIET_SECONDS - .1)
            assert not feed.timeouts and not posts
            advance(.2)
            assert feed.entered.wait(3)
            if case == 'overlap':
                # A delayed metadata read must not hold the service lock. Promote only after an explicit click.
                expect(primary.locator('#connection')).to_have_text('Server online')
                primary.locator('header [data-app-release]').click()
                expect(primary.locator('#app-check')).to_be_enabled()
                primary.locator('#app-check').click()
                expect(primary.locator('#app-check')).to_have_class(re.compile('checking'))
                feed.complete.set()
            wait()
            if case == 'available':
                assert state.asset is None and 'check_id' not in state.snapshot()
                for page in pages:
                    badge = page.locator('header [data-app-release].available')
                    expect(badge).to_have_count(1, timeout=10000)
                    expect(badge).to_have_attribute('title', f'LazyRig Server v{NEW} available')
                    expect(page.locator('#app-release-dialog')).to_be_hidden()
                if output:
                    primary.screenshot(path=str(output / 'idle-arrow.png'))
            elif case != 'overlap':
                primary.wait_for_timeout(2900)
                assert state.snapshot()['status'] == 'idle' and not state.suggestion
                for page in pages:
                    expect(page.locator('header [data-app-release].available')).to_have_count(0)
                    expect(page.locator('#app-release-dialog')).to_be_hidden()
            if case != 'overlap':
                assert not posts and feed.timeouts == [4]
                for page in pages:
                    assert not page.evaluate('window.alerts')
                primary.locator('header [data-app-release]').click()
                expect(primary.locator('#app-check')).to_be_enabled()
                expect(primary.locator('#app-install')).to_be_hidden()
                expect(primary.locator('#app-check')).to_have_text('Check for updates')
                if case == 'available':
                    expect(primary.locator('#app-latest')).to_have_text('v' + NEW)
                    if output:
                        primary.screenshot(path=str(output / 'hint-dialog.png'))
                primary.locator('#app-check').click()
            if case == 'current':
                expect(primary.locator('#app-result')).to_contain_text('up to date')
                expect(primary.locator('#app-install')).to_be_hidden()
            else:
                expect(primary.locator('#app-install')).to_be_visible(timeout=8000)
                expect(primary.locator('#app-install')).to_have_text('Download update')
                if case == 'available' and output:
                    primary.screenshot(path=str(output / 'after-manual.png'))
            if case != 'current':
                expect(pages[1].locator('header [data-app-release].available')).to_have_count(1, timeout=10000)
            assert posts == [url + 'api/app/check'], posts
            assert feed.timeouts == ([4] if case == 'overlap' else [4, 20])
            assert not errors and not blocked, (errors, blocked)
            downloads.assert_not_called()
            installer.assert_not_called()
            print(case, 'two tabs, timeouts', feed.timeouts, 'manual POSTs', len(posts), 'downloads 0', flush=True)
        finally:
            feed.complete.set()
            for page in pages:
                page.close()
            server.shutdown()
            server.server_close()
            service.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if args.output:
        args.output.mkdir(exist_ok=True, parents=True)
    with sync_playwright() as pw:
        browser = pw.chromium.launch(headless=True, args=['--disable-gpu'])
        try:
            for case in ('available', 'current', 'offline', 'overlap'):
                scenario(browser, case, args.output)
        finally:
            browser.close()


if __name__ == '__main__':
    main()
