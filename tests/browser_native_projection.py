"""Check the real dashboard Activity and Copy load details projections."""
import json
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from playwright.sync_api import expect, sync_playwright
from test_native_projection import BUILD_ROOT, CACHE_CODE, DiagnosticHTTPTests, assert_cache_advice
from browser_mcp_timeout import saved_thread, seed_thread


def main():
    case = DiagnosticHTTPTests()
    case.setUp()
    try:
        jid = case.load_failure()
        with sync_playwright() as pw:
            browser = pw.chromium.launch(executable_path=os.environ.get('CHROMIUM_EXECUTABLE'))
            page = browser.new_page(viewport={'width': 1440, 'height': 1060})
            # Use our own in-page recorder, never the system clipboard.
            page.add_init_script("""Object.defineProperty(navigator, 'clipboard', {value: {
                writeText: async text => { window.copiedReport = JSON.parse(text); }
            }});""")
            for historical in (False, True):
                if historical:
                    case.save_historical(jid)
                page.goto(case.base)
                expect(page.locator('#connection')).to_have_text('Server online')
                panel = page.locator('#activity-list')
                expect(panel).to_contain_text(CACHE_CODE)
                expect(panel).to_contain_text('No settings were changed')
                assert BUILD_ROOT not in panel.text_content()
                button = panel.locator('[data-copy-load="' + jid + '"]')
                button.evaluate('button => button.click()')
                page.wait_for_function('() => !!window.copiedReport')
                report = page.evaluate('window.copiedReport')
                assert report['error_code'] == CACHE_CODE
                assert report['attempts'][0]['reason_code'] == CACHE_CODE
                assert report['cache_settings']['kv_ram_offload_banks'] == 3
                assert_cache_advice(case, report['error'])
                assert BUILD_ROOT not in json.dumps(report).replace('\\\\', '\\')
                assert 'worker_diagnostics' not in json.dumps(report) and 'prompt' not in report
                print(json.dumps({'historical': historical, 'dashboard': 'passed', 'clipboard': 'passed',
                                  'code': report['error_code'], 'fields': sorted(report)}))
            old = case.service.store.job(jid)['error']
            assert BUILD_ROOT in old
            user = 'My own model label D11, unchanged'
            record = saved_thread('old-reply', 'Saved chat', [])
            record['messages'][0]['content'] = user
            record['messages'][1].update(status='failed', jobId=jid, errorCode=CACHE_CODE, error=old,
                                         workflow={'completed': [{'kind': 'chat', 'error': old},
                                                                 {'kind': 'chat', 'error': 'D11 restore reported an unverified endpoint'},
                                                                 {'kind': 'chat', 'error': 'Private R4B USM host cache exceeds its 6 GiB allocation cap.'}]})
            replay = (
                ('failed at C:\\Example Build\\kernels\\impl.hxx:91: D10 r12 worker fault', 'failed at impl.hxx:91: experimental worker fault'),
                ('in /mnt/build/owner/backend.cxx:25: D8 runtime disabled', 'in backend.cxx:25: experimental runtime disabled'),
                ('from \\\\builder\\workspace\\host\\library.dll', 'from library.dll'),
                ('see https://example.org/docs/help.py', 'see https://example.org/docs/help.py'),
                ('model Example D11 is unavailable', 'model Example D11 is unavailable'),
            )
            for sample, _ in replay:
                record['messages'][1]['workflow']['completed'].append({'kind': 'chat', 'error': sample})
            seed_thread(page, record)
            visible = page.locator('.message.assistant .job-error')
            expect(visible).to_contain_text('No settings were changed')
            assert BUILD_ROOT not in visible.text_content()
            with page.expect_download() as download:
                page.locator('[data-result="' + jid + '"]').click()
            result = json.loads(download.value.path().read_text())
            assert result['error_code'] == CACHE_CODE
            assert_cache_advice(case, result['error'])
            assert BUILD_ROOT not in result['error'] and BUILD_ROOT not in result['steps'][0]['error']
            assert 'K/V offload restore' in result['steps'][1]['error']
            assert '6 GiB' in result['steps'][2]['error']
            assert 'D11' not in json.dumps(result['steps'][:3]) and 'R4B' not in json.dumps(result['steps'])
            assert [item['error'] for item in result['steps'][3:]] == [expected for _, expected in replay]
            page.locator('[data-thread-menu="old-reply"]').click()
            with page.expect_download() as download:
                page.locator('#chat-export').click()
            exported = json.loads(download.value.path().read_text())
            assert exported['messages'][0]['content'] == user
            reply = exported['messages'][1]
            assert reply['error'] == result['error'] and reply['workflow']['completed'] == result['steps']
            assert case.service.store.job(jid)['error'] == old
            print('Historical chat, response and conversation JSON passed')
            browser.close()
    finally:
        case.doCleanups()


if __name__ == '__main__':
    main()
