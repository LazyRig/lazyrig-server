"""Verify concise MCP timeout activity and readable arguments in the real dashboard.

Uses deterministic local workers, a real stdio fixture, and saved legacy messages.
No native apps, real models, or external services are required.
"""
import argparse
import json
from pathlib import Path
import sys
import tempfile
import threading
import time
from http.server import ThreadingHTTPServer
from urllib.parse import urlsplit

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from chat_controls import chat_action
from playwright.sync_api import expect, sync_playwright
from browser_device_placement import fixture_config
from browser_mcp import BrowserService
from lazyrig.server import handler

ROOT = Path(__file__).resolve().parents[1]
CODE = '''import math

def build_shape(name):
    label = "a < b & c"
    markup = "<img src=x>"
    return {"name": name, "radius": math.sqrt(4), "label": label}

result = build_shape("Studio shape")'''
STRUCTURED = {'objects': ['cube', 'sphere'], 'origin': [0, 0, 0], 'visible': True}
HOST_TIMEOUT = 'MCP tool call timed out. Remote effects may already exist; inspect the application before a new operation.'
LEGACY_TEXT = ('Tool reported an error.\n'
               'The remote operation may have executed. Do not automatically repeat it; inspect the application state or ask the user. '
               'Further tools are disabled for this turn.\n' + HOST_TIMEOUT + '\n\n' + HOST_TIMEOUT)
CONTROL_TEXT = ('Do not automatically repeat it', 'Further tools are disabled for this turn',
                'Explain the uncertainty and ask the user', 'Tool reported an error.')


def saved_thread(identifier, title, calls):
    now = int(time.time() * 1000)
    return {'id': identifier, 'title': title, 'created': now, 'updated': now,
            'folderId': None, 'task': 'chat', 'model': 'qwen-chat', 'settings': {}, 'draft': '',
            'messages': [
                {'id': identifier + '-user', 'role': 'user', 'content': 'Create a local shape',
                 'created': now, 'status': 'completed'},
                {'id': identifier + '-assistant', 'role': 'assistant', 'task': 'chat',
                 'model': 'qwen-chat', 'content': '', 'reasoning': 'Preparing a small local scene.',
                 'created': now + 1, 'status': 'interrupted', 'toolCalls': calls,
                 'toolImages': [], 'attachments': [], 'artifacts': [], 'error': None},
            ]}


def seed_thread(page, record):
    page.evaluate('''async record => {
        const database = await new Promise((resolve,reject) => {
            const request=indexedDB.open('lazyrig-chat');
            request.onsuccess=()=>resolve(request.result);request.onerror=()=>reject(request.error);
        });
        await new Promise((resolve,reject)=>{
            const tx=database.transaction('threads','readwrite');tx.objectStore('threads').put(record);
            tx.oncomplete=resolve;tx.onerror=tx.onabort=()=>reject(tx.error);
        });
        database.close();localStorage.setItem('lazyrig.chat',record.id);
        localStorage.removeItem('lazyrig.draft.'+record.id);
    }''', record)
    page.reload()
    expect(page.locator('#connection')).to_have_text('Server online')
    page.locator('nav [data-view="chat"]').click()
    expect(page.locator('#chat-title')).to_have_text(record['title'])


def assert_plain_reasoning(page):
    details = page.locator('.reasoning')
    summary = details.locator('summary')
    for opened in (False, True):
        details.evaluate('(node,opened)=>node.open=opened', opened)
        summary.hover()
        summary.focus()
        style = summary.evaluate('''node => {
            const css=getComputedStyle(node);
            return {background:css.backgroundColor,border:css.borderWidth,shadow:css.boxShadow,
                    family:css.fontFamily,appFamily:getComputedStyle(document.body).fontFamily};
        }''')
        assert style['background'] == 'rgba(0, 0, 0, 0)', style
        assert style['border'] == '0px', style
        assert style['shadow'] == 'none', style
        assert style['family'] == style['appFamily'], style
    summary.evaluate('node=>node.blur()')


def scenario(browser, width, height, output):
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        scene = root / 'scene.json'
        service = BrowserService(fixture_config(root))
        # Permit a cold interpreter to import the real MCP SDK before timing
        # tool calls. The saved one-second setting must survive this fixture.
        connect = service.mcp._connection

        async def bootstrap(server_id, connection):
            assert connection['timeout'] == 1
            return await connect(server_id, dict(connection, timeout=10))

        service.mcp._connection = bootstrap
        http = ThreadingHTTPServer(('127.0.0.1', 0), handler(service))
        thread = threading.Thread(target=http.serve_forever, daemon=True)
        thread.start()
        context = browser.new_context(viewport={'width': width, 'height': height})
        context.route('**/*', lambda route: route.continue_() if urlsplit(route.request.url).hostname in {'127.0.0.1', 'localhost', '::1'} else route.abort())
        page = context.new_page()
        page.set_default_timeout(20000)
        errors, checks, model_requests, tool_requests = [], [], [], []
        page.on('pageerror', lambda error: errors.append(str(error)))

        def request_seen(request):
            if request.method != 'POST':
                return
            path = urlsplit(request.url).path
            if path == '/v1/chat/completions':
                model_requests.append(request.post_data_json)
            elif path == '/api/mcp/calls':
                tool_requests.append(request.post_data_json)
        page.on('request', request_seen)

        def shot(name):
            assert page.evaluate('document.documentElement.scrollWidth <= innerWidth'), 'Page overflows horizontally'
            for card in page.locator('.mcp-call').all():
                assert card.evaluate('node=>node.scrollWidth<=node.clientWidth'), 'Tool card overflows horizontally'
            page.screenshot(path=str(output / f'{name}-{width}.png'))

        try:
            page.goto(f'http://127.0.0.1:{http.server_port}')
            expect(page.locator('#connection')).to_have_text('Server online')
            page.locator('nav [data-view="server"]').click()
            page.locator('#mcp-manage-open').click()
            page.locator('#mcp-add').click()
            form = page.locator('#mcp-editor-form')
            form.locator('[name="name"]').fill('Local tools')
            form.locator('[name="command"]').fill(sys.executable)
            form.locator('[name="args"]').fill(json.dumps([str(ROOT / 'tests/mcp_fixture.py'), '--state', str(scene)]))
            form.locator('[name="approval"]').select_option('auto')
            page.locator('#mcp-advanced-toggle').click()
            form.locator('[name="timeout"]').fill('1')
            page.locator('#mcp-save').click()
            expect(page.locator('[data-mcp-action="connect"]')).to_be_visible()
            page.locator('[data-mcp-action="connect"]').click()
            expect(page.locator('#mcp-server-list')).to_contain_text('6 tools', timeout=30000)
            with service.mcp._lock:
                (server_id,) = service.mcp._live
                saved = service.mcp._configs[server_id]['timeout']
                assert saved == 1
                service.mcp._live[server_id]['config']['timeout'] = saved
            page.locator('#mcp-done').click()
            page.locator('nav [data-view="chat"]').click()
            chat_action(page, 'chat-mcp-open')
            page.locator('[data-mcp-select]').check()
            page.locator('#mcp-chat-apply').click()
            expect(page.locator('#mcp-chat-dialog')).not_to_be_visible()
            expect(page.locator('#mcp-dialog')).not_to_be_visible()
            page.locator('#chat-prompt').fill('Wait for a tool timeout')
            expect(page.locator('#chat-prompt')).to_have_value('Wait for a tool timeout')
            page.locator('#chat-send').click()
            expect(page.locator('#chat-messages .message.user')).to_have_count(1)
            expect(page.locator('.mcp-call-status')).to_have_text('Timed out', timeout=30000)
            expect(page.locator('#chat-stop')).to_be_hidden(timeout=30000)
            expect(page.locator('#chat-send')).to_be_visible()
            expect(page.locator('.message.assistant .job-progress')).to_have_count(0)
            expect(page.locator('.message.assistant .job-error')).to_have_count(0)
            call = page.locator('.mcp-call')
            expect(call.locator('.mcp-call-diagnostic')).to_have_text('No response within 1 second.')
            expect(call.locator('.mcp-call-uncertainty')).to_be_hidden()
            history = page.locator('details.mcp-completed > summary')
            expect(history).to_have_text('Tool calls (1)')
            history.click()
            expect(call.locator('.mcp-call-uncertainty')).to_be_visible()
            for text in CONTROL_TEXT:
                assert text not in call.inner_text(), text
            assert len(model_requests) == 1, 'A timed-out call must not ask the model to continue'
            assert len(tool_requests) == 1, 'The external call was submitted more than once'
            state = json.loads(scene.read_text())
            assert state['events'].count('long_tool_started') == 1, state
            assert state['effect_count'] == 0, state
            shot('mcp-timeout-terminal')
            checks.append('Real tool timeout ends the turn without another model request or repeated tool execution')

            page.reload()
            expect(page.locator('#connection')).to_have_text('Server online')
            page.locator('nav [data-view="chat"]').click()
            expect(page.locator('.mcp-call-status')).to_have_text('Timed out')
            expect(page.locator('#chat-stop')).to_be_hidden()
            expect(page.locator('.mcp-call-uncertainty')).to_be_hidden()
            page.locator('details.mcp-completed > summary').click()
            expect(page.locator('.mcp-call-uncertainty')).to_be_visible()
            assert len(model_requests) == len(tool_requests) == 1
            assert json.loads(scene.read_text())['events'].count('long_tool_started') == 1
            checks.append('Reload preserves the terminal timeout without restarting work')

            legacy = {'id': 'legacy-call', 'name': 'execute_code', 'server': 'Local tools',
                      'status': 'failed', 'arguments': {'code': CODE, 'settings': STRUCTURED, 'label': 'Studio shape'},
                      'resultText': LEGACY_TEXT, 'isError': True, 'execution_unknown': True}
            seed_thread(page, saved_thread('legacy-timeout', 'Saved timeout', [legacy]))
            page.locator('details.mcp-completed > summary').click()
            call = page.locator('.mcp-call')
            expect(call.locator('.mcp-call-status')).to_have_text('Timed out')
            call.locator('summary').click()
            code = call.locator('.mcp-argument[data-argument="code"] pre')
            expect(code).to_be_visible()
            assert code.text_content() == CODE
            assert '\\n' not in code.text_content()
            assert json.loads(call.locator('.mcp-argument[data-argument="settings"] pre').text_content()) == STRUCTURED
            assert call.locator('.mcp-argument[data-argument="label"] pre').text_content() == 'Studio shape'
            assert call.locator('script,img').count() == 0
            assert_plain_reasoning(page)
            expect(call.locator('.mcp-call-diagnostic')).to_have_count(1)
            expect(call.locator('.mcp-call-uncertainty')).to_have_count(1)
            text = call.inner_text()
            for phrase in CONTROL_TEXT:
                assert phrase not in text, phrase
            assert text.count(HOST_TIMEOUT) <= 1
            stored_legacy = page.evaluate('''async () => {
                const database=await new Promise(resolve=>{const r=indexedDB.open('lazyrig-chat');r.onsuccess=()=>resolve(r.result);});
                const record=await new Promise(resolve=>{const r=database.transaction('threads').objectStore('threads').get('legacy-timeout');r.onsuccess=()=>resolve(r.result);});
                database.close();return record.messages[1].toolCalls[0].resultText;
            }''')
            assert stored_legacy == LEGACY_TEXT, 'Cleaning the display must not rewrite model history'
            shot('mcp-timeout-legacy-readable')
            checks.append('Saved legacy timeout wrappers are hidden; decoded string arguments and structured JSON remain readable')
            checks.append('Reasoning disclosure stays transparent and uses the app font when opened, hovered, or focused')

            modern = {'id': 'modern-call', 'name': 'execute_code', 'server': 'Local tools',
                      'status': 'failed', 'arguments': {'code': CODE}, 'errorCode': 'mcp_tool_timeout',
                      'diagnostic': 'MCP tool call timed out.', 'displayText': '',
                      'resultText': LEGACY_TEXT, 'execution_unknown': True, 'timeoutSeconds': 1,
                      'timeoutSource': 'host_deadline', 'elapsedSeconds': 1.04}
            seed_thread(page, saved_thread('modern-timeout', 'Current timeout', [modern]))
            page.locator('details.mcp-completed > summary').click()
            call = page.locator('.mcp-call')
            expect(call.locator('.mcp-call-status')).to_have_text('Timed out')
            call.locator('summary').click()
            expect(call.locator('.mcp-argument[data-argument="code"] pre')).to_be_visible()
            expect(call.locator('.mcp-call-diagnostic')).to_have_count(1)
            expect(call.locator('.mcp-call-uncertainty')).to_have_count(1)
            for phrase in CONTROL_TEXT:
                assert phrase not in call.inner_text(), phrase
            assert HOST_TIMEOUT not in call.inner_text(), 'Modern activity must prefer display fields over legacy model history'
            checks.append('Current display fields override retained model-history text without duplicate diagnostics')

            for source, expected in [('mcp_request', 'The MCP request timed out before a result was received.'),
                                     ('transport', 'The connection timed out before a result was received.')]:
                upstream = {**modern, 'id': 'upstream-'+source, 'timeoutSource': source,
                            'timeoutSeconds': 60, 'elapsedSeconds': .25}
                seed_thread(page, saved_thread('upstream-'+source, 'Early timeout', [upstream]))
                page.locator('details.mcp-completed > summary').click()
                call = page.locator('.mcp-call')
                expect(call.locator('.mcp-call-status')).to_have_text('Timed out')
                expect(call.locator('.mcp-call-diagnostic')).to_have_text(expected)
                assert '60 seconds' not in call.inner_text(), 'An upstream timeout must not claim the host deadline elapsed'
                if source == 'mcp_request':
                    shot('mcp-timeout-upstream')
            checks.append('Early MCP and transport timeouts do not claim the configured host deadline elapsed')

            cancelled = {**modern, 'id': 'cancelled-call', 'status': 'cancelled',
                         'errorCode': 'mcp_call_cancelled', 'timeoutSource': None,
                         'diagnostic': 'MCP call cancelled or disconnected. Remote effects may already exist; cancellation does not undo them. Do not automatically retry.'}
            seed_thread(page, saved_thread('cancelled-call', 'Stopped tool', [cancelled]))
            page.locator('details.mcp-completed > summary').click()
            call = page.locator('.mcp-call')
            expect(call.locator('.mcp-call-status')).to_have_text('Cancelled')
            expect(call.locator('.mcp-call-diagnostic')).to_have_text('MCP call cancelled or disconnected.')
            expect(call.locator('.mcp-call-uncertainty')).to_have_count(1)
            assert 'Do not automatically retry' not in call.inner_text()
            assert 'Remote effects may already exist' not in call.inner_text()
            checks.append('Cancellation diagnostics and uncertainty appear once without model-control instructions')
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
    parser.add_argument('--output-dir', type=Path, default=Path('test-results/mcp-timeout'))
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
