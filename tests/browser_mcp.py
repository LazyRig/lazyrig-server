"""Exercise Chat's generic MCP workflow through real HTTP, browser and stdio.

Uses a deterministic model worker and MCP fixture, never native models or apps.
Run with the server dependencies and Playwright installed.
"""
import argparse
import json
from pathlib import Path
import sys
import tempfile
import threading
from http.server import ThreadingHTTPServer
from urllib.parse import urlsplit

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from playwright.sync_api import expect, sync_playwright
from browser_device_placement import fixture_config
from lazyrig.server import handler
from lazyrig.service import Service
from support import FixtureWorker, TokenizerService

ROOT = Path(__file__).resolve().parents[1]
SCREENSHOT_TOOL = 'get_screenshot_of_window_as_image'
REPAIR_PROMPT = 'Create RepairCube, then inspect its screenshot.'
COTTAGE_PROMPT = 'Build nine cottage parts in nine successive rounds.'


def tool_call(name, arguments):
    return '<tool_call>' + json.dumps({'name': name, 'arguments': arguments}) + '</tool_call>'


def repair_screenshot_output(messages, tools, images):
    names = [tool['function']['name'] for tool in tools]
    make = next(name for name in names if '_create_object_' in name)
    capture = next(name for name in names if '_get_screenshot_of_window_as_' in name)
    last = messages[-1]
    if last['content'] == REPAIR_PROMPT:
        return tool_call(make, {'name': 'RepairCube'})
    previous_results = [m for m in messages if m['role'] == 'tool']
    if not previous_results or 'RepairCube' not in str(previous_results[0]['content']):
        raise AssertionError('The completed object creation was missing from the continuation')
    if len(previous_results) == 2:
        text_parts = previous_results[-1]['content']
        # The production tokenizer flattens multipart messages into placeholders
        # and gives GenAI the image file separately at this exact worker boundary.
        assert '<ov_genai_image_0>' in text_parts and 'cameraLocation' in text_parts
        assert 'iVBORw0KGgo' not in text_parts
        assert len(images) == 1 and (images[0]['width'], images[0]['height']) == (1, 1)
        assert Path(images[0]['path']).read_bytes().startswith(bytes.fromhex('89504e470d0a1a0a'))
        return 'MCP result received. RepairCube was created and its screenshot returned.'
    if last['role'] == 'user' and capture in str(last['content']):
        return tool_call(capture, {'mode': 'nested'})
    # Simulate the model emitting the old 30-character slug despite a longer
    # name in the current request. The server must reject the entire response.
    return tool_call(capture.replace(SCREENSHOT_TOOL, SCREENSHOT_TOOL[:30]), {})


class ToolWorker(FixtureWorker):
    def run(self, request, timeout, cancelled):
        if request['action'] in {'image', 'image_edit'}:
            yield from super().run(request, timeout, cancelled)
            return
        messages = request['prepared']['messages']
        tools = json.loads(request['prepared']['text']).get('tools') or []
        last = messages[-1]
        turn_start = max(i for i, message in enumerate(messages) if message['role'] == 'user')
        if messages[turn_start]['content'] == COTTAGE_PROMPT:
            completed = sum(m['role'] == 'tool' for m in messages[turn_start:])
            if completed == 9:
                output = 'MCP result received. Nine cottage parts are in the scene.'
            else:
                create = next(t['function']['name'] for t in tools if '_create_object_' in t['function']['name'])
                output = tool_call(create, {'name': f'CottagePart-{completed + 1}'})
        elif any(m['role'] == 'user' and m['content'] == REPAIR_PROMPT for m in messages):
            output = repair_screenshot_output(messages, tools, request['prepared']['images'])
        elif last['role'] == 'tool' or isinstance(last.get('content'), list):
            output = 'MCP result received. The requested tool workflow is complete.'
        else:
            prompt = last['content']
            kind = 'screenshot' if 'screenshot' in prompt.lower() else 'long_tool' if 'wait' in prompt.lower() else 'create_object'
            name = next((t['function']['name'] for t in tools if '_' + kind + '_' in t['function']['name']), None)
            args = {} if kind == 'screenshot' else {'seconds': 30} if kind == 'long_tool' else {'name': prompt.split()[-1]}
            if name and kind == 'screenshot':
                # Spell the full raw method while keeping this connection's prefix and digest.
                prefix, _, suffix = name.partition('_get_screenshot_')
                name = f"{prefix}_{SCREENSHOT_TOOL}_{suffix.rsplit('_', 1)[-1]}"
            output = tool_call(name, args) if name else 'No matching MCP tool was supplied.'
        yield {'kind': 'result', 'text': output, 'generated_tokens': len(output) // 4, 'accuracy': 'estimated-test'}


class BrowserService(Service):
    def __init__(self, config):
        super().__init__(config, worker_factory=ToolWorker, tokenizer_factory=TokenizerService)

    def discover(self, config=None):
        config = self.config if config is None else config
        return {'devices': config['devices'], 'available': True, 'note': 'Contract test fixtures', 'openvino_version': 'test'}


def scenario(browser, width, height, output):
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        scene = root / 'scene.json'
        config = fixture_config(root)
        config['models'].append({**config['models'][0], 'id': 'vision-chat', 'name': 'Vision fixture', 'pipeline': 'vlm'})
        service = BrowserService(config)
        http = ThreadingHTTPServer(('127.0.0.1', 0), handler(service))
        thread = threading.Thread(target=http.serve_forever, daemon=True)
        thread.start()
        context = browser.new_context(viewport={'width': width, 'height': height})
        context.route('**/*', lambda route: route.continue_() if urlsplit(route.request.url).hostname in {'127.0.0.1', 'localhost', '::1'} else route.abort())
        page = context.new_page()
        page.set_default_timeout(20000)
        errors, checks = [], []
        page.on('pageerror', lambda error: errors.append(str(error)))

        def shot(name):
            assert page.evaluate('document.documentElement.scrollWidth <= innerWidth'), 'Page overflows horizontally'
            page.screenshot(path=str(output / f'{name}-{width}.png'))

        def compact_action(selector):
            action = page.locator(selector)
            expect(action).to_be_visible()
            assert action.evaluate("""button => {
                const card = button.closest('.mcp-choice-card');
                const action = button.getBoundingClientRect();
                const bounds = card?.getBoundingClientRect();
                return !!bounds && !!card.querySelector('[data-mcp-select]') && !button.closest('label') &&
                    parseFloat(getComputedStyle(button).fontSize) <= 11 &&
                    action.left >= bounds.left && action.right <= bounds.right &&
                    action.top >= bounds.top && action.bottom <= bounds.bottom;
            }""")

        def effects():
            return json.loads(scene.read_text())['effect_count'] if scene.exists() else 0

        def send(prompt):
            expect(page.locator('#mcp-chat-dialog')).not_to_be_visible()
            expect(page.locator('#mcp-dialog')).not_to_be_visible()
            count = page.locator('#chat-messages .message.user').count()
            page.locator('#chat-prompt').fill(prompt)
            expect(page.locator('#chat-prompt')).to_have_value(prompt)
            page.locator('#chat-send').click()
            expect(page.locator('#chat-messages .message.user')).to_have_count(count + 1, timeout=15000)

        def finished():
            expect(page.locator('#chat-stop')).to_be_hidden(timeout=30000)
            expect(page.locator('#chat-messages .message.assistant').last).to_contain_text('MCP result received', timeout=30000)

        try:
            page.goto(f'http://127.0.0.1:{http.server_port}')
            expect(page.locator('#connection')).to_have_text('Server online')
            page.locator('nav [data-view="server"]').click()
            page.locator('#mcp-manage-open').click()
            expect(page.locator('#mcp-dialog')).to_be_visible()
            assert page.evaluate("fetch('/api/mcp').then(r => r.json()).then(s => s.available && !s.servers.length)")
            expect(page.locator('#mcp-notice')).to_be_hidden()
            trust_note = page.locator('#mcp-footer-note')
            expect(trust_note).to_be_visible()
            assert trust_note.evaluate("""note => {
                const dialog = note.closest('dialog').getBoundingClientRect();
                const done = document.getElementById('mcp-done').getBoundingClientRect();
                const center = (dialog.left + dialog.right) / 2;
                const text = document.createRange();
                text.selectNodeContents(note);
                const lines = Array.from(text.getClientRects());
                return parseFloat(getComputedStyle(note).fontSize) >= 14 && lines.length > 0 &&
                    lines.every(line => Math.abs((line.left + line.right) / 2 - center) <= 1 &&
                        (line.right < done.left || line.bottom < done.top));
            }"""), 'Trust notice must stay centered, legible and clear of Done'
            page.locator('#mcp-add').click()
            expect(trust_note).to_be_hidden()
            form = page.locator('#mcp-editor-form')
            form.locator('[name="name"]').fill('Scene tools')
            form.locator('[name="command"]').fill(sys.executable)
            form.locator('[name="args"]').fill(json.dumps([str(ROOT / 'tests/mcp_fixture.py'),
                                                            '--state', str(scene), '--screenshot-name', SCREENSHOT_TOOL]))
            form.locator('[name="approval"]').select_option('auto')
            shot('mcp-connection-editor')
            page.locator('#mcp-save').click()
            expect(page.locator('[data-mcp-action="connect"]')).to_be_visible()
            assert not scene.exists(), 'Saving a connection must not execute it'
            shot('mcp-connections')
            page.locator('#mcp-done').click()
            page.locator('nav [data-view="chat"]').click()
            connect_attempts = []
            def fail_first_connect(route):
                connect_attempts.append(route.request.url)
                if len(connect_attempts) == 1:
                    route.fulfill(status=503, json={'error': {'message': 'Controlled connection error'}})
                else:
                    route.continue_()
            page.route('**/api/mcp/servers/*/connect', fail_first_connect)
            page.locator('#chat-mcp-open').click()
            expect(page.locator('#mcp-chat-manage')).to_be_hidden()
            expect(page.locator('#mcp-chat-list')).to_contain_text('Disconnected')
            assert not connect_attempts, 'Opening the picker must not connect any server'
            page.locator('[data-mcp-select]').check()
            expect(page.locator('#mcp-chat-list')).to_contain_text('Controlled connection error')
            expect(page.locator('#mcp-chat-manage')).to_be_visible()
            expect(page.locator('[data-mcp-select]')).to_be_checked()
            expect(page.locator('#chat-mcp-open')).to_have_attribute('aria-pressed', 'true')
            compact_action('[data-mcp-retry]')
            checks.append('Retry fits inside the same rounded disconnected connection card')
            page.get_by_role('button', name='Retry connecting Scene tools').click()
            expect(page.locator('#mcp-chat-list')).to_contain_text('6 tools', timeout=30000)
            expect(page.locator('#mcp-chat-manage')).to_be_hidden()
            assert len(connect_attempts) == 2, 'Selection and manual Retry must make one request each'
            assert not scene.exists(), 'Connecting and selecting must not dispatch any MCP tools'
            checks.append('Selecting directly in Chat connects a saved server, and failures offer Retry without running tools')
            shot('mcp-chat-picker')
            page.locator('#mcp-chat-apply').click()
            send('Create StudioCube')
            finished()
            assert effects() == 1
            checks.append('Dynamic discovery, conversation selection, real stdio call and model continuation')
            send('Show screenshot')
            finished()
            expect(page.locator('.message.assistant').last.locator('.mcp-call-name')).to_contain_text(SCREENSHOT_TOOL)
            expect(page.locator('#chat-messages img[data-tool-image-index]')).to_have_count(1)
            shot('mcp-chat-result')
            checks.append('Full screenshot tool name reaches the real stdio server and its image renders inline')

            dropped = []
            def drop_receipt(route):
                if route.request.method == 'POST' and not dropped:
                    response = route.fetch()
                    assert response.ok, response.text()
                    dropped.append(response.json())
                    route.abort()
                else:
                    route.continue_()
            page.route('**/api/mcp/calls', drop_receipt)
            send('Create RecoveryCube')
            page.wait_for_function('()=>document.querySelectorAll(".mcp-calls").length >= 3')
            for _ in range(100):
                if dropped:
                    break
                page.wait_for_timeout(100)
            assert dropped, 'Lost receipt scenario was not reached'
            page.reload()
            expect(page.locator('#connection')).to_have_text('Server online')
            page.locator('nav [data-view="chat"]').click()
            finished()
            assert effects() == 2, 'Reload repeated an external mutation'
            checks.append('Lost receipt and browser reload recover without duplicate effects')

            page.locator('nav [data-view="server"]').click()
            page.locator('#mcp-manage-open').click()
            page.locator('[data-mcp-action="disconnect"]').click()
            expect(page.locator('[data-mcp-action="connect"]')).to_be_visible()
            page.locator('[data-mcp-action="edit"]').click()
            form.locator('[name="approval"]').select_option('ask')
            page.locator('#mcp-save').click()
            page.locator('[data-mcp-action="connect"]').click()
            expect(page.locator('#mcp-server-list')).to_contain_text('6 tools')
            page.locator('#mcp-done').click()
            page.locator('nav [data-view="chat"]').click()
            send('Create ApprovedCube')
            expect(page.locator('[data-mcp-decision="approve"]')).to_be_visible()
            assert effects() == 2
            shot('mcp-approval')
            page.locator('[data-mcp-decision="approve"]').click()
            finished()
            assert effects() == 3
            send('Create DeclinedCube')
            expect(page.locator('[data-mcp-decision="decline"]')).to_be_visible()
            page.locator('[data-mcp-decision="decline"]').click()
            finished()
            assert effects() == 3
            checks.append('Ask approval blocks execution; approval runs once; decline has no effects')

            send('Wait for cancellation')
            expect(page.locator('[data-mcp-decision="approve"]')).to_be_visible()
            page.locator('[data-mcp-decision="approve"]').click()
            for _ in range(100):
                if 'long_tool_started' in json.loads(scene.read_text())['events']:
                    break
                page.wait_for_timeout(100)
            assert 'long_tool_started' in json.loads(scene.read_text())['events']
            page.locator('#chat-stop').click()
            expect(page.locator('#chat-stop')).to_be_hidden()
            assert effects() == 3
            checks.append('Stop cancels a running external tool without an automatic retry')
            thread_id = page.evaluate('Chat.mcpSelection().threadId')
            send('Create GrantedCube')
            allow_chat = page.get_by_role('button', name='Always allow Scene tools in this chat')
            expect(allow_chat).to_be_visible()
            # A second click before the card repaints must never submit a second operation.
            allow_chat.evaluate("button => { button.click(); button.closest('.mcp-approval-actions').querySelector('[data-mcp-decision=approve]').click(); }")
            finished()
            assert effects() == 4
            page.reload()
            expect(page.locator('#connection')).to_have_text('Server online')
            page.locator('nav [data-view="chat"]').click()
            send('Create AutomaticCube')
            finished()
            assert effects() == 5
            assert page.evaluate("fetch('/api/mcp').then(r=>r.json()).then(s=>s.servers[0].approval)") == 'ask'
            checks.append('Chat approval persists on reload and leaves the saved connection in ask mode')
            page.locator('#chat-mcp-open').click()
            compact_action('[data-mcp-revoke]')
            checks.append('Ask each time fits inside the same rounded connected connection card')
            page.locator('#mcp-chat-apply').click()

            page.locator('#chat-new').click()
            page.locator('#chat-mcp-open').click()
            expect(page.locator('[data-mcp-revoke]')).to_have_count(0)
            page.locator('[data-mcp-select]').check()
            page.locator('#mcp-chat-apply').click()
            send('Create OtherChatCube')
            page.locator('[data-mcp-decision="decline"]').click()
            finished()
            assert effects() == 5
            checks.append('Another chat using the same connection still requires approval')

            if width < 600:
                page.locator('#chat-history-toggle').click()
            page.locator(f'[data-thread="{thread_id}"]').click()
            page.locator('#chat-mcp-open').click()
            reset = page.get_by_role('button', name='Ask each time for Scene tools in this chat')
            expect(reset).to_be_visible()
            # Change consent from a second tab while the first tab's picker is open.
            other = context.new_page()
            other.goto(page.url)
            expect(other.locator('#connection')).to_have_text('Server online')
            other.locator('nav [data-view="chat"]').click()
            other.locator('#chat-mcp-open').click()
            other.get_by_role('button', name='Ask each time for Scene tools in this chat').click()
            expect(reset).to_have_count(0)
            other.close()
            page.get_by_role('button', name='Close chat tools').click()
            send('Create AfterResetCube')
            page.locator('[data-mcp-decision="decline"]').click()
            finished()
            assert effects() == 5
            checks.append('Returning to Ask each time in another tab stops automatic calls in this conversation')

            send('Create BeforeDisconnectCube')
            allow_chat.click()
            finished()
            assert effects() == 6
            page.locator('#chat-mcp-open').click()
            page.locator('[data-mcp-select]').uncheck()
            page.locator('#mcp-chat-apply').click()
            page.locator('#chat-mcp-open').click()
            expect(reset).to_have_count(0)
            page.locator('[data-mcp-select]').check()
            page.locator('#mcp-chat-apply').click()
            send('Create AfterReselectCube')
            page.locator('[data-mcp-decision="decline"]').click()
            finished()
            assert effects() == 6
            checks.append('Removing and reselecting a connection clears its chat approval')
            page.locator('#chat-new').click()
            page.locator('#chat-mcp-open').click()
            page.locator('[data-mcp-select]').check()
            page.locator('#mcp-chat-apply').click()
            calls = []
            def record_dispatch(request):
                if request.method == 'POST' and urlsplit(request.url).path == '/api/mcp/calls':
                    calls.append(request.post_data_json['tool_name'])
            page.on('request', record_dispatch)
            prior = json.loads(scene.read_text())
            previous_jobs = {job['id'] for job in service.store.jobs()}
            page.locator('#chat-model').select_option('vision-chat')
            send(REPAIR_PROMPT)
            turn = page.locator('.message.assistant').last
            approve = turn.locator('[data-mcp-decision="approve"]')
            expect(turn.locator('.mcp-call-name')).to_contain_text('create_object')
            approve.click()
            expect(turn.locator('.mcp-call-name').nth(1)).to_contain_text(SCREENSHOT_TOOL, timeout=15000)
            expect(approve).to_be_visible()
            assert calls == ['create_object'], 'Rejected or unapproved call reached the MCP host'
            approve.click()
            finished()
            expect(turn).to_contain_text('RepairCube was created and its screenshot returned.')
            image = turn.locator('img[data-tool-image-index]')
            expect(image).to_be_visible()
            assert image.evaluate('img => img.complete && img.naturalWidth === 1 && img.naturalHeight === 1')
            assert calls == ['create_object', SCREENSHOT_TOOL]
            new_jobs = [job for job in service.store.jobs() if job['id'] not in previous_jobs]
            assert [job.get('error_code') for job in new_jobs if job['status'] == 'failed'] == ['undeclared_tool']
            after = json.loads(scene.read_text())
            assert after['effect_count'] == prior['effect_count'] + 1
            assert after['events'][len(prior['events']):] == ['create_object', 'screenshot']
            checks.append('Rejected screenshot alias is corrected without repeating creation; nested PNG renders and the VLM receives pixels plus small camera metadata')
            page.locator('#chat-new').click()
            page.locator('#chat-model').select_option('qwen-chat')
            page.locator('#chat-mcp-open').click()
            page.locator('[data-mcp-select]').check()
            page.locator('#mcp-chat-apply').click()
            # Start the turn before another browser changes the server settings.
            starting_effects = effects()
            send(COTTAGE_PROMPT)
            expect(allow_chat).to_be_visible()
            admin = browser.new_page(viewport={'width': width, 'height': height})
            admin.on('pageerror', lambda error: errors.append(str(error)))
            admin.route('**/*', lambda route: route.continue_() if urlsplit(route.request.url).hostname in {'127.0.0.1', 'localhost', '::1'} else route.abort())
            admin.goto(page.url)
            expect(admin.locator('#connection')).to_have_text('Server online')
            settings = admin.locator('#server-settings-dialog')
            group = settings.locator('#server-chat-tool-limits')
            fields = [
                (group.get_by_role('spinbutton', name='Tool rounds per turn'), 'max_tool_rounds', 64, 2),
                (group.get_by_role('spinbutton', name='Tool calls per turn'), 'max_tool_calls', 256, 7),
                (group.get_by_role('spinbutton', name='Tool calls per model reply'), 'max_tool_calls_per_round', 32, 3),
            ]
            save = settings.get_by_role('button', name='Save server settings')

            def open_server_settings():
                admin.locator('nav [data-view="server"]').click()
                admin.locator('#server-settings-open').click()
                expect(settings).to_be_visible()

            def save_limits(expected):
                with admin.expect_response(lambda r: r.request.method == 'POST' and urlsplit(r.url).path == '/api/server') as post:
                    save.click()
                assert post.value.ok, post.value.text()
                assert post.value.request.post_data_json['chat_tool_limits'] == expected
                expect(settings).to_be_hidden()
                assert service.config['chat_tool_limits'] == expected

            defaults = {key: default for _, key, default, _ in fields}
            custom = {key: value for _, key, _, value in fields}
            open_server_settings()
            for field, _, default, _ in fields:
                expect(field).to_have_value(str(default))
            rounds = fields[0][0]
            for invalid in ('', '0', '1.5'):
                rounds.fill(invalid)
                save.click()
                expect(settings).to_be_visible()
                assert not rounds.evaluate('input => input.checkValidity()')
            for field, _, _, value in fields:
                field.fill(str(value))
            group.scroll_into_view_if_needed()
            assert settings.evaluate('dialog => dialog.scrollWidth <= dialog.clientWidth + 1')
            admin.screenshot(path=str(output / f'mcp-server-tool-limits-{width}.png'))
            save_limits(custom)
            admin.reload()
            expect(admin.locator('#connection')).to_have_text('Server online')
            open_server_settings()
            for field, _, _, value in fields:
                expect(field).to_have_value(str(value))
            checks.append('Server tool limits require positive integers, save through the API, and survive browser reload')

            allow_chat.click()
            expect(page.locator('#chat-stop')).to_be_hidden(timeout=45000)
            turn = page.locator('.message.assistant').last
            assert effects() == starting_effects + 9, turn.inner_text()
            expect(turn).to_contain_text('Nine cottage parts are in the scene.')
            assert [o['name'] for o in json.loads(scene.read_text())['objects'][-9:]] == [
                f'CottagePart-{i}' for i in range(1, 10)]
            checks.append('An in-flight turn retains the original limits and completes nine tool rounds')

            starting_effects = effects()
            starting_calls = len(calls)
            send(COTTAGE_PROMPT)
            expect(turn).to_contain_text('round 3 exceeds the limit of 2 rounds per message', timeout=30000)
            expect(turn).to_contain_text('Send a new message to continue')
            expect(turn.locator('.mcp-call-name')).to_have_count(2)
            expect(page.locator('#chat-stop')).to_be_hidden()
            assert effects() == starting_effects + 2
            assert calls[starting_calls:] == ['create_object'] * 2
            with page.expect_request(lambda r: r.method == 'POST' and urlsplit(r.url).path == '/v1/chat/completions') as next_turn:
                send('Create Chimney')
            history = next_turn.value.post_data_json['messages']
            assert history[-1] == {'role': 'user', 'content': 'Create Chimney'}
            cottage_turns = [i for i, message in enumerate(history)
                             if message['role'] == 'user' and message['content'] == COTTAGE_PROMPT]
            assert len(cottage_turns) == 2, 'The interrupted user request must survive into the next turn'
            interrupted = history[cottage_turns[-1] + 1:-1]
            pairs = [(call['id'], json.loads(call['function']['arguments'])['name'])
                     for message in interrupted for call in message.get('tool_calls', [])]
            results = [(message['tool_call_id'], message['content']) for message in interrupted if message['role'] == 'tool']
            assert [name for _, name in pairs] == ['CottagePart-1', 'CottagePart-2']
            assert [call_id for call_id, _ in results] == [call_id for call_id, _ in pairs]
            assert all(name in str(result) for (_, name), (_, result) in zip(pairs, results))
            finished()
            assert calls[starting_calls:] == ['create_object'] * 3
            assert json.loads(scene.read_text())['objects'][-1]['name'] == 'Chimney'
            checks.append('Round three is blocked and the next turn receives the two completed tool calls and results')

            page.locator('#chat-new').click()
            page.locator('#chat-settings-toggle').click()
            expect(page.locator('#chat-options [name="max_tool_rounds"]')).to_have_count(0)
            page.locator('#done-chat-settings').click()
            page.locator('#chat-mcp-open').click()
            page.locator('[data-mcp-select]').check()
            page.locator('#mcp-chat-apply').click()
            starting_effects = effects()
            send(COTTAGE_PROMPT)
            allow_chat.click()
            expect(turn).to_contain_text('round 3 exceeds the limit of 2 rounds per message', timeout=30000)
            expect(page.locator('#chat-stop')).to_be_hidden()
            assert effects() == starting_effects + 2
            checks.append('New conversations inherit the same limits without conversation-specific controls')

            restore = group.get_by_role('button', name='Restore default limits')
            restore.click()
            for field, _, default, _ in fields:
                expect(field).to_have_value(str(default))
            assert service.config['chat_tool_limits'] == custom, 'Restoring values must wait for Save'
            save_limits(defaults)
            admin.close()
            starting_effects = effects()
            send(COTTAGE_PROMPT)
            finished()
            expect(turn).to_contain_text('Nine cottage parts are in the scene.')
            assert effects() == starting_effects + 9
            checks.append('Restoring and saving defaults allows nine rounds in the same open chat')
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
    parser.add_argument('--output-dir', type=Path, default=Path('test-results/mcp-browser'))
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
