"""Real streamed responses and browser scrolling; deterministic inference only."""
import argparse
import copy
import json
import os
import sys
import tempfile
import threading
from http.server import ThreadingHTTPServer
from pathlib import Path
from queue import Empty, Queue

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from playwright.sync_api import expect, sync_playwright
from lazyrig.server import handler
from lazyrig.worker import Cancelled
from support import DEFAULT, FixtureWorker, Service

REASONING_PROMPT = 'Stream a reasoning trace for the layout test.'


def reasoning_events(commands, cancelled):
    lines = []
    while not cancelled.is_set():
        try:
            count = commands.get(timeout=.1)
        except Empty:
            continue
        if count is None:
            answer = '\n\n'.join(f'Response paragraph {n}.' for n in range(12))
            yield {'kind': 'result', 'text': '<think>' + '\n'.join(lines) + '</think>' + answer,
                   'generated_tokens': len(lines) + 1, 'accuracy': 'estimated-test'}
            return
        for _ in range(count):
            lines.append(f'Trace line {len(lines) + 1}.')
        yield {'kind': 'text', 'text': '<think>' + '\n'.join(lines),
               'generated_tokens': len(lines), 'accuracy': 'estimated-test',
               'timings': {'predicted_per_second': 23.3}}
    raise Cancelled()


def selection_events(commands, cancelled, reasoning):
    if reasoning:
        text = 'Select this\ncopper panel and keep reading.'
    else:
        text = 'Select this **copper panel** and keep reading.\n\n**Later paragraph'
    prefix = '<think>' if reasoning else ''
    for stage in range(5):
        yield {'kind': 'text', 'text': prefix + text, 'generated_tokens': 40 * (stage + 1),
               'accuracy': 'estimated-test', 'timings': {'predicted_per_second': 20.5 + stage}}
        while not cancelled.is_set():
            try:
                commands.get(timeout=.1)
                break
            except Empty:
                continue
        else:
            raise Cancelled()
        if not reasoning and stage == 0:
            text += '**'  # Close a Markdown span outside the selected paragraph.
        if stage != 2:  # Stage three changes metrics while the text stays the same.
            text += ''.join(f'\n\nAdditional line {stage + 1}.{i}.' for i in range(18))
    suffix = '</think>Finished reasoning.' if reasoning else ''
    yield {'kind': 'result', 'text': prefix + text + suffix, 'generated_tokens': 240,
           'accuracy': 'estimated-test'}


def check_text_selection(page, commands, region, report):
    page.locator('#chat-prompt').fill(f'Select text during {region}.')
    page.locator('#chat-send').click()
    row = page.locator('#chat-messages article.assistant').last
    body = row.locator('.reasoning-text' if region == 'reasoning' else '.message-body')
    expect(body).to_contain_text('Select this copper panel')
    if region == 'reasoning':
        row.locator('.reasoning summary').click()
    expect(body).to_be_visible()
    body.scroll_into_view_if_needed()

    def point(text, offset):
        # Use the real glyph boundaries, including the answer's inline bold span.
        return body.evaluate("""(body, [needle, offset]) => {
            const nodes = document.createTreeWalker(body, NodeFilter.SHOW_TEXT);
            for (let node; (node = nodes.nextNode());) {
                const index = node.data.indexOf(needle);
                if (index < 0) continue;
                const r = document.createRange();
                r.setStart(node, index + offset);
                r.collapse(true);
                const box = r.getBoundingClientRect();
                return [box.x, box.y + box.height / 2];
            }
            throw new Error('Missing fixture text: ' + needle);
        }""", [text, offset])

    def selected():
        return page.evaluate('() => getSelection().toString()')

    left, right = point('Select this', 0), point('copper panel', 12)
    if region == 'reasoning':
        start, middle, end, partial = left, point('Select this', 11), right, 'Select this'
    else:  # Drag backward across the boundary between the plain and bold runs.
        start, middle, end, partial = right, point('copper panel', 0), left, 'copper panel'
    page.mouse.move(*start)
    page.mouse.down()
    try:
        page.mouse.move(*middle, steps=6)
        assert selected() == partial, (region, selected())
        commands.put(True)
        expect(row.locator('.message-metrics')).to_contain_text('Decode 21.5 t/s')
        assert selected() == partial, (region, 'during drag', selected())
        if region == 'answer':
            expect(body.locator('strong', has_text='Later paragraph')).to_have_text('Later paragraph')
            expect(body).to_contain_text('Additional line 1.17.')
        page.mouse.move(*end, steps=6)
    finally:
        page.mouse.up()
    phrase = 'Select this\ncopper panel' if region == 'reasoning' else 'Select this copper panel'
    assert selected() == phrase, (region, 'end of drag', selected())
    commands.put(True)
    expect(row.locator('.message-metrics')).to_contain_text('Decode 22.5 t/s')
    assert selected() == phrase, (region, 'streaming', selected())
    commands.put(True)
    expect(row.locator('.message-metrics')).to_contain_text('Decode 23.5 t/s')
    assert selected() == phrase, (region, 'metrics-only update', selected())
    page.keyboard.press('Control+c')
    # The Windows clipboard uses CRLF for a line break in selected reasoning.
    copied = page.evaluate('navigator.clipboard.readText()')
    assert copied.replace('\r\n', '\n') == phrase
    if region == 'reasoning':
        page.mouse.click(*middle)
        page.wait_for_function('getSelection().isCollapsed')
        commands.put(True)
        expect(body).to_contain_text('Additional line 4.17.')
        page.wait_for_function('e => e.scrollTop>0 && e.scrollHeight-e.clientHeight-e.scrollTop<=2',
                               arg=body.element_handle(), timeout=3000)
        report['checks'].append('Clearing a selection in a previously pinned reasoning pane resumes live following')
        phrase = 'Additional'
        page.mouse.move(*point('Additional line 4.17.', 0))
        page.mouse.down()
        page.mouse.move(*point('Additional line 4.17.', len(phrase)), steps=6)
        page.mouse.up()
        assert selected() == phrase
    else:
        commands.put(True)
        expect(row.locator('.message-metrics')).to_contain_text('Decode 24.5 t/s')
    commands.put(True)
    expect(page.locator('#chat-stop')).not_to_be_visible(timeout=15000)
    assert selected() == phrase, (region, 'completion', selected())
    # Release the selection with a normal click and check the final rendered text.
    page.locator('#chat-prompt').click()
    expect(body).to_contain_text('Additional line 5.17.')
    report['checks'].append(f'Native {region} selection survives mid-drag streaming, copies exact text, and persists through completion')


def check_live_reasoning(page, service, commands, report):
    container = page.locator('#chat-messages')
    progress = container.locator('.job-progress')
    # The preceding test kept this model resident, so there is no intermediate load event.
    with service.scheduler.lease({'TEST.GPU'}, threading.Event()):
        page.locator('#chat-prompt').fill(REASONING_PROMPT)
        page.locator('#chat-send').click()
        expect(progress).to_have_text('Waiting for device')
    expect(progress).to_have_text('Processing conversation')
    commands.put(60)
    details = container.locator('.reasoning').last
    body = details.locator('.reasoning-text')
    expect(body).to_contain_text('Trace line 60.')
    expect(progress).to_have_text('Generating response')
    expect(container.locator('.message-metrics').last).to_contain_text('Decode 23.3 t/s')
    report['checks'].append('A waiting chat on a resident model progresses through prefill to generation with live reasoning and metrics')

    details.locator('summary').click()
    def at_end():
        page.wait_for_function('(e) => e.scrollTop>0 && e.scrollHeight-e.clientHeight-e.scrollTop<=2',
                               arg=body.element_handle(), timeout=3000)

    def read_earlier():
        body.hover()
        page.mouse.wheel(0, -180)
        page.wait_for_function('(e) => e.scrollHeight-e.clientHeight-e.scrollTop>100',
                               arg=body.element_handle(), timeout=3000)
        return body.evaluate('e => e.scrollTop')

    at_end()
    commands.put(22)
    expect(body).to_contain_text('Trace line 82.')
    at_end()

    held = read_earlier()
    commands.put(22)
    expect(body).to_contain_text('Trace line 104.')
    assert abs(body.evaluate('e => e.scrollTop') - held) <= 2
    page.mouse.wheel(0, 100000)
    at_end()
    commands.put(22)
    expect(body).to_contain_text('Trace line 126.')
    at_end()
    report['checks'].append('Open reasoning follows incoming lines, pauses on upward scrolling, and resumes at its bottom')

    held = read_earlier()
    commands.put(None)
    expect(page.locator('#chat-stop')).not_to_be_visible(timeout=15000)
    expect(body).to_be_visible()
    assert abs(body.evaluate('e => e.scrollTop') - held) <= 2
    assert container.evaluate('e => e.scrollHeight-e.scrollTop-e.clientHeight') <= 2
    report['checks'].append('Completion preserves the expanded reasoning reading position while the outer chat follows the answer')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, default=Path('test-results/browser-chat-scroll.json'))
    args = parser.parse_args()
    report = {'scope': 'Chromium, real HTTP/SSE, deterministic streaming worker', 'checks': []}
    release = threading.Event()
    json_release = threading.Event()
    reasoning_commands = Queue()
    selection_commands = Queue()
    with tempfile.TemporaryDirectory() as root:
        config = copy.deepcopy(DEFAULT)
        config['data_dir'] = root
        service = Service(config)

        def factory(*worker_args):
            worker = FixtureWorker(*worker_args)
            original = worker.run

            def run(request, timeout, cancelled):
                if request['action'] in {'image', 'image_edit'}:
                    yield from original(request, timeout, cancelled)
                    return
                prompt = request['prepared']['messages'][-1]['content']
                if prompt == 'Stream ordinary JSON':
                    text = '{"status":"streaming"}'
                    yield {'kind': 'text', 'text': text, 'generated_tokens': 6, 'accuracy': 'estimated-test'}
                    while not json_release.wait(.05):
                        if cancelled.is_set():
                            raise Cancelled()
                    yield {'kind': 'result', 'text': text, 'generated_tokens': 6, 'accuracy': 'estimated-test'}
                    return
                if prompt in ('Select text during reasoning.', 'Select text during answer.'):
                    yield from selection_events(selection_commands, cancelled, 'reasoning' in prompt)
                    return
                if prompt == REASONING_PROMPT:
                    yield from reasoning_events(reasoning_commands, cancelled)
                    return
                text = '\n\n'.join(f'Paragraph {n}: A steady reading position while this response continues.' for n in range(45))
                n = 45
                while not release.wait(.04):
                    if cancelled.is_set():
                        raise Cancelled()
                    text += f'\n\nParagraph {n}: More streamed text with **emphasis** and `code`.'
                    n += 1
                    yield {'kind': 'text', 'text': text, 'generated_tokens': n * 15,
                           'accuracy': 'estimated-test'}
                yield {'kind': 'result', 'text': text, 'generated_tokens': n * 15,
                       'accuracy': 'estimated-test'}

            worker.run = run
            return worker

        service.scheduler.factory = factory
        http = ThreadingHTTPServer(('127.0.0.1', 0), handler(service))
        threading.Thread(target=http.serve_forever, daemon=True).start()
        failures = []
        try:
            with sync_playwright() as p:
                executable = os.environ.get('CHROMIUM_EXECUTABLE')
                # Exercise the actual native thumb as well as wheel/touch input.
                browser = p.chromium.launch(ignore_default_args=['--hide-scrollbars'],
                    **({'executable_path': executable} if executable else {}))
                page = browser.new_page(viewport={'width': 1440, 'height': 900})
                page.on('pageerror', lambda e: failures.append(str(e)))
                page.goto('http://127.0.0.1:' + str(http.server_port))
                expect(page.locator('#connection')).to_have_text('Server online')
                page.locator('nav [data-view="chat"]').click()
                page.locator('#chat-task').select_option('image')
                page.locator('#chat-prompt').fill('Create an image to keep in this conversation.')
                page.locator('#chat-send').click()
                expect(page.locator('.message-images figure img')).to_be_visible(timeout=15000)
                expect(page.locator('#chat-stop')).not_to_be_visible(timeout=15000)
                page.evaluate("() => { window.historyImage = document.querySelector('.message-images figure img'); }")
                page.locator('#chat-task').select_option('chat')
                page.locator('#chat-prompt').fill('Produce a long streamed response.')
                page.locator('#chat-send').click()
                expect(page.locator('.message.assistant .message-body p').nth(48)).to_be_attached(timeout=15000)
                box = page.locator('#chat-messages').bounding_box()
                page.mouse.move(box['x'] + box['width'] / 2, box['y'] + box['height'] / 2)

                def position():
                    return page.locator('#chat-messages').evaluate('(e) => ({top:e.scrollTop, gap:e.scrollHeight-e.scrollTop-e.clientHeight, height:e.scrollHeight})')

                initial = position()
                page.wait_for_timeout(250)
                followed = position()
                assert followed['top'] > initial['top'] and followed['gap'] <= 2, (initial, followed)
                report['checks'].append('Untouched view follows newly streamed text')

                # A small wheel movement must disengage follow immediately,
                # even while still inside the former 90-pixel near-bottom zone.
                page.mouse.wheel(0, -35)
                page.wait_for_timeout(100)
                held = position()
                page.wait_for_timeout(500)
                after = position()
                report['small_wheel'] = {'before': initial, 'held': held, 'after': after}
                assert abs(after['top'] - held['top']) <= 2, report['small_wheel']
                assert after['height'] > held['height'] and after['gap'] > 90
                expect(page.locator('#chat-latest')).to_be_visible()
                report['checks'].append('Small upward wheel movement holds its position through continuing updates')

                page.locator('#chat-latest').click()
                page.wait_for_timeout(120)
                assert position()['gap'] <= 2
                page.wait_for_timeout(250)
                assert position()['gap'] <= 2
                report['checks'].append('Latest button resumes continuous following')

                page.locator('#chat-messages').focus()
                page.keyboard.press('ArrowUp')
                page.wait_for_timeout(180)
                held = position()
                page.wait_for_timeout(350)
                assert abs(position()['top'] - held['top']) <= 2, (held, position())
                report['checks'].append('Keyboard scrolling can pause following')

                # Scrolling back to the bottom manually resumes following.
                page.mouse.move(box['x'] + box['width'] / 2, box['y'] + box['height'] / 2)
                page.mouse.wheel(0, 100000)
                page.wait_for_timeout(180)
                assert position()['gap'] <= 2
                page.wait_for_timeout(200)
                assert position()['gap'] <= 2
                report['checks'].append('Manual return to the bottom resumes following')

                bar = page.locator('#chat-messages').evaluate('''(e) => {
                    const r=e.getBoundingClientRect();
                    return {x:r.x,y:r.y,width:r.width,client:e.clientHeight,
                        content:e.scrollHeight,gutter:e.offsetWidth-e.clientWidth,top:e.scrollTop};
                }''')
                thumb = bar['client'] * bar['client'] / bar['content']
                track_y = bar['y'] + bar['client'] - thumb / 2
                track_x = bar['x'] + bar['width'] - max(2, bar['gutter']/2)
                page.mouse.move(track_x, track_y)
                page.mouse.down()
                page.mouse.move(track_x, track_y - 150, steps=12)
                page.mouse.up()
                page.wait_for_timeout(250)
                dragged = position()
                page.wait_for_timeout(350)
                held_drag = position()
                report['scrollbar_drag'] = {'before':bar,'dragged':dragged,'after':held_drag}
                assert dragged['top'] < bar['top'] - 100, report['scrollbar_drag']
                assert abs(held_drag['top'] - dragged['top']) <= 2 and held_drag['height'] > dragged['height'], report['scrollbar_drag']
                expect(page.locator('#chat-latest')).to_be_visible()
                page.locator('#chat-latest').click()
                page.wait_for_timeout(150)
                assert position()['gap'] <= 2
                report['checks'].append('Native scrollbar drag pauses following while output grows, and Latest resumes')
                page.mouse.move(box['x'] + box['width'] / 2, box['y'] + box['height'] / 2)

                page.mouse.wheel(0, -450)
                page.wait_for_timeout(200)
                held = position()
                page.locator('#chat-prompt').fill('A draft while reading above.')
                page.wait_for_timeout(200)
                assert abs(position()['top'] - held['top']) <= 2
                release.set()
                expect(page.locator('#chat-stop')).not_to_be_visible(timeout=15000)
                assert abs(position()['top'] - held['top']) <= 2, (held, position())
                assert page.evaluate('() => window.historyImage.isConnected'), 'Completion replaced an existing image with a loading placeholder'
                report['checks'].append('Composer updates and completion preserve the reading position')
                report['checks'].append('Existing generated images remain mounted through stream completion')
                check_live_reasoning(page, service, reasoning_commands, report)
                page.context.grant_permissions(['clipboard-read', 'clipboard-write'])
                for region in ('reasoning', 'answer'):
                    check_text_selection(page, selection_commands, region, report)
                page.locator('#chat-new').click()
                page.locator('#chat-tools-toggle').click()
                image_tool = page.locator('#chat-image-tool')
                if image_tool.get_attribute('aria-checked') == 'true':
                    image_tool.click()
                expect(image_tool).to_have_attribute('aria-checked', 'false')
                page.keyboard.press('Escape')
                page.locator('#chat-prompt').fill('Stream ordinary JSON')
                page.locator('#chat-send').click()
                expect(page.locator('.message.assistant .message-body')).to_have_text('{"status":"streaming"}')
                expect(page.locator('#chat-stop')).to_be_visible()
                json_release.set()
                expect(page.locator('#chat-stop')).not_to_be_visible(timeout=15000)
                report['checks'].append('A tool-free chat streams ordinary JSON before completion')
                page.close()

                # Exercise the native touch-scroll path in a small viewport.
                release.clear()
                mobile = browser.new_context(viewport={'width': 390, 'height': 844}, has_touch=True, is_mobile=True)
                page = mobile.new_page()
                page.on('pageerror', lambda e: failures.append(str(e)))
                page.goto('http://127.0.0.1:' + str(http.server_port))
                expect(page.locator('#connection')).to_have_text('Server online')
                page.locator('nav [data-view="chat"]').click()
                page.locator('#chat-prompt').fill('Continue while I scroll by touch.')
                page.locator('#chat-send').click()
                expect(page.locator('.message.assistant .message-body p').nth(48)).to_be_attached(timeout=15000)
                box = page.locator('#chat-messages').bounding_box()
                cdp = mobile.new_cdp_session(page)
                x, y = box['x'] + box['width'] / 2, box['y'] + 55
                cdp.send('Input.dispatchTouchEvent', {'type': 'touchStart', 'touchPoints': [{'x': x, 'y': y}]})
                for step in range(1, 7):
                    cdp.send('Input.dispatchTouchEvent', {'type': 'touchMove', 'touchPoints': [{'x': x, 'y': y + step * 25}]})
                    page.wait_for_timeout(70)
                cdp.send('Input.dispatchTouchEvent', {'type': 'touchEnd', 'touchPoints': []})
                page.wait_for_timeout(400)
                held = position()
                page.wait_for_timeout(400)
                after = position()
                report['touch'] = {'held': held, 'after': after}
                assert abs(after['top'] - held['top']) <= 2 and after['height'] > held['height'], report['touch']
                expect(page.locator('#chat-latest')).to_be_visible()
                page.locator('#chat-latest').tap()
                page.wait_for_timeout(180)
                assert position()['gap'] <= 2
                release.set()
                expect(page.locator('#chat-stop')).not_to_be_visible(timeout=15000)
                report['checks'].append('Mobile touch scroll holds position; tapping Latest resumes following')
                mobile.close()
                assert not failures, failures
                report['browser'] = browser.version
                browser.close()
        finally:
            json_release.set()
            reasoning_commands.put(None)
            for _ in range(5):
                selection_commands.put(True)
            release.set()
            http.shutdown()
            http.server_close()
            service.close()
            report['page_errors'] = failures
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(report, indent=2) + '\n')
            print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    main()
