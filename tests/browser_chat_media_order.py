"""Chat media ordering, tool disclosures and live continuations in real Edge.

The server, browser storage, SSE and MCP stdio are real. Images, MCP
application and model outputs are deterministic fixtures in a temporary profile.
"""
import argparse
import base64
from contextlib import ExitStack
from http.server import ThreadingHTTPServer
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import threading
import time

from PIL import Image, ImageDraw, PngImagePlugin
from chat_controls import chat_action
from playwright.sync_api import expect, sync_playwright


TITLE = 'Car preview fixture'
ANSWER = 'The low-poly car is ready.'
FOLLOWUP = 'Would you like a rear view?'


def frame(view, receipt):
    image = Image.new('RGB', (240, 106), '#29343a')
    draw = ImageDraw.Draw(image)
    if view == 'splash':
        draw.rectangle((46, 14, 194, 92), fill='#576973')
    else:
        side = view == 'side'
        draw.polygon([(25, 74), (46, 51), (79, 49), (98, 33), (147, 34),
                      (168, 51), (204, 59), (212, 74)] if side else
                     [(63, 73), (69, 49), (91, 31), (145, 31), (168, 49), (176, 73)],
                     fill='#e6a260' if side else '#79b5a8')
    info = PngImagePlugin.PngInfo()
    info.add_text('receipt', receipt)
    with io.BytesIO() as buffer:
        image.save(buffer, format='PNG', pnginfo=info)
        return 'data:image/png;base64,' + base64.b64encode(buffer.getvalue()).decode()


def history(service):
    from browser_mcp_timeout import saved_thread
    from support import fixture_png

    splash = frame('splash', '1')
    frames = [splash, splash, frame('splash', '2'), frame('side', '3'), frame('front', '4')]
    assert len(set(frames)) == 4
    calls = [dict(id=f'capture-{i}', name='Capture viewport', server='Scene tools',
                  arguments={}, status='completed', displayText='Captured.') for i in range(5)]
    calls.append(dict(id='failure', name='Read material', server='Scene tools', arguments={},
                      status='failed', isError=True, displayText='', diagnostic='Material is unavailable.'))
    calls.append(dict(id='legacy-error', name='Read scene', server='Scene tools', arguments={},
                      status='completed', resultText='Tool reported an error.\nObject is unavailable.'))
    record = saved_thread('media-example', TITLE, calls)
    user, assistant = record['messages']
    user.update(task='chat', content='Build a low-poly car from this reference.',
                attachments=[dict(name='Reference', url=frames[-2])])
    urls = [f'/artifacts/{c * 32}.png' for c in 'ab']
    for url in urls:
        fixture_png(service.store.directory / url.lstrip('/'), label=url[-7:], width=150, height=80)
    assistant.update(status='completed', content=ANSWER + '\n\n' + FOLLOWUP, reasoning='',
                     toolImages=[dict(url=url, name='Viewport capture', call_id=calls[i]['id'])
                                 for i, url in enumerate(frames)],
                     artifacts=[dict(url=url, operation=op, model_name='Fixture image model')
                                for url, op in zip(urls, ['generate', 'edit'])])
    assistant['compactionCheckpoints'] = [
        dict(id='checkpoint-ui', summary='Player car and material choices preserved.',
             summarized_messages=5, merged_previous=False)
    ]
    return record, frames


def wait_until(page, condition, timeout=10):
    deadline = time.monotonic() + timeout
    while not condition():
        if time.monotonic() >= deadline:
            raise AssertionError('Timed out waiting for ' + str(condition))
        page.wait_for_timeout(100)


def preceding(first, second):
    return first.evaluate('(a,b)=>!!(a.compareDocumentPosition(b)&Node.DOCUMENT_POSITION_FOLLOWING)',
                          second.element_handle())


def assert_history_badge(badge, label, initial):
    # Exercise narrow and zoomed layouts with one-, two-, and three-digit labels.
    expect(badge).to_have_text(initial)
    badge.evaluate("""(badge, label) => {
      const row = badge.closest('article');
      const originalLabel = badge.textContent;
      const originalZoom = row.style.zoom;
      const originalWidth = row.style.maxWidth;
      try {
        for (const [width, zoom, count] of [[420, 1, 4], [150, 1.25, 16], [150, 1.5, 120]]) {
          row.style.maxWidth = width + 'px';
          row.style.zoom = zoom;
          badge.textContent = label + ' (' + count + ')';
          const style = getComputedStyle(badge);
          const box = badge.getBoundingClientRect();
          const range = document.createRange();
          range.selectNodeContents(badge);
          const text = range.getBoundingClientRect();
          if (style.listStylePosition !== 'inside' || parseFloat(style.paddingInlineStart) < 8 ||
              text.left - box.left < 8 || box.right - text.right < 8 ||
              text.top <= box.top || text.bottom >= box.bottom ||
              badge.scrollWidth > badge.clientWidth) {
            throw new Error('Clipped or cramped history badge: ' + count + ' at zoom ' + zoom);
          }
        }
      } finally {
        badge.textContent = originalLabel;
        row.style.zoom = originalZoom;
        row.style.maxWidth = originalWidth;
      }
    }""", label)



def saved_ui(page, service, args, report):
    from browser_mcp_timeout import seed_thread

    record, frames = history(service)
    seed_thread(page, record)
    row = page.locator('article.assistant').last
    user = page.locator('article.user')
    body, media = row.locator('.message-body'), row.locator('.message-images')
    shots = media.locator('img[data-tool-image-index]')
    pictures = media.locator('figure[data-operation]')
    earlier = media.locator('details.tool-image-history')
    calls = row.locator('details.mcp-completed')
    expect(shots).to_have_count(5)
    expect(body).to_have_text(ANSWER + FOLLOWUP)
    assert preceding(user.locator('.message-body'), user.locator('.message-images'))
    report['checks'].append('User text precedes its attachment.')
    if args.baseline:
        assert preceding(body, media)
        expect(media.locator('img[data-tool-image-index]:visible')).to_have_count(5)
        expect(calls).to_have_count(0)
        page.screenshot(path=str(args.output / 'old-stack.png'))
        report['checks'].append('All five MCP captures are visible below the answer on .23.')
        return
    assert preceding(media, body)
    assert media.bounding_box()['y'] + media.bounding_box()['height'] <= body.bounding_box()['y']
    expect(media.locator('img[data-tool-image-index]:visible')).to_have_count(1)
    assert shots.last.get_attribute('src') == frames[-1]
    expect(pictures).to_have_count(2)
    for image in pictures.all():
        expect(image.locator('img')).to_be_visible()
        for button in ('Download', 'Use in chat', 'Edit image'):
            expect(image.get_by_text(button, exact=True)).to_be_visible()
    expect(calls.locator('.mcp-call')).to_have_count(7)
    expect(row.locator('.mcp-call[data-call-status="failed"]:visible')).to_have_count(0)
    expect(calls.locator('.mcp-call:visible')).to_have_count(0)
    assert_history_badge(calls.locator('summary').first, 'Tool calls', 'Tool calls (7)')
    assert_history_badge(media.locator('.tool-image-history > summary'), 'Earlier tool images', 'Earlier tool images (4)')
    report['checks'].append('Both history badges retain marker and text padding at narrow widths, zoom, and three digit counts.')
    divider = row.locator('.chat-compaction > summary')
    tool_badge = calls.locator(':scope > summary')
    expect(divider).to_have_text('Context compacted')
    assert preceding(user.locator('.message-card'), divider)
    assert preceding(divider, row.locator(':scope > .message-head'))
    viewport = page.viewport_size
    for size in (viewport, {'width': 390, 'height': 844}):
        page.set_viewport_size(size)
        for prop in ('font-size', 'padding', 'border-radius', 'list-style-position', 'height'):
            expect(divider).to_have_css(prop, tool_badge.evaluate('(el, p) => getComputedStyle(el).getPropertyValue(p)', prop))
        box = divider.bounding_box()
        parent = row.locator('.chat-compaction').bounding_box()
        assert abs((box['x'] + box['width'] / 2) - (parent['x'] + parent['width'] / 2)) <= 1
        assert parent['width'] > box['width'] + 20
    page.set_viewport_size(viewport)
    divider.press('Enter')
    expect(row.get_by_text('Player car and material choices preserved.')).to_be_visible()
    expect(user.locator('.message-body')).to_be_visible()
    page.locator('nav [data-view="chat"]').click()
    expect(row.get_by_text('Player car and material choices preserved.')).to_be_visible()
    divider.press('Space')
    expect(row.get_by_text('Player car and material choices preserved.')).to_be_hidden()
    report['checks'].append('Context divider uses the Tool calls disclosure at desktop/mobile; earlier messages remain and the summary is expandable.')
    calls.locator('summary').first.press('Enter')
    expect(calls.locator('.mcp-call:visible')).to_have_count(7)
    errors = calls.locator('.mcp-call[data-call-status="failed"]:visible')
    expect(errors).to_have_count(2)
    expect(errors.first.get_by_text('Material is unavailable.', exact=True)).to_be_visible()
    errors.last.locator('summary').click()
    expect(errors.last.get_by_text('Object is unavailable.', exact=True)).to_be_visible()
    calls.locator('summary').first.press('Enter')
    expect(row.locator('.mcp-call:visible')).to_have_count(0)
    earlier.locator('summary').press('Space')
    expect(earlier.locator('img:visible')).to_have_count(4)
    for i in range(4):
        assert shots.nth(i).get_attribute('src') == frames[i]
        shots.nth(i).press('Enter')
        preview = page.locator('#image-preview')
        expect(preview).to_be_visible()
        expect(preview.locator('.preview-photo')).to_have_attribute('src', frames[i])
        page.keyboard.press('Escape')
        expect(preview).to_be_hidden()
    report['checks'].append('Latest of five frames visible, all four earlier previews opened. Two PNG encodings share pixels and two receipts share identical bytes. Output figures stayed visible; modern and legacy errors moved inside Tool calls.')
    page.locator('nav [data-view="chat"]').click()
    expect(earlier.locator('img:visible')).to_have_count(4)
    earlier.locator('summary').press('Enter')
    with page.expect_download() as png:
        pictures.first.get_by_text('Download').click()
    assert Path(png.value.path()).read_bytes().startswith(b'\x89PNG')
    report['checks'].append('A full Chat refresh kept the disclosure open. The PNG download opened.')
    page.locator('#chat-new').click()
    if page.locator('#chat-history').is_hidden():
        page.locator('#chat-history-toggle').click()
    page.locator('[data-thread="media-example"]').click()
    expect(body).to_contain_text(FOLLOWUP)
    expect(media.locator('img[data-tool-image-index]:visible')).to_have_count(1)
    page.reload()
    page.locator('nav [data-view="chat"]').click()
    expect(body).to_contain_text(FOLLOWUP)
    assert preceding(media, body)
    expect(shots).to_have_count(5)
    expect(pictures).to_have_count(2)
    expect(earlier.locator('img:visible')).to_have_count(0)
    expect(row.locator('.mcp-call-diagnostic')).to_be_hidden()
    body.scroll_into_view_if_needed()
    page.screenshot(path=str(args.output / 'saved-turn.png'))
    pictures.first.get_by_text('Use in chat').click()
    expect(page.locator('#chat-attachments .attachment')).to_have_count(1)
    pictures.last.get_by_text('Edit image').click()
    expect(page.locator('#chat-task')).to_have_value('edit')
    expect(page.locator('#chat-attachments .attachment')).to_have_count(1)
    report['checks'].append('Reopening and reloading restored the same turn. Both artifact reuse actions attached a picture to the composer.')


def connect_fixture(page, service):
    from mcp_test_support import stdio_config

    connection = service.mcp.save_server(stdio_config(service.store.directory / 'scene.json', approval='ask'))
    service.mcp.connect(connection['id'])
    wait_until(page, lambda: page.evaluate("() => fetch('/api/mcp').then(r=>r.json()).then(d=>d.servers.some(s=>s.status==='connected'))"), 30)


def streaming_ui(page, service, gates, report, *, check_narration=False):
    connect_fixture(page, service)
    expect(page.locator('#chat-title')).to_have_text('New conversation')
    expect(page.locator('#chat-task')).to_have_value('chat')
    expect(page.locator('#chat-model')).to_have_value('qwen-chat')
    chat_action(page, 'chat-mcp-open')
    page.locator('[data-mcp-select]').check()
    page.locator('#mcp-chat-apply').click()
    expect(page.locator('#mcp-chat-dialog')).to_be_hidden()
    prompt = 'Capture the three fixture views, then respond.'
    page.locator('#chat-prompt').fill(prompt)
    expect(page.locator('#chat-prompt')).to_have_value(prompt)
    page.locator('#chat-send').click()
    expect(page.locator('article.user')).to_contain_text(prompt, timeout=15000)
    row = page.locator('article.assistant').last
    approve = row.locator('[data-mcp-decision="allow-chat"]')
    expect(approve).to_be_visible(timeout=20000)
    expect(row.locator('details.mcp-completed').get_by_role('button', name='Run tool')).to_have_count(0)
    expect(row.locator('.job-progress')).to_be_visible()
    approve.click()
    history = row.locator('.tool-image-history')
    expect(row.locator('img[data-tool-image-index]')).to_have_count(2, timeout=25000)
    narration = row.locator('.message-tool-narration')
    if check_narration:
        expect(narration.locator('.message-body')).to_have_text([
            'I will check the front.', 'Now I will check the side.'
        ])
        assert preceding(narration, row.locator('.mcp-calls'))
    history.locator('summary').press('Space')
    expect(history.locator('img:visible')).to_have_count(1)
    gates[0].set()
    expect(history.locator('img:visible')).to_have_count(2, timeout=20000)
    expect(row.locator('.message-images > img[data-tool-image-index]')).to_have_count(1)
    history.locator('summary').press('Enter')
    body = row.locator('.message-card > .message-body')
    if check_narration:
        expect(row.locator('.job-progress')).to_be_visible()
        gates[1].set()
        expect(body).to_contain_text('Which view should we refine?', timeout=20000)
        expect(row.locator('.job-progress')).to_have_count(0, timeout=20000)
        expect(narration.locator('.message-body')).to_have_text([
            'I will check the front.', 'Now I will check the side.'
        ])
        page.reload()
        page.locator('nav [data-view="chat"]').click()
        expect(narration.locator('.message-body')).to_have_text([
            'I will check the front.', 'Now I will check the side.'
        ])
        expect(body).to_contain_text('Which view should we refine?')
        report['checks'].append('Two tool-round announcements remain above the calls after the final answer and a reload.')
        return
    expect(body).to_contain_text('The three views are ready.', timeout=20000)
    assert preceding(row.locator('.message-images'), body)
    expect(row.locator('.job-progress')).to_be_visible()
    # A real mouse selection remains on the same text node through completion.
    body.scroll_into_view_if_needed()
    left, right, y = body.evaluate("""el => {
        const text=el.querySelector('p').firstChild, start=text.data.indexOf('three views');
        const range=document.createRange();range.setStart(text,start);range.setEnd(text,start+11);
        const box=range.getBoundingClientRect();return [box.left+.5,box.right-.5,box.top+box.height/2];
    }""")
    page.mouse.move(left, y)
    page.mouse.down()
    page.mouse.move(right, y, steps=7)
    page.mouse.up()
    selected = page.evaluate('getSelection().toString()')
    assert selected == 'three views', selected
    gates[1].set()
    expect(body).to_contain_text('Which view should we refine?')
    expect(row.locator('.job-progress')).to_have_count(0, timeout=20000)
    assert page.evaluate('getSelection().toString()') == selected
    assert preceding(row.locator('.message-images'), body)
    expect(row.locator('.mcp-completed .mcp-call')).to_have_count(3)
    report['checks'].append('Real stdio MCP and HTTP/SSE, fixture model. Approval and progress were visible, history stayed expanded when capture three arrived, and selected streamed text survived completion.')


STEERING_TEXT = 'Keep the original car; use my markup for the rear lamps.'
STEERING_REPLY = 'Steering and image received after the tool returned.'


def steering_ui(page, service, report):
    connect_fixture(page, service)
    expect(page.locator('#chat-model')).to_have_value('qwen-chat')
    chat_action(page, 'chat-mcp-open')
    page.locator('[data-mcp-select]').check()
    page.locator('#mcp-chat-apply').click()
    expect(page.locator('#mcp-chat-dialog')).to_be_hidden()
    page.locator('#chat-prompt').fill('Inspect the current car first.')
    page.locator('#chat-send').click()
    row = page.locator('article.assistant').last
    approve = row.get_by_role('button', name='Run tool', exact=True)
    expect(approve).to_be_visible(timeout=20000)
    prompt = page.locator('#chat-prompt')
    prompt.fill(STEERING_TEXT)
    picture = frame('side', 'steering').split(',', 1)[1]
    page.locator('#chat-files').set_input_files({
        'name': 'Rear lamp markup.png', 'mimeType': 'image/png', 'buffer': base64.b64decode(picture)
    })
    expect(page.locator('#chat-steer')).to_be_enabled()
    prompt.press('Enter')
    note = row.locator('.steer-message')
    regular = page.locator('#chat-messages > article.user').last
    card = note.locator('.message-card')
    regular_card = regular.locator('.message-card')
    expect(note).to_contain_text(STEERING_TEXT)
    expect(note.locator('.message-head').get_by_role('img', name='Pending')).to_be_visible()
    expect(note).not_to_contain_text('Pending')
    expect(row.locator(':scope > .message-head')).to_be_hidden()
    reply_head = row.locator('.steer-reply-head').last
    expect(reply_head).to_be_visible()
    assert note.bounding_box()['y'] < reply_head.bounding_box()['y']
    withdraw = note.get_by_role('button', name='Withdraw to draft')
    expect(withdraw).to_have_css('opacity', '0')
    note.hover()
    expect(withdraw).to_have_css('opacity', '1')
    page.locator('#chat-prompt').hover()
    withdraw.focus()
    expect(withdraw).to_have_css('opacity', '1')
    withdraw.press('Enter')
    expect(note).to_have_count(0)
    expect(prompt).to_have_value(STEERING_TEXT)
    expect(page.locator('#chat-attachments img')).to_have_count(1)
    prompt.press('Enter')
    expect(note.locator('.message-head').get_by_role('img', name='Pending')).to_be_visible()
    expect(note.locator('.message-images img')).to_be_visible()
    expect(approve).to_be_visible()
    expect(prompt).to_have_value('')
    initial_viewport = page.viewport_size
    for viewport in (initial_viewport, {'width': 390, 'height': 844}):
        page.set_viewport_size(viewport)
        for selector, props in (
            ('.message-body', ('font-size', 'line-height')),
            ('.message-head', ('font-size', 'justify-content', 'margin-bottom')),
            ('.message-card', ('padding', 'border-radius')),
        ):
            for prop in props:
                expected = regular.locator(selector).evaluate('(el, p) => getComputedStyle(el).getPropertyValue(p)', prop)
                expect(note.locator(selector)).to_have_css(prop, expected)
        edge = 'el => Math.round(el.getBoundingClientRect().right)'
        assert abs(card.evaluate(edge) - regular_card.evaluate(edge)) <= 1
        expect(card).not_to_have_css('background-color', regular_card.evaluate('el => getComputedStyle(el).backgroundColor'))
    page.set_viewport_size(initial_viewport)
    page.reload()
    page.locator('nav [data-view="chat"]').click()
    expect(note.get_by_role('img', name='Pending')).to_be_visible(timeout=20000)
    expect(approve).to_be_visible()
    approve.click()
    expect(row.locator(':scope > .message-card > .message-body')).to_have_text(STEERING_REPLY, timeout=25000)
    expect(note).to_contain_text(STEERING_TEXT)
    expect(note.get_by_role('img', name='Pending')).to_have_count(0)
    expect(withdraw).to_have_count(0)
    expect(card).to_have_css('background-color', regular_card.evaluate('el => getComputedStyle(el).backgroundColor'))
    expect(row.locator('.mcp-completed > summary')).to_have_text('Tool calls (1)')
    report['checks'].append('Steering matches ordinary chat bubble geometry and type on desktop/mobile, stays pending through tool approval and reload, and normalizes after one delivery with its image.')


def main(args, report):
    sys.path.insert(0, str(args.app_root.resolve()))
    from lazyrig import __build__
    from lazyrig.server import WEB, handler
    from lazyrig.worker import Cancelled
    from browser_device_placement import fixture_config
    from browser_mcp import tool_call
    from support import FixtureWorker, Service

    assert WEB.parent.parent.resolve() == args.app_root.resolve()
    gates = [threading.Event(), threading.Event()]

    def worker_factory(*worker_args):
        worker = FixtureWorker(*worker_args)
        def run(request, timeout, cancelled):
            messages = request['prepared']['messages']
            tools = json.loads(request['prepared']['text'])['tools']
            count = sum(message['role'] == 'tool' for message in messages)
            if args.steering:
                if count:
                    assert count == 1
                    assert messages[-2]['role'] == 'tool'
                    assert messages[-1]['role'] == 'user'
                    assert STEERING_TEXT in json.dumps(messages[-1])
                    assert request['prepared']['images']
                    yield dict(kind='result', text=STEERING_REPLY, generated_tokens=18, accuracy='estimated-test')
                else:
                    assert STEERING_TEXT not in json.dumps(messages)
                    name = next(t['function']['name'] for t in tools if '_screenshot_' in t['function']['name'])
                    yield dict(kind='result', text=tool_call(name, {}), generated_tokens=18, accuracy='estimated-test')
                return
            def wait(gate):
                while not gate.wait(.1):
                    if cancelled.is_set():
                        raise Cancelled()
            if count < 3:
                if count == 2:
                    wait(gates[0])
                name = next(t['function']['name'] for t in tools if '_screenshot_' in t['function']['name'])
                text = tool_call(name, {})
                if args.tool_narration and count < 2:
                    prefix = ['I will check the front.', 'Now I will check the side.'][count]
                    yield dict(kind='text', text=prefix, generated_tokens=7, accuracy='estimated-test')
                    text = prefix + '\n' + text
            else:
                text = 'The three views are ready.'
                yield dict(kind='text', text=text, generated_tokens=7, accuracy='estimated-test')
                wait(gates[1])
                text += '\n\nWhich view should we refine?'
            yield dict(kind='result', text=text, generated_tokens=20, accuracy='estimated-test')
        worker.run = run
        return worker

    with tempfile.TemporaryDirectory() as tmp, ExitStack() as stack:
        root = Path(tmp)
        config = fixture_config(root)
        if args.steering:
            config['models'][0]['pipeline'] = 'vlm'
        service = Service(config)
        service.scheduler.factory = worker_factory
        stack.callback(service.close)
        server = ThreadingHTTPServer(('127.0.0.1', 0), handler(service))
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        stack.callback(thread.join)
        stack.callback(server.server_close)
        stack.callback(server.shutdown)
        p = stack.enter_context(sync_playwright())
        browser = p.chromium.launch(executable_path=str(args.edge) if args.edge else None, headless=True,
                                    args=['--disable-gpu', '--disable-background-networking'])
        stack.callback(browser.close)
        for gate in gates:
            stack.callback(gate.set)
        origin = f'http://127.0.0.1:{server.server_port}'
        def enter_chat():
            page = browser.new_page(viewport={'width': 1360, 'height': 900}, accept_downloads=True)
            page.set_default_timeout(10000)
            page.on('pageerror', lambda error: report['errors'].append(str(error)))
            page.route('**/*', lambda route: route.continue_() if route.request.url.startswith(origin + '/') else route.abort())
            page.goto(origin)
            expect(page.locator('#connection')).to_have_text('Server online')
            page.locator('nav [data-view="chat"]').click()
            wait_until(page, lambda: page.evaluate("() => localStorage.getItem('lazyrig.chat') !== null"))
            return page
        report.update(edge=browser.version, build=__build__, port=server.server_port)
        page = enter_chat()
        saved_ui(page, service, args, report)
        page.context.close()
        if args.steering:
            steering_ui(enter_chat(), service, report)
        elif not args.baseline:
            streaming_ui(enter_chat(), service, gates, report, check_narration=args.tool_narration)
        assert not report['errors'], report['errors']


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--app-root', type=Path, default=Path(__file__).resolve().parents[1])
    edge = Path(os.environ.get('ProgramFiles(x86)', '')) / 'Microsoft/Edge/Application/msedge.exe'
    default_browser = os.environ.get('CHROMIUM_EXECUTABLE') or (edge if edge.is_file() else None)
    parser.add_argument('--edge', type=Path, default=default_browser,
                        help='Browser executable; defaults to Edge if installed or Playwright Chromium.')
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--baseline', action='store_true', help='Demonstrate .23 ordering')
    parser.add_argument('--tool-narration', action='store_true', help='Verify tool-round text survives the next pass and reload')
    parser.add_argument('--steering', action='store_true', help='Verify steering across tool approval and reload')
    options = parser.parse_args()
    options.output.mkdir(parents=True, exist_ok=True)
    results = dict(checks=[], errors=[], passed=False)
    try:
        main(options, results)
        results['passed'] = True
    finally:
        (options.output / 'edge.json').write_text(json.dumps(results, indent=2) + '\n', encoding='utf-8')
        print(json.dumps(results, indent=2))
