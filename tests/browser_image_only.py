"""Image-only Chat through a real browser, HTTP handler and isolated fixture worker."""
import base64
import copy
import io
import json
import os
import sys
import tempfile
import threading
from http.server import ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from PIL import Image
from playwright.sync_api import expect, sync_playwright

from lazyrig.server import handler
from support import DEFAULT, FixtureWorker, Service


def run_composer(page, base, vision_id='qwen-chat', text_id='text-chat', *, lose_first_receipt=False):
    errors, bodies, keys = [], [], []
    page.on('pageerror', lambda error: errors.append(str(error)))

    def observe(request):
        if request.url == base + '/v1/chat/completions' and request.method == 'POST':
            bodies.append(request.post_data_json)
            keys.append(request.headers['idempotency-key'])

    if lose_first_receipt:
        def accepted_without_reply(route):
            response = route.fetch()
            assert response.ok and response.json()['id'] == route.request.headers['idempotency-key']
            route.abort('connectionreset')

        page.route(base + '/v1/chat/completions', accepted_without_reply, times=1)
    page.on('request', observe)
    page.goto(base)
    expect(page.locator('#connection')).to_have_text('Server online')
    page.locator('nav [data-view="chat"]').click()
    prompt = page.locator('#chat-prompt')
    send = page.locator('#chat-send')
    model = page.locator('#chat-model')
    model.select_option(vision_id)
    expect(send).to_be_enabled()
    image = io.BytesIO()
    Image.new('RGB', (128, 128), (22, 67, 203)).save(image, format='PNG')
    data = image.getvalue()
    url = 'data:image/png;base64,' + base64.b64encode(data).decode()
    part = {'type': 'image_url', 'image_url': {'url': url}}

    def attach():
        with page.expect_file_chooser() as chooser:
            page.locator('#chat-attach').click()
        chooser.value.set_files({'name': 'blue.png', 'mimeType': 'image/png', 'buffer': data})
        expect(page.locator('#chat-attachments img')).to_have_count(1)
        expect(send).to_be_enabled()
        assert prompt.evaluate('e => !e.required && e.validity.valid')

    def submit(via_key=False):
        count = len(bodies)
        with page.expect_response(lambda res: res.url == base + '/v1/chat/completions') as response:
            if via_key:
                prompt.press('Enter')
            else:
                send.click()
        assert response.value.ok, response.value.status
        expect(page.locator('#chat-stop')).to_be_hidden(timeout=90000)
        expect(page.locator('.job-error')).to_have_count(0)
        if lose_first_receipt and not count:
            assert len(bodies) == 2 and keys[0] and keys[0] == keys[1]
            assert bodies[0] == bodies[1]
        else:
            assert len(bodies) == count + 1, len(bodies)
        return [msg for msg in bodies[-1]['messages'] if msg['role'] == 'user']

    def check_saved(expected):
        rows = page.evaluate("""() => new Promise((resolve, reject) => {
            const open = indexedDB.open('lazyrig-chat');
            open.onerror = () => reject(open.error);
            open.onsuccess = () => {
                const db = open.result, read = db.transaction('threads').objectStore('threads')
                    .get(localStorage.getItem('lazyrig.chat'));
                read.onsuccess = () => { db.close(); resolve(read.result.messages.filter(m=>m.role==='user')); };
                read.onerror = () => reject(read.error);
            };
        })""")
        assert len(rows) == expected
        assert all(row['content'] == '' and [item['url'] for item in row['attachments']] == [url] for row in rows)
        expect(page.locator('.message.user .message-images img')).to_have_count(expected)
        assert all(not text.strip() for text in page.locator('.message.user .message-body').all_text_contents())

    attach()
    page.locator('#chat-attachments [data-remove-file]').click()
    expect(page.locator('#chat-attachments img')).to_have_count(0)
    assert prompt.evaluate('e => e.required && e.validity.valueMissing')
    send.click()
    prompt.press('Enter')
    prompt.fill('  ')
    prompt.press('Enter')
    prompt.fill('')
    page.locator('#chat-files').set_input_files({'name': 'bad.bin', 'mimeType': 'application/octet-stream', 'buffer': b'bad'})
    expect(page.get_by_text('Use PNG, JPEG, WebP, GIF, MP4, PDF or a supported text file.', exact=True)).to_be_visible()
    expect(page.locator('#chat-attachments img')).to_have_count(0)
    assert not bodies
    attach()
    assert submit() == [{'role': 'user', 'content': [part]}]
    check_saved(1)
    page.reload()
    expect(page.locator('#connection')).to_have_text('Server online')
    page.locator('nav [data-view="chat"]').click()
    expect(send).to_be_enabled()
    check_saved(1)
    attach()
    prompt.fill('  ')
    assert submit(via_key=True) == [{'role': 'user', 'content': [part]}] * 2
    check_saved(2)
    attach()
    prompt.fill('Describe both.')
    assert submit()[-1]['content'] == [{'type': 'text', 'text': 'Describe both.'}, part]
    prompt.fill('What color?')
    assert submit(via_key=True)[-1]['content'] == 'What color?'
    if text_id:
        page.locator('#chat-new').click()
        model.select_option(text_id)
        # Chat also supports documents, but a text-only model cannot consume the picture.
        expect(page.locator('#chat-attach')).to_be_visible()
        assert 'image/' not in page.locator('#chat-files').get_attribute('accept')
        page.locator('#chat-files').set_input_files({'name':'blue.png', 'mimeType':'image/png', 'buffer':data})
        expect(page.locator('#toast')).to_contain_text('vision model')
        expect(page.locator('#chat-attachments img')).to_have_count(0)
        assert prompt.evaluate('e => e.required && e.validity.valueMissing')
        send.click()
        prompt.fill('Plain text')
        assert submit()[-1]['content'] == 'Plain text'
        assert len(bodies) == 5 + int(lose_first_receipt)
        assert len(set(keys)) == 5
    assert not errors, errors
    return len(bodies)


def main():
    with tempfile.TemporaryDirectory() as directory:
        config = copy.deepcopy(DEFAULT)
        config['data_dir'] = directory
        config['models'][0]['pipeline'] = 'vlm'
        config['models'][1] = dict(config['models'][0], id='text-chat', pipeline='llm')
        service = Service(config)
        calls = []

        def factory(*args):
            worker = FixtureWorker(*args)
            run = worker.run

            def observe(request, timeout, cancelled):
                if request['action'] == 'text':
                    calls.append(copy.deepcopy(request['prepared']))
                yield from run(request, timeout, cancelled)

            worker.run = observe
            return worker

        service.scheduler.factory = factory
        server = ThreadingHTTPServer(('127.0.0.1', 0), handler(service))
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with sync_playwright() as pw:
                browser = pw.chromium.launch(executable_path=os.environ.get('CHROMIUM_EXECUTABLE'),
                                             args=['--disable-background-networking'])
                page = browser.new_page(viewport={'width': 1440, 'height': 1000})
                count = run_composer(page, 'http://127.0.0.1:' + str(server.server_port),
                                     lose_first_receipt=True)
                browser.close()
                assert [len(r['images']) for r in calls] == [1, 2, 3, 3, 0]
                first = json.loads(calls[0]['text'])['messages'][-1]
                assert first == {'role': 'user', 'content': '<ov_genai_image_0>'}, first
                print(json.dumps({'browser': browser.version, 'submissions': count,
                                  'worker_image_counts': [len(r['images']) for r in calls]}))
        finally:
            server.shutdown()
            server.server_close()
            thread.join(3)
            service.close()


if __name__ == '__main__':
    main()
