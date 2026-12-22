"""Real history, picker, request, and scheduler. Only the model workers are simulated."""
import base64
import copy
import os
import tempfile
import threading
from contextlib import ExitStack
from pathlib import Path

from playwright.sync_api import expect, sync_playwright
from browser_preset_labels import session
from model_presets_fixture import config
from support import FixtureWorker, fixture_png


def thread(tid, model, task='chat', attachments=()):
    messages = []
    if task == 'chat':
        messages = [
            dict(id='u'+tid, role='user', task=task, content='Saved prompt', attachments=list(attachments)),
            dict(id='a'+tid, role='assistant', task=task, content='Saved response', status='completed',
                 model=model, artifacts=[])]
    return dict(id=tid, title=tid, created=1000, updated=2000, task=task, model=model,
                settings={'image_model': '', 'steps': '2'}, draft='Draft '+tid, messages=messages)


def prepare(page, threads):
    page.evaluate("""rows => new Promise((resolve,reject) => {
        const req=indexedDB.open('lazyrig-chat',1);
        req.onupgradeneeded=()=>req.result.createObjectStore('threads',{keyPath:'id'});
        req.onsuccess=()=>{
            const db=req.result,tx=db.transaction('threads','readwrite');
            for(const row of rows)tx.objectStore('threads').put(row);
            tx.oncomplete=()=>{db.close();localStorage.setItem('lazyrig.chat',rows[0].id);resolve();};
            tx.onerror=()=>reject(tx.error);
        };
        req.onerror=()=>reject(req.error);
    })""", threads)
    page.reload()
    expect(page.locator('#connection')).to_have_text('Server online')
    page.locator('nav [data-view="chat"]').click()
    expect(page.locator('[data-thread="active"]')).to_have_attribute('aria-current', 'true')


def run():
    with ExitStack() as stack:
        root = Path(stack.enter_context(tempfile.TemporaryDirectory())).resolve()
        cfg = config(root, stack)
        a, image, vlm = cfg['models']
        a.update(id='live')
        image.update(device='CPU', memory_gib=3, generation={'width': 512, 'height': 512, 'steps': 2})
        vlm.update(id='seeing', device='GPU.2', placement={'mode': 'single', 'devices': ['GPU.2']})
        cfg['models'].extend([dict(copy.deepcopy(a), id='old'),
                              dict(copy.deepcopy(a), id='second', device='CPU', memory_gib=3),
                              dict(copy.deepcopy(image), id='old-image'),
                              dict(copy.deepcopy(vlm), id='old-camera')])
        png = root/'dot.png'
        fixture_png(png)
        photo = dict(name='dot.png', url='data:image/png;base64,'+base64.b64encode(png.read_bytes()).decode(),
                     bytes=png.stat().st_size)
        browser = stack.enter_context(sync_playwright()).chromium.launch(executable_path=os.getenv('CHROMIUM_EXECUTABLE'))
        stack.callback(browser.close)
        with session(cfg, browser) as (page, _, svc):
            page.set_default_timeout(5000)
            activity, requests, calls = [], [], []
            hold, started, resume = threading.Event(), threading.Event(), threading.Event()
            def factory(mode, model, timeout, cancel):
                mid = model['id']
                activity.append(('load', mid))
                worker = FixtureWorker(mode, model, timeout, cancel)
                close, run = worker.close, worker.run
                def stop():
                    activity.append(('unload', mid))
                    close()
                def observe(request, deadline, cancelled):
                    calls.append((mid, request['action']))
                    if hold.is_set():
                        started.set()
                        if not resume.wait(12):
                            raise RuntimeError('Test stream was not resumed')
                    yield from run(request, deadline, cancelled)
                worker.close, worker.run = stop, observe
                return worker
            svc.scheduler.factory = factory
            def load(mid, operation=None):
                model = copy.deepcopy(svc.model(mid))
                if operation:
                    model['_image_operation'] = operation
                svc.scheduler.ensure(model, threading.Event(), lambda *a, **kw: None)
                page.evaluate('refresh(true)')
            def unload(mid):
                svc.scheduler.unload(mid, lambda *a, **kw: None)
                page.evaluate('refresh(true)')
            page.on('request', lambda req: requests.append(req.url) if req.method == 'POST' and
                    (req.url.endswith(('/load','/unload')) or '/v1/' in req.url) else None)
            picker = page.locator('#chat-model')
            def browse(tid, expected=None):
                before = activity[:], requests[:], calls[:]
                page.locator(f'[data-thread="{tid}"]').click()
                expect(page.locator(f'[data-thread="{tid}"]')).to_have_attribute('aria-current', 'true')
                if expected:
                    expect(picker).to_have_value(expected)
                assert before == (activity, requests, calls), (tid, before, activity, requests, calls)
            def send(endpoint='/v1/chat/completions'):
                page.locator('#chat-prompt').fill('Continue please')
                with page.expect_response(lambda r: r.url.endswith(endpoint)) as response:
                    page.locator('#chat-send').click()
                assert response.value.ok, response.value.text()
                body = response.value.request.post_data_json
                expect(page.locator('#chat-stop')).to_be_hidden(timeout=10000)
                expect(page.locator('.job-error')).to_have_count(0)
                assert body['model'] == picker.input_value() == calls[-1][0], (body, calls)
                return body

            load('live')
            prepare(page, [thread('active', 'live'), thread('archived', 'old'),
                           thread('photos', 'old-camera', attachments=[photo]),
                           thread('plain', 'old'), thread('multi', 'second'), thread('previous', 'second'),
                           thread('generate', 'old-image', 'image'), thread('edit', 'old-image', 'edit'),
                           thread('another', 'old')])
            browse('archived')
            expect(page.locator('[data-message="aarchived"] .message-head strong').first).to_have_text('old')
            print('Browsing only:', activity, requests, 'picker:', picker.input_value())
            assert activity == [('load','live')] and not requests
            body = send()
            print('First Send:', activity, 'requested:', body['model'], 'worker:', calls[-1])
            assert body['model'] == 'live' and activity == [('load','live')]
            assert [m['content'] for m in body['messages']][-3:] == ['Saved prompt', 'Saved response', 'Continue please']
            page.reload()
            expect(picker).to_have_value('live')
            expect(page.locator('[data-message="aarchived"] .message-head strong').first).to_have_text('old')
            assert send()['model'] == 'live'
            # Do not substitute a text worker for visual history.
            browse('photos', 'old-camera')
            load('seeing')
            browse('active', 'live')
            browse('photos', 'seeing')
            body = send()
            assert body['model'] == 'seeing' and any(p['type']=='image_url' for p in body['messages'][0]['content'])
            load('second')
            picker.select_option('live')
            browse('multi', 'live')
            browse('generate', 'old-image')
            browse('previous', 'second')
            browse('generate', 'old-image')
            browse('plain', 'live')
            # A deliberate override must survive polling and reach the selected worker.
            picker.select_option('old')
            page.evaluate('refresh(true)')
            expect(picker).to_have_value('old')
            assert send()['model'] == 'old'
            assert ('unload', 'live') in activity
            # A foreground change must not take ownership of a pending job.
            browse('active', 'old')
            hold.set()
            n = len(calls)
            try:
                page.locator('#chat-prompt').fill('Hold this reply')
                with page.expect_request(lambda r: r.url.endswith('/v1/chat/completions')) as submission:
                    page.locator('#chat-send').click()
                assert submission.value.post_data_json['model'] == 'old'
                expect(page.locator('#chat-stop')).to_be_visible()
                assert started.wait(4)
                browse('photos', 'seeing')
                browse('active', 'old')
                expect(picker).to_be_disabled()
                expect(page.locator('#chat-stop')).to_be_visible()
            finally:
                hold.clear()
                resume.set()
            expect(page.locator('#chat-stop')).to_be_hidden()
            expect(page.locator('.job-error')).to_have_count(0)
            assert calls[n:] == [('old', 'text')]
            load('qwen-image')
            browse('generate', 'qwen-image')
            assert send('/v1/images/generations')['model'] == 'qwen-image'
            browse('edit', 'old-image')
            load('qwen-image','edit')
            browse('generate')
            browse('edit', 'qwen-image')
            for mid in list(svc.scheduler.resident):
                unload(mid)
            browse('another','old')
            # The compact picker applies only on confirmation.
            page.set_viewport_size({'width':390, 'height':844})
            page.locator('#chat-setup').click()
            page.locator('#setup-models button[value="live"]').click()
            page.keyboard.press('Escape')
            expect(picker).to_have_value('old')
            page.locator('#chat-setup').click()
            page.locator('#setup-models button[value="live"]').click()
            page.locator('#chat-apply').click()
            expect(picker).to_have_value('live')
            assert not svc.scheduler.resident
            assert send()['model'] == 'live'
            unload('live')
            print('PASS selection, actual payload and worker, history, reload, photos, generation, edits, multi-worker priority, no load, pending job, explicit desktop/mobile picks')


if __name__ == '__main__':
    run()
