"""Restore an accepted image job after an actual HTTP 401, including a v0.42 saved failure."""
import base64
import copy
from http.server import ThreadingHTTPServer
from pathlib import Path
import re
import sys
import tempfile
import threading

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from playwright.sync_api import expect, sync_playwright
from lazyrig.server import handler
from support import DEFAULT, Service
from test_image_edits import export_fixture
from test_chat_image_tools import source_image


READ_ASSISTANT = """() => new Promise((resolve,reject)=>{
    const open=indexedDB.open('lazyrig-chat');
    open.onsuccess=()=>{
        const db=open.result;
        const read=db.transaction('threads').objectStore('threads').get(localStorage.getItem('lazyrig.chat'));
        read.onsuccess=()=>{db.close();resolve(read.result?.messages.filter(m=>m.role==='assistant').at(-1));};
        read.onerror=()=>reject(read.error);
    };
})"""

LEGACY_FAILURE = """() => new Promise((resolve,reject)=>{
    const open=indexedDB.open('lazyrig-chat');
    open.onsuccess=()=>{
        const db=open.result, tx=db.transaction('threads','readwrite'),store=tx.objectStore('threads');
        const get=store.get(localStorage.getItem('lazyrig.chat'));
        get.onsuccess=()=>{
            const thread=get.result, message=thread.messages.at(-1);
            if(message.status!=='awaiting_auth'||!message.workflow.step.accepted){tx.abort();return;}
            message.status='failed';message.error='An API key is required';
            message.task='chat';message.workflow.task='chat';
            // Exercise even an older turn whose POST acknowledgement was not saved.
            message.workflow.step.accepted=false;
            store.put(thread);
        };
        tx.oncomplete=()=>{db.close();resolve();};tx.onabort=()=>reject(tx.error||new Error('Migration fixture failed'));
    };
})"""


def main():
    with tempfile.TemporaryDirectory() as directory:
        config = copy.deepcopy(DEFAULT)
        config.update(data_dir=directory, api_key='fixture-initial')
        config['models'][1].update(path=str(export_fixture(Path(directory)/'qwen')), runtime_profile='qwen-image-21',
                                   generation={'width':256, 'height':256, 'steps':2})
        service = Service(config)
        server = ThreadingHTTPServer(('127.0.0.1', 0), handler(service))
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with sync_playwright() as pw:
                browser = pw.chromium.launch()
                for legacy in (False, True):
                    page = browser.new_page()
                    errors, submissions, denied = [], [], []
                    def on_request(request):
                        if request.method == 'POST' and '/v1/' in request.url:
                            submissions.append(request.headers.get('idempotency-key'))
                    page.on('pageerror', lambda error: errors.append(str(error)))
                    page.on('request', on_request)
                    page.on('response', lambda response: denied.append(response.url) if response.status == 401 else None)
                    page.goto(f'http://127.0.0.1:{server.server_port}')
                    def connect():
                        expect(page.locator('#key-dialog')).to_be_visible()
                        page.locator('#client-key').fill(service.config['api_key'])
                        page.locator('#key-form button').click()
                        expect(page.locator('#connection')).to_have_text('Server online')
                    connect()
                    page.locator('nav [data-view="chat"]').click()
                    page.locator('#chat-task').select_option('edit')
                    files = [{'name':color+'.png','mimeType':'image/png','buffer':base64.b64decode(source_image(color=color).split(',')[1])}
                             for color in ('red','blue')]
                    page.locator('#chat-files').set_input_files(files)
                    page.locator('#chat-prompt').fill('Put the keyboard from image 1 in the mall from image 2.')
                    rotated = False
                    def rotate_key_before_poll(route):
                        nonlocal rotated
                        if not rotated:
                            rotated = True
                            service.config['api_key'] = 'fixture-rotated-' + str(legacy)
                        route.continue_()
                    page.route(re.compile(r'/api/jobs/[a-f0-9]{32}$'), rotate_key_before_poll)
                    page.locator('#chat-send').click()
                    expect(page.locator('#key-dialog')).to_be_visible()
                    page.wait_for_function('async () => (await (' + READ_ASSISTANT + ')())?.status === "awaiting_auth"')
                    assert len(submissions) == 1 and any(path.endswith(submissions[0]) for path in denied)
                    if legacy:
                        page.evaluate(LEGACY_FAILURE)
                    page.reload()
                    connect()
                    output = page.locator('.message.assistant figure img')
                    expect(output).to_have_count(1, timeout=15000)
                    page.wait_for_function("document.querySelector('.message.assistant figure img')?.naturalWidth > 0")
                    page.wait_for_function('async () => (await (' + READ_ASSISTANT + ')())?.status === "completed"')
                    message = page.evaluate(READ_ASSISTANT)
                    assert message['artifacts'][0]['url'].endswith(submissions[0]+'.png')
                    assert (Path(directory)/'artifacts'/(submissions[0]+'.png')).is_file()
                    assert len(submissions) == 1 and len(message['workflow']['completed']) == 1
                    assert not errors, errors
                    page.close()
                    print('PASS', 'previously failed history' if legacy else 'paused receipt',
                          'restored the original PNG after reauthentication, with exactly one inference POST.', flush=True)
                browser.close()
        finally:
            server.shutdown()
            server.server_close()
            thread.join(3)
            service.close()


if __name__ == '__main__':
    main()
