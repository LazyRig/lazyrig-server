"""Check producing-model captions in saved image conversations using real Chromium, IndexedDB and job storage."""
import copy
from contextlib import ExitStack
from http.server import ThreadingHTTPServer
import os
from pathlib import Path
import sys
import tempfile
import threading
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from playwright.sync_api import expect, sync_playwright

from lazyrig.server import handler
from support import DEFAULT, Service, fixture_png


def main():
    with tempfile.TemporaryDirectory() as tmp, ExitStack() as stack:
        config = copy.deepcopy(DEFAULT)
        config['data_dir'] = tmp
        service = Service(config)
        stack.callback(service.close)
        urls = [f'/artifacts/{c * 32}.png' for c in 'abcdef1']
        for url in urls:
            fixture_png(Path(tmp) / url.lstrip('/'))
        preserved = 'Archived-Qwen-Image-2.1-Turbo-' + 'LongCheckpointName' * 5
        legacy_id = 'd' * 32
        service.store.save_job({'id': legacy_id, 'kind': 'chat', 'status': 'completed', 'model': 'qwen-chat',
                                'created': time.time(), 'prompt': 'Saved tool edit',
                                'image_model': 'retired-image-model', 'artifacts': [{'url': urls[3], 'operation': 'edit'}]})
        http = ThreadingHTTPServer(('127.0.0.1', 0), handler(service))
        thread = threading.Thread(target=http.serve_forever, daemon=True)
        thread.start()
        stack.callback(thread.join, 3)
        stack.callback(http.server_close)
        stack.callback(http.shutdown)
        browser = stack.enter_context(sync_playwright()).chromium.launch(
            executable_path=os.environ.get('CHROMIUM_EXECUTABLE'), args=['--no-sandbox'])
        stack.callback(browser.close)
        page = browser.new_page(viewport={'width': 1280, 'height': 900})
        errors = []
        page.on('pageerror', lambda error: errors.append(str(error)))
        page.goto(f'http://127.0.0.1:{http.server_port}')
        expect(page.locator('#connection')).to_have_text('Server online')
        page.locator('nav [data-view="chat"]').click()
        page.wait_for_function("localStorage.getItem('lazyrig.chat') !== null")
        # Save a conversation representing two image producers under one LLM, plus older records.
        base = {'role': 'assistant', 'model': 'qwen-chat', 'task': 'chat', 'status': 'completed', 'content': 'Done.'}
        messages = [
            {**base, 'id': 'mixed', 'artifacts': [
                {'url': urls[0], 'operation': 'generate', 'model_name': 'Model A at generation time', 'model': 'model-a'},
                {'url': urls[1], 'operation': 'edit', 'model_name': preserved, 'model': 'model-b'}]},
            {**base, 'id': 'workflow', 'artifacts': [{'url': urls[2]}], 'workflow': {
                'completed': [{'kind': 'image', 'result': {'x_artifacts': [
                    {'url': urls[2], 'model': 'image-step-only'}]}}]}},
            {**base, 'id': 'archived', 'artifacts': [{'url': urls[3]}]},
            {**base, 'id': 'unknown', 'artifacts': [{'url': urls[4]}]},
            {**base, 'id': 'direct', 'task': 'image', 'model': 'recorded-direct-model',
             'jobId': 'f' * 32, 'artifacts': [{'url': urls[5]}, {'url': urls[6]}]},
            {**base, 'id': 'text-only', 'content': 'Text reply.'},
        ]
        page.evaluate("""messages => new Promise((resolve, reject) => {
            const key = localStorage.getItem('lazyrig.chat'), open = indexedDB.open('lazyrig-chat');
            open.onerror = () => reject(open.error);
            open.onsuccess = () => {
                const db=open.result, tx=db.transaction('threads','readwrite'), store=tx.objectStore('threads');
                const get=store.get(key);
                get.onsuccess=()=>store.put({...get.result, title:'Caption history', messages});
                tx.oncomplete=()=>{db.close();resolve()};
                tx.onabort=()=>reject(tx.error);
            }
        })""", messages)
        page.reload()
        page.locator('nav [data-view="chat"]').click()
        expect(page.locator('[data-message="mixed"] .message-head strong')).to_have_text('qwen-chat')
        labels = page.locator('.artifact-model')
        expect(page.locator('.message-images figure img')).to_have_count(7)
        expect(labels).to_have_text(['Generated with Model A at generation time', 'Edited with ' + preserved,
                                     'Image model image-step-only', 'Edited with retired-image-model',
                                     'Generated with recorded-direct-model'])
        expect(page.locator('[data-message="unknown"] .artifact-model')).to_have_count(0)
        expect(page.locator('[data-message="direct"] figure').nth(1).locator('.artifact-model')).to_have_count(0)
        expect(page.locator('[data-message="text-only"] .artifact-model')).to_have_count(0)
        # Rendering again should neither duplicate labels nor transfer the last model to unknown outputs.
        page.locator('nav [data-view="models"]').click()
        page.locator('nav [data-view="chat"]').click()
        expect(labels).to_have_count(5)
        page.set_viewport_size({'width': 390, 'height': 844})
        long_name = labels.nth(1)
        long_name.scroll_into_view_if_needed()
        assert long_name.evaluate("""label => {
            const r = label.getBoundingClientRect(), f = label.closest('figcaption').getBoundingClientRect();
            return r.height > 1.5 * parseFloat(getComputedStyle(label).lineHeight) &&
                r.x >= f.x - 1 && r.right <= f.right + 1 && r.x >= 0 && r.right <= innerWidth;
        }"""), 'Long model name did not wrap within its image caption.'
        assert not errors, errors
        print('PASS: per-image snapshots, archived producer recovery, missing provenance, compact mobile wrapping.')


if __name__ == '__main__':
    main()
