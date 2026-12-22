"""A failed model preflight must never lock out removal of the registry entry."""
import copy
import json
import os
from pathlib import Path
import tempfile
import threading
from contextlib import ExitStack

from playwright.sync_api import expect, sync_playwright
from browser_model_presets import config, open_form, save, session, store
from lazyrig import model_presets


def remove(page, mid, *, busy=False):
    button = page.locator('#remove-model')
    expect(button).to_be_enabled()
    button.click()
    alert = page.get_by_role('alertdialog')
    expect(alert).to_contain_text(mid)
    with page.expect_response(lambda r: r.url.endswith(f'/api/models/{mid}/remove')) as resp:
        alert.locator('[data-recipe-ok]').click()
    if busy:
        assert not resp.value.ok
        expect(page.locator('#model-editor #toast')).to_contain_text('Wait for current jobs')
        expect(button).to_be_enabled()
        return
    assert resp.value.ok and resp.value.json()['files_deleted'] is False
    expect(page.locator('#model-editor')).to_be_hidden()
    expect(page.locator(f'[data-model-row="{mid}"]')).to_have_count(0)


def run():
    with ExitStack() as stack:
        root = Path(stack.enter_context(tempfile.TemporaryDirectory())).resolve()
        cfg = config(root, stack)
        other, image, model = cfg['models']
        image['default_image_tool'] = True
        bf = 'Qwen4-35B-A3B-bf16-ov'
        xl = 'Qwen4-35B-A3B-int4xl-r4-ov'
        model.update(id=bf, name=bf)
        cfg['models'].append(dict(copy.deepcopy(model), id=xl, name=xl, path=str(root/'missing-xl')))
        browser = stack.enter_context(sync_playwright()).chromium.launch(executable_path=os.getenv('CHROMIUM_EXECUTABLE'))
        stack.callback(browser.close)
        with session(cfg, browser) as (page, _, svc):
            form = open_form(page, bf, 'general')
            form.locator('#long-context-switch').check()
            store(page, 'Personal')
            save(page)
            assert svc.model(bf)['experimental_long_context']
            settings = svc.settings_path

        # Simulate an unmounted export. These files are all synthetic.
        moved = root/'detached'
        (root/'qwen4').rename(moved)
        files = {p: p.read_bytes() for base in [moved, root/'image', root/'text']
                 for p in base.rglob('*') if p.is_file()}
        with session(cfg, browser, expected_inspection_failures=1) as (page, _, svc):
            history = {'id': 'keep', 'title': 'Saved chat', 'model': bf, 'task': 'chat',
                       'messages': [{'id': 'msg', 'role': 'assistant', 'task': 'chat', 'model': bf,
                                     'content': 'Keep this answer', 'status': 'completed'}]}
            page.evaluate("""thread => new Promise((ok,fail) => {
                const req = indexedDB.open('lazyrig-chat',1);
                req.onupgradeneeded = () => req.result.createObjectStore('threads',{keyPath:'id'});
                req.onsuccess = () => {
                    const tx = req.result.transaction('threads','readwrite');
                    tx.objectStore('threads').put(thread);
                    tx.oncomplete = () => {req.result.close();ok();};
                    tx.onerror = () => fail(tx.error);
                };
                req.onerror = () => fail(req.error);
            })""", history)
            for mid in [xl, bf]:
                expect(page.locator(f'[data-model-status="{mid}"]')).to_contain_text('Unavailable')
                form = open_form(page, mid, 'advanced')
                button = form.locator('#remove-model')
                print(mid, 'remove enabled', button.is_enabled(), 'lock', button.get_attribute('title'))
                if mid == bf:
                    expect(form.locator('[type=submit]')).to_be_disabled()
                    assert mid in svc.config[model_presets.KEY]
                expect(button).to_be_enabled()
                before = settings.read_bytes()
                button.click()
                page.get_by_role('alertdialog').locator('[data-recipe-cancel]').click()
                expect(button).to_be_visible()
                assert settings.read_bytes() == before
                remove(page, mid)
                assert mid not in svc.config.get(model_presets.KEY, {})
                page.reload()
                expect(page.locator('#connection')).to_have_text('Server online')
                expect(page.locator(f'[data-model-row="{mid}"]')).to_have_count(0)
            # Idle loaded models can be removed, but in-flight work is protected.
            mid = other['id']
            svc.scheduler.ensure(svc.model(mid), threading.Event(), lambda *a, **kw: None)
            worker = svc.scheduler.resident[mid][1]
            page.evaluate('refresh(true)')
            open_form(page, mid, 'advanced')
            with svc.lock:
                svc._preparing += 1
            try:
                remove(page, mid, busy=True)
                assert worker.is_alive() and svc.model(mid)
            finally:
                with svc.lock:
                    svc._preparing -= 1
            remove(page, mid)
            assert not worker.is_alive()
            mid = image['id']
            assert svc.model(mid)['default_image_tool']
            open_form(page, mid, 'advanced')
            remove(page, mid)
            assert json.loads(settings.read_text())['models'] == []
            page.reload()
            expect(page.locator('#connection')).to_have_text('Server online')
            kept = page.evaluate("""() => new Promise((ok,fail) => {
                const req = indexedDB.open('lazyrig-chat',1);
                req.onsuccess = () => {
                    const read = req.result.transaction('threads').objectStore('threads').get('keep');
                    read.onsuccess = () => {req.result.close();ok(read.result.messages);};
                    read.onerror = () => fail(read.error);
                };
            })""")
            assert kept == history['messages']
        with session(cfg, browser) as (page, _, svc):
            assert not svc.config['models']
            expect(page.locator('#models-empty')).to_be_visible()
        assert files and all(p.read_bytes() == contents for p, contents in files.items())
        print('PASS missing stock + blocked offload, preset deletion, cancel, busy, idle, default, empty restart and files')


if __name__ == '__main__':
    run()
