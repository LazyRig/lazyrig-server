"""Two clients sharing the model registry through the dashboard and HTTP API."""
import copy
import os
import sys
import tempfile
import threading
from http.server import ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from playwright.sync_api import expect, sync_playwright
from lazyrig.server import handler
from support import DEFAULT, Service, expert_files
from test_image_edits import klein_export_fixture


def run(browser, width):
    with tempfile.TemporaryDirectory() as data:
        export = klein_export_fixture(Path(data) / 'klein')
        config = {**copy.deepcopy(DEFAULT), 'data_dir': data, 'models': [], 'terminal_metrics': False}
        service = Service(config)
        server = ThreadingHTTPServer(('127.0.0.1', 0), handler(service))
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        base = f'http://127.0.0.1:{server.server_port}'
        context = browser.new_context(viewport={'width': width, 'height': 850})
        operator = browser.new_context(base_url=base)
        context.route('**/*', lambda route: route.continue_() if route.request.url.startswith(base + '/') else route.abort())
        page = context.new_page()
        errors = []
        page.on('pageerror', lambda error: errors.append(str(error)))

        def post(path, body):
            response = operator.request.post(path, data=body)
            assert response.ok, response.text()

        def add(alias, name):
            post('/api/models', {'id': alias, 'name': name, 'path': str(export), 'device': 'TEST.GPU'})

        try:
            page.goto(base)
            expect(page.locator('#connection')).to_have_text('Server online')
            group = page.locator('.segmented')
            for button in group.get_by_role('button').all():
                button.click()
                expect(button).to_have_attribute('aria-pressed', 'true')
                assert button.evaluate("""el => {
                    const group = getComputedStyle(el.parentElement), button = getComputedStyle(el);
                    const inset = parseFloat(group.paddingTop) + parseFloat(group.borderTopWidth);
                    return parseFloat(group.borderTopLeftRadius) - parseFloat(button.borderTopLeftRadius) === inset;
                }"""), 'Filter corner radii must follow the inset around the selected button'
            group.get_by_role('button', name='All models').click()
            page.locator('#empty-add-model').click()
            expect(page.locator('#register-dialog')).to_be_visible()
            expect(page.locator('#register-id')).to_be_visible()
            expect(page.locator('#register-device')).to_be_visible()
            expect(page.locator('#register-form [name="memory_gib"]')).to_be_hidden()
            page.locator('#register-options summary').click()
            expect(page.locator('#register-form [name="memory_gib"]')).to_be_visible()
            page.keyboard.press('Escape')
            # The same entry point registers an IR and forwards an unconverted
            # local source or HF URL to Imports; neither path starts downloading.
            raw = Path(data) / 'source-model'
            raw.mkdir()
            (raw / 'config.json').write_text('{}', encoding='utf-8')
            for source in (str(raw), 'https://huggingface.co/example/model'):
                page.locator('#empty-add-model').click()
                field = page.locator('#register-path')
                field.fill(str(export))
                field.fill(source)
                proceed = page.get_by_role('button', name='Continue in Imports', exact=True)
                expect(proceed).to_be_visible()
                expect(page.locator('#register-generic')).to_be_hidden()
                proceed.click()
                expect(page.locator('#downloads-view')).to_be_visible()
                expect(page.locator('#download-url')).to_have_value(source)
                page.locator('nav [data-view="models"]').click()
            page.locator('#empty-add-model').click()
            page.locator('#register-path').fill(str(export))
            expect(page.locator('#inspection-result')).to_contain_text('IR components')
            expect(page.locator('#register-id')).to_have_value('klein')
            expect(page.get_by_role('button', name='Register model', exact=True)).to_be_visible()
            page.keyboard.press('Escape')
            # Selecting one local GGUF should inspect it immediately without importing its siblings.
            from test_gguf import header
            folder = Path(data) / "native"
            folder.mkdir()
            chosen = folder / "small-1.gguf"
            chosen.write_bytes(header())
            (folder / "other.gguf").write_bytes(header("other"))
            page.locator('#empty-add-model').click()
            page.locator('#register-path').fill(str(folder))
            page.locator('[data-browse="register-path"]').click()
            page.locator('#folder-list button').filter(has_text=chosen.name).click()
            expect(page.locator('#register-path')).to_have_value(str(chosen.resolve()))
            expect(page.locator('#inspection-result')).to_contain_text('future_arch · GGUF v3')
            expect(page.locator('#register-form [name="context_limit"]')).to_have_value("16384")
            page.keyboard.press('Escape')
            page.locator('#empty-import-model').click()
            expect(page.locator('#downloads-view')).to_be_visible()
            page.locator('nav [data-view="models"]').click()
            search = page.locator('#model-search')
            search.fill('studio')
            add('klein-a', 'First model')
            expect(page.locator('#registered-count')).to_have_text('1', timeout=8000)
            expect(page.locator('#models-empty')).to_be_hidden()
            expect(page.locator('#model-no-matches')).to_be_visible()
            post('/api/settings', {'model': 'klein-a', 'name': 'Studio model'})
            row = page.locator('[data-model-row="klein-a"]')
            expect(row).to_be_visible(timeout=8000)
            expect(search).to_be_focused()
            expect(search).to_have_value('studio')

            row.locator('summary').click()
            primary = row.locator('[data-placement-primary]')
            primary.select_option('TEST.CPU')
            primary.focus()
            add('klein-b', 'Studio two')
            expect(page.locator('[data-model-row="klein-b"]')).to_be_visible(timeout=8000)
            expect(primary).to_have_value('TEST.CPU')
            expect(primary).to_be_focused()
            row.locator('[data-placement-cancel]').click()

            row.locator('.model-name').click()
            draft = page.locator('#model-editor [name="name"]')
            draft.fill('Unsaved draft')
            post('/api/settings', {'model': 'klein-b', 'name': 'Studio renamed'})
            expect(page.locator('.model-name[data-edit="klein-b"]')).to_have_text('Studio renamed', timeout=8000)
            expect(draft).to_have_value('Unsaved draft')
            expect(draft).to_be_focused()
            post('/api/models/klein-a/remove', {})
            expect(page.locator('#model-editor')).to_be_hidden(timeout=8000)
            expect(row).to_have_count(0)
            expect(search).to_be_focused()

            page.locator('.model-name[data-edit="klein-b"]').click()
            draft.fill('Keep this draft')
            # A stale settings request for the removed alias can arrive after opening another model.
            page.evaluate("editModel('klein-a')")
            page.evaluate('refresh(true)')
            expect(draft).to_be_visible()
            expect(draft).to_have_value('Keep this draft')
            expect(page.locator('.model-name[data-edit="klein-b"]')).to_have_attribute('aria-expanded', 'true')
            page.keyboard.press('Escape')

            page.locator('nav [data-view="server"]').click()
            expect(page.locator('#api-example')).to_contain_text('GET '+base+'/v1/models')
            page.locator('#example-type').select_option('image')
            expect(page.locator('#api-example')).to_contain_text('"model": "klein-b"')
            post('/api/models/klein-b/remove', {})
            expect(page.locator('#api-example')).to_contain_text('GET '+base+'/v1/models', timeout=8000)
            page.locator('nav [data-view="models"]').click()
            expect(page.locator('#models-empty')).to_be_visible()
            expect(page.locator('#registered-count')).to_have_text('0')
            assert not errors, errors
        finally:
            operator.close()
            context.close()
            server.shutdown()
            server.server_close()
            thread.join()
            service.close()


def unavailable_export(browser):
    """A missing model is visible, recoverable, and cannot affect other rows."""
    from test_service_placement import hardware_config

    with tempfile.TemporaryDirectory() as data:
        root = Path(data)
        config = hardware_config(data)
        model, image = config['models']
        model.update(path=str(root / 'offline'), pipeline='vlm', placement={
            'mode': 'expert_offload', 'devices': ['GPU.1'], 'expert_offload_percent': 61})
        image.update(path=str(klein_export_fixture(root / 'image')))
        service = Service(config)
        server = ThreadingHTTPServer(('127.0.0.1', 0), handler(service))
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        base = f'http://127.0.0.1:{server.server_port}'
        context = browser.new_context(viewport={'width': 1366, 'height': 925})
        context.route('**/*', lambda route: route.continue_() if route.request.url.startswith(base + '/') else route.abort())
        page = context.new_page()
        errors = []
        page.on('pageerror', lambda error: errors.append(str(error)))
        try:
            page.goto(base)
            row = page.locator('[data-model-row="qwen-chat"]')
            badge, warning = row.locator('[data-model-status]'), row.locator('[data-model-warning]')
            expect(badge).to_have_text('Unavailable')
            expect(warning).to_be_visible()
            expect(warning).to_contain_text('Restore')
            expect(page.locator('[data-model-status="qwen-image"]')).to_have_text('unloaded')
            expect(page.locator('#toast')).to_be_hidden()
            row.locator('[data-load]').click()
            expect(page.locator('#toast')).to_have_text(warning.inner_text())
            assert not service.state()['jobs']

            export = Path(model['path'])
            expert_files(export)
            expect(warning).to_be_hidden(timeout=8500)
            expect(badge).to_have_text('unloaded')
            (export / 'openvino_language_model.bin').unlink()
            expect(warning).to_contain_text('openvino_language_model.bin', timeout=8500)
            assert not service.settings_path.exists()

            # The editor must allow replacing an unavailable registration without
            # dropping its saved expert offload mode or trusting the replacement.
            replacement = root / 'relocated'
            expert_files(replacement)
            row.locator('.model-name').click()
            form = page.locator('#model-form')
            form.locator('#edit-path').fill(str(replacement))
            with page.expect_response(lambda r: r.url == base + '/api/settings', timeout=8000) as save:
                form.locator('[type=submit]').click()
            assert save.value.ok, save.value.text()
            expect(form).to_be_hidden()
            expect(warning).to_be_hidden()
            page.reload()
            expect(badge).to_have_text('unloaded')
            expect(warning).to_be_hidden()
            saved = service.model('qwen-chat')
            assert Path(saved['path']) == replacement
            assert saved['placement']['mode'] == 'expert_offload'
            assert saved['placement']['expert_offload_percent'] == 61
            assert not errors, errors
        finally:
            context.close()
            server.shutdown()
            server.server_close()
            thread.join()
            service.close()


if __name__ == '__main__':
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(executable_path=os.environ.get('CHROMIUM_EXECUTABLE'))
        try:
            unavailable_export(browser)
            print('Unavailable export, automatic recovery and re-link passed', flush=True)
            for width in (1366, 390):
                run(browser, width)
                print(f'Registry sync, drafts and API examples passed at {width}px', flush=True)
        finally:
            browser.close()
