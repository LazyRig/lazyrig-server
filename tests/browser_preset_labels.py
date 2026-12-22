"""Preset labels follow independently loaded values across real service restarts."""
import copy
from contextlib import ExitStack, contextmanager
from http.server import ThreadingHTTPServer
import json
import os
from pathlib import Path
import sys
import tempfile
import threading
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from playwright.sync_api import expect, sync_playwright
from model_controls import model_section
from lazyrig import long_context_dev as kv, runtime_overlay
from lazyrig.server import handler
from support import DEFAULT, Service, FixtureWorker
from test_experimental_profiles import fixture
from test_image_edits import export_fixture
from test_image_settings import scheduler_file
from test_server_contract import fixture_export


@contextmanager
def session(config, browser, *, expected_inspection_failures=0):
    with ExitStack() as stack:
        service = Service(config)
        stack.callback(service.close)
        http = stack.enter_context(ThreadingHTTPServer(('127.0.0.1', 0), handler(service)))
        thread = threading.Thread(target=http.serve_forever, daemon=True)
        thread.start()
        stack.callback(thread.join, 5)
        stack.callback(http.shutdown)
        page = browser.new_page(viewport={'width': 1366, 'height': 936})
        stack.callback(page.close)
        errors, saves = [], []
        page.on('pageerror', lambda error: errors.append(str(error)))
        page.on('response', lambda response: errors.append((response.status, response.url))
                if response.url.endswith('/api/models/inspect') and not response.ok else None)
        page.on('request', lambda r: saves.append(r.post_data_json)
                if r.method == 'POST' and r.url.endswith('/api/settings') else None)
        page.goto(f'http://127.0.0.1:{http.server_port}/#models')
        expect(page.locator('#connection')).to_have_text('Server online')
        yield page, saves, service
        assert errors==[(400, f'http://127.0.0.1:{http.server_port}/api/models/inspect')]*expected_inspection_failures, errors
        assert not service.scheduler.resident and not service.running


def open_form(page, mid, tab='generation'):
    page.locator(f'.model-name[data-edit="{mid}"]').click()
    expect(page.locator('#model-editor')).to_be_visible()
    model_section(page, tab)
    return page.locator('#model-form')


def save(page):
    with page.expect_response(lambda r: r.request.method == 'POST' and r.url.endswith('/api/settings')) as response:
        page.locator('#model-form button[type=submit]').click()
    assert response.value.ok, response.value.text()
    expect(page.locator('#model-form')).to_be_hidden()


def check_chat(page, service, mid):
    """Real Chat persistence and API, terminating at a fixture worker."""
    calls, bodies = [], []
    def factory(*args):
        worker = FixtureWorker(*args)
        run = worker.run
        def observe(request, timeout, cancelled):
            if request['action'] == 'text':
                calls.append(copy.deepcopy(request))
            yield from run(request, timeout, cancelled)
        worker.run = observe
        return worker

    service.scheduler.factory = factory
    page.on('request', lambda r: bodies.append(r.post_data_json)
            if r.method == 'POST' and r.url.endswith('/v1/chat/completions') else None)
    page.locator('nav [data-view=chat]').click()
    page.locator('#chat-model').select_option(mid)
    prompt, send = page.locator('#chat-prompt'), page.locator('#chat-send')
    temp = page.locator('#chat-options [name=temperature]')
    key = "localStorage.getItem('lazyrig.chat')"
    draft = "()=>JSON.parse(localStorage.getItem('lazyrig.draft.'+" + key + "))"

    def turn(index, override):
        prompt.fill(f'Please reply briefly to turn {index}.')
        with page.expect_response(lambda r: r.url.endswith('/v1/chat/completions')) as response:
            send.click()
        assert response.value.ok, response.value.status
        expect(page.locator('#chat-stop')).to_be_hidden()
        expect(page.locator('.job-error')).to_have_count(0)
        expect(prompt).to_have_value('')
        assert len(calls) == len(bodies) == index, (calls, bodies)
        body, call = bodies[-1], calls[-1]
        assert body['model'] == mid
        assert len([msg for msg in body['messages'] if msg['role'] == 'user']) == index
        assert not {'chat_template_kwargs', 'top_k', 'top_p'}.intersection(body)
        if override:
            assert body['temperature'] == call['temperature'] == 0
        else:
            assert 'temperature' not in body and call['temperature'] == 1.0
        assert call['generation']['top_p'] == .95 and call['generation']['top_k'] == 20
        assert call['prepared']['template_context']['enable_thinking'] is True

    def reopen(expected):
        thread = page.evaluate(key)
        assert thread and page.evaluate(draft)['settings']['temperature'] == expected
        page.reload()
        expect(page.locator('#connection')).to_have_text('Server online')
        expect(page.locator('#chat-model')).to_have_value(mid)
        expect(temp).to_have_value(expected)
        assert page.evaluate(key) == thread

    turn(1, False)
    reopen('')
    turn(2, False)
    if not temp.is_visible():
        page.locator('#chat-settings-toggle').click()
    temp.fill('0')
    temp.blur()
    reopen('0')
    turn(3, True)
    service.scheduler.unload(mid, lambda *a, **kw: None)


def check_modes(config, browser, root, export):
    """Use a real new four-bit registration with no sampler fields or persisted presets."""
    config = {**config, 'models': [], 'data_dir': str(root / 'fresh')}
    mid = 'renamed-four-bit'
    (export / 'openvino_config.json').write_text('{"quantization_config":{"bits":4}}')
    identity = json.loads((export / 'config.json').read_bytes())
    identity['text_config']['max_position_embeddings'] = 1048576
    (export / 'config.json').write_text(json.dumps(identity))
    with session(config, browser) as (page, saves, service):
        service.register(dict(id=mid, device='GPU.1', path=str(export)))
        m = service.model(mid)
        assert m['inspection']['is_qwen4'] and m['inspection']['weight_bits'] == 4
        assert m['template_context'] == {'enable_thinking': True}
        assert m['generation'] == {'max_tokens': 65536}
        page.reload()
        expect(page.locator('#connection')).to_have_text('Server online')
        check_chat(page, service, mid)
        page.locator('nav [data-view=models]').click()
        form = open_form(page, mid, 'general')
        menu, sample = form.locator('#d10-preset'), form.locator('#sampling-preset')
        temp = form.locator('[name=gen_temperature]')
        expect(menu).to_have_value('stock')
        expect(sample).to_have_value('qwen4-thinking')
        expect(temp).to_have_attribute('placeholder', 'Qwen4 default · 1')
        menu.select_option('0')
        expect(sample).to_have_value('qwen4-thinking')
        expect(temp).to_have_value('')
        expect(temp).to_have_attribute('placeholder', 'Qwen4 default · 1')
        expect(form.locator('#d11-compatibility')).to_be_visible()
        save(page)
        assert saves[-1]['generation'] == {'max_tokens': 131072}
        assert saves[-1]['template_context'] == {'enable_thinking': True}
        assert kv.active(service.model(mid))
        saved = service.settings_path.read_bytes()
    with session(config, browser) as (page, saves, service):
        assert service.settings_path.read_bytes() == saved and kv.active(service.model(mid))
        check_chat(page, service, mid)
        page.locator('nav [data-view=models]').click()
        form = open_form(page, mid)
        menu, sample = form.locator('#d10-preset'), form.locator('#sampling-preset')
        temp = form.locator('[name=gen_temperature]')
        expect(menu).to_have_value('0')
        expect(sample).to_have_value('qwen4-thinking')
        sample.select_option('qwen4-instruct')
        expect(menu).to_have_value('0')
        expect(temp).to_have_value('0.7')
        expect(form.locator('#toast')).to_be_visible()
        page.locator('#model-tab-general').click()
        menu.select_option('stock')
        expect(menu).to_have_value('stock')
        # Switching runtime rebuilds the form while its sampling notice is visible.
        expect(page.locator('#toast')).to_have_count(1)
        expect(page.locator('#toast')).to_be_hidden()
        page.locator('#model-tab-generation').click()
        sample.select_option('qwen4-thinking')
        expect(form.locator('#toast')).to_be_visible()
        sample.select_option('qwen4-instruct')
        page.locator('#model-tab-general').click()
        expect(sample).to_have_value('qwen4-instruct')
        assert json.loads(form.locator('[name=template_context]').input_value())['enable_thinking'] is False
        page.locator('#model-tab-generation').click()
        form.locator('[name=gen_top_p]').fill('.83')
        expect(sample).to_have_value('')
        expect(menu).to_have_value('stock')
        page.locator('#model-tab-general').click()
        menu.select_option('0')
        expect(menu).to_have_value('0')
        expect(sample).to_have_value('')
        assert form.locator('[name=gen_top_p]').evaluate('el=>el.valueAsNumber') == .83
        expect(form.locator('[name=gen_presence_penalty]')).to_have_value('1.5')
        save(page)
        assert saves[-1]['generation']['top_p'] == .83
        assert saves[-1]['template_context']['enable_thinking'] is False
        # The previous 512K preset saved an ordinary zero with no marker.
        # An intentional zero has exactly the same representation.
        service.settings({**saves[-1], 'generation': {'max_tokens': 131072, 'temperature': 0},
                          'template_context': {}})
        saved = service.settings_path.read_bytes()
    with session(config, browser) as (page, saves, service):
        form = open_form(page, mid)
        menu, sample = form.locator('#d10-preset'), form.locator('#sampling-preset')
        temp = form.locator('[name=gen_temperature]')
        expect(menu).to_have_value('0')
        expect(sample).to_have_value('')
        expect(temp).to_have_value('0')
        assert not saves and saved == service.settings_path.read_bytes()
        page.locator('#model-tab-general').click()
        for choice in ('stock', '0'):
            menu.select_option(choice)
            expect(menu).to_have_value(choice)
            expect(temp).to_have_value('0')
            expect(sample).to_have_value('')
        page.locator('#model-tab-generation').click()
        form.locator('#reset-qwen4-thinking').click()
        expect(sample).to_have_value('qwen4-thinking')
        expect(temp).to_have_value('1')
        expect(menu).to_have_value('0')
        expect(form.locator('#reset-qwen4-thinking')).to_be_hidden()
        save(page)
        assert saves[-1]['generation'] == dict(max_tokens=131072, temperature=1, top_p=.95, top_k=20, min_p=0,
                                               presence_penalty=0, repetition_penalty=1, frequency_penalty=0)
        assert saves[-1]['template_context']['enable_thinking'] is True
        saved = service.settings_path.read_bytes()
    with session(config, browser) as (page, saves, service):
        form = open_form(page, mid)
        expect(form.locator('#d10-preset')).to_have_value('0')
        expect(form.locator('#sampling-preset')).to_have_value('qwen4-thinking')
        expect(form.locator('[name=gen_temperature]')).to_have_value('1')
        assert not saves and service.settings_path.read_bytes() == saved


def run():
    with ExitStack() as stack:
        root = Path(stack.enter_context(tempfile.TemporaryDirectory())).resolve()
        export = root / 'four'
        export.mkdir()
        model, devices, layout = fixture(export)
        for stem in ('openvino_mtp_model', 'openvino_vision_embeddings_model', 'openvino_text_embeddings_model',
                     'openvino_tokenizer', 'openvino_detokenizer'):
            for ext in ('xml', 'bin'):
                (export / f'{stem}.{ext}').write_bytes(b'fixture')
        devices['devices'][0].update(total_memory_gib=23.334)
        # No preset selection or saved preset key, no sampler override.
        model.update(inspection=dict(is_qwen4=True, weight_bits=4, declared_context_limit=1048576),
                     generation={'max_tokens': 65536}, context_limit=131072, memory_gib=22.5,
                     plugin_config={'KV_CACHE_PRECISION': 'u4'}, template_context={},
                     scheduler_config=dict(max_num_seqs=1, max_num_batched_tokens=2048, cache_size=0,
                                           dynamic_split_fuse=True, enable_prefix_caching=True))
        config = copy.deepcopy(DEFAULT)
        chat, image = config['models']
        fixture_export(root / 'text')
        chat.update(device=model['device'], path=str(root / 'text'),
                    generation=dict(temperature=.7, top_p=.8, top_k=20, min_p=0,
                                    presence_penalty=1.5, repetition_penalty=1, frequency_penalty=0))
        pic = export_fixture(root / 'image')
        scheduler_file(pic)
        for name in ('transformer', 'vae_decoder'):
            (pic / name).mkdir(exist_ok=True)
        image.update(path=str(pic), device=model['device'], runtime_profile='qwen-image-21',
                     max_width=2752, max_height=2752, generation={'width': 2048, 'height': 2048, 'steps': 40})
        config.update(devices, data_dir=str(root / 'data'), models_dir=str(root), terminal_metrics=False)
        config['models'].append(model)
        stack.enter_context(patch.object(kv, '_check_platform'))
        stack.enter_context(patch.object(kv, '_registered_layout', return_value=layout))
        stack.enter_context(patch.object(kv, '_proof', return_value=root / 'proof'))
        stack.enter_context(patch.object(runtime_overlay, 'model_status', return_value={'status': 'Unverified'}))
        browser = stack.enter_context(sync_playwright()).chromium.launch(executable_path=os.getenv('CHROMIUM_EXECUTABLE'))
        stack.callback(browser.close)
        with session(config, browser) as (page, saves, service):
            form = open_form(page, model['id'], 'general')
            expect(form.locator('#d10-preset')).to_have_value('stock')
            expect(form.locator('#sampling-preset')).to_have_value('qwen4-thinking')
            # Opening the editor must not materialize inherited sampling defaults.
            expect(form.locator('[name=gen_temperature]')).to_have_value('')
            assert not saves
            form.locator('#d10-preset').select_option('0')
            expect(form.locator('#d10-preset')).to_have_value('0')
            expect(form.locator('#sampling-preset')).to_have_value('qwen4-thinking')
            assert not saves
            save(page)
            initial = service.settings_path.read_bytes()
            # A failed stock transition must not commit the intermediate mode.
            try:
                service.settings({'model': model['id'], kv.SWITCH: False,
                                  'apply_stock_context': '128k', 'context_limit': -10})
            except ValueError:
                assert service.settings_path.read_bytes() == initial and kv.active(service.model(model['id']))
            else:
                raise AssertionError('Invalid switch-back accepted')
            form = open_form(page, chat['id'])
            sample = form.locator('#sampling-preset')
            expect(sample).to_have_value('qwen3.8-instruct')
            sample.select_option('qwen3.8-thinking')
            expect(sample).to_have_value('qwen3.8-thinking')
            field = form.locator('[name=gen_frequency_penalty]')
            field.fill('0.2')
            expect(sample).to_have_value('')
            field.fill('0.00')
            expect(sample).to_have_value('qwen3.8-thinking')
            save(page)
            form = open_form(page, image['id'])
            dimensions = form.locator('#image-size-preset')
            expect(dimensions).to_have_value('2048x2048')
            dimensions.select_option('2400x1792')
            field = form.locator('[name=gen_width]')
            field.fill('2304')
            expect(dimensions).to_have_value('')
            field.fill('2400')
            expect(dimensions).to_have_value('2400x1792')
            form.locator('[name=gen_steps]').fill('35')
            expect(dimensions).to_have_value('2400x1792')
            save(page)
            assert len(saves) == 3
            saved = service.settings_path.read_bytes()
        with session(config, browser) as (page, saves, service):
            for mid, menu, value in ((model['id'], '#d10-preset', '0'), (chat['id'], '#sampling-preset', 'qwen3.8-thinking'),
                                     (image['id'], '#image-size-preset', '2400x1792')):
                form = open_form(page, mid, 'general' if mid == model['id'] else 'generation')
                expect(form.locator(menu)).to_have_value(value)
                page.locator('#close-editor').click()
            assert not saves and service.settings_path.read_bytes() == saved
            form = open_form(page, model['id'], 'general')
            form.locator('#d10-preset').select_option('stock')
            expect(form.locator('#sampling-preset')).to_have_value('qwen4-thinking')
            save(page)
            page.locator('nav [data-view=chat]').click()
            page.locator('#chat-task').select_option('image')
            page.locator('#chat-settings-toggle').click()
            fields = page.locator('#chat-options')
            size = fields.locator('select[name=size]')
            expect(size).to_have_value('auto')
            size.select_option('custom')
            fields.locator('[name=width]').fill('2048')
            height = fields.locator('[name=height]')
            height.fill('2048')
            expect(size).to_have_value('2048x2048')
            height.fill('2016')
            expect(size).to_have_value('custom')
            height.fill('2048')
            expect(size).to_have_value('2048x2048')
            expect(height).to_be_visible()
            size.select_option('auto')
            expect(height).not_to_be_visible()
            saved = service.settings_path.read_bytes()
        with session(config, browser) as (page, saves, service):
            form = open_form(page, model['id'], 'general')
            expect(form.locator('#d10-preset')).to_have_value('stock')
            expect(form.locator('#sampling-preset')).to_have_value('qwen4-thinking')
            assert not saves and service.settings_path.read_bytes() == saved
        check_modes(config, browser, root, export)
        print(json.dumps({'restarts': 2, 'fresh_registration_restarts': 3, 'chat_draft_both_modes': True,
                          'saved_zero_and_reset': True, 'contexts_preserve_custom_sampling': True, 'independent_values': True, 'stock_128': True, 'experimental_512': True,
                          'sampling': ['Qwen4', 'Qwen3.8'], 'model_and_chat_image_sizes': True, 'implicit_saves': 0}))


if __name__ == '__main__':
    run()
