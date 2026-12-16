"""Exercise sparse prefill in Chromium through the dashboard, API and saved settings."""
import json
import os
from contextlib import ExitStack
from http.server import ThreadingHTTPServer
from pathlib import Path
import tempfile
import threading
import time
from urllib.parse import urlsplit

from playwright.sync_api import expect, sync_playwright

from browser_device_placement import fixture_config
from lazyrig.server import handler
from support import Service


def scenario(browser, width, mtp_cache):
    with tempfile.TemporaryDirectory() as directory, ExitStack() as stack:
        config = fixture_config(Path(directory))
        for suffix in ('xml', 'bin'):
            (Path(directory) / 'export' / ('openvino_mtp_model.' + suffix)).write_text('fixture')
        existing = {'enable_prefix_caching': True, 'cache_interval_multiplier': 256,
                    'max_num_batched_tokens': 2048}
        fixed = {'enable_prefix_caching': True, 'checkpoint_spacing_tokens': 4096,
                 'max_num_batched_tokens': 2048}
        config['models'][0]['scheduler_config'] = existing.copy()
        service = Service(config)
        service.detected['xattention_gpu_int4_limited'] = True
        service.detected['mtp_prefix_caching_supported'] = mtp_cache
        service.detected['scheduler_defaults'] = {'enable_prefix_caching': False, 'max_num_batched_tokens': 256}
        # Deliberately differ from the installed runtime. Placeholders follow the
        # server's discovery result and never become persisted overrides.
        service.detected['sparse_prefill_defaults'] = {
            'xattention_stride': 32, 'xattention_threshold': 0.725, 'num_last_dense_tokens_in_prefill': 256}
        stack.callback(service.close)
        http = ThreadingHTTPServer(('127.0.0.1', 0), handler(service))
        thread = threading.Thread(target=http.serve_forever, daemon=True)
        thread.start()
        stack.callback(thread.join, 3)
        stack.callback(http.server_close)
        stack.callback(http.shutdown)
        page = browser.new_page(viewport={'width': width, 'height': 900})
        stack.callback(page.close)
        errors = []
        page.on('pageerror', lambda error: errors.append(str(error)))
        page.goto(f'http://127.0.0.1:{http.server_port}')
        expect(page.locator('#connection')).to_have_text('Server online')
        form = page.locator('#model-form')
        mode = form.locator('#sparse-prefill-mode')
        raw = form.locator('[name=scheduler_config]')
        options = form.locator('details[data-sparse-options]')
        threshold = form.locator('[data-sparse-key=xattention_threshold]')
        multiplier = form.get_by_label('Hybrid checkpoint multiplier', exact=True)
        spacing = form.get_by_label('Checkpoint spacing (tokens)', exact=True)
        mtp = form.locator('[name="mtp_enabled"]')
        prefix = form.locator('[name="runtime_enable_prefix_caching"]')

        def help_text(label, fragment):
            form.get_by_role('button', name=f'About {label}', exact=True).click()
            expect(page.locator('#setting-help-copy')).to_contain_text(fragment)
            page.get_by_role('button', name='Close explanation').click()

        def tab(name):
            form.locator(f'[data-settings-tab="{name}"]').click()

        def open_model(model_id):
            page.locator(f'.model-name[data-edit="{model_id}"]').click()
            tab('runtime')

        def save():
            with page.expect_response(lambda r: urlsplit(r.url).path == '/api/settings'
                                      and r.request.method == 'POST') as response:
                form.locator('button[type=submit]').click()
            assert response.value.ok, response.value.text()
            expect(page.locator('#model-editor')).not_to_be_visible()
            expect(page.locator('#toast')).to_contain_text('Settings saved')
            models = json.loads(service.settings_path.read_text(encoding='utf-8'))['models']
            return next(m['scheduler_config'] for m in models if m['id'] == 'qwen-chat')

        open_model('qwen-chat')
        expect(mode).to_have_value('')
        expect(prefix.locator('option[value=""]')).to_have_text('LazyRig default · Enabled')
        step = form.locator('[name="runtime_max_num_batched_tokens"]')
        expect(step).to_have_attribute('placeholder', 'Runtime default · 256')
        note = form.locator('[data-prefix-cache-status]')
        expect(note).to_contain_text('4096-token checkpoints and a 2048-token scheduler step')
        step.fill('4096')
        expect(note).not_to_be_visible()
        step.fill('4352')
        expect(note).to_contain_text('only part of a shared prefix')
        step.fill('2048')
        expect(note).to_be_visible()
        cache = form.locator('[name="runtime_cache_size"]')
        cache.fill('1')
        expect(note).not_to_be_visible()
        cache.fill('')
        expect(note).to_be_visible()
        expect(threshold).not_to_be_visible()
        expect(multiplier).to_be_editable()
        expect(multiplier).to_have_value('256')
        expect(spacing).not_to_be_editable()
        expect(spacing).to_have_value('4096')
        expect(spacing).to_have_css('opacity', '0.4')
        expect(multiplier).to_have_css('opacity', '1')
        help_text('Checkpoint spacing (tokens)', '16 tokens per KV cache block')
        mode.select_option('XATTENTION')
        expect(multiplier).not_to_be_editable()
        expect(multiplier).to_have_value('16')
        expect(spacing).to_be_editable()
        expect(spacing).to_have_value('4096')
        expect(multiplier).to_have_css('opacity', '0.4')
        expect(spacing).to_have_css('opacity', '1')
        tab('generation')
        expect(mtp).to_be_disabled()
        expect(mtp).to_have_css('opacity', '0.4')
        expect(form.locator('[name="mtp_device"]')).to_be_disabled()
        help_text('MTP decoding', 'XAttention')
        tab('runtime')
        help_text('Hybrid checkpoint multiplier', '256 tokens per KV cache block')
        help_text('Checkpoint spacing (tokens)', 'multiples of 256')
        spacing.fill('8192')
        expect(multiplier).to_have_value('32')
        spacing.fill('4096')
        cache_hint = form.locator('[data-xattention-cache-warning]')
        expect(cache_hint).to_be_visible()
        expect(cache_hint).to_contain_text('unsupported INT4')
        expect(cache_hint).to_contain_text('Choose INT8 · u8 or FP16')
        assert json.loads(raw.input_value()) == {
            **fixed, 'use_sparse_attention': True, 'sparse_attention_config': {'mode': 'XATTENTION'}}
        options.locator('summary').click()
        expect(threshold).to_be_visible()
        for key, value in service.detected['sparse_prefill_defaults'].items():
            control = form.locator(f'[data-sparse-key="{key}"]')
            expect(control).to_have_value('')
            expect(control).to_have_attribute('placeholder', f'Runtime default · {value}')
        expect(form.locator('[data-sparse-key=xattention_block_size]')).to_have_attribute('placeholder', 'Runtime default')
        tuning = {'xattention_threshold': 0.8, 'xattention_block_size': 128,
                  'xattention_stride': 16, 'num_last_dense_tokens_in_prefill': 100}
        for key, value in tuning.items():
            form.locator(f'[data-sparse-key="{key}"]').fill(str(value))
        assert options.evaluate('(el) => el.scrollWidth <= el.clientWidth + 1')
        expected = {**fixed, 'use_sparse_attention': True,
                    'sparse_attention_config': {'mode': 'XATTENTION', **tuning}}
        expect(multiplier).to_have_value('16')
        expect(spacing).to_have_value('4096')
        assert json.loads(raw.input_value()) == expected
        assert save() == expected

        # A different registered model and a diffusion model must retain their own settings.
        open_model('custom-chat')
        expect(mode).to_have_value('')
        form.locator('#close-editor').click()
        open_model('qwen-image')
        expect(mode).to_have_count(0)
        form.locator('#close-editor').click()

        page.reload()
        expect(page.locator('#connection')).to_have_text('Server online')
        open_model('qwen-chat')
        expect(mode).to_have_value('XATTENTION')
        expect(multiplier).to_have_value('16')
        expect(spacing).to_have_value('4096')
        expect(threshold).to_have_value('0.8')
        # Advanced JSON edits must populate the normal controls and survive a UI edit.
        tab('advanced')
        modified = {**expected, 'sparse_attention_config': {**expected['sparse_attention_config'], 'xattention_threshold': 0.9}}
        raw.fill(json.dumps(modified))
        tab('runtime')
        expect(threshold).to_have_value('0.9')
        if not threshold.is_visible():
            options.locator('summary').click()
        threshold.fill('0.85')
        modified['sparse_attention_config']['xattention_threshold'] = 0.85
        assert save() == modified

        open_model('qwen-chat')
        mode.select_option('TRISHAPE')
        expect(multiplier).to_be_editable()
        expect(multiplier).to_have_value('256')
        expect(spacing).not_to_be_editable()
        expect(spacing).to_have_value('4096')
        help_text('Checkpoint spacing (tokens)', 'Read-only with Tri-shape')
        expect(threshold).not_to_be_visible()
        retained = form.locator('[data-sparse-key=num_retained_start_tokens_in_cache]')
        if not retained.is_visible():
            options.locator('summary').click()
        expect(retained).to_be_visible()
        retained.fill('128')
        scheduler = save()
        assert scheduler['sparse_attention_config']['mode'] == 'TRISHAPE'
        assert scheduler['sparse_attention_config']['num_retained_start_tokens_in_cache'] == 128
        assert all(not k.startswith('xattention_') for k in scheduler['sparse_attention_config'])

        open_model('qwen-chat')
        expect(mode).to_have_value('TRISHAPE')
        expect(cache_hint).not_to_be_visible()
        expect(retained).to_have_value('128')
        mode.select_option('')
        expect(retained).not_to_be_visible()
        mode.select_option('TRISHAPE')
        expect(retained).to_have_value('')
        assert json.loads(raw.input_value())['sparse_attention_config'] == {'mode': 'TRISHAPE'}
        mode.select_option('XATTENTION')
        expect(threshold).to_have_value('')
        assert json.loads(raw.input_value())['sparse_attention_config'] == {'mode': 'XATTENTION'}
        mode.select_option('')
        assert save() == existing
        open_model('qwen-chat')
        expect(mode).to_have_value('')
        multiplier.fill('9')
        mode.select_option('XATTENTION')
        expect(spacing).to_have_value('144')
        expect(multiplier).to_have_value('')
        assert not spacing.evaluate('el => el.checkValidity()')
        assert 'multiple of 256' in spacing.evaluate('el => el.validationMessage')
        mode.select_option('')
        expect(multiplier).to_have_value('9')
        mode.select_option('XATTENTION')
        spacing.fill('')
        expect(multiplier).to_have_value('')
        expect(spacing).to_have_attribute('placeholder', 'Runtime default · adaptive')
        defaults = save()
        assert 'cache_interval_multiplier' not in defaults and 'checkpoint_spacing_tokens' not in defaults

        # Advanced JSON is also the entry point for legacy, literal multipliers.
        open_model('qwen-chat')
        tab('advanced')
        legacy = {**defaults, 'cache_interval_multiplier': 16}
        raw.fill(json.dumps(legacy))
        tab('runtime')
        expect(spacing).to_have_value('4096')
        expect(multiplier).to_have_value('16')
        assert save() == legacy

        open_model('qwen-chat')
        spacing.fill('8192')
        tab('devices')
        picker = form.locator('[data-device-picker]')
        picker.locator('summary').click()
        picker.locator('[data-placement-mode]').select_option('single')
        picker.locator('[data-placement-primary]').select_option('CPU')
        picker.locator('[data-placement-apply]').click()
        tab('runtime')
        expect(spacing).to_have_value('8192')
        expect(multiplier).to_have_value('256')
        help_text('Checkpoint spacing (tokens)', '32 tokens per KV cache block on CPU')
        assert save()['checkpoint_spacing_tokens'] == 8192
        open_model('qwen-chat')
        expect(multiplier).to_have_value('256')
        expect(spacing).to_have_value('8192')
        mode.select_option('TRISHAPE')
        expect(prefix).to_have_value('true')
        tab('generation')
        expect(mtp).to_be_enabled()
        mtp.select_option('true')
        tab('runtime')
        expect(mode.locator('option[value="XATTENTION"]')).to_be_disabled()
        if mtp_cache:
            expect(prefix).to_be_enabled()
            expect(prefix).to_have_value('true')
            prefix.select_option('false')
            assert save()['enable_prefix_caching'] is False
            open_model('qwen-chat')
            expect(prefix).to_have_value('false')
            prefix.select_option('')
            assert 'enable_prefix_caching' not in save()
            open_model('qwen-chat')
            expect(prefix).to_have_value('')
            expect(prefix.locator('option:checked')).to_have_text('LazyRig default · Enabled')
            prefix.select_option('true')
        else:
            expect(prefix).to_be_disabled()
            expect(prefix).to_have_value('false')
            help_text('Reuse cached prompt prefixes', 'saved choice (Enabled)')
            expect(form.locator('[data-prefix-cache-status]')).to_contain_text('pauses prefix caching during MTP')
        assert save()['enable_prefix_caching'] is True
        open_model('qwen-chat')
        expect(prefix).to_be_enabled(enabled=mtp_cache)
        tab('generation')
        mtp.select_option('false')
        tab('runtime')
        expect(prefix).to_be_enabled()
        expect(prefix).to_have_value('true')
        expect(mode.locator('option[value="XATTENTION"]')).to_be_enabled()
        assert save()['enable_prefix_caching'] is True
        open_model('qwen-chat')
        for choice in ('false', ''):
            prefix.select_option(choice)
            tab('generation')
            mtp.select_option('true')
            mtp.select_option('false')
            tab('runtime')
            expect(prefix).to_have_value(choice)
        # The advanced editor can also expose a conflicting pair from an old registry.
        tab('generation')
        mtp.select_option('true')
        tab('advanced')
        scheduler = json.loads(raw.input_value())
        scheduler['sparse_attention_config'] = {'mode': 'XATTENTION'}
        raw.fill(json.dumps(scheduler))
        tab('generation')
        expect(mtp).to_be_enabled()
        expect(form.locator('[name="mtp_device"]')).to_be_disabled()
        help_text('MTP decoding', 'before saving')
        mtp.select_option('false')
        expect(mtp).to_be_disabled()
        tab('runtime')
        expect(mode).to_have_value('XATTENTION')
        assert save()['sparse_attention_config']['mode'] == 'XATTENTION'
        assert not errors, errors


def reopen_after_save(browser, width, hold_older):
    """A slow poll must not reopen the prior settings or restore them on the next save."""
    with tempfile.TemporaryDirectory() as temp, ExitStack() as stack:
        folder = Path(temp)
        cfg = fixture_config(folder)
        for ext in ('xml', 'bin'):
            (folder / 'export' / ('openvino_mtp_model.' + ext)).write_text('fixture')
        cfg['models'][0]['scheduler_config'] = dict(enable_prefix_caching=True, max_num_batched_tokens=2048)
        svc = Service(cfg)
        stack.callback(svc.close)
        svc.detected['mtp_prefix_caching_supported'] = False
        real = svc.state
        armed = threading.Event()
        entered = {active: threading.Event() for active in (False, True)}
        allow = {active: threading.Event() for active in (False, True)}

        def guarded(*args, **kwargs):
            # Delay only completed dashboard GET snapshots. Never modify their contents
            # or block the POST that saves and returns the canonical model settings.
            response = real(*args, **kwargs)
            if armed.is_set() and kwargs.get('summary'):
                before_write = response['models'][0].get('mtp', {}).get('enabled', False)
                if not before_write or hold_older:
                    entered[before_write].set()
                    if not allow[before_write].wait(8):
                        raise TimeoutError("Test failed to release dashboard response")
            return response

        svc.state = guarded
        http = stack.enter_context(ThreadingHTTPServer(('127.0.0.1', 0), handler(svc)))
        server = threading.Thread(target=http.serve_forever, daemon=True)
        server.start()
        stack.callback(server.join, 4)
        stack.callback(http.shutdown)
        page = browser.new_page(viewport={'width': width, 'height': 900}, service_workers='block')
        stack.callback(page.close)
        errors = []
        page.on('pageerror', lambda err: errors.append(str(err)))
        page.set_default_timeout(5000)
        page.goto(f'http://127.0.0.1:{http.server_port}')
        expect(page.locator('#connection')).to_have_text('Server online')
        form = page.locator('#model-form')
        selector = form.locator('[name=mtp_enabled]')
        reuse = form.locator('[name=runtime_enable_prefix_caching]')
        def intercepted(before_write):
            deadline = time.monotonic() + 3
            while not entered[before_write].is_set() and time.monotonic() < deadline:
                # Service Playwright's loopback route callbacks. Only the real HTTP
                # handler's event can advance the test to a pending response.
                page.wait_for_timeout(10)
            return entered[before_write].is_set()


        def open_model():
            page.locator('[data-edit="qwen-chat"].model-name').first.click()
            form.locator('#model-tab-generation').click()

        def save():
            with page.expect_response(lambda r: r.url.endswith('/api/settings') and r.request.method == 'POST') as ack:
                form.locator('[type=submit]').click()
            assert ack.value.ok
            expect(form).to_be_hidden()
            return ack.value.json()['models'][0]['mtp']['enabled']

        open_model()
        selector.select_option('true')
        assert save() is True
        page.wait_for_function('()=>!pendingRefresh && state.models[0].mtp.enabled===true')
        open_model()
        selector.select_option('false')
        expect(reuse).to_be_enabled()
        armed.set()
        try:
            if hold_older:
                page.evaluate('()=>{ void refresh(); }')
                assert intercepted(True), 'No snapshot from before the write'
            assert save() is False
            assert svc.model('qwen-chat')['mtp']['enabled'] is False
            allow[True].set()
            assert intercepted(False), 'No snapshot after the write'
            open_model()
            observed = dict(width=width, old_response_pending_at_save=hold_older, mtp_in_post=False,
                            reopened_mtp=selector.input_value() == 'true', prefix_disabled=reuse.is_disabled())
        finally:
            armed.clear()
            for event in allow.values():
                event.set()
        page.wait_for_function('()=>!pendingRefresh && state.models[0].mtp.enabled===false')
        observed['mtp_after_poll'] = selector.input_value() == 'true'
        form.locator('#model-tab-general').click()
        form.locator('[name=idle_timeout_seconds]').fill('177')
        observed['mtp_after_unrelated_edit'] = save()
        page.wait_for_function('()=>!pendingRefresh')
        assert svc.model('qwen-chat')['idle_timeout_seconds'] == 177
        assert observed['mtp_after_unrelated_edit'] == svc.model('qwen-chat')['mtp']['enabled']
        assert not errors and not svc.running and not svc.scheduler.resident
        for field in ('reopened_mtp', 'prefix_disabled', 'mtp_after_poll', 'mtp_after_unrelated_edit'):
            assert observed[field] is False, (field, observed)
        persisted = json.loads(svc.settings_path.read_text(encoding='utf-8'))
        saved = next(m for m in persisted['models'] if m['id'] == 'qwen-chat')
        assert saved['mtp']['enabled'] is False and saved['idle_timeout_seconds'] == 177
        # Release the service's data lock before checking the original launch config.
        stack.close()
        restored = Service(cfg)
        try:
            model = restored.model('qwen-chat')
            assert model['mtp']['enabled'] is False and model['idle_timeout_seconds'] == 177
            assert not restored.running and not restored.scheduler.resident
        finally:
            restored.close()


if __name__ == '__main__':
    with sync_playwright() as pw:
        browser = pw.chromium.launch(executable_path=os.environ.get('CHROMIUM_EXECUTABLE'))
        try:
            for width in (1440, 390):
                for mtp_cache in (False, True):
                    scenario(browser, width, mtp_cache)
                    print(f'PASS: sparse prefill, MTP cache support={mtp_cache}, saved settings ({width}px).', flush=True)
                for hold_older in (False, True):
                    reopen_after_save(browser, width, hold_older)
                    print(f'PASS: reopen, unrelated edit and restart, older poll={hold_older} ({width}px).', flush=True)
        finally:
            browser.close()
