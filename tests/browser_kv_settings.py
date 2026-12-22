"""Real dashboard and Save path, with a synthetic architecture and no model load."""
import copy
from contextlib import ExitStack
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
from support import DEFAULT, Service
from test_experimental_profiles import fixture


def run(width):
    with ExitStack() as stack:
        root = Path(stack.enter_context(tempfile.TemporaryDirectory())).resolve()
        export = root / 'export'
        export.mkdir()
        model, device_config, layout = fixture(export)
        model['inspection'] = dict(is_qwen4=True, weight_bits=4, declared_context_limit=1048576,
                                   pipeline='vlm', path=str(export))
        for stem in ('openvino_mtp_model', 'openvino_vision_embeddings_model', 'openvino_text_embeddings_model',
                     'openvino_tokenizer', 'openvino_detokenizer'):
            for ext in ('xml', 'bin'):
                (export / f'{stem}.{ext}').write_bytes(b'fixture')
        data = root / 'data'
        cfg = copy.deepcopy(DEFAULT)
        cfg.update(device_config, data_dir=str(data), models_dir=str(root), models=[model], terminal_metrics=False)
        cfg['devices'][0].update(budget_gib=19.8, total_memory_gib=23.334)
        # Stand in for model identity and platform discovery only. Exercise
        # enrollment, the saved file, scheduler options and both profile edits.
        stack.enter_context(patch.object(kv, '_check_platform'))
        stack.enter_context(patch.object(kv, '_registered_layout', return_value=layout))
        stack.enter_context(patch.object(kv, '_proof', return_value=root / 'verified.json'))
        stack.enter_context(patch.object(runtime_overlay, 'model_status', return_value={
            'status': 'Unverified', 'message': 'Synthetic local fixture'}))
        service = Service(cfg)
        stack.callback(service.close)
        old = kv._settings(service.config['models'][0])
        http = stack.enter_context(ThreadingHTTPServer(('127.0.0.1', 0), handler(service)))
        thread = threading.Thread(target=http.serve_forever, daemon=True)
        thread.start()
        stack.callback(thread.join, 5)
        stack.callback(http.shutdown)
        browser = stack.enter_context(sync_playwright()).chromium.launch(
            executable_path=os.environ.get('CHROMIUM_EXECUTABLE'))
        stack.callback(browser.close)
        page = browser.new_page(viewport={'width': width, 'height': 960})
        errors, requests = [], []
        page.on('pageerror', lambda error: errors.append(str(error)))
        page.on('console', lambda msg: errors.append(msg.text) if msg.type == 'error' and 'Content Security Policy' in msg.text else None)
        page.on('request', lambda req: requests.append(req.url) if req.method == 'POST' else None)
        page.goto(f'http://127.0.0.1:{http.server_port}/#models')
        expect(page.locator('#connection')).to_have_text('Server online')

        def edit():
            page.locator('[data-edit="fixture-name"]').first.click()
            expect(page.locator('#model-form')).to_be_visible()
            return page.locator('#long-context-switch')

        def save():
            with page.expect_response(lambda r: r.url.endswith('/api/settings') and r.request.method == 'POST') as resp:
                page.locator('#model-form button[type=submit]').click()
            assert resp.value.ok, resp.value.text()
            expect(page.locator('#model-form')).to_be_hidden()
            saved = json.loads((data / 'settings.json').read_text())
            assert not service.scheduler.resident and not service.running
            assert saved['devices'][0]['budget_gib'] == 19.8
            return saved['models'][0]

        toggle = edit()
        expect(toggle).not_to_be_checked()
        expect(toggle).to_have_accessible_name('K/V offload (Experimental)')
        toggle.check()
        expect(page.get_by_role('switch', name='Automatic K/V placement')).to_be_checked()
        expect(page.locator('#kv-ram-offload')).to_be_hidden()
        page.get_by_role('switch', name='Automatic K/V placement').uncheck()
        expect(page.locator('#kv-ram-offload')).to_be_visible()
        expect(page.locator('#d11-compatibility')).to_contain_text('Unverified')
        form = page.locator('#model-form')
        menu = form.locator('#d10-preset')
        slider = form.locator('[name=kv_ram_offload_banks]')
        context = form.locator('[name=context_limit]')
        mtp = form.locator('[name=mtp_enabled]')
        draft_tokens = form.locator('[name=mtp_num_assistant_tokens]')
        prefix = form.locator('[name=runtime_enable_prefix_caching]')

        labels = ['128K context (default)', '512K Manual', '512K Auto']
        expect(form.locator('#d10-preset-note')).to_have_count(0)
        expect(form.locator('#d11-compatibility')).to_be_visible()

        def check_menu(expected=''):
            expect(menu.locator('option')).to_have_text(labels)
            expect(menu.locator('option:not([value=""])')).to_have_count(3)
            expect(menu).to_have_value(expected)

        def tab(name):
            model_section(page, name)

        def check_picker(container, fixed):
            picker = container.locator('[data-device-picker]')
            summary = picker.locator('summary')
            summary.click()
            mode = picker.locator('[data-placement-mode]')
            readout = picker.locator('[data-placement-fixed]')
            if fixed:
                expect(mode).to_have_count(0)
                expect(readout).to_contain_text('Single device')
                expect(readout).to_contain_text('turn off K/V offload')
                expect(readout).to_contain_text('General')
            else:
                expect(readout).to_have_count(0)
                expect(mode).to_be_enabled()
                # The stock recipe preserves the independently chosen expert
                # setting. Only a plain stock route allows a CPU as primary.
                expect(mode).to_have_value('expert_offload')
                mode.click()
                if page.evaluate("CSS.supports('appearance', 'base-select')"):
                    assert mode.evaluate("el => el.matches(':open')")
                    mode.locator('option[value=single]').click()
                else:
                    page.keyboard.press('Home')
                    page.keyboard.press('ArrowDown')
                    page.keyboard.press('Enter')
                expect(mode).to_have_value('single')
            primary = picker.locator('[data-placement-primary]')
            expect(primary).to_be_enabled()
            expect(primary.locator('option[value="CPU"]')).to_have_count(0 if fixed else 1)
            picker.locator('[data-placement-cancel]').click()
            expect(summary).to_be_focused()

        row = page.locator('[data-model-row="fixture-name"]')
        tab('devices')
        check_picker(form, True)
        tab('general')

        def check_profile(limit, banks, reuse, draft):
            expect(page.locator('#d10-bank-value')).to_contain_text(f'{banks} of 10')
            assert slider.evaluate('(s) => getComputedStyle(s).getPropertyValue("--bank-share")') == f'{banks * 10}%'
            expect(page.locator('#d11-budget-note')).to_be_visible()
            warning = page.locator('#d11-budget-note').inner_text()
            assert 'at least 22.5 GiB on GPU.1' in warning, warning
            expect(page.locator('#d11-allocation')).to_contain_text('scheduler 22.5 GiB / 19.8 GiB budget')
            saved = save()
            assert saved[kv.PREFS]['stock'] == old
            assert saved['context_limit'] == limit and saved['memory_gib'] == 22.5
            assert saved['generation'] == {'max_tokens': 131072, 'temperature': .7}
            assert saved['template_context']['enable_thinking'] is False
            assert saved[kv.ADAPTIVE] is False
            effective = kv.handshake(saved)
            assert (effective['kv_precision'], effective['batch'], effective['kv_ram_offload_banks'],
                    effective['prefix_caching'], effective['mtp_draft_tokens']) == ('u4', 256, banks, reuse, draft)
        check_menu()
        menu.select_option('0')
        expect(prefix).to_have_value('true')
        expect(mtp).to_have_value('false')
        check_profile(524288, 5, True, 0)
        check_picker(row, True)
        expect(edit()).to_be_checked()
        check_menu('0')
        # Editing any owned field makes the form custom. Reversing it recognizes
        # the recipe again without filling anything, including adjacent fields.
        display = form.locator('[name=name]')
        display.fill('Unrelated edit')
        check_menu('0')
        context.fill('500000')
        check_menu()
        context.fill('524288')
        check_menu('0')
        tab('runtime')
        prefix.select_option('false')
        check_menu()
        prefix.select_option('true')
        check_menu('0')
        tab('general')
        expect(display).to_have_value('Unrelated edit')
        # Set the earlier MTP combination through the regular editable controls.
        context.fill('393216')
        slider.press('ArrowLeft')
        expect(slider).to_have_value('4')
        slider.press('ArrowLeft')
        tab('runtime')
        prefix.select_option('false')
        tab('generation')
        mtp.select_option('true')
        draft_tokens.fill('3')
        tab('general')
        check_menu()
        check_profile(393216, 3, False, 3)
        page.reload()
        expect(page.locator('#connection')).to_have_text('Server online')
        expect(edit()).to_be_checked()
        check_menu()
        expect(context).to_have_value('393216')
        expect(slider).to_have_value('3')
        expect(prefix).to_have_value('false')
        expect(mtp).to_have_value('true')
        expect(draft_tokens).to_have_value('3')
        menu.select_option('0')
        expect(prefix).to_have_value('true')
        expect(mtp).to_have_value('false')
        slider.press('ArrowLeft')
        expect(slider).to_have_value('4')
        slider.press('ArrowLeft')
        expect(slider).to_have_value('3')
        expect(page.locator('#d10-preset')).to_have_value('')
        tab('devices')
        page.locator('#d11-expert-percent').fill('40')
        tab('general')
        saved = save()
        assert saved[kv.SPLIT] == 3 and saved['placement']['expert_offload_percent'] == 40
        edit().uncheck()
        restored = save()
        # The switch no longer substitutes hidden stock preferences for
        # settings visible in the editor. The explicit stock recipe still exists.
        assert not kv.active(restored)
        assert restored['context_limit']==saved['context_limit']==524288
        assert restored['placement']==saved['placement']
        assert restored['generation']==saved['generation']
        assert restored['scheduler_config'].get('max_num_seqs')==old['scheduler_config'].get('max_num_seqs')
        old=kv._settings(restored)
        edit().check()
        expect(slider).to_have_value('3')
        expect(page.locator('#d11-expert-percent')).to_have_value('40')
        # Opening and choosing a mode-changing preset only stages an edit.
        page.locator('#close-editor').click()
        edit()
        check_menu()
        before = (data / 'settings.json').read_bytes()
        menu.select_option('0')
        expect(toggle).to_be_checked()
        check_menu('0')
        assert (data / 'settings.json').read_bytes() == before
        check_profile(524288, 5, True, 0)
        page.reload()
        expect(page.locator('#connection')).to_have_text('Server online')
        expect(edit()).to_be_checked()
        check_menu('0')
        before = (data / 'settings.json').read_bytes()
        menu.select_option('stock')
        expect(toggle).not_to_be_checked()
        check_menu('stock')
        expect(context).to_have_value('131072')
        expect(prefix).to_have_value('true')
        expect(mtp).to_have_value('false')
        expect(form.locator('[name=gen_max_tokens]')).to_have_value('65536')
        assert (data / 'settings.json').read_bytes() == before
        tab('generation')
        sampling = form.locator('#sampling-preset')
        sampling.select_option('qwen4-thinking')
        expect(sampling).to_have_value('qwen4-thinking')
        check_menu('stock')
        top = form.locator('[name=gen_top_p]')
        top.fill('0.87')
        expect(sampling).to_have_value('')
        check_menu('stock')
        top.fill('.950')
        expect(sampling).to_have_value('qwen4-thinking')
        tab('general')
        display.fill('Friendly name')
        check_menu('stock')
        stock = save()
        assert not kv.active(stock)
        assert stock['name'] == 'Friendly name'
        assert stock['context_limit'] == 131072 and stock['generation']['max_tokens'] == 65536
        assert stock['plugin_config'] == {'KV_CACHE_PRECISION': 'u4'}
        assert stock['scheduler_config'] == dict(max_num_batched_tokens=2048, max_num_seqs=1,
                                                  enable_prefix_caching=True, dynamic_split_fuse=True, cache_size=0)
        assert not stock['mtp']['enabled'] and stock['memory_gib'] == 19.8
        check_picker(row, False)
        assert not edit().is_checked()
        tab('devices')
        check_picker(form, False)
        tab('general')
        check_menu('stock')
        expect(sampling).to_have_value('qwen4-thinking')
        before = (data / 'settings.json').read_bytes()
        # Changing a template field affects sampling, never context.
        template = form.locator('[name=template_context]')
        for value, expected in (({'enable_thinking': False}, ''), ({'enable_thinking': True, 'detail': 2}, 'qwen4-thinking'),
                                ({'reasoning_effort': 'none'}, ''), ({'enable_thinking': True}, 'qwen4-thinking')):
            template.evaluate('(t,s)=>{t.value=s;t.dispatchEvent(new Event("input",{bubbles:true}))}', json.dumps(value))
            expect(sampling).to_have_value(expected)
            check_menu('stock')
        assert (data / 'settings.json').read_bytes() == before

        # Unqualified runtime: changing only primary cache storage must not
        # set the inference precision hint or mark the model qualified.
        page.reload()
        expect(page.locator('#connection')).to_have_text('Server online')
        expect(edit()).not_to_be_checked()
        menu.select_option('0')
        tab('runtime')
        precision = form.locator('[name=runtime_KV_CACHE_PRECISION]')
        hint = form.locator('[name=runtime_INFERENCE_PRECISION_HINT]')
        expect(precision).to_have_value('u4')
        for code in ('u4', 'u8', 'f16', 'bf16'):
            expect(precision.locator(f'option[value="{code}"]')).to_be_enabled()
        expect(precision.locator('option[value="f32"]')).to_be_disabled()
        precision.select_option('bf16')
        expect(hint).to_have_value('')
        check_menu()
        saved = save()
        assert saved['plugin_config'] == {'KV_CACHE_PRECISION': 'bf16'}
        assert kv.handshake(saved)['kv_native_placement'].endswith(':bf16:5')
        page.reload()
        expect(page.locator('#connection')).to_have_text('Server online')
        expect(edit()).to_be_checked()
        tab('runtime')
        expect(precision).to_have_value('bf16')
        expect(hint).to_have_value('')
        expect(page.locator('#d11-compatibility')).to_contain_text('Unverified')
        assert not any(url.endswith('/load') for url in requests)
        assert not errors, errors
        print(json.dumps({'width': width, 'settings_saved': 7, 'bf16_reopened': True, 'automatic_loads': 0,
                          'named_presets': labels, 'stock_128': True, 'sampling_matching': True, 'custom_mtp_reopened': True,
                          'stock_restored': True, 'retained_budget': 19.8}))


if __name__ == '__main__':
    for size in (1440, 390):
        run(size)
