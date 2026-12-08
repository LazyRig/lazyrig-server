
"""Exercise in-place Qwen4 default resets using the model settings dialog."""
import copy
import json
import os
from http.server import ThreadingHTTPServer
from pathlib import Path
import tempfile
import threading

from playwright.sync_api import expect, sync_playwright
from lazyrig.server import handler
from support import DEFAULT, Service, ngram_expert_fixture, packed_expert_graph
from test_server_contract import fixture_export


def main():
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        export = root / 'legacy-export'
        fixture_export(export)
        for ext in ('xml', 'bin'):
            (export / f'openvino_model.{ext}').unlink()
        packed_expert_graph(export, 'openvino_language_model', ngram=True)
        ngram_expert_fixture(export)
        (export / 'config.json').write_text(json.dumps({'model_type': 'qwen4_moe',
            'text_config': {'model_type': 'qwen4_moe_text', 'max_position_embeddings': 1048576}}), encoding='utf-8')
        (export / 'openvino_config.json').write_text('{"quantization_config":{"bits":8}}', encoding='utf-8')
        config = copy.deepcopy(DEFAULT)
        config.update(data_dir=str(root / 'data'), models_dir=str(root), terminal_metrics=False)
        config['devices'] = [{'id':'GPU.1','name':'Intel Arc Pro B60','device_type':'discrete',
            'total_memory_gib':23.33,'budget_gib':19.8,'policy':'budget','detected':True},
            {'id':'CPU','name':'CPU','device_type':'cpu','budget_gib':64,'policy':'budget','detected':True}]
        config['models'] = [dict(config['models'][0], id='older-custom-alias', name='Older model',
            path=str(export), pipeline='vlm', device='GPU.1', context_limit=65536, memory_gib=19.8,
            placement={'mode':'expert_offload','devices':['GPU.1'],'shared_memory':'budget','expert_offload_percent':60},
            plugin_config={'KV_CACHE_PRECISION':'u4','INFERENCE_PRECISION_HINT':'f16'},
            scheduler_config={'cache_size':5,'cache_interval_multiplier':1024,'max_num_batched_tokens':4096,'enable_prefix_caching':False},
            idle_timeout_seconds=120,
            generation={'max_tokens':8192,'temperature':0.5})]
        service = Service(config)
        http = ThreadingHTTPServer(('127.0.0.1', 0), handler(service))
        threading.Thread(target=http.serve_forever, daemon=True).start()
        try:
            with sync_playwright() as pw:
                browser = pw.chromium.launch(executable_path=os.environ.get('CHROMIUM_EXECUTABLE'))
                for width in (1440,390):
                    page = browser.new_page(viewport={'width':width,'height':1000})
                    errors = []
                    page.on('pageerror', lambda error: errors.append(str(error)))
                    page.goto(f'http://127.0.0.1:{http.server_port}/#models')
                    expect(page.locator('#connection')).to_have_text('Server online')
                    page.locator('[data-edit="older-custom-alias"]').first.click()
                    form = page.locator('#model-form')
                    context = form.locator('[name="context_limit"]')
                    expect(context).to_have_attribute('placeholder','131072')
                    if width == 1440:
                        expect(context).to_have_value('65536')
                        context.fill('')
                        form.locator('[name="idle_timeout_seconds"]').fill('')
                        page.locator('[data-settings-tab="generation"]').click()
                        output = form.locator('[name="gen_max_tokens"]')
                        expect(output).to_have_attribute('placeholder','32768')
                        expect(form.locator('[data-reset-field="gen_max_tokens"]')).to_have_count(0)
                        output.fill('')
                        expect(output).to_have_value('')
                        page.locator('[data-settings-tab="runtime"]').click()
                        batch = form.locator('[name="runtime_max_num_batched_tokens"]')
                        expect(batch).to_have_attribute('placeholder','LazyRig default · 2048')
                        form.locator('[data-reset-field="runtime_KV_CACHE_PRECISION"]').click()
                        expect(form.locator('[data-reset-field="runtime_cache_size"]')).to_have_count(0)
                        cache = form.locator('[name="runtime_cache_size"]')
                        expect(cache).to_have_value('5')
                        expect(cache).to_have_attribute('placeholder','Dynamic (runtime default)')
                        cache.fill('')
                        with page.expect_response(lambda r:r.url.endswith('/api/settings') and r.request.method=='POST') as save:
                            form.locator('[type="submit"]').click()
                        assert save.value.ok,save.value.text()
                        model = service.model('older-custom-alias')
                        assert (model['context_limit'], model['generation']['max_tokens'])==(131072,32768),model
                        assert model['generation']['temperature']==.5
                        assert model['idle_timeout_seconds']==0
                        assert model['plugin_config']=={'KV_CACHE_PRECISION':'u8','INFERENCE_PRECISION_HINT':'f16'}
                        assert model['scheduler_config']=={'cache_size':0,'cache_interval_multiplier':1024,'max_num_batched_tokens':4096,'enable_prefix_caching':False}
                    else:
                        expect(context).to_have_value('131072')
                        page.locator('[data-settings-tab="runtime"]').click()
                        expect(form.locator('[data-model-reset]')).to_have_count(0)
                        assert form.evaluate('(f) => f.scrollWidth <= f.clientWidth')
                        expect(form.locator('[data-reset-field="runtime_max_num_batched_tokens"]')).to_have_count(0)
                        form.locator('[name="runtime_max_num_batched_tokens"]').fill('')
                        expect(form.locator('[name="runtime_max_num_batched_tokens"]')).to_have_value('')
                        form.locator('[data-qwen4-runtime-defaults]').click()
                        with page.expect_response(lambda r:r.url.endswith('/api/settings') and r.request.method=='POST') as save:
                            form.locator('[type="submit"]').click()
                        assert save.value.ok,save.value.text()
                        model = service.model('older-custom-alias')
                        assert model['scheduler_config']=={'cache_size':0,'max_num_batched_tokens':2048,
                            'max_num_seqs':1,'dynamic_split_fuse':True,'enable_prefix_caching':True}
                        assert model['placement']['expert_offload_percent']==60
                        page.locator('[data-edit="older-custom-alias"]').first.click()
                        page.locator('[data-settings-tab="devices"]').click()
                        expert = form.locator('[data-expert-percent]')
                        expect(expert).to_have_attribute('placeholder','50')
                        expect(expert).to_have_value('60')
                        form.locator('[data-device-picker] > summary').click()
                        expect(form.locator('[data-reset-field="expert-offload-percent"]')).to_have_count(0)
                        expert.fill('')
                        expert.press('Tab')
                        form.locator('[data-placement-apply]').click()
                        with page.expect_response(lambda r:r.url.endswith('/api/settings') and r.request.method=='POST') as save:
                            form.locator('[type="submit"]').click()
                        assert save.value.ok,save.value.text()
                        assert service.model('older-custom-alias')['placement']['expert_offload_percent']==50
                        page.locator('[data-edit="older-custom-alias"]').first.click()
                        page.locator('[data-settings-tab="advanced"]').click()
                        reset = form.locator('[data-reset-field="plugin_config"]')
                        reset.focus()
                        page.keyboard.press('Enter')
                        expect(form.locator('[name="plugin_config"]')).to_have_value('{}')
                        page.locator('[data-settings-tab="runtime"]').click()
                        assert form.evaluate('(f) => f.scrollWidth <= f.clientWidth')
                    assert not errors,errors
                    page.close()
                    print(f'{width}px: Qwen4 current defaults verified in the existing model editor')
                browser.close()
        finally:
            http.shutdown()
            http.server_close()
            service.close()


if __name__ == '__main__':
    main()
