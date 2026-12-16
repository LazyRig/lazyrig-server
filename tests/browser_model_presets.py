"""Loopback settings editor. Real persistence, no physical worker."""
import copy, json, os
from contextlib import ExitStack
from pathlib import Path
import tempfile
from unittest.mock import patch

from playwright.sync_api import sync_playwright, expect
from lazyrig import long_context_dev as kv, runtime_overlay, model_presets
from support import DEFAULT
from test_experimental_profiles import fixture
from test_server_contract import fixture_export
from test_image_edits import export_fixture
from test_image_settings import scheduler_file
from browser_preset_labels import session, open_form, save


def config(root, stack):
    export=root/'qwen4'
    export.mkdir()
    model,devices,layout=fixture(export)
    for stem in ('openvino_mtp_model','openvino_vision_embeddings_model','openvino_text_embeddings_model',
                 'openvino_tokenizer','openvino_detokenizer'):
        for ext in ('xml','bin'):
            (export/f'{stem}.{ext}').write_bytes(b'fixture')
    gpu=devices['devices'][0]
    gpu.update(total_memory_gib=23.334)
    devices['devices'].extend([dict(gpu,id='GPU.2',memory_adapter='adapter-B',budget_gib=23),
                               dict(gpu,id='GPU.0',memory_adapter='adapter-C',name='Intel Iris Xe',device_type='integrated')])
    model.update(inspection=dict(is_qwen4=True,weight_bits=4,declared_context_limit=1048576),
                 generation={'max_tokens':65536},context_limit=131072,memory_gib=22.5,
                 plugin_config={'KV_CACHE_PRECISION':'u4'},template_context={},
                 scheduler_config=dict(max_num_seqs=1,max_num_batched_tokens=2048,cache_size=0,
                                       dynamic_split_fuse=True,enable_prefix_caching=True))
    cfg=copy.deepcopy(DEFAULT)
    chat,image=cfg['models']
    fixture_export(root/'text')
    chat.update(id='other', name='Different text engine', device='GPU.1',path=str(root/'text'),
                generation={'temperature':.8,'max_tokens':128})
    pic=export_fixture(root/'image')
    scheduler_file(pic)
    for name in ('transformer','vae_decoder'):
        (pic/name).mkdir(exist_ok=True)
    image.update(path=str(pic), device='GPU.1',runtime_profile='qwen-image-21',
                 max_width=2752,max_height=2752,generation={'width':2048,'height':2048,'steps':40})
    cfg.update(devices, data_dir=str(root/'data'),models_dir=str(root),terminal_metrics=False)
    cfg['models'].append(model)
    def layout_for(path,*args,**kw):
        if Path(path)!=export:
            raise ValueError('Not a K/V fixture')
        return layout
    stack.enter_context(patch.object(kv,'_check_platform'))
    stack.enter_context(patch.object(kv,'_registered_layout',side_effect=layout_for))
    stack.enter_context(patch.object(kv,'_proof',return_value=root/'proof'))
    stack.enter_context(patch.object(runtime_overlay,'model_status',return_value={'status':'Unverified'}))
    return cfg

def assert_no_builtin_delete(form):
    expect(form.locator('[data-delete-preset]')).to_be_hidden()

def store(page,name,replace=None):
    page.locator('#model-form [data-save-preset]').click()
    modal=page.locator('dialog.model-preset-dialog:not([role=alertdialog])')
    expect(modal).to_be_visible()
    if replace:
        modal.locator('[name=destination]').select_option(replace)
    modal.locator('input').fill(name)
    with page.expect_response(lambda r:r.url.endswith('/api/model-presets') and r.request.post_data_json.get('action')=='save',timeout=8000) as resp:
        modal.locator('[data-recipe-ok]').click()
        if replace:
            alert=page.locator('dialog[role=alertdialog]')
            expect(alert.locator('[data-recipe-cancel]')).to_be_focused()
            alert.locator('[data-recipe-ok]').click()
    assert resp.value.ok,resp.value.text()
    expect(modal).to_have_count(0)
    item=next(p for p in resp.value.json()['presets'] if p['name']==name)
    expect(page.locator('#d10-preset')).to_have_value(item['id'])
    return item

def device(page,mid):
    return page.locator('tr').filter(has=page.locator(f'.model-name[data-edit="{mid}"]')).locator('[data-device-picker]')

def saved(page,mid):
    return page.locator(f'#model-form #d10-preset option[value="{mid}"]')

def run():
    with ExitStack() as stack:
        root=Path(stack.enter_context(tempfile.TemporaryDirectory())).resolve()
        cfg=config(root,stack)
        mid=cfg['models'][-1]['id']
        image=cfg['models'][1]['id']
        browser=stack.enter_context(sync_playwright()).chromium.launch(executable_path=os.getenv('CHROMIUM_EXECUTABLE'))
        stack.callback(browser.close)
        dialogs=[]
        def watch(page):
            page.on('dialog',lambda d:(dialogs.append(d.message),d.dismiss()))
            page.set_default_timeout(4800)
        # A real server with the ordinary dashboard and two eligible physical GPU fixtures.
        with session(cfg,browser) as (page,saves,svc):
            watch(page)
            expect(device(page,mid)).to_be_visible()
            form=open_form(page,mid,'general')
            preset=form.locator('#d10-preset')
            alert=page.locator('dialog[role=alertdialog]')
            expect(preset.locator('option')).to_have_text(['128K context (default)','512K context K/V Offload'])
            expect(preset).to_have_value('stock')
            assert_no_builtin_delete(form)
            for key in ('0','stock','0'):
                preset.select_option(key)
                expect(preset).to_have_value(key)
                expect(alert).to_have_count(0)
                expect(form.locator('#sampling-preset')).to_have_value('qwen4-thinking')
            assert not saves
            # A definition persists immediately even when the model edit is
            # cancelled. Remove the unused definition without applying it.
            unopened=store(page,'Spare')
            page.locator('#close-editor').click()
            form=open_form(page,mid,'general')
            expect(preset).to_have_value('stock')
            expect(saved(page,unopened['id'])).to_have_count(1)
            form.locator('[data-save-preset]').click()
            chooser=page.locator('dialog.model-preset-dialog:not([role=alertdialog])')
            expect(chooser.locator('[data-delete-saved]')).to_be_hidden()
            chooser.locator('[name=destination]').select_option(unopened['id'])
            chooser.locator('[data-delete-saved]').click()
            expect(alert).to_have_accessible_name('Delete preset?')
            alert.locator('[data-recipe-ok]').click()
            expect(chooser).to_have_count(0)
            expect(saved(page,unopened['id'])).to_have_count(0)
            assert not saves
            preset.select_option('0')
            expect(preset).to_have_value('0')
            # An overwritten edit prompts. Escape and explicit Cancel preserve it.
            initial=form.locator('[name=context_limit]')
            initial.fill('460000')
            expect(preset).to_have_value('')
            expect(form.locator('#model-preset-custom')).to_have_text('Custom')
            expect(form.locator('#model-preset-custom')).to_be_visible()
            expect(preset.locator('option[value=""]')).to_have_count(0)
            preset.click()
            page.keyboard.press('Escape')
            expect(preset).to_be_focused()
            expect(alert).to_have_count(0)
            for cancel in ('Escape','Cancel','Replace'):
                preset.select_option('stock')
                expect(alert).to_be_visible()
                expect(alert.locator('[data-recipe-cancel]')).to_be_focused()
                if cancel=='Escape':page.keyboard.press('Escape')
                elif cancel=='Cancel':page.keyboard.press('Enter')
                else:alert.locator('[data-recipe-ok]').click()
                expect(alert).to_have_count(0)
                expect(preset).to_be_focused()
                expect(initial).to_have_value('131072' if cancel=='Replace' else '460000')
            assert not saves
            preset.select_option('0')
            # Expert settings are independently saved under Devices.
            page.locator('#model-tab-devices').click()
            expert=form.locator('#d11-expert-percent')
            expect(expert).to_be_visible()
            expect(form.locator('.r4b-control #d11-expert-percent')).to_have_count(0)
            expert.fill('35')
            expect(preset).to_have_value('0')
            page.locator('#model-tab-general').click()
            form.locator('[name=name]').fill('New local title')
            preset.select_option('stock')
            expect(form.locator('[data-device-caption]')).to_contain_text('Expert offload')
            preset.select_option('0')
            expect(expert).to_have_value('35')
            expect(form.locator('[name=name]')).to_have_value('New local title')
            expect(form.locator('[name=runtime_enable_prefix_caching]')).to_have_value('true')
            expect(form.locator('[name=mtp_enabled]')).to_have_value('false')
            assert not dialogs
            save(page)
            assert svc.model(mid)['placement']['expert_offload_percent']==35
            picker=device(page,mid)
            expect(picker).to_be_visible()
            picker.locator('summary').click()
            expect(picker.locator('[data-placement-primary] option[value="GPU.0"]')).to_be_disabled()
            expect(picker.locator('[data-placement-note]')).to_contain_text('B60')
            picker.locator('[data-placement-primary]').select_option('GPU.2')
            with page.expect_response(lambda r:r.url.endswith('/api/settings')) as changed:
                picker.locator('[data-placement-apply]').click()
            assert changed.value.ok,changed.value.text()
            expect(picker.locator('summary')).to_contain_text('GPU.2')
            assert svc.model(mid)['device']=='GPU.2'
            assert svc.model(mid)['placement']==kv.experts.route('GPU.2',35)
            assert svc.model(mid)['memory_gib']==22.5 and svc.model(mid)[kv.SPLIT]==4
            print('picker: stock -> experimental + expert -> second B60, preserved bank count and reservation',flush=True)
            # Snapshot from all five tabs, no change to any applied model.
            form=open_form(page,mid,'devices')
            expect(form.locator('[name=device]')).to_have_value('GPU.2')
            form.locator('[name=memory_gib]').fill('22.75')
            page.locator('#model-tab-generation').click()
            form.locator('[name=gen_temperature]').fill('0')
            page.locator('#model-tab-advanced').click()
            form.locator('[name=template_context]').fill('{"enable_thinking": false}')
            form.locator('[name=plugin_config]').fill('{"KV_CACHE_PRECISION":"u4","INFERENCE_NUM_THREADS":4}')
            page.locator('#model-tab-runtime').click()
            form.locator('[name=runtime_max_num_batched_tokens]').fill('128')
            page.locator('#model-tab-general').click()
            form.locator('[name=idle_timeout_seconds]').fill('251')
            form.locator('[name=name]').fill('Deep default')
            old=copy.deepcopy(svc.config['models'])
            item=store(page,'Code + image')
            uid=item['id']
            assert svc.config['models']==old and len(saves)==2
            assert item['values']['experimental_expert_percent']==35
            assert item['values']['generation']['temperature']==0
            assert item['values']['plugin_config']['INFERENCE_NUM_THREADS']==4
            assert item['values']['scheduler_config']['max_num_batched_tokens']==128
            assert item['values']['experimental_device']=='GPU.2'
            assert str(root) not in json.dumps(item)
            preset.select_option('stock')
            expect(preset).to_have_value('stock')
            expect(alert).to_have_count(0)
            assert_no_builtin_delete(form)
            preset.select_option(uid)
            expect(preset).to_have_value(uid)
            expect(expert).to_have_value('35')
            expect(form.locator('[name=gen_temperature]')).to_have_value('0')
            form.locator('[name=idle_timeout_seconds]').fill('252')
            expect(preset).to_have_value('')
            form.locator('[name=idle_timeout_seconds]').fill('251')
            expect(preset).to_have_value(uid)
            form.locator('[name=idle_timeout_seconds]').fill('254')
            replacement=store(page,'Deep routine',uid)
            assert replacement['id']==uid and replacement['revision']==2
            save(page)
            expected=copy.deepcopy(svc.model(mid))
            assert expected['idle_timeout_seconds']==254
            assert expected['name']=='Deep default' and expected['generation']['temperature']==0
            assert kv.handshake(expected)['batch']==128
            assert expected['placement']==kv.experts.route('GPU.2',35)
            print('snapshot on all five tabs and explicit overwrite',flush=True)
        # Fresh service and browser context. Unrelated stock/image registrations have independent presets.
        with session(cfg,browser) as (page,saves,svc):
            watch(page)
            assert svc.model(mid)==expected
            form=open_form(page,mid,'general')
            preset=form.locator('#d10-preset')
            expect(preset).to_have_value(uid)
            expect(preset.locator('option:checked')).to_have_text('Deep routine')
            delete=form.locator('[data-delete-preset]')
            delete.click()
            page.keyboard.press('Escape')
            expect(preset).to_have_value(uid)
            delete.click()
            with page.expect_response(lambda r:r.url.endswith('/api/model-presets') and r.request.post_data_json['action']=='delete') as deleted:
                page.locator('dialog[role=alertdialog] [data-recipe-ok]').click()
            assert deleted.value.ok
            expect(preset).to_have_value('')
            assert_no_builtin_delete(form)
            assert svc.model(mid)==expected and not saves
            # Saved Custom (no current dirty edits) -> stock does not prompt.
            preset.select_option('stock')
            expect(preset).to_have_value('stock')
            save(page)
            assert not kv.active(svc.model(mid))
            expect(device(page,mid)).to_be_visible()
            print('restart, deletion, untouched current model, Custom -> stock',flush=True)
            records={}
            for alias in ('other',image):
                form=open_form(page,alias,'general')
                expect(form.locator('#d10-preset option')).to_have_count(0)
                form.locator('[name=name]').fill('Title '+alias)
                page.locator('#model-tab-generation').click()
                if alias==image:
                    form.locator('[name=gen_steps]').fill('37')
                else:
                    form.locator('[name=gen_temperature]').fill('0')
                page.locator('#model-tab-general').click()
                records[alias]=store(page,'Studio')
                assert 'path' not in records[alias]['values']
                save(page)
            assert records[image]['id']!=records['other']['id']
        with session(cfg,browser) as (page,saves,svc):
            watch(page)
            for alias,record in records.items():
                form=open_form(page,alias,'general')
                expect(form.locator('#d10-preset')).to_have_value(record['id'])
                expect(form.locator('#d10-preset option')).to_have_count(1)
                assert svc.model(alias)['name']=='Title '+alias
                page.locator('#close-editor').click()
            assert svc.model('other')['generation']['temperature']==0
            assert svc.model(image)['generation']['steps']==37
            form=open_form(page,mid,'general')
            expect(form.locator('#d10-preset')).to_have_value('stock')
            expect(form.locator('#d10-preset option')).to_have_count(2)
            assert not saves
        assert not dialogs
        print(json.dumps({'typed_saves':True,'image':True,'non_qwen_text':True,'experimental':True,
                 'fixture_devices':3,'restarts':2,'native_confirm':0,'model_loads':0}),flush=True)

if __name__=='__main__':
    run()
