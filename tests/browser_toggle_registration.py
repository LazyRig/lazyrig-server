"""Real dashboard and settings lifecycle. No weights, GPU or external service."""
import copy, tempfile, json, os, shutil
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch
from playwright.sync_api import expect, sync_playwright
from browser_model_presets import config, store, device
from browser_preset_labels import session, open_form, save
from lazyrig import long_context_dev as kv, model_presets
from browser_activity_signals import loaded
from test_experimental_profiles import fixture

common=['enabled','name','path','pipeline','context_limit','memory_gib','idle_timeout_seconds','device',
        'gen_max_tokens','gen_temperature','gen_top_p','gen_top_k','gen_min_p','gen_presence_penalty',
        'gen_repetition_penalty','gen_frequency_penalty','plugin_config','scheduler_config','template_context',
        'mtp_enabled','mtp_num_assistant_tokens','mtp_device','kv_ram_offload_banks']
def values(form):
    return form.evaluate("""(f,names)=>Object.fromEntries(names.map(k=>{
      const el=f.elements[k];
      if(!el)throw new Error('missing '+k);
      return [k,el.type==='checkbox'?el.checked:(el.tagName==='TEXTAREA'?JSON.parse(el.value):el.value)];
    }))""",common)

def kept(start,end):
    assert start==end,{k:(v,end[k]) for k,v in start.items() if v!=end[k]}
def editable(form):
    for selector in ('[name=pipeline]','#edit-path','[data-browse=edit-path]'):
        expect(form.locator(selector)).to_be_enabled()
    expect(form.locator('#edit-path')).to_be_editable()
def select_folder(page,form,path):
    form.locator('[data-browse=edit-path]').click()
    expect(page.locator('#folder-dialog')).to_be_visible()
    page.locator('#folder-path').fill(str(path))
    with page.expect_response(lambda r:'/api/folders?' in r.url) as resp:
        page.locator('#folder-go').click()
    assert resp.value.ok
    page.locator('#folder-select').click()
    expect(form.locator('#edit-path')).to_have_value(str(path))
def expect_payload(m,body,banks):
    expected={k:m[k] for k in ('name','context_limit','memory_gib','idle_timeout_seconds',
                       'generation','plugin_config','scheduler_config','template_context')}
    expected.update(enabled=m.get('enabled',True),model=m['id'],experimental_long_context=True,
                    experimental_device=m['device'],kv_ram_offload_banks=banks,kv_adaptive=True,
                    experimental_expert_percent=m['placement'].get('expert_offload_percent',0),
                    mtp={**m['mtp'],'device':m['mtp'].get('device','')})
    kept(expected,body)

def test_switch(cfg,browser,mid):
    with session(cfg,browser) as (page,saves,svc):
        page.set_default_timeout(3900)
        old=copy.deepcopy(svc.model(mid))
        form=open_form(page,mid,'general')
        menu=form.locator('#d10-preset')
        toggle=form.locator('#long-context-switch')
        custom=form.locator('#model-preset-custom')
        alert=page.get_by_role('alertdialog')
        expect(menu).to_be_enabled()
        expect(menu).to_have_value('stock')
        expect(custom).to_be_hidden()
        editable(form)
        start=values(form)
        assert start['gen_max_tokens']=='65536' and start['context_limit']=='131072'
        assert start['scheduler_config']['max_num_batched_tokens']==2048
        toggle.click()
        expect(toggle).to_be_checked()
        expect(menu).to_have_value('')
        expect(custom).to_be_visible()
        expect(menu).to_have_accessible_description('Custom')
        editable(form)
        kept(start,values(form))
        menu.focus()
        page.keyboard.press('Alt+ArrowDown')
        expect(form.locator('select:open')).to_be_visible()
        expect(menu.locator('option')).to_have_text(['128K context (default)','512K Manual', '512K Auto'])
        expect(menu.locator('option:checked')).to_have_count(0)
        page.keyboard.press('Escape')
        expect(menu).to_be_focused()
        kept(start,values(form))
        toggle.click()
        expect(menu).to_have_value('stock')
        kept(start,values(form))
        toggle.click()
        expect(alert).to_have_count(0)
        assert not saves
        save(page)
        expect_payload(old,saves[-1],int(start['kv_ram_offload_banks']))
        assert svc.model(mid)['scheduler_config']==old['scheduler_config']
        assert kv.handshake(svc.model(mid))['batch']==2048
        print('128K stock -> K/V-only Custom -> stock -> K/V. Full draft and exact envelope checked',flush=True)
    with session(cfg,browser) as (page,saves,svc):
        page.set_default_timeout(4200)
        form=open_form(page,mid,'general')
        menu=form.locator('#d10-preset')
        toggle=form.locator('#long-context-switch')
        expect(menu).to_be_enabled()
        expect(menu).to_have_value('')
        expect(form.locator('#model-preset-custom')).to_be_visible()
        kept(start,values(form))
        before=svc.settings_path.read_bytes()
        form.locator('[name=context_limit]').fill('100000')
        form.locator('[name=idle_timeout_seconds]').fill('355')
        form.locator('[name=name]').fill('Unsaved name')
        auto=form.get_by_role('switch',name='Automatic K/V placement',exact=True)
        expect(auto).to_be_checked()
        auto.uncheck()
        expect(auto).not_to_be_checked()
        expect(form.locator('#kv-ram-offload')).to_be_enabled()
        form.locator('#kv-ram-offload').focus()
        page.keyboard.press('ArrowRight')
        page.locator('#model-tab-generation').click()
        form.locator('[name=gen_temperature]').fill('0')
        form.locator('[name=gen_max_tokens]').fill('512')
        page.locator('#model-tab-runtime').click()
        form.locator('[name=runtime_max_num_batched_tokens]').fill('512')
        page.locator('#model-tab-devices').click()
        form.locator('#d11-expert-percent').fill('31')
        page.locator('#model-tab-advanced').click()
        form.locator('[name=template_context]').fill('{"enable_thinking":false}')
        page.locator('#model-tab-general').click()
        dirty=values(form)
        toggle.click()
        expect(toggle).not_to_be_checked()
        editable(form)
        kept(dirty,values(form))
        expect(form.locator('[data-device-caption]')).to_contain_text('Expert offload')
        toggle.click()
        kept(dirty,values(form))
        expect(auto).not_to_be_checked()
        expect(form.locator('#kv-ram-offload')).to_be_enabled()
        expect(form.locator('#d11-expert-percent')).to_have_value('31')
        expect(page.get_by_role('alertdialog')).to_have_count(0)
        menu.select_option('0')
        alert=page.get_by_role('alertdialog')
        expect(alert).to_be_visible()
        alert.locator('[data-recipe-cancel]').click()
        kept(dirty,values(form))
        expect(menu).to_be_focused()
        expect(menu).to_have_value('')
        assert not saves and svc.settings_path.read_bytes()==before
        page.locator('#close-editor').click()
        form=open_form(page,mid,'general')
        kept(start,values(form))
        toggle.click()
        save(page)
        assert svc.model(mid)['scheduler_config']==old['scheduler_config']
        assert svc.model(mid)['context_limit']==131072
        form=open_form(page,mid,'general')
        expect(menu).to_have_value('stock')
        kept(start,values(form))
        # Change a custom draft in stock, toggle on, then explicitly save.
        form.locator('[name=context_limit]').fill('100000')
        form.locator('[name=idle_timeout_seconds]').fill('215')
        page.locator('#model-tab-generation').click()
        form.locator('[name=gen_max_tokens]').fill('777')
        form.locator('[name=gen_temperature]').fill('0')
        page.locator('#model-tab-general').click()
        before=values(form)
        toggle.click()
        kept(before,values(form))
        save(page)
        expect_payload({**old,'context_limit':100000,'idle_timeout_seconds':215,'generation':{'max_tokens':777,'temperature':0}},
                       saves[-1],int(before['kv_ram_offload_banks']))
        print('restart, untouched custom values across tabs, Custom with cancel and outbound settings exact',flush=True)

def test_export(cfg,browser,mid,root):
    with session(cfg,browser,expected_inspection_failures=1) as (page,saves,svc):
        page.set_default_timeout(4900)
        form=open_form(page,mid,'general')
        menu=form.locator('#d10-preset')
        toggle=form.locator('#long-context-switch')
        menu.select_option('0')
        editable(form)
        save(page)
        form=open_form(page,mid,'general')
        editable(form)
        user=store(page,'Known 512K')
        assert 'path' not in user['values']
        assert user['values']['pipeline']=='vlm'
        prior=svc.settings_path.read_bytes()
        # Mismatching pipeline rejected on a detached copy before enrollment.
        scope=model_presets.summary(svc.config,svc.model(mid))['scope']
        edit=dict(scope=scope,path=str(root/'qwen4'),pipeline='llm')
        for bad,reason in ((edit,'uses VLM'),({**edit,'scope':'stale'},'Registration changed'),
                           ({**edit,'pipeline':'image'},'separate model')):
            try:svc.settings({'model':mid,kv.SWITCH:True,'registration_edit':bad})
            except ValueError as exc:assert reason in str(exc),exc
            else:raise AssertionError('incompatible export accepted')
        assert svc.settings_path.read_bytes()==prior
        form.locator('[name=pipeline]').select_option('llm')
        expect(form.locator('#export-inspection')).to_contain_text('uses VLM')
        with page.expect_response(lambda r:r.url.endswith('/api/settings')) as response:
            form.locator('[type=submit]').click()
        assert response.value.status==400 and 'uses VLM' in response.value.text(),response.value.text()
        expect(form.locator('#r4b-save-note')).to_contain_text('uses VLM')
        toggle.click()
        expect(form.locator('[name=pipeline]')).to_have_value('llm')
        editable(form)
        page.locator('#close-editor').click()
        form=open_form(page,mid,'general')
        initial=svc.settings_path.read_bytes()
        with patch.object(kv,'prepare_enrollment',wraps=kv.prepare_enrollment) as enroll, \
             patch.object(kv,'verify_export',wraps=kv.verify_export) as verify:
            select_folder(page,form,root/'alternate')
            expect(form.locator('#export-inspection')).to_contain_text('10 indexed K/V banks')
            expect(menu).to_have_value('')
            assert not enroll.called
            assert not (root/'alternate.adaptive.json').exists()
            form.locator('[data-save-preset]').click()
            expect(page.locator('dialog.model-preset-dialog')).to_have_count(0)
            assert svc.settings_path.read_bytes()==initial
            with loaded(svc,mid,None,'unavailable') as worker:
                save(page)
                assert not worker.alive and mid not in svc.scheduler.resident
            assert enroll.called and verify.called
            assert all(Path(call.args[0]['path']).name=='alternate' for call in enroll.call_args_list+verify.call_args_list)
            assert Path(saves[-1]['registration_edit']['path']).name=='alternate'
            assert 'path' not in saves[-1]
        assert kv.active(svc.model(mid)) and Path(svc.model(mid)['path']).name=='alternate'
        assert (root/'alternate.adaptive.json').is_file()
        assert model_presets.summary(svc.config,svc.model(mid))['count']==0
        assert svc.model(mid)[kv.PREFS]['owner']==[mid,str(root/'alternate')]
        form=open_form(page,mid,'general')
        expect(menu).to_be_enabled()
        expect(menu.locator('option')).to_have_count(3)
        select_folder(page,form,root/'qwen4')
        toggle.click()
        expect(toggle).not_to_be_checked()
        expect(form.locator('#edit-path')).to_have_value(str(root/'qwen4'))
        editable(form)
        save(page)
        assert not kv.active(svc.model(mid))
        assert Path(svc.model(mid)['path']).name=='qwen4'
        form=open_form(page,mid,'general')
        expect(menu.locator('option[value="'+user['id']+'"]')).to_have_count(1)
        print('pipeline rejection, editable path, Browse recheck, fresh proof, loaded worker drained, no reload, registration isolation',flush=True)

def run():
    with ExitStack() as stack:
        root=Path(stack.enter_context(tempfile.TemporaryDirectory())).resolve()
        cfg=config(root,stack)
        mid=cfg['models'][-1]['id']
        copydir=root/'alternate'
        shutil.copytree(root/'qwen4',copydir)
        layout=kv._registered_layout(root/'qwen4')
        raw=kv._registered_layout.side_effect
        kv._registered_layout.side_effect=lambda path,*a,**kw: (*layout[:-1],copydir) if Path(path)==copydir else raw(path,*a,**kw)
        kv._proof.side_effect=lambda path:root/(Path(path).name+'.json')
        for export in [copydir,root/'qwen4']:
            data=json.loads((export/'config.json').read_text())
            data['text_config']['max_position_embeddings']=1048576
            (export/'config.json').write_text(json.dumps(data))
            (export/'openvino_config.json').write_text('{"quantization_config":{"bits":4}}')
        browser=stack.enter_context(sync_playwright()).chromium.launch(executable_path=os.getenv('CHROMIUM_EXECUTABLE'))
        stack.callback(browser.close)
        test_switch(cfg,browser,mid)
        test_export(cfg,browser,mid,root)
if __name__=='__main__':run()
