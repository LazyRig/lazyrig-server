"""Single-sequence private allocator. Real app routing; no GPU driver is called."""
import copy, json, os, tempfile
from contextlib import ExitStack
from types import SimpleNamespace as NS
from pathlib import Path
from unittest.mock import patch
from playwright.sync_api import expect,sync_playwright
from browser_model_presets import config,store
from browser_preset_labels import session,open_form,save
from lazyrig import long_context_dev as kv,runtime_settings as rt,device_info as di

class Schedule:
    max_num_seqs=256
    cache_size=0
    max_num_batched_tokens=256
    enable_prefix_caching=False
    dynamic_split_fuse=True
    use_cache_eviction=False
    use_sparse_attention=False
    cache_interval_multiplier=2048

def check_runtime(model):
    # Provide a fake binding surface. Both public and K/V property conversion
    # are implemented by the app, including the MTP sub-config.
    release=kv.pair.current()
    gpu=release['custom_versions']['gpu']
    core=NS(available_devices=['GPU.1','CPU'],get_versions=lambda d:{'GPU':NS(build_number=gpu)},
            get_property=lambda d,k:{'FULL_DEVICE_NAME':'Intel Arc B60','DEVICE_TYPE':'DISCRETE'}.get(k,1))
    ov=NS(get_version=lambda:release['base_versions']['openvino'],Core=lambda:core,
          properties=NS(streams=NS(Num=int)))
    gen=NS(__version__=release['custom_versions']['genai'],SchedulerConfig=Schedule,
           draft_model=lambda *a,**kw:kw['scheduler_config'])
    if not kv.active(model):
        props=rt.pipeline_properties(gen,model)
        assert props['scheduler_config'].max_num_seqs==3
        return
    with tempfile.TemporaryDirectory() as tmp,patch.object(kv,'active_bundle',return_value=Path(tmp).resolve()),\
         patch.object(kv.pair,'current',return_value=release),patch.object(kv,'_loaded_path',side_effect=lambda name:kv.active_bundle()/'profiles'/kv.PROFILE/name),\
         patch.object(di,'_remote_kv_candidate',return_value=True):
        (Path(tmp)/'profiles'/kv.PROFILE).mkdir(parents=True)
        # The scheduler injects the selected physical budget only into the worker copy.
        target={'id':'GPU.1','device_type':'discrete','budget_gib':22.5}
        worker=kv.live_kv.launch_model(model,target)
        props,device,_=kv.pipeline_setup(kv.PROFILE,gen,ov,worker)
        placement=props['MODEL_PROPERTIES']['language_model'][kv.PRIVATE_KV_PLACEMENT]
        assert placement.startswith('live1:') == kv.live_kv.active(model)
        assert device=='GPU.1'
        assert props['scheduler_config'].max_num_seqs==1
        if model['mtp']['enabled']:assert props['draft_model'].max_num_seqs==1

def verify(form,page,kv_on):
    page.locator('#model-tab-runtime').click()
    field=form.locator('[name=runtime_max_num_seqs]')
    expect(field).to_have_value('1' if kv_on else '3')
    if kv_on:
        expect(field).to_be_disabled()
        expect(form.locator('#kv-sequence-limit')).to_be_visible()
        expect(form.locator('#kv-sequence-limit')).to_have_text('1 required by K/V offload')
    else:expect(field).to_be_editable()
    page.locator('#model-tab-advanced').click()
    assert json.loads(form.locator('[name=scheduler_config]').input_value())['max_num_seqs']==(1 if kv_on else 3)
    page.locator('#model-tab-general').click()

def run():
    with ExitStack() as stack:
        root=Path(stack.enter_context(tempfile.TemporaryDirectory())).resolve()
        cfg=config(root,stack)
        mid=cfg['models'][-1]['id']
        cfg['models'][-1]['scheduler_config']['max_num_seqs']=3
        browser=stack.enter_context(sync_playwright()).chromium.launch(executable_path=os.getenv('CHROMIUM_EXECUTABLE'))
        stack.callback(browser.close)
        for family in ['dense','indexed','trusted_indexed']:
            for n in (None,False,0,-1,3.5,'2'):
                try:kv._runtime_tuning({'scheduler_config':{'max_num_seqs':n}},family)
                except ValueError:pass
                else:raise AssertionError('Invalid sequence count admitted')
            for n in (1,2,3):
                assert kv._runtime_tuning({'scheduler_config':{'max_num_seqs':n}},family)[1]['max_num_seqs']==1
        with session(cfg,browser) as (page,saves,svc):
            page.set_default_timeout(4200)
            check_runtime(svc.model(mid))
            form=open_form(page,mid,'general')
            menu=form.locator('#d10-preset')
            toggle=form.locator('#long-context-switch')
            verify(form,page,False)
            expect(menu).to_have_value('')
            toggle.click()
            verify(form,page,True)
            item=store(page,'One active request')
            assert item['values']['scheduler_config']['max_num_seqs']==1
            toggle.click()
            verify(form,page,False)
            menu.select_option(item['id'])
            verify(form,page,True)
            save(page)
            assert saves[-1]['scheduler_config']['max_num_seqs']==1
            assert svc.model(mid)[kv.PREFS]['stock']['scheduler_config']['max_num_seqs']==3
            check_runtime(svc.model(mid))
            # API cannot raise the effective limit. No changes to the stock preference.
            body=copy.deepcopy(saves[-1])
            body['scheduler_config']['max_num_seqs']=5
            result=svc.settings(body)
            model=svc.model(mid)
            assert model['scheduler_config']['max_num_seqs']==1
            assert model[kv.PREFS]['stock']['scheduler_config']['max_num_seqs']==3
            check_runtime(model)
            draft=copy.deepcopy(model)
            draft['scheduler_config']['enable_prefix_caching']=False
            draft['mtp']={'enabled':True,'num_assistant_tokens':2}
            assert kv.live_kv.active(draft)
            try:check_runtime(draft)
            except ValueError as e:assert 'manual' in str(e).lower() and 'MTP' in str(e),e
            else:raise AssertionError('A second draft cache cannot use the single-owner transaction')
            draft[kv.ADAPTIVE]=False
            check_runtime(draft)
            draft['scheduler_config']['enable_prefix_caching']=True
            try:check_runtime(draft)
            except ValueError as e:assert 'MTP off' in str(e),e
            else:raise AssertionError('MTP plus reuse slipped through')
        with session(cfg,browser) as (page,saves,svc):
            form=open_form(page,mid,'general')
            expect(form.locator('#d10-preset')).to_have_value(item['id'])
            verify(form,page,True)
            form.locator('#long-context-switch').click()
            verify(form,page,False)
            save(page)
            assert not kv.active(svc.model(mid))
            assert svc.model(mid)['scheduler_config']['max_num_seqs']==3
            check_runtime(svc.model(mid))
            print('Stock 3 -> K/V 1 -> stock 3 persisted, named, direct API, restart; generic and indexed one target and MTP draft 1',flush=True)
if __name__=='__main__':run()
