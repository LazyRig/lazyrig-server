"""Inspect, register, save, reload and resolve request budgets on CPU-only fixtures."""
import copy,json,os,tempfile,contextlib
from pathlib import Path
from contextlib import ExitStack
from unittest.mock import patch
from playwright.sync_api import expect,sync_playwright
from browser_model_presets import config,store
from browser_preset_labels import session,open_form,save
from test_server_contract import fixture_export
from lazyrig import catalog,context,long_context_dev as kv,compat
from support import FixtureWorker

def build(root,name,token_limit,qwen=False,vision=True):
    path=root/name
    fixture_export(path)
    if vision:
        for ext in ['xml','bin']:
            (path/('openvino_model.'+ext)).rename(path/('openvino_language_model.'+ext))
            for role in ('vision','text'):
                (path/f'openvino_{role}_embeddings_model.{ext}').write_bytes(b'tiny fixture')
    stem='openvino_language_model' if vision else 'openvino_model'
    model_type='qwen3_8' if qwen else 'test'
    cfg={'model_type':model_type,'text_config':dict(max_position_embeddings=token_limit,
        num_key_value_heads=2,num_hidden_layers=2,layer_types=['full_attention']*2,head_dim=128)}
    (path/'config.json').write_text(json.dumps(cfg))
    def pair(i):
        return ''.join(f'<layer type="ReadValue"><data variable_id="past_key_values.{i}.{which}" variable_shape="-1,2,-1,128"/></layer>' for which in ('key','value'))+'<layer type="ScaledDotProductAttention"/>'
    (path/(stem+'.xml')).write_text('<net version="11"><layers>'+pair(0)+pair(1)+'</layers></net>')
    return path

def check_budget(svc,mid,cap,expected):
    model=svc.model(mid)
    assert model['context_limit']==cap and 'max_tokens' not in model['generation'],model['generation']
    assert context.output_token_budget(model,{})==expected
    assert context.output_token_budget(model,{'max_completion_tokens':123})==123
    assert context.output_token_budget(model,{'max_tokens':77})==77
    if kv.active(model):
        assert kv.handshake(model)['context_limit']==cap
        assert kv.handshake(model)['kv_family']=='dense'
        for wrong in (0,cap+1,None,True,2.5):
            clone=copy.deepcopy(model)
            clone['generation']['max_tokens']=wrong
            try:kv.validate_registration(clone)
            except ValueError:pass
            else:raise AssertionError(('invalid output budget accepted',wrong))

def boundary(svc,mid):
    model=svc.model(mid)
    assert model['context_limit']==65536
    body=dict(model=mid,messages=[dict(role='user',content='fixture')],auto_compact=False)
    def counted(count):
        return patch.object(svc.tokens,'encode',return_value=('x',[],count,'estimated-test',{'template_context':{},'template_notes':[]}))
    with counted(32768):
        proof=svc.inspect_context(body)
        assert proof['input_tokens']==32768 and proof['fits'] and proof['output_budget']==32768,proof
    with counted(65533):
        for request in (body,{**body,'max_tokens':4}):
            try:oversize=svc.inspect_context(request)
            except ValueError as exc:assert 'context' in str(exc).lower() or 'budget' in str(exc).lower(),exc
            else:assert oversize['fits'] is False,oversize
        info=svc.inspect_context({**body,'max_tokens':3})
        assert info['remaining_tokens']==3 and info['fits'] and info['output_budget']==3,info

def exercise_worker(page,svc,mid,budget):
    calls=[]
    def factory(*args):
        worker=FixtureWorker(*args)
        run=worker.run
        def observe(req,timeout,cancelled):
            if req['action']=='text':calls.append(copy.deepcopy(req))
            yield from run(req,timeout,cancelled)
        worker.run=observe
        return worker
    svc.scheduler.factory=factory
    try:
        for data,temp,tokens in [({},.7,budget),({'max_tokens':20,'temperature':0},0,20)]:
            body=dict(model=mid,messages=[dict(role='user',content='One short fixture message')],**data)
            result=page.evaluate("""async body=>{const res=await fetch('/v1/chat/completions',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)});return [res.status,await res.json()];}""",body)
            assert result[0]==200,result
            assert calls[-1]['temperature']==temp,calls[-1]['temperature']
            assert calls[-1]['max_tokens']==tokens,calls[-1]['max_tokens']
        assert len(calls)==2
    finally:
        if mid in svc.scheduler.resident:svc.scheduler.unload(mid,lambda *a,**kw:None)

def part(cfg,browser,export,mid,cap,expected,qwen):
    with session(cfg,browser) as (page,saves,svc):
        page.set_default_timeout(4200)
        body=dict(id=mid,device='GPU.1',path=str(export))
        report=svc.inspect_model_source(body)
        assert report['default_context_limit']==cap,report
        assert report['is_qwen38']==qwen
        if qwen:assert report['settings_defaults']['generation']['max_tokens']==expected
        svc.register(body)
        check_budget(svc,mid,cap,expected)
        assert not svc.model(mid)['generation']
        if qwen:
            boundary(svc,mid)
            exercise_worker(page,svc,mid,expected)
        page.reload()
        expect(page.locator('#connection')).to_have_text('Server online')
        form=open_form(page,mid,'general')
        menu=form.locator('#d10-preset')
        expect(menu.locator('option')).to_have_count(0)
        expect(form.locator('#model-preset-custom')).to_be_visible()
        toggle=form.locator('#long-context-switch')
        expect(toggle).not_to_be_checked()
        budget=form.locator('[name=gen_max_tokens]')
        expect(budget).to_have_value('')
        expect(budget).to_have_attribute('placeholder',str(expected))
        # Blank must remain inherited in a stock user snapshot as well.
        form.locator('[name=idle_timeout_seconds]').fill('101')
        stock=store(page,'Stock inherited')
        assert stock['values']['generation']=={}
        save(page)
        check_budget(svc,mid,cap,expected)
        form=open_form(page,mid,'general')
        expect(menu).to_have_value(stock['id'])
        toggle.click()
        expect(toggle).to_be_checked()
        expect(menu).to_have_value('')
        expect(form.locator('[name=context_limit]')).to_have_value(str(cap))
        expect(budget).to_have_value('')
        expect(budget).to_have_attribute('placeholder','Default · '+str(expected))
        expect(form.locator('[name=gen_temperature]')).to_have_attribute('placeholder','Default · 0.7')
        expect(form.locator('[name=gen_top_p]')).to_have_attribute('placeholder','Model / runtime default')
        assert not budget.evaluate('el=>el.required')
        # Force an invalid edit, then reset to inheritance.
        page.locator('#model-tab-generation').click()
        budget.fill('0')
        assert not budget.evaluate('el=>el.checkValidity()')
        budget.fill(str(cap+1))
        assert not budget.evaluate('el=>el.checkValidity()')
        budget.fill('')
        assert budget.evaluate('el=>el.checkValidity()')
        if qwen:
            expect(form.locator('#sampling-preset')).to_have_value('')
            # The fixture has embedding stubs but no verified vision grid or merger.
            expect(form.locator('.r4b-note').first).to_contain_text(
                'This export has no supported image input path with K/V offload. '
                'Turn it off for stock vision.')
            expect(form.locator('[name=mtp_enabled]')).to_be_disabled()
        else:
            assert 'images' not in form.locator('[data-settings-section=generation]').inner_text().lower()
        page.locator('#model-tab-general').click()
        form.locator('[name=idle_timeout_seconds]').fill('102')
        new=store(page,'GPU inherited')
        assert new['values']['generation']=={}
        assert not any(item['id'] in ('stock','0') for item in [stock,new])
        save(page)
        assert saves[-1]['generation']=={}
        assert kv.active(svc.model(mid))
        if qwen:
            assert not kv.supports_images(svc.model(mid))
        check_budget(svc,mid,cap,expected)
        if qwen:
            boundary(svc,mid)
            exercise_worker(page,svc,mid,expected)
        print(mid,cap,expected,'inherited and explicit request settings, both routes, no built-in recipes',flush=True)
    with session(cfg,browser) as (page,saves,svc):
        page.set_default_timeout(4200)
        form=open_form(page,mid,'general')
        menu=form.locator('#d10-preset')
        expect(menu).to_have_value(new['id'])
        expect(menu.locator('option')).to_have_text(['Stock inherited','GPU inherited'])
        expect(form.locator('[name=gen_max_tokens]')).to_have_value('')
        check_budget(svc,mid,cap,expected)
        menu.select_option(stock['id'])
        expect(form.locator('#long-context-switch')).not_to_be_checked()
        expect(form.locator('[name=gen_max_tokens]')).to_have_value('')
        menu.select_option(new['id'])
        expect(form.locator('#long-context-switch')).to_be_checked()
        expect(form.locator('[name=gen_max_tokens]')).to_have_value('')
        page.locator('#model-tab-generation').click()
        form.locator('[name=gen_temperature]').fill('0')
        form.locator('[name=gen_max_tokens]').fill('777')
        page.locator('#model-tab-general').click()
        form.locator('#long-context-switch').click()
        save(page)
        model=svc.model(mid)
        assert not kv.active(model)
        assert model['generation']==dict(max_tokens=777,temperature=0)
        assert context.output_token_budget(model,{})==777
        assert context.output_token_budget(model,{'max_tokens':333})==333
        print(mid,'dormant defaults, restart, explicit 0/777 preserved',flush=True)

def run():
    with ExitStack() as stack:
        root=Path(stack.enter_context(tempfile.TemporaryDirectory())).resolve()
        native=kv._registered_layout
        cfg=config(root,stack)
        cfg['models']=[]
        kv._registered_layout.side_effect=native
        kv._proof.side_effect=lambda path:root/(Path(path).name+'.json')
        q=build(root,'renamed',262144,True)
        g=build(root,'generic',262144,False,False)
        small=build(root,'tiny-context',16384,True)
        browser=stack.enter_context(sync_playwright()).chromium.launch(executable_path=os.getenv('CHROMIUM_EXECUTABLE'))
        stack.callback(browser.close)
        part(cfg,browser,q,'Qwen3.8-27B-int4-ov',65536,32768,True)
        part(cfg,browser,g,'plain',32768,8192,False)
        with session(cfg,browser) as (page,saves,svc):
            svc.register(dict(path=str(small),id='short',device='GPU.1'))
            check_budget(svc,'short',16384,8192)
            svc.register(dict(path=str(q),id='legacy',device='GPU.1',context_limit=32768,generation={'max_tokens':123,'temperature':0}))
            old=svc.model('legacy')
            assert old['context_limit']==32768 and old['generation']=={'max_tokens':123,'temperature':0}
            legacy=copy.deepcopy(old)
            legacy['inspection'].pop('is_qwen38')
            legacy['generation'].clear()
            assert context.output_token_budget(legacy,{})==16384
            assert legacy['context_limit']==32768
            assert not catalog._qwen38_config({'model_type':'qwen3'},Path('Qwen3-8B-int4-ov'))
            assert not catalog._qwen38_config({'model_type':'llama'},Path('Qwen3.8-27B-int4-ov'))
            assert catalog._qwen38_config({'model_type':'qwen3'},Path('Qwen3.8-27B-int4-ov'))
            # Some converted Qwen3.8 checkpoints identify the architecture as Qwen3.5.
            converted = {'architectures': ['Qwen3_5ForConditionalGeneration'],
                         'model_type': 'qwen3_5', 'text_config': {'model_type':'qwen3_5_text'}}
            assert catalog._qwen38_config(converted,Path('Qwen3.8-27B-int4-ov'))
            assert not catalog._qwen38_config(converted,Path('Qwen3.5-27B-int4-ov'))
            print('smaller declared context, legacy explicit limits, alias controls and family discrimination OK',flush=True)
if __name__=='__main__':run()
