"""Focused dashboard contract, in-process worker-owned signal fixtures only."""
import json, multiprocessing as mp, os, tempfile
from contextlib import ExitStack, contextmanager
from pathlib import Path
from playwright.sync_api import expect,sync_playwright
from browser_model_presets import config, store, device
from browser_preset_labels import session,open_form,save
from test_model_presets import graph
from lazyrig import native_activity as live, placement, long_context_dev as kv
from support import FixtureWorker

@contextmanager
def loaded(service,mid,view,status):
    model=service.model(mid)
    w=FixtureWorker(None,model,0,None)
    w.activity_view=view
    w.activity_status=status
    sch=service.scheduler
    with sch.condition:
        sch.states[mid]='loaded'
        sch.resident[mid]=(model,w)
    try:yield w
    finally:
        with sch.condition:
            sch.resident.pop(mid,None)
            sch.states[mid]='unloaded'
        w.close()

def twin_check(page,service,mid):
    form=open_form(page,mid,'general')
    menu=form.locator('#d10-preset')
    menu.select_option('0')
    page.locator('#model-tab-generation').click()
    form.locator('[name=gen_temperature]').fill('0')
    page.locator('#model-tab-general').click()
    expect(menu).to_have_value('0')
    save(page)
    def projection():
        m=service.model(mid)
        plan,=placement.prepare(m,service.config)
        c=service.state()['models']
        row=next(r for r in c if r['id']==mid)
        picker=device(page,mid)
        picker.locator('summary').click()
        options=picker.locator('[data-placement-primary] option').evaluate_all('(ls)=>ls.map(x=>[x.value,x.disabled])')
        picker.locator('[data-placement-cancel]').click()
        return (kv._settings(m),m[kv.SPLIT],plan['_placement']['target'],row['long_context']['targets'],options)
    expected=projection()
    assert expected[0]['generation']['temperature']==0
    form=open_form(page,mid,'general')
    twin=store(page,'My 512K')
    assert twin['values']['generation']['temperature']==0
    menu.select_option('stock')
    menu.select_option(twin['id'])
    expect(menu).to_have_value(twin['id'])
    save(page)
    assert projection()==expected
    form=open_form(page,mid,'general')
    expect(menu).to_have_value(twin['id'])
    form.locator('[name=context_limit]').fill('440000')
    expect(menu).to_have_value('')
    form.locator('[name=context_limit]').fill('524288')
    page.locator('#model-tab-advanced').click()
    cfg=form.locator('[name=scheduler_config]')
    scheduler=json.loads(cfg.input_value())
    assert scheduler.pop('cache_interval_multiplier')==2048
    scheduler['checkpoint_spacing_tokens']=32768
    cfg.fill(json.dumps(scheduler))
    expect(menu).to_have_value(twin['id'])
    save(page)
    assert projection()==expected
    print('built-in, named and normalized manual 512K identical including T=0, placement route, device labels, capability choices',flush=True)

def signal_check(page,service,root):
    ctx=mp.get_context('spawn')
    mid='other'
    page.emulate_media(reduced_motion="no-preference")
    panel=page.locator('#model-activity')
    seen=[]
    page.on('request',lambda r:seen.append(r.url) if r.url.endswith('/activity') else None)
    def show(mid):
        if panel.is_hidden() or page.locator('#lram-model').input_value()!=mid:
            page.locator(f'[data-lram-toggle="{mid}"]').click()
        expect(panel).to_be_visible()
        panel.scroll_into_view_if_needed()
    def pulse(name, duration, easing):
        cell=page.locator(f'[data-cell="{name}"]')
        page.wait_for_function("""key=>{
          const el=document.querySelector('[data-cell="'+key+'"]');
          return el && el.getAnimations().some(a=>a.playState==='running');
        }""",arg=name)
        timing=cell.evaluate("""el=>{
          const a=el.getAnimations().find(a=>a.playState==='running');
          const t=a.effect.getTiming(), frames=a.effect.getKeyframes();
          return [t.duration,t.easing,t.iterations,frames.map(f=>Number(f.opacity)),el.hasAttribute('data-held')];
        }""")
        assert timing==[duration,easing,1,[.96,0],False], (name,timing)
        return cell
    view=live.ActivityView(ctx,service.model(mid))
    with loaded(service,mid,view,'ready') as worker:
        show(mid)
        expect(page.locator('#lram-counts')).to_have_text('92 blocks')
        expect(page.locator('#lram-map-desc')).to_have_text('92 blocks · 2 component stages')
        expect(page.locator('#lram-legend [data-kind=bank]')).to_have_count(0)
        expect(panel).to_have_attribute('data-resident','true')
        view.words[0]=1;view.words[1]=2
        expect(panel).to_have_attribute('data-active','true')
        view.words[2]=9
        expect(page.locator('#lram-number')).to_have_text('9')
        expect(page.locator('[data-envelope]')).to_have_count(0)
        view.words[11]=1;view.words[67]=1;view.words[137]=1;view.words[268]=1
        expect(page.locator('#lram-note')).to_have_text('Each lit cell shows a component active in this request.')
        row=service.model_map(mid,activity=True)
        assert row['marks']==[['text:7',1],['text:63',1],['vision:8',1]],row
        assert (row['named_slots'],row['ir_matched_slots'],row['published_slots'])==(4,3,3),row
        expect(page.locator('[data-envelope]')).to_have_count(2)
        expect(page.locator('[data-envelope="text:7"]')).to_have_count(1)
        expect(page.locator('[data-envelope="text:63"]')).to_have_count(1)
        expect(page.locator('[data-cell="bank:5"]')).to_have_count(0)
        expect(page.locator('[data-cell="vision:8"]')).to_have_count(1)
        # Verify motion on real DOM animation targets. Only the measured
        # outer envelope may renew the inner shimmer.
        first=page.locator('[data-envelope="text:7"]')
        second=page.locator('[data-envelope="text:63"]')
        vision=pulse('vision:8',2600,'ease-in-out')
        expect(page.locator('[data-held]')).to_have_count(0)
        cycles=page.locator('[data-envelope] .lram-light').evaluate_all("""cells=>cells.map(n=>{
          const c=getComputedStyle(n);
          return [c.animationName,c.animationPlayState,parseFloat(c.animationDuration),parseFloat(c.animationDelay)];
        })""")
        assert len(cycles)==2 and cycles[0]!=cycles[1],cycles
        assert all(n=='lram-cell-fade' and state=='paused' and .172<=period<=.308
                   and -period<offset<=0 for n,state,period,offset in cycles),cycles
        view.words[11]+=1
        expect(first).to_have_attribute('data-held','')
        expect(second).not_to_have_attribute('data-held','')
        expect(first.locator('.lram-light')).to_have_css('animation-play-state','running')
        expect(second.locator('.lram-light')).to_have_css('animation-play-state','paused')
        opacity=first.locator('.lram-light').evaluate("""async el=>{
          const samples=[];
          for(let i=0;i<6;i++){
            samples.push(Number(getComputedStyle(el).opacity));
            await new Promise(resolve=>requestAnimationFrame(resolve));
          }
          return samples;
        }""")
        assert max(opacity)-min(opacity)>.01,opacity
        expect(page.locator('[data-held]')).to_have_count(0)
        expect(first).to_have_css('opacity','0')
        expect(first.locator('.lram-light')).to_have_css('animation-play-state','paused')
        view.words[67]+=1
        expect(second).to_have_attribute('data-held','')
        expect(first).not_to_have_attribute('data-held','')
        token_slot=next(i for i,cell in view.cells.items() if cell=='token_embedding')
        view.words[token_slot]+=1
        stage=pulse('token_embedding',430,'ease-out')
        expect(stage).to_have_css('opacity','0')
        view.words[token_slot]+=1
        pulse('token_embedding',430,'ease-out')
        expect(stage).to_have_css('opacity','0')
        expect(vision).to_have_css('opacity','0')
        assert not vision.evaluate('el=>el.getAnimations().length')
        print('Measured animation',json.dumps({'cycles':cycles,'sampled_opacity':opacity,
              'token_ms':430,'vision_ms':2600,'independent_hold_and_expiry':True}),flush=True)
        assert not any(k in row for k in ('name','path','request','messages','text'))
        view.words[0]=0
        expect(panel).to_have_attribute('data-active','false')
        expect(page.locator('[data-held]')).to_have_count(0)
        # Different worker, same alias, no hook. Its first token must never create named blocks.
        replacement=live.ActivityView(ctx,service.model(mid),observe=False)
        replacement.begin('text')
        replacement.update({'kind':'text','generated_tokens':18,'text':'not on the activity endpoint'})
        worker.activity_view=replacement
        worker.activity_status='request'
        expect(page.locator('#lram-number')).to_have_text('18')
        expect(page.locator('#lram-note')).to_contain_text('Request progress only')
        expect(page.locator('[data-held]')).to_have_count(0)
        assert 'not on the activity endpoint' not in str(service.model_map(mid,activity=True))
        replacement.finish(completed=False)
        expect(panel).to_have_attribute('data-active','false')
        page.locator('#lram-close').click()
        expect(panel).to_be_hidden()
        page.wait_for_timeout(250)
        n=len(seen)
        page.wait_for_timeout(630)
        assert len(seen)==n and n>0
    embeddings='fixture-name'
    view=live.ActivityView(ctx,service.model(embeddings))
    with loaded(service,embeddings,view,'ready'):
        show(embeddings)
        expect(panel).to_have_attribute('data-resident','true')
        view.words[0]=1;view.words[1]=2
        expect(panel).to_have_attribute('data-active','true')
        wanted=('token_embedding','ngram_embedding')
        slots={name:i for i,name in view.cells.items() if name in wanted}
        assert set(slots)==set(wanted)
        view.words[slots['ngram_embedding']]+=1
        ngram=pulse('ngram_embedding',430,'ease-out')
        # Component polygons are part of the static map before their first event.
        quiet=page.locator('[data-cell="token_embedding"]')
        assert quiet.evaluate("el=>getComputedStyle(el).opacity==='0' && el.getAnimations().length===0")
        expect(ngram).to_have_css('opacity','0')
        view.words[slots['token_embedding']]+=1
        token=pulse('token_embedding',430,'ease-out')
        expect(ngram).to_have_css('opacity','0')
        expect(token).to_have_css('opacity','0')
        expect(page.locator('[data-held]')).to_have_count(0)
        view.words[0]=0
        expect(panel).to_have_attribute('data-active','false')
        print('Separate measured token and N-gram pulses, 430ms ease-out and no synthetic block activity',flush=True)
    image='qwen-image'
    view=live.ActivityView(ctx,service.model(image),observe=False)
    with loaded(service,image,view,'request'):
        show(image)
        expect(panel).to_have_attribute('data-resident','true')
        view.begin('image')
        view.update({'kind':'progress','step':2,'steps':13,'simulated':False})
        expect(page.locator('#lram-number')).to_have_text('2/13')
        expect(page.locator('#lram-kicker')).to_have_text('Image pipeline')
        expect(page.locator('#lram-state')).to_have_text('Generating')
        expect(page.locator('#lram-legend [data-kind=bank]')).to_have_count(0)
        expect(page.locator('#lram-legend [data-kind=token_embedding]')).to_have_count(0)
        expect(page.locator('#lram-note')).to_contain_text('Denoising progress')
        assert service.model_map(image,activity=True)['marks']==[['denoiser',2]]
        expect(page.locator('[data-envelope]')).to_have_count(0)
        view.finish(completed=True)
    expect(panel).to_have_attribute('data-resident','false')
    print('92 + 2 layout, injected 4 native slots (3 matched/published), no token-driven blocks, worker swap/cancel, hidden traffic stopped, image progress and unload exact',flush=True)

def run():
    with ExitStack() as stack:
        root=Path(stack.enter_context(tempfile.TemporaryDirectory())).resolve()
        cfg=config(root,stack)
        cfg['models'][0].update(graph(root/'text'))
        cfg['models'][0].update(mtp={'enabled':False},name='Qwen3.8 27B')
        (root/'image'/'transformer'/'config.json').write_text('{"num_layers":12}')
        browser=stack.enter_context(sync_playwright()).chromium.launch(executable_path=os.getenv('CHROMIUM_EXECUTABLE'))
        stack.callback(browser.close)
        with session(cfg,browser) as (page,saves,service):
            page.set_default_timeout(4500)
            signal_check(page,service,root)
            twin_check(page,service,'fixture-name')

if __name__=='__main__':
    run()
