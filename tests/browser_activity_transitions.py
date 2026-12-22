"""No inference. Drive the real Models dashboard with disposable worker events."""
import os, json, tempfile, multiprocessing as mp, threading, time
from pathlib import Path
from contextlib import ExitStack
from playwright.sync_api import expect, sync_playwright
from browser_model_presets import config
from browser_preset_labels import session,open_form
from browser_activity_signals import loaded
from lazyrig import native_activity as live
from unittest.mock import patch

mid='fixture-name'
ctx=mp.get_context('spawn')
def centered(page):
    for w in [1440,390,320]:
        page.set_viewport_size({'width':w,'height':900})
        form=open_form(page,mid,'general')
        picker=form.locator('#d10-preset')
        expect(picker).to_be_enabled()
        picker.select_option('0')
        expect(picker).to_have_value('0')
        field=form.locator('[name=context_limit]')
        field.fill('471000')
        expect(picker).to_have_value('')
        picker.select_option('stock')
        alert=page.get_by_role('alertdialog',name='Replace unsaved changes?')
        expect(alert).to_be_visible()
        expect(alert.locator('[data-recipe-cancel]')).to_be_focused()
        expect(alert.locator('.recipe-body > p:first-child')).to_contain_text('This will replace unsaved custom settings.')
        dims=alert.evaluate("""el=>{
         const body=el.querySelector('.recipe-body'), msg=body.querySelector('p'), h=el.querySelector('.modal-heading'), foot=el.querySelector('.settings-footer');
         const rect=x=>x.getBoundingClientRect(), style=getComputedStyle(body), css=getComputedStyle(msg);
         const cx=b=>b.x+b.width/2, cy=b=>b.y+b.height/2;
         const dy=cy(rect(body))-cy(rect(msg)), range=document.createRange();range.selectNodeContents(msg);
         const positions=()=>[h.querySelector('h2'),...foot.querySelectorAll('button')].map(q=>[rect(q).x,rect(q).y,rect(q).width,rect(q).height]);
         const rows=[...range.getClientRects()].map(b=>Math.abs(cx(b)-cx(rect(body))));
         const after=positions();el.classList.remove('center-recipe-message');
         const before=positions();el.classList.add('center-recipe-message');
         return {rows,dy,align:css.textAlign,pad:[style.paddingLeft,style.paddingRight,style.paddingTop,style.paddingBottom],
             scroll:el.scrollWidth-el.clientWidth,before,after,left:rect(el).left,right:rect(el).right};
        }""")
        print('Alert',w,dims,flush=True)
        assert dims['align']=='center' and max(dims['rows'])<1 and abs(dims['dy'])<1,dims
        assert dims['pad'][0]==dims['pad'][1] and dims['pad'][2]==dims['pad'][3],dims
        assert dims['scroll']<=1 and 0<=dims['left']<dims['right']<=w,dims
        assert dims['before']==dims['after'],dims
        alert.screenshot(path=logs/f'preset-modal-{w}.png',animations='disabled')
        page.keyboard.press('Escape')
        expect(picker).to_be_focused()
        expect(field).to_have_value('471000')
        page.locator('#close-editor').click()
        expect(form).to_be_hidden()

def layout(page):
    for width in (1920, 1100, 761, 720, 621, 390, 320):
        page.set_viewport_size({'width':width,'height':824})
        page.locator('#model-activity').scroll_into_view_if_needed()
        sizes=page.locator('#model-activity').evaluate("""panel=>{
          const box=s=>panel.querySelector(s).getBoundingClientRect();
          const map=box('.lram-figure'), left=box('.lram-context'), ring=box('#lram-tiles');
          const legend=box('#lram-legend'), badge=box('#lram-state');
          return {fit:panel.scrollWidth<=panel.clientWidth+1 && document.documentElement.scrollHeight<=innerHeight+1,
            sides:left.right<=ring.left+1 && ring.right<=legend.left+1 && legend.top<ring.bottom,
            middle:Math.abs((map.left+map.right-ring.left-ring.right)/2)<1,
            stacked:legend.top>=ring.bottom-1, status:badge.bottom<=ring.top+1};
        }""")
        assert sizes['fit'], (width,sizes)
        if width>760:
            assert sizes['sides'] and sizes['middle'], (width,sizes)
            expect(page.locator('#lram-kicker')).to_be_visible()
        else:
            assert sizes['status'], (width,sizes)
            if width<=620:
                assert sizes['stacked'] and sizes['middle'], (width,sizes)
        expect(page.locator('#lram-counts')).to_be_visible()
        expect(page.locator('#lram-device')).to_be_visible()
        expect(page.locator('.lram-footer')).to_have_count(0)
        expect(page.locator('#lram-state')).to_be_visible()
        expect(page.locator('#lram-legend')).to_be_visible()
    page.set_viewport_size({'width':1440,'height':1080})
    page.locator('#model-activity').scroll_into_view_if_needed()


def activity(page,s):
    page.set_viewport_size({'width':1440,'height':1080})
    panel=page.locator('#model-activity')
    note=page.locator('#lram-note')
    phase=page.locator('#lram-phase')
    counts=page.locator('#lram-counts')
    core=page.locator('#lram-number')
    chooser=page.locator('#lram-model')
    def show(k):
        if panel.is_hidden() or chooser.input_value()!=k:
            page.locator(f'[data-lram-toggle="{k}"]').click()
        expect(panel).to_be_visible()
        expect(chooser).to_have_value(k)
        panel.scroll_into_view_if_needed()
    def silent(text):
        expect(phase).to_have_text(text)
        expect(note).to_have_text('')
        expect(note).to_be_hidden()
        expect(panel.locator('[data-held]')).to_have_count(0)
    def state(what):
        with s.scheduler.condition:s.scheduler.states[mid]=what
    def watch():
        page.evaluate("""()=>{
        const n=document.getElementById('lram-note');
        window.footerEvents=[];
        new MutationObserver(()=>window.footerEvents.push(n.textContent)).observe(n,{childList:true,subtree:true,characterData:true});
        }""")
    show(mid)
    expect(counts).to_have_text('68 blocks · 40 expert banks')
    expect(page.locator('#lram-map-desc')).to_have_text('68 blocks · 40 expert banks · 3 component stages')
    silent('Unloaded')
    expect(core).to_have_text('Off')
    expect(page.locator('#lram-kicker')).to_have_text('Model layout')
    expect(page.locator('#lram-state')).to_have_text('Unloaded')
    expect(page.locator('#lram-legend [data-kind=bank]')).to_have_text('Expert banks')
    expect(page.locator('#lram-legend [data-kind=vision]')).to_have_text('Vision')
    layout(page)
    panel.screenshot(path=logs/f'preset-off.png',animations='disabled')
    watch()
    state('loading');silent('Loading')
    expect(page.locator('#lram-state')).to_have_text('Loading')
    state('unloading');silent('Unloading')
    state('unloaded');silent('Unloaded')
    with s.lock:
        cfg=next(m for m in s.config['models'] if m['id']==mid)
        cfg['enabled']=False
    silent('Disabled')
    expect(page.locator('#lram-state')).to_have_text('Disabled')
    with s.lock:cfg['enabled']=True
    silent('Unloaded')
    v=live.ActivityView(ctx,s.model(mid))
    assert v.words is not None
    with loaded(s,mid,v,'ready') as worker:
        silent('No recent activity')
        expect(core).to_have_text('Loaded')
        expect(page.locator('#lram-state')).to_have_text('Loaded')
        worker.activity_status='unavailable'
        page.wait_for_timeout(650)
        silent('No recent activity')
        worker.activity_status='ready'
        v.words[0]=1;v.words[1]=2
        silent('Before first token')
        assert not any(page.evaluate("window.footerEvents")),page.evaluate("window.footerEvents")
        v.words[2]=9;v.words[8]=1;v.words[134]=1
        expect(note).to_have_text('Each lit cell shows a component active in this request.')
        expect(core).to_have_text('9')
        expect(page.locator('#lram-state')).to_have_text('Generating')
        expect(panel.locator('[data-held]')).to_have_count(2)
        state('unloading')
        silent('Unloading')
        assert not note.get_attribute('title')
        state('loaded')
        expect(note).to_have_text('Each lit cell shows a component active in this request.')
        state('unloading')
        silent('Unloading')
    silent('Unloaded')
    expect(counts).to_have_text('68 blocks · 40 expert banks')
    expect(page.locator('#lram-map-desc')).to_have_text('68 blocks · 40 expert banks · 3 component stages')
    # Request-only on a live worker, then replace it by a worker with named slots.
    r=live.ActivityView(ctx,s.model(mid),observe=False)
    with loaded(s,mid,r,'request') as worker:
        expect(note).to_contain_text('Request progress only.')
        r.begin('text');r.update(dict(kind='text',generated_tokens=5))
        expect(core).to_have_text('5')
        expect(panel.locator('[data-held]')).to_have_count(0)
        r.finish(completed=False)
        worker.activity_status='ready'
        v=live.ActivityView(ctx,s.model(mid));worker.activity_view=v
        silent('No recent activity')
        v.words[0]=1;v.words[1]=2;v.words[8]=1;v.words[2]=16
        expect(note).to_have_text('Each lit cell shows a component active in this request.')
        expect(core).to_have_text('16')
        # Hold the next real HTTP snapshot, switch models and then
        # let the old response return. It must never paint over the new model.
        original=s.model_map
        ready,release=threading.Event(),threading.Event()
        def pause(name,*,activity=False):
            data=original(name,activity=activity)
            if activity and name==mid and not ready.is_set():
                ready.set();release.wait(3)
            return data
        with patch.object(s,'model_map',side_effect=pause):
            try:
                assert ready.wait(2)
                chooser.select_option('other')
                expect(chooser).to_have_value('other')
                silent('Unloaded')
            finally:release.set()
            page.wait_for_timeout(620)
            silent('Unloaded')
            expect(core).to_have_text('Off')
            assert '68 blocks' not in counts.text_content()
            assert not note.get_attribute('title')
    show(mid)
    silent('Unloaded')
    expect(counts).to_have_text('68 blocks · 40 expert banks')
    expect(page.locator('#lram-map-desc')).to_have_text('68 blocks · 40 expert banks · 3 component stages')
    assert not any('not reported by this runtime' in x for x in page.evaluate('window.footerEvents'))
    page.locator('#lram-close').click()
    print('Activity: unloaded Qwen4, starting, unloading, disabled, missing native status, idle, named, request-only, stale model-switch response, counts retained.',flush=True)

with ExitStack() as stack:
    logs = Path(stack.enter_context(tempfile.TemporaryDirectory()))
    if os.environ.get('LAZYRIG_TEST_ARTIFACTS'):
        logs = Path(os.environ['LAZYRIG_TEST_ARTIFACTS'])
        logs.mkdir(parents=True, exist_ok=True)
    root=Path(stack.enter_context(tempfile.TemporaryDirectory())).resolve()
    cfg=config(root,stack)
    directory=Path(cfg['models'][-1]['path'])
    f=directory/'config.json'
    actual=json.loads(f.read_text())
    actual.setdefault('text_config',{}).update(num_hidden_layers=40,num_experts=256,mtp_num_hidden_layers=1)
    actual['vision_config']={'depth':27}
    f.write_text(json.dumps(actual))
    for role in ['openvino_ngram_embeddings_model.xml','openvino_text_embeddings_model.xml','openvino_vision_embeddings_model.xml']:
        if not (directory/role).exists():(directory/role).write_text('<net/>')
    browser=stack.enter_context(sync_playwright()).chromium.launch(executable_path=os.environ.get('CHROMIUM_EXECUTABLE'))
    stack.callback(browser.close)
    with session(cfg,browser) as (page,saves,s):
        centered(page)
        activity(page,s)
        assert not saves
