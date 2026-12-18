"""Exercise identical settings across five tabs without relying on recipe ids."""
import copy,json,os,tempfile
from contextlib import ExitStack
from pathlib import Path
from playwright.sync_api import expect,sync_playwright
from browser_model_presets import config,store,device
from browser_preset_labels import session,open_form,save
from lazyrig import placement,long_context_dev as kv

def inspect_tabs(page,form):
    snapshot={}
    for tab in ['general','devices','generation','runtime','advanced']:
        page.locator('#model-tab-'+tab).click()
        section=form.locator('[data-settings-section="'+tab+'"]')
        expect(section).to_be_visible()
        snapshot[tab]=section.evaluate("""(section)=>{
          const inspect=el=>[el.name||el.getAttribute('data-reset-field')||el.getAttribute('data-runtime-key')||el.type,
            el.disabled,el.readOnly,el.hidden,el.checkVisibility(),el.required,
            el.tagName==='SELECT'?[...el.options].map(o=>[o.value,o.hidden,o.disabled]):null];
          return {controls:[...section.querySelectorAll('input,select,textarea,button:not(.help-button)')]
            .filter(el=>!el.closest('.model-recipes')).map(inspect),
            warnings:[...section.querySelectorAll('.placement-warning,[role=alert],[data-prefix-cache-status],[data-reservation-warning],#d11-expert-state,.r4b-note')]
              .filter(el=>el.checkVisibility()).map(el=>el.textContent.trim())};
        }""")
        for e in section.locator('[name=pipeline], #edit-path, [data-browse=edit-path]').all():expect(e).to_be_enabled()
    page.locator('#model-tab-general').click()
    assert all(k['controls'] for k in snapshot.values())
    return snapshot

def equal(a,b):
    for t in a:
        if a[t]==b[t]:continue
        for x in ['controls','warnings']:
            l,r=a[t][x],b[t][x]
            assert l==r,(t,x,len(l),len(r),[(i,li,ri) for i,(li,ri) in enumerate(zip(l,r)) if li!=ri][:4])

def run():
    with ExitStack() as stack:
        root=Path(stack.enter_context(tempfile.TemporaryDirectory())).resolve()
        cfg=config(root,stack)
        mid=cfg['models'][-1]['id']
        browser=stack.enter_context(sync_playwright()).chromium.launch(executable_path=os.getenv('CHROMIUM_EXECUTABLE'))
        stack.callback(browser.close)
        with session(cfg,browser) as (page,saves,svc):
            page.set_default_timeout(3800)
            form=open_form(page,mid,'general')
            menu=form.locator('#d10-preset')
            menu.select_option('0')
            page.locator('#model-tab-generation').click()
            form.locator('[name=gen_temperature]').fill('0')
            page.locator('#model-tab-general').click()
            expect(menu).to_have_value('0')
            save(page)
            payload=copy.deepcopy(saves[-1])
            assert payload[kv.SPLIT]==5 and payload[kv.ADAPTIVE] is False
            def runtime():
                item=svc.model(mid)
                plan,=placement.prepare(item,svc.config)
                pick=device(page,mid)
                expect(pick).to_be_visible()
                pick.locator('summary').click()
                targets=pick.locator('option').evaluate_all('os=>os.map(o=>[o.value,o.hidden,o.disabled])')
                pick.locator('[data-placement-cancel]').click()
                return kv.handshake(item), plan['_placement']['target'],targets
            expected=runtime()
            form=open_form(page,mid,'general')
            expect(menu).to_have_value('0')
            builtin=inspect_tabs(page,form)
            twin=store(page,'My test recipe')
            assert twin['values']['generation']=={'temperature':0,'max_tokens':131072}
            menu.select_option('stock')
            menu.select_option(twin['id'])
            expect(menu).to_have_value(twin['id'])
            equal(builtin,inspect_tabs(page,form))
            save(page)
            assert runtime()==expected and saves[-1]==payload,(payload,saves[-1])
            form=open_form(page,mid,'general')
            menu.select_option('stock')
            form.locator('#long-context-switch').click()
            expect(menu).to_have_value('')
            form.locator('[name=context_limit]').fill('524288')
            form.locator('#kv-ram-offload').focus()
            page.keyboard.press('Home')
            for _ in range(4):page.keyboard.press('ArrowRight')
            expect(form.locator('#kv-ram-offload')).to_have_value('4')
            page.locator('#model-tab-generation').click()
            form.locator('[name=gen_max_tokens]').fill('131072')
            page.locator('#model-tab-advanced').click()
            form.locator('[name=scheduler_config]').fill(json.dumps(payload['scheduler_config']))
            page.locator('#model-tab-general').click()
            expect(menu).to_have_value('')
            form.locator('#kv-ram-offload').press('ArrowRight')
            expect(form.locator('#kv-ram-offload')).to_have_value('5')
            expect(menu).to_have_value(twin['id'])
            equal(builtin,inspect_tabs(page,form))
            save(page)
            assert runtime()==expected and saves[-1]==payload,(payload,saves[-1])
        with session(cfg,browser) as (page,saves,svc):
            form=open_form(page,mid,'general')
            expect(form.locator('#d10-preset')).to_have_value(twin['id'])
            equal(builtin,inspect_tabs(page,form))
            assert not saves
            print('Built-in, named, manual and reopened settings equivalent. Five tabs, option/lock/warning state, payload, device row, plan, native handshake, T=0. Controls:',sum(len(g['controls']) for g in builtin.values()),flush=True)

if __name__=='__main__':run()
