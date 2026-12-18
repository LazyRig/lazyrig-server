"""Exercise the real open preset menu at desktop, tablet and phone widths."""
from contextlib import ExitStack
from pathlib import Path
import os,json,tempfile
from playwright.sync_api import sync_playwright,expect
from browser_model_presets import config,store
from browser_preset_labels import session,open_form

measure="""row=>{
 const shape=e=>{const b=e.getBoundingClientRect(),s=getComputedStyle(e);
   return {x:b.x,y:b.y,w:b.width,h:b.height,scroll:e.scrollWidth-e.clientWidth,
     display:s.display,margin:s.margin};};
 return {row:shape(row),parent:shape(row.closest('.settings-scroll')),
  items:[...row.querySelectorAll('select,[data-save-preset],[data-delete-preset]:not([hidden])')].filter(e=>e.offsetWidth).map(shape),
  options:[...row.querySelectorAll('option')].map(shape),html:row.outerHTML.slice(0,620)};
}"""
with ExitStack() as stack:
    out = Path(stack.enter_context(tempfile.TemporaryDirectory()))
    if os.environ.get('LAZYRIG_TEST_ARTIFACTS'):
        out = Path(os.environ['LAZYRIG_TEST_ARTIFACTS'])
        out.mkdir(parents=True, exist_ok=True)
    root=Path(stack.enter_context(tempfile.TemporaryDirectory())).resolve()
    cfg=config(root,stack)
    browser=stack.enter_context(sync_playwright()).chromium.launch(executable_path=os.environ.get('CHROMIUM_EXECUTABLE'))
    stack.callback(browser.close)
    with session(cfg,browser) as (page,saves,server):
        page.set_default_timeout(3600)
        form=open_form(page,cfg['models'][-1]['id'],'general')
        row=form.locator('.model-recipes')
        pick=row.locator('#d10-preset')
        expect(pick).to_be_enabled()
        expect(pick).to_have_value('stock')
        labels=['128K context (default)','512K Manual', '512K Auto']
        reports=[]
        for named in [False,True]:
            if named:
                page.set_viewport_size(dict(width=1440,height=930))
                item=store(page,'My studio defaults')
                labels=labels+[item['name']]
                expect(row.locator('[data-delete-preset]')).to_be_visible()
            expect(pick.locator('option')).to_have_text(labels)
            assert pick.locator('option').evaluate_all('a=>a.slice(0,3).map(o=>o.value)')==['stock','0','1']
            expect(form.locator('#sampling-preset option').first).to_have_text('Custom / keep current settings')
            for width in [1440,860,720,540,450,390,360,320]:
                page.set_viewport_size(dict(width=width,height=920))
                pick.scroll_into_view_if_needed()
                pick.click()
                expect(row.locator('select:open')).to_be_visible()
                expect(pick.locator('option').nth(1)).to_be_visible()
                page.mouse.move(4,6)
                d=row.evaluate(measure)
                reports.append(dict(width=width,named=named,**d))
                print(width,named,[(i['x'],i['y'],i['w'],i['h'],i['scroll']) for i in d['items']], 'options',[(i['w'],i['h'],i['scroll']) for i in d['options']],flush=True)
                if width in [1440,390,320]:
                    box=row.bounding_box()
                    x=max(0,box['x']-16)
                    y=max(0,box['y']-13)
                    page.screenshot(path=out/f"preset-{width}-{int(named)}.png",animations="disabled",
                        clip=dict(x=x,y=y,width=min(width-x,box['width']+32),height=box['height']+252))
                r=d['row']
                control,*buttons=d['items']
                assert len(buttons)==1+int(named),d
                assert d['parent']['scroll']<=1 and r['scroll']<=1 and r['x']+r['w']<=width,d
                for a in d['items']+d['options']:
                    assert a['x']>=0 and a['x']+a['w']<=width+.1 and a['scroll']<=1,d
                assert max(i['h'] for i in d['options'])-min(i['h'] for i in d['options'])<=1,d
                for action in buttons:
                    assert abs(action['h']-control['h'])<=.5,d
                    if r['w']>=515:
                        assert abs(action['y']-control['y'])<=.5,d
                    if r['w']<320:
                        assert action['y']>=control['y']+control['h'],d
                if len(buttons)==2 and r['w']>=255:
                    assert abs(buttons[1]['y']-buttons[0]['y'])<=.5,d
                page.keyboard.press('Escape')
                expect(row.locator('select:open')).to_have_count(0)
                expect(form).to_be_visible()
                if width in [1440,390,320]:
                    page.screenshot(path=out/f"preset-closed-{width}-{int(named)}.png",animations="disabled",
                        clip=dict(x=x,y=y,width=min(width-x,box['width']+32),height=box['height']+51))
        pick.click()
        pick.locator('option[value="0"]').click()
        expect(pick).to_have_value('0')
        expect(form.locator('[name=context_limit]')).to_have_value('524288')
        pick.click()
        expect(row.locator('select:open')).to_be_visible()
        selected=row.evaluate(measure)
        assert selected['options'][1]['h']<=selected['options'][0]['h']+1,selected
        assert selected['items'][0]['scroll']<=1,selected
        pick.locator('option[value="stock"]').click()
        expect(form.locator('[name=context_limit]')).to_have_value('131072')
        form.locator('[name=idle_timeout_seconds]').fill('753')
        form.locator('#d10-preset').scroll_into_view_if_needed()
        store(page,'Q'*64)
        pick.scroll_into_view_if_needed()
        box=row.bounding_box()
        page.screenshot(path=out/f"preset-long.png",animations="disabled",
            clip=dict(x=0,y=box['y']-10,width=320,height=box['height']+50))
        pick.click()
        expect(row.locator('select:open')).to_be_visible()
        long=row.evaluate(measure)
        print('Long preset at 320px:',long['items'][0],long['options'][-1],flush=True)
        assert long['parent']['scroll']<=1 and long['row']['scroll']<=1,long
        assert long['options'][-1]['scroll']<=1 and long['items'][0]['scroll']<=1,long
        expect(pick.locator('option:checked')).to_have_text('Q'*64)
        expect(pick).to_have_accessible_name('Preset')
        page.keyboard.press('Escape')
        assert not saves
        (out/f'preset-measure.json').write_text(json.dumps(reports))
        print('Measured',len(reports),'opened menus, no model changes.')
