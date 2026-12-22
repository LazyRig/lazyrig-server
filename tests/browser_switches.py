"""All dashboard switch tracks share the Imports geometry. No runtime download or real inference."""
from contextlib import ExitStack
import os
from pathlib import Path
import tempfile

from playwright.sync_api import expect, sync_playwright
from browser_preset_labels import session, open_form
from model_presets_fixture import config


def run():
    with ExitStack() as stack:
        root = Path(stack.enter_context(tempfile.TemporaryDirectory())).resolve()
        cfg = config(root, stack)
        mid = cfg['models'][-1]['id']
        browser = stack.enter_context(sync_playwright()).chromium.launch(executable_path=os.getenv('CHROMIUM_EXECUTABLE'))
        stack.callback(browser.close)
        with session(cfg, browser) as (page, saves, _):
            page.set_default_timeout(4000)
            page.route('**/api/runtime/check', lambda r: r.fulfill(json={
                'status': 'ready', 'choices': [], 'allow_nightly': r.request.post_data_json.get('allow_nightly', False)}))
            def measure(selector):
                control = page.locator(selector)
                expect(control).to_be_visible()
                expect(control).to_be_enabled()
                control.scroll_into_view_if_needed()
                track = control.locator('.chat-tool-track') if selector=='#chat-image-tool' else control
                def sample():
                    checked = control.get_attribute('aria-checked')=='true' if selector=='#chat-image-tool' else control.is_checked()
                    geometry = track.evaluate("""node=>{
                        const r=node.getBoundingClientRect(),t=getComputedStyle(node,'::before');
                        const parent=node.closest('label,button')||node.parentElement,box=parent.getBoundingClientRect();
                        const center=b=>b.top+b.height/2;
                        return [r.width,r.height,parseFloat(t.width),parseFloat(t.height),
                            parseFloat(t.top),parseFloat(t.left),Math.abs(center(box)-center(r)),box.height];
                    }""")
                    print(width, selector, 'on' if checked else 'off', geometry)
                    assert geometry[:6]==[36,20,14,14,2,18 if checked else 2],geometry
                    assert geometry[6]<=.6
                    assert track.evaluate("""node=>{
                        const r=node.getBoundingClientRect(), target=node.closest('button')||node;
                        return [[-22,0],[22,0],[0,-12],[0,12]].every(([dx,dy])=>{
                          const hit=document.elementFromPoint(r.left+r.width/2+dx,r.top+r.height/2+dy);
                          return hit&&target.contains(hit);
                        });
                    }"""), 'Visual track must retain a comfortably clickable target'
                    photo = os.getenv('LR_SWITCH_PROOF')
                    if photo:
                        track.locator('..').screenshot(
                            path=str(Path(photo)/f'{width}-{selector[1:]}-{int(checked)}.png'))
                    return checked
                old = sample()
                control.focus()
                page.keyboard.press('Tab')
                page.keyboard.press('Shift+Tab')
                assert control.evaluate("e=>e.matches(':focus-visible')&&getComputedStyle(e).outlineStyle==='none'&&getComputedStyle(e).backgroundImage.includes('linear-gradient')")
                page.keyboard.press('Space')
                expect(control).to_be_enabled()
                assert sample() != old
                control.click()
                expect(control).to_be_enabled()
                assert sample() == old

            loc = page.locator
            loc('nav [data-view=downloads]').click()
            for width in (1450,390):
                page.set_viewport_size({'width':width,'height':890})
                measure('#download-register')
            page.set_viewport_size({'width':1450,'height':890})
            loc('#runtime-update-open').click()
            for width in (1450,390):
                page.set_viewport_size({'width':width,'height':890})
                measure('#runtime-allow-nightly')
            page.keyboard.press('Escape')
            loc('nav [data-view=models]').click()
            form = open_form(page,mid,'general')
            form.locator('#d10-preset').select_option(label='512K Auto')
            expect(form.locator('#kv-placement-auto')).to_be_checked()
            for width in (1450,390):
                page.set_viewport_size({'width':width,'height':890})
                assert form.locator('#long-context-switch').evaluate("e=>getComputedStyle(e).appearance!=='none'")
                assert form.locator('input[name=enabled]').evaluate("e=>getComputedStyle(e).appearance!=='none'")
                measure('#kv-placement-auto')
                expect(form.locator('#kv-ram-offload')).to_be_hidden()
                form.locator('label[for=kv-placement-auto]').click()
                expect(form.locator('#kv-ram-offload')).to_be_visible()
                form.locator('#kv-placement-auto').click()
            page.set_viewport_size({'width':1450,'height':890})
            form.locator('#kv-placement-auto').uncheck()
            form.locator('#model-tab-devices').click()
            form.locator('[data-device-picker] summary').click()
            form.locator('[data-placement-primary]').select_option('GPU.0')
            form.locator('[data-placement-apply]').click()
            form.locator('#model-tab-general').click()
            auto = form.locator('#kv-placement-auto')
            expect(auto).to_be_disabled()
            expect(form.locator('#kv-mode-help')).to_contain_text('requires a dedicated GPU')
            # Pointer events still arrive at the label of a disabled checkbox.
            label = form.locator('label[for=kv-placement-auto]')
            label.scroll_into_view_if_needed()
            rect = label.bounding_box()
            page.mouse.click(rect['x']+rect['width']/2, rect['y']+rect['height']/2)
            expect(auto).not_to_be_checked()
            expect(form.locator('#kv-ram-offload')).to_be_enabled()
            loc('#close-editor').click()
            page.set_viewport_size({'width':1450,'height':890})
            loc('nav [data-view=chat]').click()
            loc('#chat-tools-toggle').click()
            for width in (1450,390):
                page.set_viewport_size({'width':width,'height':890})
                measure('#chat-image-tool')
            page.keyboard.press('Escape')
            page.set_viewport_size({'width':1450,'height':890})
            # The viewport media query reopens the history panel on desktop.
            expect(loc('#chat-history')).to_be_visible()
            loc('#chat-folder-new').click()
            loc('#chat-folder-form [name=folder_name]').fill('Archive')
            loc('#chat-folder-submit').click()
            folder = loc('[data-folder-toggle]').filter(has_text='Archive')
            if folder.get_attribute('aria-selected')!='true':
                folder.click()
            loc('#chat-new').click()
            loc('[data-folder-menu]').first.click()
            loc('#chat-folder-remove-start').click()
            for width in (1450,390):
                page.set_viewport_size({'width':width,'height':890})
                measure('#chat-folder-delete-conversations')
            page.keyboard.press('Escape')
            assert not saves
            print('PASS five switches, plain checkboxes, no model settings writes')


if __name__ == '__main__':
    run()
