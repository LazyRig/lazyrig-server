"""Production Chat controls, synthetic worker, real HTTP, durable replay and browser state."""
import copy
import os
from pathlib import Path
import re
import sys
import tempfile
import threading
from http.server import ThreadingHTTPServer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from playwright.sync_api import expect, sync_playwright
from lazyrig.server import handler
from support import DEFAULT, Service


def selection(field):
    field.fill('selected query')
    field.press('Control+a')
    assert field.evaluate("""el=>[el.selectionStart,el.selectionEnd,getComputedStyle(el).borderRadius,
          getComputedStyle(el,'::selection').backgroundColor]""") == [0, 14, '0px', 'rgb(133, 91, 54)']
    field.fill('')


def scrollport(page):
    # A scrollbar on the document can extend behind the fixed header. Exercise
    # the real page, including navigation, with enough rows to force overflow.
    for view in ('models', 'devices', 'server', 'downloads'):
        page.locator(f'nav [data-view="{view}"]').click()
        info=page.locator('.shell').evaluate("""shell=>{
          const header=document.querySelector('body>header'), main=shell.querySelector('main');
          const old=main.style.minHeight;
          main.style.minHeight='220vh';
          const start=header.getBoundingClientRect(), s=shell.getBoundingClientRect();
          shell.scrollTop=180;
          const moved=shell.scrollTop, top=header.getBoundingClientRect().top;
          const root=document.documentElement.scrollHeight-innerHeight;
          shell.scrollTop=0;
          main.style.minHeight=old;
          return {origin:s.top, bottom:start.bottom, top, moved, root, edge:s.right-innerWidth};
        }""")
        assert info['origin']==info['bottom'] and abs(info['edge'])<1, (view,info)
        assert info['moved']==180 and info['top']==0 and info['root']<=1, (view,info)
    page.locator('nav [data-view="models"]').click()


def exercise(browser, origin, width):
    compact = width < 560
    ctx = browser.new_context(viewport={'width': width, 'height': 844},
                              has_touch=compact, is_mobile=compact, device_scale_factor=1)
    ctx.route('**/*', lambda r: r.continue_() if r.request.url.startswith(origin) else r.abort())
    page = ctx.new_page()
    page.set_default_timeout(5000)
    errors = []
    page.on('pageerror', lambda e: errors.append(str(e)))
    page.goto(origin)
    loc = page.locator
    expect(loc('#connection')).to_have_text('Server online')
    def edges(selector):
        return loc(selector).evaluate("el=>{const {left,right}=el.getBoundingClientRect();return [left,right]}")

    scrollport(page)
    selection(loc('#model-search'))
    bounds = edges('.model-panel')
    loc('nav [data-view="server"]').click()
    assert edges('.api-grid') == bounds
    loc('nav [data-view="chat"]').click()
    expect(loc('#chat-model')).to_have_value('qwen-chat')
    assert edges('.chat-layout') == bounds
    assert edges('.chat-toolbar') == edges('#chat-composer')
    assert edges('.chat-toolbar')[1] == bounds[1]
    assert edges('#chat-history' if width > 1120 else '.chat-toolbar')[0] == bounds[0]
    history, toggle = loc('#chat-history'), loc('#chat-history-toggle')
    drawer = width <= 1120
    expect(toggle).to_have_attribute('aria-expanded', str(not drawer).lower())
    if drawer:
        toggle.click()
    selection(loc('#chat-history-search'))
    if drawer:
        loc('#chat-history-close').click()
        expect(toggle).to_be_focused()
        expect(history).to_be_hidden()
    if compact:
        loc('#chat-setup').click()
        loc('#setup-tasks button[value="image"]').click()
        expect(loc('#setup-models button')).to_have_attribute('value','qwen-image')
        loc('#chat-setup-dialog .actions [data-modal-close]').click()
        expect(loc('#chat-task')).to_have_value('chat')
        loc('#chat-setup').click()
        loc('#setup-tasks button[value="image"]').click()
        loc('#chat-apply').click()
        expect(loc('#chat-task')).to_have_value('image')
        expect(loc('#chat-model')).to_have_value('qwen-image')
        loc('#chat-setup').click()
        loc('#setup-tasks button[value="chat"]').click()
        loc('#chat-apply').click()
        expect(loc('#chat-model')).to_have_value('qwen-chat')
        loc('#chat-more').click()
        loc('#chat-more-dialog [data-chat-action="chat-settings-toggle"]').click()
        expect(loc('#chat-settings-dialog')).to_be_visible()
        loc('#done-chat-settings').click()
    draft = 'Preserve my draft while moving between layouts.'
    prompt = loc('#chat-prompt')
    prompt.fill(draft)
    maximize = loc('#chat-maximize')
    maximize.click()
    expect(maximize).to_have_attribute('aria-label','Restore chat')
    expect(loc('body>header')).to_be_hidden()
    expect(history).to_be_hidden()
    expect(prompt).to_have_value(draft)
    toggle.click()
    expect(loc('.chat-layout')).to_have_class(re.compile(r'\bdrawer-open\b'))
    expect(loc('#chat-history-search')).to_be_focused()
    assert loc('.chat-workspace').evaluate('el=>el.inert')
    page.keyboard.press('Escape')
    expect(history).to_be_hidden()
    expect(toggle).to_be_focused()
    assert not loc('.chat-workspace').evaluate('el=>el.inert')
    maximize.click()
    expect(toggle).to_have_attribute('aria-expanded',str(not drawer).lower())
    expect(prompt).to_have_value(draft)
    assert page.evaluate('document.documentElement.scrollWidth <= innerWidth')
    if compact:
        prompt.tap()
        expect(loc('body')).to_have_class(re.compile(r'\bchat-typing\b'))
        loc('#chat-send').tap()
    else:
        loc('#chat-send').click()
    expect(loc('#chat-messages article.user')).to_have_count(1)
    expect(loc('#chat-messages article.user')).to_contain_text(draft)
    answer = loc('#chat-messages article.assistant')
    expect(answer).to_contain_text('history and token limits.')
    expect(loc('#chat-stop')).to_be_hidden()
    expect(answer.locator('.message-head>.ui-icon')).to_be_visible()
    button = answer.get_by_role('button',name=re.compile('Generation details'))
    details = answer.locator('.metric-details')
    expect(button).to_have_attribute('aria-expanded','false')
    button.focus()
    page.keyboard.press('Enter')
    expect(details).to_be_visible()
    expect(details).to_contain_text('Context')
    assert button.get_attribute('aria-controls')==details.get_attribute('id')
    page.keyboard.press('Space')
    expect(details).to_be_hidden()
    expect(answer.locator('.message-metrics')).to_contain_text(re.compile(r'Context .+ / 32,?768'))
    expect(loc('#chat-view :is([role="progressbar"],progress,.context-progress,.context-bar)')).to_have_count(0)
    page.reload()
    expect(loc('#connection')).to_have_text('Server online')
    loc('nav [data-view="chat"]').click()
    expect(answer).to_contain_text('history and token limits.')
    expect(answer).to_have_count(1)
    expect(button).to_have_attribute('aria-expanded','false')
    button.tap() if compact else button.click()
    expect(details).to_be_visible()
    expect(details).to_contain_text('Context')
    expect(loc('#chat-messages article.user')).to_have_count(1)
    assert not errors, errors
    print(width, 'chat workspace, search, drawer, maximize, metrics and reload passed',flush=True)
    ctx.close()


def main():
    with tempfile.TemporaryDirectory() as root:
        service = Service({**copy.deepcopy(DEFAULT), 'data_dir': root})
        server = ThreadingHTTPServer(('127.0.0.1', 0), handler(service))
        threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            with sync_playwright() as driver:
                browser = driver.chromium.launch(headless=True, executable_path=os.environ.get('CHROMIUM_EXECUTABLE'),
                                                 ignore_default_args=['--hide-scrollbars'], args=['--disable-features=OverlayScrollbar'])
                for width in (2048, 1360, 1120, 390, 320):
                    exercise(browser, f'http://127.0.0.1:{server.server_port}/', width)
                browser.close()
        finally:
            server.shutdown()
            server.server_close()
            service.close()


if __name__ == '__main__':
    main()
