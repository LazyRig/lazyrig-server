"""Check settings scrolling, popup geometry and keyboard behavior in the live dashboard."""
import copy
import os
from http.server import ThreadingHTTPServer
from pathlib import Path
import sys
import tempfile
import threading

from playwright.sync_api import expect, sync_playwright

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lazyrig.server import handler
from support import DEFAULT, Service


def check_scroll_body(dialog):
    body = dialog.locator('.settings-scroll')
    footer = dialog.locator('.settings-footer')
    body_box = body.bounding_box()
    footer_box = footer.bounding_box()
    assert body_box['y'] + body_box['height'] <= footer_box['y'] - 4
    assert dialog.evaluate('(d) => d.scrollHeight <= d.clientHeight + 1')
    assert body.evaluate('(b) => b.scrollHeight > b.clientHeight + 15')
    body.evaluate('(b) => { b.scrollTop = b.scrollHeight; }')
    assert body.evaluate('(b) => b.scrollTop > 0')
    assert footer.bounding_box() == footer_box
    body.evaluate('(b) => { b.scrollTop = 0; }')


def check_popup(picker, dialog):
    panel = picker.locator('.device-picker-menu')
    scroll = panel.locator('.device-picker-body')
    actions = panel.locator('.actions')
    expect(panel).to_be_visible()
    bounds, box, buttons = dialog.bounding_box(), panel.bounding_box(), actions.bounding_box()
    for axis, extent in (('x', 'width'), ('y', 'height')):
        assert box[axis] >= bounds[axis] + 6, (box, bounds)
        assert box[axis] + box[extent] <= bounds[axis] + bounds[extent] - 6, (box, bounds)
    assert buttons['y'] + buttons['height'] <= box['y'] + box['height']
    assert panel.evaluate('(p) => p.scrollHeight <= p.clientHeight + 1')
    scroll.evaluate('(el) => { el.scrollTop = el.scrollHeight; }')
    assert actions.bounding_box() == buttons
    scroll.evaluate('(el) => { el.scrollTop = 0; }')


def exercise(page, origin, width):
    errors = []
    page.on('pageerror', lambda error: errors.append(str(error)))
    page.goto(origin)
    expect(page.locator('#connection')).to_have_text('Server online')
    page.locator('.model-name[data-edit="qwen-chat"]').click()
    model = page.locator('#model-editor')
    expect(model).to_be_visible()
    assert page.evaluate("getComputedStyle(document.documentElement).overflowY === 'hidden'")
    if width <= 710:
        section = model.get_by_role('combobox', name='Model settings section')
        expect(section).to_be_visible()
        assert section.locator('option').all_text_contents() == [
            'General', 'Devices', 'Generation', 'Runtime', 'Advanced']
        assert section.bounding_box()['height'] >= 40
        expect(model.locator('.settings-tabs')).to_be_hidden()
        section.select_option('runtime')
        check_scroll_body(model)
        section.click()
        page.keyboard.press('End')
        page.keyboard.press('Enter')
        expect(section).to_be_focused()
        expect(model.locator('#model-section-advanced')).to_be_visible()
        section.select_option('devices')
    else:
        tabs = model.get_by_role('tablist')
        assert tabs.evaluate('(el) => el.scrollWidth <= el.clientWidth + 1')
        expect(tabs.get_by_role('tab')).to_have_count(5)
        runtime = tabs.get_by_role('tab', name='Runtime')
        runtime.click()
        check_scroll_body(model)
        runtime.press('End')
        expect(tabs.get_by_role('tab', name='Advanced')).to_be_focused()
        tabs.get_by_role('tab', name='Devices').click()
    expect(model.locator('[data-placement-name]')).to_be_visible()
    expect(model.locator('[data-placement-budget]')).to_be_visible()
    expect(model.locator('[data-placement-effective]')).to_be_visible()
    expect(model.locator('[data-editor-state]')).to_contain_text('unloaded')
    assert model.evaluate('(d) => d.scrollWidth <= d.clientWidth + 1')
    picker = model.locator('.device-picker')
    trigger = picker.locator('summary')
    trigger.click()
    check_popup(picker, model)
    mode = picker.locator('[data-placement-mode]')
    mode.click()
    if page.evaluate("CSS.supports('appearance', 'base-select')"):
        assert mode.evaluate("el => el.matches(':open')")
    page.keyboard.press('Escape')
    expect(picker).to_have_attribute('open', '')
    expect(model).to_be_visible()
    page.keyboard.press('Escape')
    expect(picker.locator('.device-picker-menu')).to_be_hidden()
    expect(trigger).to_be_focused()
    page.keyboard.press('Escape')
    expect(model).to_be_hidden()

    page.locator('nav [data-view="server"]').click()
    page.locator('#server-settings-open').click()
    server = page.locator('#server-settings-dialog')
    check_scroll_body(server)
    field = server.locator('select[name=host]')
    original = field.input_value()
    field.click()
    if page.evaluate("CSS.supports('appearance', 'base-select')"):
        assert field.evaluate("el => getComputedStyle(el).appearance === 'base-select'")
        assert field.evaluate("""el => {
            const picker = getComputedStyle(el, '::picker(select)');
            const selected = getComputedStyle(el.querySelector('option:checked'));
            const token = document.createElement('span');
            token.style.cssText = 'position:absolute; color:var(--amber); background:var(--surface)';
            el.parentNode.append(token);
            const surface = getComputedStyle(token).backgroundColor;
            const amber = getComputedStyle(token).color;
            token.style.backgroundColor = 'var(--selected-bg)';
            const selectedSurface = getComputedStyle(token).backgroundColor;
            token.remove();
            return parseFloat(picker.borderRadius) > 0 && picker.overflowY === 'auto'
                && picker.backgroundColor === surface && selected.backgroundColor === selectedSurface
                && selected.color === amber;
        }""")
    page.keyboard.press('End')
    page.keyboard.press('Enter')
    assert field.input_value() != original
    server.get_by_role('button', name='Cancel').click()
    page.locator('#server-settings-open').click()
    expect(field).to_have_value(original)
    server.get_by_role('button', name='Cancel').click()
    assert page.evaluate('document.documentElement.scrollWidth <= innerWidth')
    assert not errors, errors


def main():
    with tempfile.TemporaryDirectory() as data:
        service = Service({**copy.deepcopy(DEFAULT), 'data_dir': data})
        server = ThreadingHTTPServer(('127.0.0.1', 0), handler(service))
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with sync_playwright() as pw:
                browser = pw.chromium.launch(executable_path=os.environ.get('CHROMIUM_EXECUTABLE'),
                                             ignore_default_args=['--hide-scrollbars'])
                for width, height in ((1366, 850), (1024, 600), (390, 844), (320, 568), (844, 390)):
                    context = browser.new_context(viewport={'width': width, 'height': height},
                                                  reduced_motion='reduce')
                    try:
                        exercise(context.new_page(), f'http://127.0.0.1:{server.server_port}', width)
                        print(f'Settings controls passed at {width} × {height}', flush=True)
                    finally:
                        context.close()
                browser.close()
        finally:
            server.shutdown()
            server.server_close()
            thread.join()
            service.close()


if __name__ == '__main__':
    main()
