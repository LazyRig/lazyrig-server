"""Reproduce the Models device picker in actual Edge against isolated LazyRig settings.

Supply the settings.json containing the registered Qwen4 export. Only its model
record and device list seed the temporary server. The test never loads a model.
"""
import argparse
import copy
import json
import os
from http.server import ThreadingHTTPServer
from pathlib import Path
import sys
import tempfile
import threading
from urllib.parse import urlsplit

from playwright.sync_api import expect, sync_playwright


MODEL = 'Qwen4-35B-A3B-int8-ov'
AUTO = 'Auto \u00b7 GPU.1'
EXPERT = 'Expert offload \u00b7 GPU.1'

# Observe trusted input in capture phase before any application event handler.
TRACE = """
window.pickerTrace = [];
for (const kind of ['pointerdown', 'pointerup', 'click', 'change', 'submit']) {
  document.addEventListener(kind, event => {
    const path = event.composedPath().filter(el => el instanceof Element);
    if (!path.some(el => el.matches('[data-device-picker], .settings-footer, #model-form'))) return;
    const name = el => el.id ? '#' + el.id : el.tagName.toLowerCase() +
      Array.from(el.attributes).filter(a => a.name.startsWith('data-')).map(a => '[' + a.name + ']').join('') +
      (el.classList.contains('settings-footer') ? '.settings-footer' : '');
    const hit = event instanceof MouseEvent ? document.elementFromPoint(event.clientX,event.clientY) : null;
    window.pickerTrace.push({kind, trusted:event.isTrusted, path:path.map(name), hit:hit && name(hit)});
  }, true);
}
"""


def run(args, root, report):
    sys.path.insert(0, str(args.app_root.resolve()))
    from lazyrig import __build__
    from lazyrig.config import SERVER_DEFAULT
    from lazyrig.server import WEB, handler
    from lazyrig.service import Service

    assert WEB.resolve().parent.parent == args.app_root.resolve()
    source = json.loads(args.settings.read_text(encoding='utf-8-sig'))
    model = next(m for m in source['models'] if m['id'] == MODEL)
    assert Path(model['path'], 'config.json').is_file(), 'The registered export is required'
    report['source_placement'] = model.get('placement')
    model = dict(model, device='GPU.1', placement={
        'mode': 'auto', 'devices': ['GPU.1'], 'shares': {},
        'allow_fallback': False, 'shared_memory': 'budget'})
    config = copy.deepcopy(SERVER_DEFAULT)
    config.update(models=[model], devices=source['devices'], models_dir=str(root / 'models'),
                  data_dir=str(root / 'data'), terminal_metrics=False)
    (root / 'models').mkdir()
    data = root / 'data'
    data.mkdir()
    saved_path = data / 'settings.json'
    saved_path.write_text(json.dumps(config), encoding='utf-8')
    report.update(build=__build__, export=model['id'], viewport=[args.width, args.height])
    service = Service(config)
    try:
        with ThreadingHTTPServer(('127.0.0.1', 0), handler(service)) as server:
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                with sync_playwright() as playwright:
                    browser = playwright.chromium.launch(
                        executable_path=str(args.edge), headless=True,
                        args=['--disable-gpu', '--disable-background-networking'])
                    try:
                        report.update(edge=browser.version, port=server.server_port)
                        exercise(browser, server.server_port, saved_path, args, report)
                    finally:
                        browser.close()
            finally:
                server.shutdown()
                thread.join()
    finally:
        service.close()


def exercise(browser, port, saved_path, args, report):
    origin = f'http://127.0.0.1:{port}'
    context = browser.new_context(viewport={'width': args.width, 'height': args.height})
    context.route('**/*', lambda route: route.continue_() if
                  urlsplit(route.request.url).netloc == f'127.0.0.1:{port}' else route.abort())
    context.add_init_script(TRACE)
    page = context.new_page()
    page.set_default_timeout(8500)
    errors, console, posts = report['page_errors'], report['console_errors'], report['settings_posts']
    page.on('pageerror', lambda err: errors.append(err.stack or str(err)))
    page.on('console', lambda msg: console.append(msg.text) if msg.type == 'error' else None)
    requests = report['settings_requests']
    page.on('request', lambda req: requests.append('POST /api/settings') if is_settings_post(req) else None)
    page.on('response', lambda res: posts.append(res.status) if is_settings_post(res.request) else None)
    form = page.locator('#model-form')
    row = page.locator(f'[data-model-row="{MODEL}"]')
    inline = form.locator('[data-device-picker]')
    quick = row.locator('[data-device-picker]')
    caption = '[data-device-caption]'

    def stored():
        registry = json.loads(saved_path.read_text(encoding='utf-8'))
        return next(m for m in registry['models'] if m['id'] == MODEL)

    def models(reload=False):
        if reload:
            page.reload()
        else:
            page.goto(origin)
        expect(page.locator('#connection')).to_have_text('Server online')
        page.locator('nav [data-view="models"]').click()
        expect(row).to_be_visible()

    def edit(name=None, expected_name=None):
        row.get_by_role('button', name='Settings for ' + MODEL, exact=True).click()
        expect(form).to_be_visible()
        display_name = form.locator('[name="name"]')
        if expected_name is not None:
            form.locator('[data-settings-tab="general"]').click()
            expect(display_name).to_be_visible()
            expect(display_name).to_have_value(expected_name)
        if name is not None:
            display_name.fill(name)
        form.locator('[data-settings-tab="devices"]').click()

    def open_picker(picker):
        picker.locator('summary').click()
        expect(picker.locator('.device-picker-menu')).to_be_visible()

    def choose(picker, mode):
        select = picker.locator('[data-placement-mode]')
        select.click()
        # Edge renders the dashboard's customizable select in its top layer.
        # Use actual pointer input to pick an option, even the unchanged Automatic.
        select.locator(f'option[value="{mode}"]').click()
        expect(select).to_have_value(mode)

    def record(stage, picker):
        result = {'stage': stage, 'open': picker.evaluate('el=>el.open'),
                  'caption': picker.locator(caption).inner_text(),
                  'stored': stored()['placement'], 'post_count': len(posts),
                  'policy_parent': picker.locator('[data-placement-fallback]').evaluate(
                      "el=>({tag:el.closest('.placement-policy').tagName, enclosing_label:!!el.closest('label')})"),
                  'events': page.evaluate('window.pickerTrace.splice(0)')}
        result['settings_requests'] = len(requests)
        if args.screenshots and stage in ('installed-expert_offload', 'draft-expert_offload'):
            screenshot = args.report.with_name(f'{args.report.stem}-{stage}.png')
            form.screenshot(path=str(screenshot))
            result['screenshot'] = screenshot.name
        report['checks'].append(result)
        return result

    def save(button):
        with page.expect_response(lambda res: is_settings_post(res.request)) as result:
            button.click()
        assert result.value.status == 200, result.value.status
        page.wait_for_function('()=>!pendingRefresh')

    def assert_hit(check, selector):
        for kind in ('pointerdown', 'pointerup', 'click'):
            assert any(e['kind'] == kind and e['trusted'] and
                       any(selector in part for part in e['path'])
                       for e in check['events']), (check['stage'], kind, selector)

    def state(mode, percent=None):
        placement = stored()['placement']
        assert placement['mode'] == mode and placement['devices'] == ['GPU.1'], placement
        assert placement.get('expert_offload_percent') == percent, placement

    models()
    if args.reproduce:
        for index, mode in enumerate(('auto', 'expert_offload')):
            if index:
                models(reload=True)
            edit()
            open_picker(inline)
            choose(inline, mode)
            inline.get_by_role('button', name='Use selection').click()
            stuck = record('installed-' + mode, inline)
            assert_hit(stuck, '[data-placement-apply]')
            assert stuck['open'] and stuck['caption'] == AUTO and not requests, stuck['stage']
            state('auto')
        models(reload=True)
        edit()
        form.locator('.settings-footer').get_by_role('button', name='Cancel', exact=True).click()
        expect(form).to_be_hidden()
        open_picker(quick)
        choose(quick, 'expert_offload')
        quick.get_by_role('button', name='Apply', exact=True).click()
        stuck = record('installed-quick-apply', quick)
        assert_hit(stuck, 'settings-footer')
        assert_hit(stuck, '[data-placement-apply]')
        assert stuck['open'] and stuck['caption'] == AUTO and not requests
        state('auto')
        assert any("setting 'hidden'" in err and 'render' in err for err in errors), errors
        return

    draft_name = 'Qwen4 device picker regression'
    edit(draft_name)
    for mode, label in (('auto', AUTO), ('expert_offload', EXPERT)):
        open_picker(inline)
        choose(inline, mode)
        for policy in ('fallback', 'shared'):
            control = inline.locator(f'[data-placement-{policy}]')
            assert control.is_visible() == (mode == 'auto'), (mode, policy)
        if mode == 'expert_offload':
            expect(inline.locator('[data-expert-percent]')).to_have_value('70')
        inline.get_by_role('button', name='Use selection').click()
        expect(inline.locator('.device-picker-menu')).to_be_hidden()
        expect(inline.locator(caption)).to_have_text(label)
        assert form.locator('[name="name"]').input_value() == draft_name
        assert not requests and stored()['name'] != draft_name
        state('auto')
        assert_hit(record('draft-' + mode, inline), '[data-placement-apply]')

    footer = form.get_by_role('button', name='Save model settings')
    save(footer)
    expect(form).to_be_hidden()
    state('expert_offload', 70)
    assert stored()['name'] == draft_name
    assert_hit(record('footer-save-expert', quick), 'settings-footer')
    models(reload=True)
    expect(quick.locator(caption)).to_have_text(EXPERT)
    edit(expected_name=draft_name)
    expect(inline.locator(caption)).to_have_text(EXPERT)
    open_picker(inline)
    expect(inline.locator('[data-expert-percent]')).to_have_value('70')
    choose(inline, 'auto')
    inline.get_by_role('button', name='Use selection').click()
    expect(inline.locator('.device-picker-menu')).to_be_hidden()
    expect(inline.locator(caption)).to_have_text(AUTO)
    state('expert_offload', 70)
    assert_hit(record('draft-return-auto', inline), '[data-placement-apply]')
    save(footer)
    expect(form).to_be_hidden()
    state('auto')
    assert_hit(record('footer-save-auto', quick), 'settings-footer')

    models(reload=True)
    expect(quick.locator(caption)).to_have_text(AUTO)
    open_picker(quick)
    choose(quick, 'expert_offload')
    quick.locator('[data-expert-percent]').fill('65')
    save(quick.get_by_role('button', name='Apply', exact=True))
    expect(quick.locator('.device-picker-menu')).to_be_hidden()
    expect(quick.locator(caption)).to_have_text(EXPERT)
    state('expert_offload', 65)
    assert_hit(record('quick-apply-65', quick), '[data-placement-apply]')
    models(reload=True)
    edit(expected_name=draft_name)
    open_picker(inline)
    expect(inline.locator('[data-expert-percent]')).to_have_value('65')
    expect(inline.locator(caption)).to_have_text(EXPERT)
    record('reopened-quick-setting', inline)
    assert len(requests) == 3 and posts == [200, 200, 200], (requests, posts)
    assert not errors and not console, (errors, console)


def is_settings_post(request):
    return urlsplit(request.url).path == '/api/settings' and request.method == 'POST'


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--app-root', type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument('--settings', type=Path, required=True)
    parser.add_argument('--edge', type=Path, default=Path(os.getenv('ProgramFiles(x86)', '')) /
                        'Microsoft/Edge/Application/msedge.exe')
    parser.add_argument('--report', type=Path, required=True)
    parser.add_argument('--reproduce', action='store_true', help='Assert the .22 failure instead')
    parser.add_argument('--screenshots', action='store_true', help='Save the dialog after choosing Expert offload')
    parser.add_argument('--width', type=int, default=1440)
    parser.add_argument('--height', type=int, default=900)
    args = parser.parse_args()
    args.report.parent.mkdir(parents=True, exist_ok=True)
    report = dict(checks=[], page_errors=[], console_errors=[], settings_requests=[], settings_posts=[])
    try:
        with tempfile.TemporaryDirectory(prefix='lazyrig-picker-') as directory:
            run(args, Path(directory), report)
        report['passed'] = True
    finally:
        args.report.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
        print(f"Edge evidence: {args.report.resolve()} ({len(report['checks'])} checkpoints)")
