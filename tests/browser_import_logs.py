"""Exercise the Imports view through real Chromium polling of local fixture jobs."""
import copy
import os
import sys
import tempfile
import threading
import time
from http.server import ThreadingHTTPServer
from io import BytesIO
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from PIL import Image
from playwright.sync_api import expect, sync_playwright

from lazyrig.server import handler
from support import DEFAULT, Service


def job(index, phase, first=1, last=110):
    """Use the converter's bounded line window, with a few wrapped messages."""
    log = []
    for number in range(first, last + 1):
        line = f'job-{index} line-{number:04d}'
        if number % 7 == 0:
            line += ' /models/example/export/component' * 8
        log.append(line)
    return dict(id=f'{index:032x}', created=index, destination=f'/models/demo-{index}',
                status=phase, bytes=300, total_bytes=1000, profile='fixture', log=log)


def bottom(log):
    gap = log.evaluate('(el) => el.scrollHeight - el.clientHeight - el.scrollTop')
    return abs(gap) <= 2


def settled(page):
    page.evaluate('() => new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r)))')


def visible_line_offset(log, marker):
    return log.evaluate("""(el, marker) => {
        const walk = document.createTreeWalker(el, NodeFilter.SHOW_TEXT);
        while (walk.nextNode()) {
            const node = walk.currentNode;
            const index = node.textContent.indexOf(marker);
            if (index < 0) continue;
            const range = document.createRange();
            range.setStart(node, index);
            range.setEnd(node, index + marker.length);
            return range.getBoundingClientRect().top - el.getBoundingClientRect().top;
        }
        throw Error('Missing fixture line ' + marker);
    }""", marker)


def run(page, origin, service):
    rows = service.downloads
    first = job(1, 'downloading')
    second = job(2, 'converting')
    rows.save(first)
    rows.save(second)
    errors, import_mutations, log_reads = [], [], []
    page.on('pageerror', lambda error: errors.append(str(error)))
    page.on('request', lambda req: import_mutations.append(req.url)
            if '/api/downloads' in req.url and req.method != 'GET' else None)
    page.on('request', lambda req: log_reads.append(req.url) if req.url.endswith('/log') else None)
    page.route('**/*', lambda route: route.continue_() if route.request.url.startswith(origin + '/') else route.abort())
    page.goto(origin)
    expect(page.locator('#connection')).to_have_text('Server online')
    page.locator('nav [data-view="downloads"]').click()
    source = page.locator('#download-url')
    output = page.locator('#download-destination')
    alias = page.locator('#download-alias')
    # Explicit metadata lookup only. Changing the repository must invalidate the previous selection.
    listings = []
    def variants(route):
        listings.append(route.request.post_data_json)
        route.fulfill(json={'revision': 'a' * 40,
                            'files': [{'file': 'alternate.gguf', 'parts': 1, 'size_bytes': 4000},
                                      {'file': 'partial.gguf', 'parts': 2, 'size_bytes': 100, 'missing': 'part2'}]})
    page.route('**/api/models/inspect', variants)
    source.fill('https://huggingface.co/example/variants')
    files = page.locator('#gguf-file')
    assert not listings
    page.locator('#gguf-list').click()
    files.select_option('alternate.gguf')
    expect(files.locator('option[value="partial.gguf"]')).to_be_disabled()
    expect(page.locator('#download-form [name=conversion]')).to_be_disabled()
    expect(alias).to_have_value('alternate')
    assert len(listings) == 1 and listings[0]['purpose'] == 'gguf_files'
    source.fill('https://huggingface.co/example/a/resolve/main/chosen.gguf')
    expect(files).to_be_hidden()
    expect(alias).to_have_value('chosen')
    expect(page.locator('#download-form [name=conversion]')).to_be_disabled()
    page.unroute('**/api/models/inspect', variants)
    source.fill('https://huggingface.co/black-forest-labs/FLUX.2-klein-9B')
    expect(page.locator('#download-form [name=conversion]')).to_be_enabled()
    expect(files).to_have_value('')
    initial = output.input_value()
    assert initial.endswith('FLUX.2-klein-9B')
    source.fill('https://huggingface.co/black-forest-labs/FLUX.2-klein-4B')
    expect(source).to_be_focused()
    expect(output).to_have_value(initial.replace('klein-9B', 'klein-4B'))
    expect(alias).to_have_value('FLUX.2-klein-4B')
    output.fill('D:/exports/my-custom-export')
    source.fill(r'C:\HF models\FLUX.2-klein-9B')
    expect(alias).to_have_value('FLUX.2-klein-9B')
    expect(output).to_have_value('D:/exports/my-custom-export')
    expect(page.locator('[name="revision"]')).to_be_disabled()
    output.fill('')
    alias.fill('my-model')
    source.fill('https://huggingface.co/black-forest-labs/FLUX.2-klein-4B')
    expect(output).to_have_value(initial.replace('klein-9B', 'klein-4B'))
    expect(alias).to_have_value('my-model')
    expect(page.locator('[name="revision"]')).to_be_enabled()
    page.get_by_role('button', name='Browse source folders').click()
    expect(page.locator('#folder-title')).to_have_text('Choose a source folder or GGUF file')
    page.locator('#folder-path').fill(service.config['data_dir'])
    page.locator('#folder-go').click()
    expect(page.locator('#folder-path')).to_have_value(service.config['data_dir'])
    # Wait for the folder listing, not just the editable path field.
    page.wait_for_function('path => folderState.path === path', arg=service.config['data_dir'])
    page.locator('#folder-select').click()
    expect(page.locator('#folder-dialog')).to_be_hidden()
    expect(source).to_have_value(service.config['data_dir'])
    assert output.input_value().endswith('-ov')

    def details(record):
        return page.locator(f'details[data-download-log="{record["id"]}"]')

    detail_a, detail_b = details(first), details(second)
    card = page.locator('.download-row').filter(has=detail_b)
    now = time.time()
    second.update(created=now-150, last_log_at=now-75, compression_pass_finished=True,
                  converter_activity={'checked_at': now, 'signal': 'quiet', 'idle_seconds': 70,
                                      'idle_limit_seconds': 600, 'output_files': 2, 'output_bytes': 4*1024**2})
    rows.save(second)
    expect(card.locator('[data-import-signal]')).to_contain_text('No converter activity for 1m 10s', timeout=7000)
    expect(card.locator('[data-import-timing]')).to_contain_text('4.0 MiB in 2 export files')
    expect(card.locator('[data-import-timing]')).to_contain_text('Weight-compression pass completed')
    expect(card.locator('progress')).to_have_css('animation-play-state', 'paused')
    second['converter_activity'].update(signal='cpu', idle_seconds=0, checked_at=time.time())
    rows.save(second)
    expect(card.locator('[data-import-signal]')).to_have_text('Converter using CPU', timeout=7000)
    expect(card.locator('progress')).to_have_css('animation-play-state', 'running')
    state_url = '**/api/state?summary=dashboard'
    page.route(state_url, lambda route: route.abort())
    expect(card.locator('[data-import-signal]')).to_contain_text('Live connection lost', timeout=7000)
    expect(card.locator('progress')).to_have_css('animation-play-state', 'paused')
    page.unroute(state_url)
    expect(page.locator('#connection')).to_have_text('Server online', timeout=7000)
    a, b = detail_a.locator('.conversion-log'), detail_b.locator('.conversion-log')
    assert not log_reads, 'Collapsed imports fetched logs during dashboard polls'
    for detail, log in [(detail_a, a), (detail_b, b)]:
        detail.locator('summary').click()
        expect(log).to_be_visible()
        expect(log).to_contain_text('line-0110')
        settled(page)
        assert bottom(log), 'Opening a long log must show its last line'

    def progress(record):
        return page.locator('.download-row').filter(has=details(record)).locator('progress')

    bar = progress(first)
    expect(bar).to_have_attribute('value', '300')
    expect(bar).to_have_attribute('max', '1000')
    a.focus()
    a.hover()
    page.mouse.wheel(0, -280)
    page.wait_for_function('(sel) => { const el=document.querySelector(sel); return el.scrollHeight-el.clientHeight-el.scrollTop > 200; }',
                           arg=f'[data-download-log="{first["id"]}"] .conversion-log')
    settled(page)
    held = a.evaluate('el => el.scrollTop')
    assert held > 10
    first = job(1, 'converting', last=120)
    first.update(bytes=1000)
    rows.save(first)
    rows.save(job(2, 'converting', last=120))
    rows.save(job(3, 'queued', last=0))
    expect(a).to_contain_text('job-1 line-0120', timeout=7000)
    expect(b).to_contain_text('job-2 line-0120')
    settled(page)
    assert abs(a.evaluate('el => el.scrollTop') - held) <= 2, 'Reading position moved after append'
    assert bottom(b), 'Other open jobs must independently follow new lines'
    expect(a).to_be_focused()
    assert bar.evaluate('el => el.matches(":indeterminate")'), 'Conversion reused the completed download percentage'

    expect(bar).to_have_attribute('aria-label', 'Converting to OpenVINO')
    assert bar.evaluate("el => el.getAnimations().some(a => a.playState === 'running')")
    page.emulate_media(reduced_motion='reduce')
    assert not bar.evaluate("el => el.getAnimations().some(a => a.playState === 'running')")
    strip = Image.open(BytesIO(bar.screenshot())).convert('RGB')
    colors = {rgb: count for count, rgb in strip.getcolors(strip.width * strip.height)}
    assert colors.get((151, 94, 52), 0) > strip.width, 'The dark activity stripe must remain visible'
    assert colors.get((173, 114, 70), 0) > strip.width, 'The lighter activity stripe must remain muted'
    page.emulate_media(reduced_motion='no-preference')

    # The backend only returns the newest 120 lines. Preserve a visible line
    # across head eviction, including wrapped text, not just a pixel offset.
    marker = next(f'job-1 line-{n:04d}' for n in range(60, 120)
                  if 12 < visible_line_offset(a, f'job-1 line-{n:04d}') < a.evaluate('e => e.clientHeight') - 20)
    offset = visible_line_offset(a, marker)
    rows.save(job(1, 'converting', first=11, last=130))
    rows.save(job(2, 'converting', first=11, last=130))
    expect(a).to_contain_text('job-1 line-0130', timeout=7000)
    expect(b).to_contain_text('job-2 line-0130')
    settled(page)
    assert abs(visible_line_offset(a, marker) - offset) <= 2, 'Visible log line moved when old lines expired'
    assert bottom(b)
    page.route(state_url, lambda route: route.abort())
    page.evaluate('refresh()')
    expect(page.locator('#connection')).to_have_text('Disconnected')
    rows.save(job(1, 'converting', first=12, last=131))
    page.unroute(state_url)
    page.evaluate('refresh()')
    expect(a).to_contain_text('line-0131')
    assert abs(visible_line_offset(a, marker) - offset) <= 2
    assert bottom(b)

    frame = a.locator('..')
    for width in (1440, 390):
        page.set_viewport_size({'width': width, 'height': 900})
        settled(page)
        inner = a.bounding_box()
        outer = frame.bounding_box()
        assert outer['x'] < inner['x'] and inner['x'] + inner['width'] < outer['x'] + outer['width']
        assert outer['y'] < inner['y'] and inner['y'] + inner['height'] < outer['y'] + outer['height']
        assert frame.evaluate('(el) => parseFloat(getComputedStyle(el).borderTopRightRadius)') > 0
        assert frame.evaluate('(el) => ["hidden","clip"].includes(getComputedStyle(el).overflowY)')
        assert a.evaluate('(el) => el.offsetWidth > el.clientWidth'), 'Native scrollbar has no internal gutter'

    a.hover()
    page.mouse.wheel(0, 15000)
    page.wait_for_function('(sel) => {const e = document.querySelector(sel); return e.scrollHeight - e.scrollTop - e.clientHeight <= 2;}',
                           arg=f'[data-download-log="{first["id"]}"] .conversion-log')
    rows.save(job(1, 'converting', first=21, last=140))
    expect(a).to_contain_text('line-0140', timeout=7000)
    settled(page)
    assert bottom(a), 'Manual return to bottom must resume following'
    detail_a.locator('summary').click()
    rows.save(job(1, 'validating', first=26, last=145))
    expect(page.locator('.download-row').filter(has=detail_a)).to_contain_text('Validating export', timeout=7000)
    expect(a).to_be_hidden()
    detail_a.locator('summary').click()
    expect(a).to_contain_text('line-0145')
    settled(page)
    assert bottom(a), 'Reopening a log must follow its latest line'

    rows.save(job(1, 'completed', first=27, last=146))
    expect(a).to_contain_text('line-0146', timeout=7000)
    expect(bar).to_be_hidden()
    assert bottom(a)
    detail_b.locator('summary').click()
    for i in range(10, 55):
        rows.save(job(i, 'completed', last=2))
    page.evaluate('refresh()')
    more = page.get_by_role('button', name='Load older imports')
    expect(more).to_be_visible()
    before = len(log_reads)
    more.click()
    expect(page.locator('.download-row')).to_have_count(42)
    more.click()
    expect(page.locator('.download-row')).to_have_count(48)
    expect(more).to_be_hidden()
    assert len(log_reads) == before, 'Opening older history fetched collapsed or previously settled logs'
    page.set_viewport_size({'width': 1440, 'height': 900})
    page.locator('nav [data-view="chat"]').click()
    plus = page.locator('#chat-new')
    def check_icon_only(background):
        expect(plus).to_have_css('background-color', background)
        expect(plus).to_have_css('border-top-width', '1px')
        expect(plus).to_have_css('outline-style', 'none')
        expect(plus).to_have_css('box-shadow', 'none')
        expect(plus).to_have_css('width', '34px')
        expect(plus).to_have_css('height', '34px')

    check_icon_only('rgb(34, 40, 44)')
    plus.hover()
    expect(plus.locator('svg')).to_have_css('stroke', 'rgb(196, 204, 206)')
    check_icon_only('rgb(44, 52, 57)')
    page.mouse.move(1, 1)
    expect(plus).not_to_have_css('color', 'rgb(255, 179, 107)')
    plus.focus()
    page.keyboard.press('Shift+Tab')
    page.keyboard.press('Tab')
    expect(plus).to_be_focused()
    expect(plus).to_have_css('outline-style', 'none')
    assert plus.evaluate("e=>e.matches(':focus-visible')&&getComputedStyle(e).backgroundImage.includes('linear-gradient')")
    expect(plus).to_have_css('border-top-left-radius', '50%')
    assert not import_mutations, import_mutations
    check_ratio_form(page, origin)
    assert not errors, errors


def check_ratio_form(page, origin):
    page.locator('nav [data-view="downloads"]').click()
    form = page.locator('#download-form')
    form.locator('summary').click()
    precision = form.locator('[name=precision]')
    conversion = form.locator('[name=conversion]')
    ratio = form.locator('[name=ratio]')
    register = form.locator('[name=register]')
    register.uncheck()
    expect(ratio).to_be_hidden()
    precision.select_option('int4')
    expect(ratio).to_be_visible()
    ratio.fill('0')
    assert not ratio.evaluate('el => el.checkValidity()')
    ratio.fill('1.1')
    assert not ratio.evaluate('el => el.checkValidity()')
    ratio.fill('1')
    assert ratio.evaluate('el => el.checkValidity()')
    ratio.fill('0.8')
    conversion.select_option('never')
    expect(ratio).to_be_hidden()
    expect(ratio).to_be_disabled()
    conversion.select_option('auto')
    expect(ratio).to_have_value('0.8')
    url = origin + '/api/downloads'
    page.route(url, lambda route: route.fulfill(status=202, json={'id': 'form-check'}))
    for weight_format, value, expected in [('int4', '0.8', .8), ('int4', '', None), ('int8', '', None)]:
        precision.select_option(weight_format)
        if weight_format == 'int4':
            ratio.fill(value)
        with page.expect_response(lambda response: response.url == url) as received:
            form.get_by_role('button', name='Import model', exact=True).click()
        payload = received.value.request.post_data_json
        assert payload['precision'] == weight_format
        if expected is None:
            assert 'ratio' not in payload
        else:
            assert payload['ratio'] == expected
    page.unroute(url)


def main():
    with tempfile.TemporaryDirectory() as directory:
        config = copy.deepcopy(DEFAULT)
        config['data_dir'] = directory
        service = Service(config)
        server = ThreadingHTTPServer(('127.0.0.1', 0), handler(service))
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with sync_playwright() as playwright:
                browser = playwright.chromium.launch(executable_path=os.environ.get('CHROMIUM_EXECUTABLE'),
                                                     ignore_default_args=['--hide-scrollbars'])
                page = browser.new_page(viewport={'width': 1440, 'height': 900})
                run(page, f'http://127.0.0.1:{server.server_port}', service)
                browser.close()
        finally:
            server.shutdown()
            server.server_close()
            thread.join(3)
            service.close()
    print('PASS: Chromium import logs, concurrent polling, completed jobs and chat hover')


if __name__ == '__main__':
    main()
