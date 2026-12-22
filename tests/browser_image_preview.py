"""Preview, mark, and send full-size images through real Chromium and the chat composer."""
import base64
import copy
import io
from http.server import ThreadingHTTPServer
from pathlib import Path
import sys
import tempfile
import threading

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from PIL import Image
from chat_controls import chat_choice
from playwright.sync_api import expect, sync_playwright
from lazyrig.server import handler
from support import DEFAULT, Service
from test_chat_image_tools import source_image
from test_image_edits import export_fixture


def check_draft_corners(image):
    geometry = image.evaluate("""img => {
        const composer = img.closest('form');
        const outer = composer.getBoundingClientRect(), inner = img.getBoundingClientRect();
        const radius = el => parseFloat(getComputedStyle(el).borderTopLeftRadius);
        const number = img.parentElement.querySelector('.picture-number');
        return {left: inner.left - outer.left, top: inner.top - outer.top,
                radiusDifference: radius(composer) - radius(img),
                badgeMatches: !number || (radius(number) === radius(img) &&
                    number.getBoundingClientRect().bottom === inner.bottom)};
    }""")
    assert geometry['left'] == geometry['top'] == geometry['radiusDifference'] > 0, geometry
    assert geometry['badgeMatches'], geometry


def preview_bitmap(modal):
    """Inspect the bitmap a real right-click reaches, independently of the page screenshot."""
    surface = modal.locator('.preview-surface')
    surface.evaluate("""el => el.addEventListener('contextmenu', event => {
        window.previewContextTarget = event.target;
    }, {once:true})""")
    surface.click(button='right')
    encoded = surface.evaluate("""() => {
        const target = window.previewContextTarget;
        delete window.previewContextTarget;
        if (target instanceof HTMLCanvasElement) return target.toDataURL();
        if (!(target instanceof HTMLImageElement)) throw Error('Right-click missed the image');
        const copy = document.createElement('canvas');
        copy.width = target.naturalWidth;
        copy.height = target.naturalHeight;
        copy.getContext('2d').drawImage(target, 0, 0);
        return copy.toDataURL();
    }""")
    with Image.open(io.BytesIO(base64.b64decode(encoded.split(',')[1]))) as copied:
        return copied.convert('RGBA')


def check_ink_color(modal):
    ink = modal.get_by_label('Ink color')
    ink.fill('#39c256')
    # Compare the swatch after the dialog fades in so the backdrop does not tint its pixels.
    expect(modal).to_have_css('opacity', '1')
    screen = Image.open(io.BytesIO(ink.screenshot())).convert('RGB')
    expected = (57, 194, 86)
    for xy in [(3, screen.height//2), (screen.width//2, 3),
               (screen.width - 4, screen.height//2), (screen.width//2, screen.height - 4)]:
        assert screen.getpixel(xy) == expected, ('Inset ink swatch', xy, screen.getpixel(xy))
    assert screen.getpixel((0, 0)) != expected, 'Color control must keep rounded corners'


def check_toolbar_layout(modal, expected_rows):
    toolbar = modal.locator('.preview-toolbar')
    controls = toolbar.locator('.preview-tools, input, select, .preview-undo, .preview-send')
    boxes = [el.bounding_box() for el in controls.all()]
    assert len(boxes) == 5 and all(boxes)
    assert max(b['height'] for b in boxes) - min(b['height'] for b in boxes) <= 1, boxes
    lines = {}
    for box in boxes:
        lines.setdefault(round(box['y']), []).append(box)
    assert len(lines) in expected_rows, boxes
    bounds = toolbar.bounding_box()
    center = bounds['x'] + bounds['width'] / 2
    for line in lines.values():
        end = line[-1]['x'] + line[-1]['width']
        assert abs((line[0]['x'] + end) / 2 - center) <= 1, line
        assert all(0 < b['x'] - a['x'] - a['width'] <= 16 for a, b in zip(line, line[1:])), line


def check_artifact_caption(figure):
    expect(figure.get_by_role('button', name='Copy image URL')).to_be_visible()
    expect(figure.locator('.artifact-model')).to_be_visible()
    # Final metadata can replace the provisional figure between Playwright calls.
    # Measure the currently mounted pair together. Do not retry the layout assertions.
    boxes = figure.page.wait_for_function("""() => {
        const fig = document.querySelector('.message.assistant figure');
        const pair = ['.artifact-url', '.artifact-model'].map(s => fig?.querySelector(s)?.getBoundingClientRect());
        return pair.every(rect => rect?.width > 0 && rect.height > 0) && pair.map(rect => rect.toJSON());
    }""")
    copy_button, name = boxes.json_value()
    boxes.dispose()
    assert 0 < name['x'] - copy_button['x'] - copy_button['width'] <= 10, (name, copy_button)
    assert abs(name['y'] + name['height']/2 - copy_button['y'] - copy_button['height']/2) <= 1, (name, copy_button)
    expect(figure.locator('figcaption')).not_to_contain_text('GenAI')


def main():
    with tempfile.TemporaryDirectory() as directory:
        config = copy.deepcopy(DEFAULT)
        config.update(data_dir=directory, api_key='fixture-key')
        config['models'][0]['pipeline'] = 'vlm'
        config['models'][1].update(path=str(export_fixture(Path(directory)/'model')), runtime_profile='qwen-image-21',
                                   generation={'width':256,'height':256,'steps':1})
        service=Service(config)
        service.detected.update(openvino_version='core-test', genai_version='genai-test')
        http=ThreadingHTTPServer(('127.0.0.1',0), handler(service))
        thread=threading.Thread(target=http.serve_forever, daemon=True); thread.start()
        try:
            with sync_playwright() as pw:
                browser=pw.chromium.launch()
                page=browser.new_page(viewport={'width':1200,'height':900})
                errors, requests=[], []
                page.on('pageerror', lambda e: errors.append(str(e)))
                page.on('request', lambda r: requests.append(r.url) if r.method=='POST' and '/v1/' in r.url else None)
                page.goto(f'http://127.0.0.1:{http.server_port}')
                page.locator('#client-key').fill(config['api_key']); page.locator('#key-form button').click()
                expect(page.locator('#connection')).to_have_text('Server online')
                expect(page.locator('#backend-version')).to_have_text('core-test\nGenAI genai-test')
                page.locator('nav [data-view="chat"]').click()
                chat_choice(page, 'task', 'edit')
                urls=[source_image((400,200),'blue'),source_image((170,240),'green')]
                page.locator('#chat-files').set_input_files([
                    {'name':name,'mimeType':'image/png','buffer':base64.b64decode(url.split(',')[1])}
                    for name,url in zip(('subject.png','mall.png'),urls)])
                draft=page.locator('#chat-attachments img')
                expect(draft).to_have_count(2)
                check_draft_corners(draft.first)
                page.locator('#chat-prompt').fill('Edit the marked detail.')
                draft.first.press('Enter')
                modal=page.locator('#image-preview')
                send=modal.get_by_role('button',name='Send to chat')
                expect(send).to_be_enabled()
                check_toolbar_layout(modal, expected_rows=(1,))
                blur=modal.evaluate("el=>getComputedStyle(el,'::backdrop').backdropFilter")
                assert 'blur(' in blur
                def drag(start,end):
                    box=modal.locator('.preview-surface').bounding_box()
                    x,y,w,h=(box[k] for k in ('x','y','width','height'))
                    page.mouse.move(x+start[0]*w,y+start[1]*h);page.mouse.down()
                    page.mouse.move(x+end[0]*w,y+end[1]*h,steps=6);page.mouse.up()
                unmarked = preview_bitmap(modal)
                assert unmarked.size == (400, 200) and unmarked.getpixel((3, 3)) == (0, 0, 255, 255)
                check_ink_color(modal)
                modal.get_by_label('Stroke width').select_option('8')
                drag((.2,.25),(.8,.25))
                expect(modal.get_by_role('button',name='Undo')).to_be_enabled()
                marked = preview_bitmap(modal)
                assert marked.size == unmarked.size
                assert marked.getpixel((3, 3)) == unmarked.getpixel((3, 3))
                assert marked.getpixel((200, 50)) == (57, 194, 86, 255), marked.getpixel((200, 50))
                modal.get_by_role('button',name='Undo').click()
                expect(modal.get_by_role('button',name='Undo')).to_be_disabled()
                assert preview_bitmap(modal).tobytes() == unmarked.tobytes()
                modal.get_by_label('Ink color').fill('#ff3a30')
                modal.get_by_role('button',name='Circle').click()
                drag((.25,.25),(.75,.75))
                modal.get_by_role('button',name='Arrow').click()
                drag((.13,.85),(.5,.5))
                send.click()
                expect(modal).to_be_hidden()
                expect(draft).to_have_count(2)
                expect(draft.first).to_have_attribute('alt','subject-marked.png')
                expect(draft.nth(1)).to_have_attribute('src',urls[1])
                expect(page.locator('#chat-prompt')).to_have_value('Edit the marked detail.')
                payload=base64.b64decode(draft.first.get_attribute('src').split(',')[1])
                with Image.open(io.BytesIO(payload)) as im:
                    assert im.size==(400,200)
                    def at(x,y): return im.convert('RGB').getpixel((x,y))
                    def marked_near(x,y):
                        return max(at(x+i,y+j)[0] for i in range(-2,3) for j in range(-2,3))
                    assert at(4,4)==(0,0,255)
                    assert marked_near(100,100)>200, ('circle edge', at(100,100), marked_near(100,100))
                    assert marked_near(200,100)>200, ('arrow tip', at(200,100), marked_near(200,100))
                assert not requests
                page.locator('#chat-send').click()
                result=page.locator('.message.assistant figure img')
                expect(result).to_have_count(1)
                expect(page.locator('figure .artifact-model')).to_have_text('Edited with '+config['models'][1]['name'])
                expect(page.locator('#chat-stop')).to_be_hidden()
                check_artifact_caption(page.locator('.message.assistant figure'))
                path=next((Path(directory)/'artifacts').glob('*.png'))
                original=path.read_bytes()
                page.locator('#chat-prompt').fill('Preserve my follow-up instruction')
                sent=page.locator('.message.user img').nth(1)
                assert sent.evaluate("""el => getComputedStyle(el).borderTopLeftRadius ===
                    getComputedStyle(el.closest('.message-card')).borderTopLeftRadius""")
                sent.click()
                expect(modal.locator('h2')).to_have_text('mall.png')
                page.keyboard.press('Escape');expect(modal).to_be_hidden()
                result.click();expect(send).to_be_enabled()
                with Image.open(io.BytesIO(original)) as saved:
                    expected = saved.convert('RGBA')
                copy_result = preview_bitmap(modal)
                assert copy_result.size == expected.size and copy_result.tobytes() == expected.tobytes()
                drag((.2,.5),(.8,.5))
                marked_result = preview_bitmap(modal)
                assert marked_result.size == expected.size and marked_result.tobytes() != expected.tobytes()
                assert marked_result.getpixel((4, 4)) == expected.getpixel((4, 4))
                send.click();expect(modal).to_be_hidden()
                expect(draft).to_have_count(1)
                expect(page.locator('#chat-prompt')).to_have_value('Preserve my follow-up instruction')
                assert path.read_bytes()==original and len(requests)==1
                page.set_viewport_size({'width':390,'height':844})
                check_draft_corners(draft.first)
                result.click();expect(send).to_be_in_viewport()
                assert modal.evaluate('el=>el.scrollWidth<=el.clientWidth')
                check_toolbar_layout(modal, expected_rows=(2,))
                page.set_viewport_size({'width':320,'height':640})
                check_toolbar_layout(modal, expected_rows=(2, 3))
                expect(send).to_be_in_viewport()
                page.get_by_role('button',name='Close image preview').click()
                check_artifact_caption(page.locator('.message.assistant figure'))
                page.locator('#chat-attachments [data-remove-file]').click()
                expect(draft).to_have_count(0)
                assert not errors,errors
                browser.close()
            print('PASS: keyboard, click, protected result, blur, pen/undo, circle and arrow, image pixels, original dimensions and file, draft order, nested corners on desktop and mobile, no extra inference.')
        finally:
            http.shutdown();http.server_close();thread.join(3);service.close()


if __name__=='__main__':
    main()
