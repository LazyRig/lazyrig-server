"""Real composer and HTTP paths with synthetic media and a recording fixture worker."""
import base64
import copy
import json
import os
from pathlib import Path
import sys
import tempfile
import threading
from http.server import ThreadingHTTPServer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from playwright.sync_api import sync_playwright, expect
from lazyrig.server import handler
from media_fixtures import BLUE, RED, fake_video_export, image, movie, pdf, scan
from support import DEFAULT, FixtureWorker, Service


def run(page, base, calls):
    submissions, errors, external = [], [], []
    page.on("pageerror", lambda err: errors.append(str(err)))
    def route(req):
        if not req.url.startswith((base + "/", "data:", "blob:")):
            external.append(req.url.partition("?")[0])
        if req.url == base + "/v1/chat/completions" and req.method == "POST":
            submissions.append(req.post_data_json)
    page.on("request", route)
    page.set_default_timeout(12_000)
    page.goto(base)
    model = page.locator("#chat-model")
    attach = page.locator("#chat-attach")
    input_file = page.locator("#chat-files")
    prompt = page.locator("#chat-prompt")
    cards = page.locator("#chat-attachments .attachment")
    send = page.locator("#chat-send")
    toast = page.locator("#toast")

    def open_chat():
        expect(page.locator("#connection")).to_have_text("Server online")
        page.locator('nav [data-view="chat"]').click()
        expect(send).to_be_enabled()

    def request(text="", keyboard=True):
        prompt.fill(text)
        with page.expect_response(lambda res: res.url == base + "/v1/chat/completions") as response:
            if keyboard:
                prompt.press("Enter")
            else:
                send.click()
        assert response.value.ok, response.value.status
        expect(page.locator(".message.assistant").last).to_contain_text("Test worker response.", timeout=18_000)
        expect(page.locator("#chat-stop")).to_be_hidden()
        expect(page.locator(".job-error")).to_have_count(0)
        return [x for x in submissions[-1]["messages"] if x["role"] == "user"]

    def drop(name, mime, data):
        page.locator("#chat-composer").evaluate("""(el,[n,t,s])=>{
            const d=new DataTransfer();
            d.items.add(new File([Uint8Array.from(atob(s),v=>v.charCodeAt(0))],n,{type:t}));
            el.dispatchEvent(new DragEvent('dragover',{dataTransfer:d,bubbles:true,cancelable:true}));
            el.dispatchEvent(new DragEvent('drop',{dataTransfer:d,bubbles:true,cancelable:true}));
        }""", [name, mime, base64.b64encode(data).decode()])

    def clip(color=(RED, BLUE)):
        return dict(name="order.mp4", mimeType="video/mp4", buffer=movie(color))

    def capture(name):
        out = os.getenv("MEDIA_QA_SCREENSHOTS")
        if out:
            page.locator("#chat-composer").screenshot(path=str(Path(out) / (name + ".png")))

    open_chat()
    model.select_option("fixture-v")
    expect(attach).to_be_visible()
    assert all(s in input_file.get_attribute("accept") for s in ("image/png", ".pdf", ".mp4", ".md"))
    with page.expect_file_chooser() as picker:
        attach.click()
    picker.value.set_files([dict(name="one.png", mimeType="image/png", buffer=image()),
                            clip(), dict(name="story.pdf", mimeType="application/pdf", buffer=pdf())])
    expect(cards).to_have_count(3)
    drop("summary.md", "text/markdown", b"TAIL_93")
    expect(cards).to_have_count(4)
    expect(cards.nth(1)).to_contain_text("8 frames")
    expect(cards.nth(2)).to_contain_text("story.pdf")
    expect(cards.nth(3)).to_contain_text("summary.md")
    capture("attachments")
    page.set_viewport_size({"width": 392, "height": 844})
    expect(cards.nth(3)).to_be_visible()
    assert page.locator("#chat-composer").evaluate("el => el.scrollWidth <= el.clientWidth + 1")
    capture("attachments-compact")
    page.set_viewport_size({"width": 1430, "height": 950})
    page.wait_for_function("""()=>new Promise(resolve=>{
      let req=indexedDB.open('lazyrig-chat');
      req.onsuccess=()=>{
        let db=req.result;
        let t=db.transaction('threads').objectStore('threads').get(localStorage.getItem('lazyrig.chat'));
        t.onsuccess=()=>{db.close();resolve(t.result?.runtimeDraft?.length===4)};
      };
    })""")
    page.reload()
    open_chat()
    expect(cards).to_have_count(4)
    first = request("Compare the order.", keyboard=False)
    assert len(first) == 1
    payload = first[0]["content"]
    assert [p["type"] for p in payload] == ["text", "image_url", "video_frames", "text", "text"]
    assert len(payload[2]["video_frames"]["frames"]) == 8
    assert "WILLOW-1754" in payload[3]["text"] and "TAIL_93" in payload[4]["text"]
    counts=[(len(q.get("images", [])),len(q.get("videos",[]))) for q in calls]
    assert counts == [(1,1)], (counts,page.locator("#chat-messages").inner_text()[-630:], errors)
    assert len(calls[0]["videos"][0]["frames"]) == 8
    assert "<ov_genai_image_0>\n<ov_genai_video_0>" in calls[0]["messages"][-1]["content"]
    assert "video/mp4" not in json.dumps(first)
    # Exercise the direct, local transport and context budget as a separate
    # client would, without asking for a second inference or loading a model.
    def post(path, body):
        return page.evaluate("""async ([path,body])=>{
          const r=await fetch(path,{method:"POST",headers:{"Content-Type":"application/json"},
            body:JSON.stringify(body)});
          return [r.status,await r.json()];
        }""", [path, body])

    status, ctx = post("/api/context", dict(model="fixture-v", messages=first, max_tokens=80))
    assert status == 200, (status, str(ctx)[:120])
    assert (ctx["video_count"], ctx["video_frames"], ctx["image_count"]) == (1, 8, 1)
    assert ctx["accuracy"] == "estimated-multimodal" and ctx["fits"] is None
    status, reason = post("/api/context", dict(model="fixture-v", messages=first, max_tokens=4090))
    assert 400 <= status < 500 and "visual tokens" in str(reason), (status, str(reason)[:120])
    status, reason = post("/api/chat/attachments", dict(model="fixture-v", name="demo.mp4", data="https://invalid.example/movie.mp4"))
    assert 400 <= status < 500 and "base64" in str(reason)
    status, reason = post("/api/context", dict(model="fixture-v", messages=[
        dict(role="user", content=[dict(type="video_frames", video_frames=dict(frames=["file:///invalid.png"]*4, fps=2.))])]))
    assert 400 <= status < 500 and "PNG" in str(reason)
    assert len(calls) == 1
    page.reload()
    open_chat()
    expect(page.locator(".message.user .chat-file-chip")).to_have_count(3)
    expect(page.locator(".message.user img[data-image-preview]")).to_have_count(1)
    repeat = request("What was the key?")
    assert repeat[0] == first[0] and len(calls[1]["videos"]) == 1
    model.select_option("plain")
    prompt.fill("test blocked")
    send.click()
    expect(toast).to_contain_text("contains video")
    assert len(submissions) == 2
    page.locator("#chat-new").click()
    model.select_option("plain")
    assert ".txt" in input_file.get_attribute("accept") and ".mp4" not in input_file.get_attribute("accept")
    drop("order.mp4", "video/mp4", movie())
    expect(toast).to_contain_text("native video")
    drop("scan.pdf", "application/pdf", scan())
    expect(toast).to_contain_text("OCR")
    drop("unknown.exe", "application/octet-stream", b"MZ\x90\0")
    expect(toast).to_contain_text("supported text")
    drop("bad.txt", "text/plain", b"MZ\0")
    expect(toast).to_contain_text("binary")
    expect(cards).to_have_count(0)
    drop("report.txt", "text/plain", b"MARK_COPPER_0039")
    expect(cards).to_have_count(1)
    assert prompt.evaluate("e=>!e.required")
    page.locator("#chat-attachments [data-remove-file]").click()
    assert prompt.evaluate("e=>e.required")
    prompt.fill("")
    send.click()
    assert len(submissions) == 2
    drop("report.txt", "text/plain", b"MARK_COPPER_0039")
    expect(cards).to_have_count(1)
    item = request()
    assert "MARK_COPPER_0039" in item[0]["content"][0]["text"] and not calls[-1].get("videos")
    page.locator("#chat-new").click()
    model.select_option("fixture-v")
    drop("reversed.mp4", "video/mp4", movie([BLUE, RED]))
    expect(cards).to_have_count(1)
    assert prompt.evaluate("e=>!e.required")
    reverse = request()
    assert len(reverse[0]["content"]) == 1 and reverse[0]["content"][0]["type"] == "video_frames"
    assert calls[0]["videos"][0]["sha256"] != calls[-1]["videos"][0]["sha256"]
    assert len(submissions) == len(calls) == 4 and not external and not errors, (external, errors)
    return dict(accepted=len(submissions), image_counts=[len(c["images"]) for c in calls],
                clips=[len(c.get("videos", [])) for c in calls], no_external_requests=True, reload=True,
                picker=True, ondrop=True, preflight=True, rejected=["scan", "wrong model", "executable", "binary text"])


def main():
    with tempfile.TemporaryDirectory() as directory:
        cfg = copy.deepcopy(DEFAULT)
        cfg["data_dir"] = directory
        text = cfg["models"][0]
        cfg["models"] = [dict(text, **fake_video_export(Path(directory) / "sample"), id="fixture-v"),
                         dict(text, id="plain")]
        service = Service(cfg)
        calls = []
        class Recorder(FixtureWorker):
            def run(self, request, timeout, cancelled):
                calls.append(copy.deepcopy(request["prepared"]))
                yield from super().run(request, timeout, cancelled)
        service.scheduler.factory = Recorder
        server = ThreadingHTTPServer(("127.0.0.1", 0), handler(service))
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with sync_playwright() as pw:
                br = pw.chromium.launch(executable_path=os.getenv("CHROMIUM_EXECUTABLE"),
                                        args=["--disable-gpu", "--disable-background-networking"])
                page = br.new_page(viewport={"width": 1430, "height": 950})
                payload = run(page, f"http://127.0.0.1:{server.server_port}", calls)
                print(json.dumps(dict(browser=br.version, **payload)))
                br.close()
        finally:
            server.shutdown()
            server.server_close()
            thread.join(3)
            service.close()


if __name__ == "__main__":
    main()
