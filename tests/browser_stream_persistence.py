"""Actual browser + SQLite + local job API with a deterministic vision worker.
No actual model or GPU required. Use --baseline only against the pre-fix code.
"""

import argparse
from contextlib import ExitStack
from http.server import ThreadingHTTPServer
from pathlib import Path
import io
import json
import os
import random
import struct
import tempfile
import threading
import time
from PIL import Image, ImageDraw
from playwright.sync_api import sync_playwright, expect
from browser_device_placement import fixture_config
from support import FixtureWorker, Service
from lazyrig.server import handler
from lazyrig import __build__
from lazyrig.worker import Cancelled

MEASURE = r"""
(() => {
  const native=IDBObjectStore.prototype.put;
  window.idbProbe=[];
  IDBObjectStore.prototype.put=function(value,...more){
    const result=native.call(this,value,...more);
    if(this.name==='threads'&&this.transaction.db.name==='lazyrig-chat'){
      const t=value.messages.at(-1)||{};
      const row={at:Math.round(performance.now()),status:t.status||'', id:t.workflow?.step?.id||t.jobId||'',
        bytes:new TextEncoder().encode(JSON.stringify(value)).length,accepted:!!t.workflow?.step?.accepted};
      this.transaction.addEventListener('complete',()=>window.idbProbe.push(row));
    }
    return result;
  };
  window.readSaved=()=>new Promise((resolve,reject)=>{
    const req=indexedDB.open('lazyrig-chat');
    req.onsuccess=()=>{
      const db=req.result;
      const tx=db.transaction('threads');
      const r=tx.objectStore('threads').get(localStorage.getItem('lazyrig.chat'));
      r.onsuccess=()=>{
        const user=r.result?.messages?.at(-2), bot=r.result?.messages?.at(-1);
        resolve({content:bot?.content, reasoning:bot?.reasoning||'', state:bot?.status,
          id:bot?.workflow?.step?.id||bot?.jobId, accepted:bot?.workflow?.step?.accepted,
          draft:r.result?.draft, attachment:user?.attachments?.length, messages:r.result?.messages?.length,
          artifacts:bot?.artifacts?.length, cursor:bot?.workflow?.step?.seq||0});
      };
      r.onerror=()=>reject(r.error);
      tx.oncomplete=()=>db.close();
    };
  });
})();
"""


DROP_SSE = r"""
(() => {
  const original=window.fetch;
  let cut=false;
  window.fetch=async function(...args){
    const response=await original.apply(window,args);
    if(cut||!String(args[0]).includes('/events?after=')||!response.ok) return response;
    cut=true;
    const input=response.body.getReader(), decoder=new TextDecoder();
    let chunks=0;
    return new Response(new ReadableStream({
      async pull(controller){
        const {value,done}=await input.read();
        if(done){controller.close();return;}
        if(decoder.decode(value).includes('"kind": "text"') && ++chunks===3){
          await input.cancel().catch(()=>{});
          window.didCutSSE=true;
          controller.error(new TypeError('Injected subscriber loss'));
          return;
        }
        controller.enqueue(value);
      }
    }),{headers:response.headers,status:response.status});
  };
})();
"""

# Simulate a client process lost without pagehide or a graceful checkpoint.
NO_HIDE = "addEventListener('pagehide',e=>e.stopImmediatePropagation(),true)"
LEGACY = r"""
() => new Promise((resolve,reject)=>{
  const req=indexedDB.open('lazyrig-chat');
  req.onsuccess=()=>{
    const db=req.result, tx=db.transaction('threads','readwrite');
    const st=tx.objectStore('threads'), r=st.get(localStorage.getItem('lazyrig.chat'));
    r.onsuccess=()=>{
      const t=r.result, bot=t.messages.at(-1);
      bot.jobId=bot.workflow.step.id;
      delete bot.workflow;
      bot.status='running'; bot.seq=0;
      st.put(t);
    };
    tx.oncomplete=()=>{db.close();resolve();};
    tx.onerror=()=>reject(tx.error);
  };
})
"""


# Synthetic legacy partials. The browser will reread them without a pagehide
# overwrite. Use the same storage and request builder as resumed conversations.
PARTIALS = r"""
() => new Promise((resolve,reject)=>{
  const req=indexedDB.open('lazyrig-chat');
  req.onsuccess=()=>{
    const db=req.result, tx=db.transaction('threads','readwrite');
    const st=tx.objectStore('threads'), r=st.get(localStorage.getItem('lazyrig.chat'));
    r.onsuccess=()=>{
      const t=r.result;
      const add=(id,props)=>{
        t.messages.push({id:'user-'+id,task:'chat',role:'user',content:id,attachments:[]},
          {id:'bot-'+id,task:'chat',role:'assistant',status:'cancelled',content:'',stopRequested:true,...props});
      };
      add('steer',{content:'VISIBLE_END<tool_call>{"name":"BAD_UNFINISHED',
        steering:[{id:'n',text:'STEER_77',status:'applied',previousReply:'BEFORE_77',attachments:[]}]});
      add('hidden',{content:'<think>BAD_REASONING',reasoning:'BAD_PRIVATE'});
      add('json',{content:'{"name":"BAD_ACTION","arguments":{'});
      add('queue',{content:'BAD_PENDING',workflow:{version:2,step:{kind:'chat'},callQueue:[{id:'BAD_CALL'}]}});
      add('failure',{status:'failed',stopRequested:false,content:'BAD_ERROR'});
      st.put(t);
    };
    tx.oncomplete=()=>{db.close();resolve();};
    tx.onerror=()=>reject(tx.error);
  };
})
"""


class Quiet(ThreadingHTTPServer):
    def handle_error(self, request, client_address):
        import sys

        if not isinstance(sys.exc_info()[1], (ConnectionResetError, BrokenPipeError, ConnectionAbortedError)):
            super().handle_error(request, client_address)


def screenshot():
    img = Image.frombytes("RGB", (768, 448), random.Random(1729).randbytes(768 * 448 * 3))
    ui = ImageDraw.Draw(img)
    ui.rectangle((0, 0, 768, 54), fill="#122436")
    ui.text((18, 18), "Synthetic screenshot  /  PREVIEW", fill="white")
    b = io.BytesIO()
    img.save(b, format="PNG")
    return {"name": "fixture-screen.png", "mimeType": "image/png", "buffer": b.getvalue()}


def wal_state(path):
    # Passive observations, never change journal, checkpoint or sync modes.
    try:
        with path.with_name(path.name + "-shm").open("rb", buffering=0) as f:
            h = f.read(96)
        if len(h) != 96 or h[:48] != h[48:] or not h[12]:
            return None
        page = struct.unpack_from("=H", h, 14)[0]
        return (h[32:40].hex(), struct.unpack_from("=I", h, 16)[0], 65536 if page == 1 else page)
    except OSError:
        return None


def wait(page, test, limit=24):
    end = time.monotonic() + limit
    while time.monotonic() < end:
        if test():
            return
        page.wait_for_timeout(25)
    raise AssertionError("Timed out: " + page.locator("body").inner_text()[-560:])


def run(
    baseline=False, reconnect=False, scenario="complete", count=180, delay=0.034, legacy=False, drop=False, draft=False,
    follow_up=False, stop_preview=False,
):
    with ExitStack() as stack:
        root = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        config = fixture_config(root)
        config["models"][0].update(pipeline="vlm", context_limit=65536, generation={"max_tokens": 20000})
        service = Service(config, restore=False)
        stack.callback(service.close)
        started = threading.Event()
        send = threading.Event()
        finish = threading.Event()
        waiting = threading.Event()
        midway = threading.Event()
        resume = threading.Event()
        trials = []
        # Exercise real reasoning/content separation, including on Stop. The
        # follow-up checks only inspect synthetic data generated by this fixture.
        prefix = "<think>INNER_739_PRIVATE</think>" if follow_up else ""
        rows = []
        observations = []
        sql = {"commits": 0, "jobs": 0, "inserts": 0}
        dbpath = Path(config["data_dir"]) / "state.sqlite3"

        def record(sqltext):
            if sqltext == "COMMIT":
                sql["commits"] += 1
            if sqltext.startswith("BEGIN"):
                observations.append(wal_state(dbpath))
            if sqltext.startswith("INSERT OR REPLACE INTO jobs"):
                sql["jobs"] += 1
            if sqltext.startswith("INSERT INTO events"):
                sql["inserts"] += 1

        def block(event, cancelled):
            deadline = time.monotonic() + 45
            while not event.wait(0.01):
                if cancelled.is_set():
                    raise Cancelled()
                assert time.monotonic() < deadline

        def factory(*args):
            worker = FixtureWorker(*args)

            def generate(req, timeout, cancelled):
                trials.append(len(req["prepared"]["images"]))
                if follow_up and len(trials) > 1:
                    yield {"kind": "result", "text": "TRACK_REPLY_" + str(len(trials)),
                           "generated_tokens": 4, "accuracy": "fixture"}
                    return
                started.set()
                block(send, cancelled)
                for n in range(1, count + 1):
                    if cancelled.is_set():
                        raise Cancelled()
                    if n == count // 2 and reconnect:
                        midway.set()
                        block(resume, cancelled)
                    chunk = "Report " + str(n).zfill(4) + " " + ("elm cedar oak. " * 10) + "\n"
                    if follow_up and n == 1:
                        chunk = "Lantern_739 still burned in the window. " + chunk
                    rows.append(chunk)
                    yield {
                        "kind": "text",
                        "text": prefix + "".join(rows),
                        "generated_tokens": n * 100,
                        "accuracy": "fixture",
                    }
                    time.sleep(delay)
                waiting.set()
                block(finish, cancelled)
                if scenario == "failure":
                    raise RuntimeError("Fixture failed after streaming")
                if cancelled.is_set():
                    raise Cancelled()
                yield {
                    "kind": "result",
                    "text": prefix + "".join(rows),
                    "generated_tokens": count * 100,
                    "accuracy": "fixture",
                }

            worker.run = generate
            return worker

        service.scheduler.factory = factory
        http = Quiet(("127.0.0.1", 0), handler(service))
        thread = threading.Thread(target=http.serve_forever, daemon=True)
        thread.start()
        stack.callback(http.server_close)
        stack.callback(thread.join)
        stack.callback(http.shutdown)
        p = stack.enter_context(sync_playwright())
        browser = p.chromium.launch(headless=True, executable_path=os.environ.get("CHROMIUM_EXECUTABLE"))
        stack.callback(browser.close)
        for gate in (send, resume, finish):
            stack.callback(gate.set)
        context = browser.new_context(viewport={"width": 1360, "height": 920})
        context.add_init_script(MEASURE)
        if reconnect or follow_up:
            context.add_init_script(NO_HIDE)
        if drop:
            context.add_init_script(DROP_SSE)
        page = context.new_page()
        errors = []
        sent = []
        sse = []
        page.set_default_timeout(12000)
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.on(
            "request",
            lambda r: sent.append(r.post_data_json["messages"] if follow_up else r.url)
            if r.method == "POST" and r.url.endswith("/v1/chat/completions")
            else None,
        )
        page.on("request", lambda r: sse.append(r.url.split("?")[-1]) if "/events?" in r.url else None)
        url = f"http://127.0.0.1:{http.server_port}/"

        def open_chat():
            page.goto(url, wait_until="domcontentloaded")
            expect(page.locator("#connection")).to_have_text("Server online")
            page.locator('nav [data-view="chat"]').click()
            page.wait_for_function("()=>!!localStorage.getItem('lazyrig.chat')")

        open_chat()
        page.locator("#chat-files").set_input_files(screenshot())
        expect(page.locator("#chat-attachments img")).to_have_count(1)
        page.locator("#chat-prompt").fill("Summarize the synthetic screen.")
        page.locator("#chat-send").click()
        wait(page, lambda: started.is_set(), 10)
        wait(page, lambda: page.evaluate("async()=>!!(await readSaved()).accepted"))
        page.wait_for_timeout(700)
        pre = page.evaluate("readSaved()")
        assert pre["id"] and pre["messages"] == 2 and pre["attachment"] == 1 and pre["accepted"], pre
        jid = pre["id"]
        assert trials == [1] and len(sent) == 1, (trials, sent)
        before = page.evaluate("idbProbe.length")
        service.store.db.set_trace_callback(record)
        first = wal_state(dbpath)
        t0 = time.monotonic()
        send.set()
        if reconnect:
            wait(page, midway.is_set)
            page.wait_for_timeout(220)
            # Do not manufacture a durable progress snapshot before resuming.
            latest = page.evaluate("readSaved()")
            assert latest["id"] == jid and not latest["content"], latest
            if draft:
                # An explicit user edit during inference is a real checkpoint.
                # The subscription resumes from its durable intermediate cursor.
                page.locator("#chat-prompt").fill("Another question while you finish…")
                wait(page, lambda: page.evaluate("async()=> (await readSaved()).draft") == "Another question while you finish…")
                edited = page.evaluate("readSaved()")
                assert edited["attachment"] == 1 and edited["id"] == jid and edited["content"]
                assert edited["cursor"] > 0 and edited["draft"] == "Another question while you finish…"
                assert page.evaluate("idbProbe.length") > before
            if legacy:
                page.evaluate(LEGACY)
            open_chat()
            wait(page, lambda: len(sse) >= 2)
            if draft:
                expect(page.locator("#chat-prompt")).to_have_value("Another question while you finish…")
            resume.set()
            before = 0
        if drop:
            wait(page, lambda: len(sse) > 1)
            assert page.evaluate("!!window.didCutSSE") and sse[-1] != "after=0", sse
        wait(page, waiting.is_set)
        if stop_preview:
            assert scenario == "cancel" and not (drop or reconnect or legacy)
            expect(page.locator("#chat-messages .assistant .message-body").first).to_contain_text(
                "Report " + str(count).zfill(4))
            assert service.store.job(jid)["text"] != prefix + "".join(rows)
        else:
            wait(page, lambda: service.job(jid).get("text") == prefix + "".join(rows))
            page.wait_for_timeout(260)
        elapsed = time.monotonic() - t0
        store = service.store
        store.db.set_trace_callback(None)
        final = wal_state(dbpath)
        events = store.events(jid)
        texts = [e for e in events if e["kind"] == "text"]
        # Only durable checkpoints get event IDs. Each is an exact monotonic
        # prefix. Nothing visible in the dashboard grants its own cursor.
        indices = [int(e['context']['generated_tokens']) // 100 for e in texts]
        assert indices == sorted(set(indices)) and 0 < indices[0] <= indices[-1] <= count
        assert (indices[-1] < count) == stop_preview
        assert all('preview' not in e for e in events)
        assert len({e['seq'] for e in texts}) == len(texts)
        assert all(e['text'] == prefix + ''.join(rows[:i]) for e, i in zip(texts, indices))
        assert texts[-1]['text'] == prefix + ''.join(rows[:indices[-1]])
        mid = page.evaluate("idbProbe.slice(" + str(before) + ")")
        if follow_up:
            expect(page.locator("#chat-messages .assistant .message-body").first).to_contain_text("Lantern_739")
        if scenario == "cancel":
            page.locator("#chat-stop").click()
            wait(page, lambda: service.job(jid).get("cancel_requested"))
        finish.set()
        expected = {"complete": "completed", "cancel": "cancelled", "failure": "failed"}[scenario]
        wait(page, lambda: page.evaluate("async()=> (await readSaved()).state") == expected)
        end = page.evaluate("readSaved()")
        assert end["attachment"] == 1 and end["messages"] == 2, end
        assert (
            end["content"] == service.job(jid)["content"]
            and end["content"].rstrip() == "".join(rows).rstrip()
        ), (len(end["content"]), len(service.job(jid)["content"]))
        assert len(sent) == 1 and trials == [1] and not errors, (trials, sent, errors)
        assert service.job(jid)["status"] == expected
        if stop_preview:
            committed = service.store.events(jid)
            kinds = [e["kind"] for e in committed]
            assert kinds.index("cancelling") > max(i for i, k in enumerate(kinds) if k == "text")
            assert [e["text"] for e in committed if e["kind"] == "text"][-1] == prefix + "".join(rows)
        if draft:
            assert end["draft"] == "Another question while you finish…"
            expect(page.locator("#chat-prompt")).to_have_value(end["draft"])
        if not baseline:
            assert not mid, mid
        total = page.evaluate("idbProbe")
        report = {
            "build": __build__,
            "browser": browser.version,
            "events": len(texts), "worker_fragments": count,
            "worker_token_counter": count * 100,
            "synthetic_png_bytes": len(screenshot()["buffer"]),
            "scenario": scenario, "stop_preview": stop_preview,
            "reload": reconnect,
            "legacy": legacy,
            "drop": drop,
            "continued_draft": draft,
            "seconds": round(elapsed, 2),
            "during_stream": {"idb_puts": len(mid), "idb_json_bytes": sum(x["bytes"] for x in mid), **sql},
            "submissions": len(sent),
            "events_after": sse,
            "status": expected,
            "receipt": bool(pre["accepted"]),
            "retained_image": bool(end["attachment"]),
            "final_chars": len(end["content"]),
            "page_errors": errors,
            "thread_puts_last_document": len(total),
            "thread_json_bytes_last_document": sum(x["bytes"] for x in total),
        }
        states = [first, *observations, final]
        if all(states) and len(observations) == sql["commits"]:
            frames = sum(
                (b[1] - a[1] if a[0] == b[0] and a[1] <= b[1] else b[1]) for a, b in zip(states, states[1:])
            )
            report["during_stream"]["wal_resets"] = sum(1 for a, b in zip(states, states[1:]) if a[0] != b[0])
            report["during_stream"].update(wal_frames=frames, wal_frame_bytes=frames * (first[2] + 24))
        else:
            report["wal_missing"] = sum(x is None for x in states)
        if baseline:
            assert len(mid) >= 3, report
        else:
            assert sql["inserts"] == len(texts) and not sql["jobs"], report
            if delay <= 0.035 and count >= 60:
                assert sql["commits"] < count and len(texts) < count // 2, report
        # Bytes from IDB are serialized sizes, WAL frames come from SQLite's
        # read-only shared index. Neither is a physical drive measurement.
        if follow_up:
            assert not draft and not baseline and scenario in ("complete", "cancel")
            assert end["reasoning"] == "INNER_739_PRIVATE", end["reasoning"]
            original = [m for m in sent[0] if m["role"] != "system"]
            assert len(original) == 1 and original[0]["role"] == "user"
            for turn in (1, 2):
                if turn == 2:
                    open_chat()
                    expect(page.locator("#chat-messages .assistant .message-body").first).to_contain_text("Lantern_739")
                q = "Continue the lantern story " + str(turn)
                page.locator("#chat-prompt").fill(q)
                page.locator("#chat-send").click()
                wait(page, lambda: len(sent) > turn)
                messages = [m for m in sent[turn] if m["role"] != "system"]
                assert len(messages) == 2 * turn + 1
                assert messages[0] == original[0] and messages[-1] == {"role": "user", "content": q}
                part = messages[1]
                assert part["role"] == "assistant" and not part.get("tool_calls")
                assert part["content"].count("Lantern_739") == 1, "Missing or duplicated partial reply"
                if scenario == "cancel":
                    assert part["content"] == end["content"].rstrip() + "\n\n[This reply was stopped before completion.]"
                    assert "INNER_739_PRIVATE" not in json.dumps(messages)
                else:
                    assert part["content"].rstrip() == end["content"].rstrip() and "stopped" not in part["content"]
                if turn == 2:
                    assert messages[2]["content"] == "Continue the lantern story 1"
                    assert messages[3]["content"] == "TRACK_REPLY_2"
                wait(page, lambda: page.evaluate("async()=> (await readSaved()).content") == "TRACK_REPLY_" + str(turn + 1))
            assert trials == [1, 1, 1] and len(sent) == 3 and not errors
            report.update(next_request_checked=True, after_reload_checked=True, follow_up_submissions=2)
            if scenario == "cancel":
                page.evaluate(PARTIALS)
                open_chat()
                page.locator("#chat-prompt").fill("Continue 77")
                page.locator("#chat-send").click()
                wait(page, lambda: len(sent) == 4)
                tail = sent[-1][-13:]
                assert [m["content"] for m in tail[:3]] == ["steer", "BEFORE_77", "STEER_77"]
                assert tail[3]["content"] == "VISIBLE_END\n\n[This reply was stopped before completion.]"
                assert [m["role"] for m in tail] == ["user", "assistant"] * 6 + ["user"]
                assert all("ended before completion" in tail[i]["content"] for i in (5, 7, 9, 11))
                assert not any(m.get("tool_calls") for m in tail)
                assert "BAD_" not in json.dumps(tail) and not errors
                wait(page, lambda: page.evaluate("async()=> (await readSaved()).content") == "TRACK_REPLY_4")
                report.update(negative_controls=True, applied_steer_order=True, follow_up_submissions=3)
        return report


if __name__ == "__main__":
    args = argparse.ArgumentParser()
    args.add_argument("--baseline", action="store_true")
    args.add_argument("--follow-up", action="store_true")
    args.add_argument("--reload", action="store_true")
    args.add_argument("--legacy", action="store_true")
    args.add_argument("--drop", action="store_true")
    args.add_argument("--stop-preview", action="store_true")
    args.add_argument("--draft", action="store_true")
    args.add_argument("--scenario", default="complete", choices=["complete", "cancel", "failure"])
    args.add_argument("--count", type=int, default=180)
    args.add_argument("--delay", type=float, default=0.034)
    args.add_argument("--output", type=Path)
    options = args.parse_args()
    result = run(
        options.baseline,
        options.reload or options.legacy or options.draft,
        options.scenario,
        options.count,
        options.delay,
        options.legacy,
        options.drop,
        options.draft,
        options.follow_up, options.stop_preview,
    )
    if options.output:
        options.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
