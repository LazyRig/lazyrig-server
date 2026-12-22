"""Real dashboard and status polling, controlled app-release receipts, no installation or external access."""
import copy
import os
from pathlib import Path
import sys
import tempfile
import threading
from http.server import ThreadingHTTPServer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from playwright.sync_api import expect, sync_playwright
from lazyrig.server import handler
from support import DEFAULT, Service


def exercise(browser, origin, scenario):
    page = browser.new_page(viewport={"width": 1360, "height": 900})
    events, errors, checks, health = [], [], [], []
    page.on("framenavigated", lambda frame: events.append(frame.url) if frame == page.main_frame else None)
    page.on("pageerror", lambda error: errors.append(str(error)))
    page.add_init_script("const now=Date.now.bind(Date); Date.now=()=>now()+(window.advanceClock||0)")
    tag, expected, key = "0.45", "20991231.4", "1" * 32
    state = dict(status="available", installed="0.44", build="20991111.1",
                 supported=True, version=tag, check_id=key, target_build=expected)
    allow_correct_build = False
    def route(request):
        nonlocal state
        req = request.request
        if req.url.endswith("/health"):
            health.append(req.url)
            return request.fulfill(json=dict(ok=True, version=tag, build=(
                expected if allow_correct_build else "20991231.3")))
        if req.method == "POST":
            checks.append(req.url.rsplit("/", 1)[-1])
            assert req.post_data_json == dict(check_id=key)
            if checks[-1] == "stage":
                state["status"] = "staged"
                return request.fulfill(json=state, status=202)
            assert checks == ["stage", "update"]
            state = dict(installed=tag, build=expected, supported=True, status="idle",
                         last_update=dict(check_id=key, version=tag, build=expected, status="installed"))
            if scenario == "failed":
                state["last_update"].update(status="failed", message="Previous build restored")
            if scenario == "disconnect":
                return request.abort("connectionreset")
            return request.fulfill(json=dict(status="installing", installed="0.44", build="20991111.1",
                                             supported=True), status=202)
        return request.fulfill(json=state)
    page.route(origin + "/api/app/*", route)
    page.route(origin + "/api/health", route)
    page.goto(origin)
    expect(page.locator("#connection")).to_have_text("Server online")
    page.locator("header [data-app-release].available").click()
    apply = page.locator("#app-install")
    expect(apply).to_have_text("Download update")
    apply.click()
    expect(apply).to_have_text("Install and restart")
    page.locator("#app-cancel").click()
    expect(page.locator("#app-release-dialog")).not_to_be_visible()
    assert checks == ["stage"] and len(events) == 1
    page.locator("header [data-app-release]").click()
    apply.click()
    expect(page.locator("#app-result")).to_contain_text("Restarting")
    if scenario == "failed":
        expect(page.locator("#app-result")).to_contain_text("Previous build restored")
        assert not health
    else:
        # Receipt ready but the responding process still serves another build of this version.
        page.wait_for_timeout(2250)
        assert len(health) >= 1 and len(events) == 1, (health, events)
        if scenario == "timeout":
            page.evaluate("window.advanceClock=130000")
            expect(page.locator("#app-result")).to_contain_text("could not be verified in time")
            allow_correct_build = True
            page.locator("#app-check").click()
            expect(apply).to_have_text("Reload dashboard")
            assert len(events) == 1
        with page.expect_navigation(wait_until="domcontentloaded", timeout=7000):
            if scenario == "timeout":
                apply.click()
            else:
                allow_correct_build = True
        assert page.evaluate("performance.getEntriesByType('navigation')[0].type") == "reload"
    page.wait_for_timeout(1250)
    assert len(events) == (1 if scenario == "failed" else 2), events
    assert checks == ["stage", "update"] and not errors, (checks, errors)
    print(scenario, "health probes", len(health), "navigations", len(events), flush=True)
    page.close()


def main():
    with tempfile.TemporaryDirectory() as root:
        service = Service({**copy.deepcopy(DEFAULT), "data_dir": root})
        server = ThreadingHTTPServer(("127.0.0.1", 0), handler(service))
        threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            with sync_playwright() as driver:
                browser = driver.chromium.launch(headless=True, executable_path=os.environ.get("CHROMIUM_EXECUTABLE"))
                for case in ("failed", "timeout", "disconnect"):
                    exercise(browser, f"http://127.0.0.1:{server.server_port}", case)
                browser.close()
        finally:
            server.shutdown()
            server.server_close()
            service.close()


if __name__ == "__main__":
    main()
