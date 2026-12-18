"""Automatic versus Manual, real dashboard + loopback settings, no model load."""
from contextlib import ExitStack
import json
import os
from pathlib import Path
import tempfile

from playwright.sync_api import sync_playwright, expect
from lazyrig import long_context_dev as kv
from browser_model_presets import store
from browser_preset_labels import session, open_form, save
from model_presets_fixture import config


def controls(form):
    return (form.get_by_role("switch", name="Automatic K/V placement"),
            form.locator('#kv-ram-offload'))


def select_gpu(page, form, gpu):
    page.locator("#model-tab-devices").click()
    picker = form.locator("[data-placement-editor] [data-device-picker]")
    picker.locator("summary").click()
    picker.locator("[data-placement-primary]").select_option(gpu)
    picker.locator("[data-placement-apply]").click()
    expect(form.locator('[name="device"]')).to_have_value(gpu)
    page.locator("#model-tab-general").click()


def run():
    with ExitStack() as stack:
        root = Path(stack.enter_context(tempfile.TemporaryDirectory())).resolve()
        cfg = config(root, stack)
        mid = cfg["models"][-1]["id"]
        browser = stack.enter_context(sync_playwright()).chromium.launch(executable_path=os.getenv("CHROMIUM_EXECUTABLE"))
        stack.callback(browser.close)
        # Off stays off on first open. Only a deliberate choice enables K/V.
        with session(cfg, browser) as (page, saves, service):
            page.set_default_timeout(5000)
            form = open_form(page, mid, "general")
            expect(form.locator("#long-context-switch")).not_to_be_checked()
            expect(form.locator("#kv-ram-offload")).to_be_hidden()
            menu = form.locator("#d10-preset")
            expect(menu.locator("option")).to_have_text(["128K context (default)", "512K Manual", "512K Auto"])
            auto, count = controls(form)
            expect(auto).to_have_count(0)
            form.locator("#long-context-switch").check()
            expect(auto).to_be_checked()
            expect(count).to_be_hidden()
            auto.press("Space")
            expect(auto).not_to_be_checked()
            expect(count).to_be_visible()
            auto.press("Space")
            expect(auto).to_be_checked()
            expect(count).to_be_hidden()
            form.locator("#long-context-switch").uncheck()
            # Even before offload is enabled, use the device draft, not the saved ID.
            select_gpu(page, form, "GPU.0")
            expect(menu.locator('option[value="1"]')).to_be_disabled()
            expect(menu.locator('option[value="0"]')).to_be_enabled()
            select_gpu(page, form, "GPU.1")
            expect(menu.locator('option[value="1"]')).to_be_enabled()
            expect(form.locator("#long-context-switch")).not_to_be_checked()
            assert not saves
            menu.select_option(label="512K Manual")
            expect(auto).not_to_be_checked()
            expect(count).to_have_value("5")
            expect(menu).to_have_value("0")
            count.press("ArrowLeft")
            expect(count).to_have_value("4")
            expect(menu).to_have_value("")
            count.press("ArrowRight")
            expect(menu).to_have_value("0")
            menu.select_option(label="512K Auto")
            expect(menu).to_have_value("1")
            expect(auto).to_be_checked()
            expect(count).to_be_hidden()
            expect(count).to_be_disabled()
            expect(form.locator("#kv-mode-help")).to_contain_text("next load")
            expect(form.locator("#kv-live-state")).to_be_hidden()
            auto.uncheck()
            expect(count).to_be_enabled()
            count.fill("6")
            expect(count).to_have_value("6")
            saved = store(page, "Static six")
            auto.check()
            expect(count).to_be_hidden()
            expect(menu).to_have_value("1")
            assert not saves
            save(page)
            assert saves[-1][kv.ADAPTIVE] is True and saves[-1][kv.SPLIT] == 6
            assert kv.handshake(service.model(mid))["kv_ram_offload_banks"] == 0
            assert kv.live_kv.BUDGET not in service.model(mid)
            expect(page.locator(f'tr:has(.model-name[data-edit="{mid}"])')).to_contain_text("Automatic")
            # Publish a synthetic aligned snapshot through the same worker
            # transport, summary endpoint and poll loop as a live model.
            from types import SimpleNamespace
            sched = service.scheduler
            record = [0] * kv.live_kv.WORDS
            mb = 1024 * 1024
            record[0], record[1], record[2], record[4], record[5] = 2, 1, 10, 4, 328*mb
            record[8], record[9], record[21], record[22], record[26] = 4, 1, 7, 3786, 1
            record[23], record[28], record[31], record[40] = 4987, 4, 32832, 8192
            record[24], record[25], record[38] = 328*mb, 310*mb, 315*mb
            resident = service.model(mid)
            with sched.condition:
                sched.resident[mid] = (resident, SimpleNamespace(kv_view=record))
                sched.states[mid] = "loaded"
            try:
                label = page.locator(f'tr:has(.model-name[data-edit="{mid}"]) .model-meta')
                expect(label).to_contain_text("6 GPU / 4 RAM", timeout=9000)
                form = open_form(page, mid, "general")
                status = form.locator("#kv-live-state")
                expect(status).to_be_visible()
                expect(status).to_contain_text("6 GPU / 4 RAM")
                expect(status).to_contain_text("adapter 310.0 MiB, process 315.0 MiB, allocator 328.0 MiB")
                expect(status).to_contain_text("committed in 3.79 ms")
                with sched.condition:
                    sched.states[mid] = "unloading"
                expect(status).to_be_hidden(timeout=9000)
                expect(label).not_to_contain_text("6 GPU / 4 RAM")
                page.locator("#close-editor").click()
            finally:
                with sched.condition:
                    sched.resident.pop(mid, None)
                    sched.states[mid] = "unloaded"
        with session(cfg, browser) as (page, saves, service):
            page.set_default_timeout(5000)
            form = open_form(page, mid, "general")
            auto, count = controls(form)
            expect(auto).to_be_checked()
            expect(count).to_be_hidden()
            expect(form.locator("#d10-preset")).to_have_value("1")
            expect(count).to_have_value("6")
            # Dismissing an unsaved mode draft must neither save nor send a
            # lifecycle POST, and the next open must restore the saved mode.
            posts = []
            page.on("request", lambda r: posts.append(r.url)
                    if r.method == "POST" and r.url.endswith(("/api/settings", "/load", "/unload")) else None)
            for dismiss in ('#model-form .settings-footer button[data-modal-close]', '#close-editor'):
                expect(auto).to_have_accessible_name("Automatic K/V placement")
                auto.uncheck()
                expect(auto).to_have_accessible_name("Automatic K/V placement")
                expect(count).to_be_visible()
                page.locator(dismiss).click()
                expect(form).to_be_hidden()
                assert not posts and not saves, (posts, saves)
                assert service.model(mid)[kv.ADAPTIVE] is True and service.model(mid)[kv.SPLIT] == 6
                form = open_form(page, mid, "general")
                auto, count = controls(form)
                expect(auto).to_be_checked()
                expect(count).to_be_hidden()
                expect(count).to_have_value("6")
            form.locator("#d10-preset").select_option(saved["id"])
            expect(auto).not_to_be_checked()
            expect(count).to_be_visible()
            expect(count).to_have_value("6")
            save(page)
            assert saves[-1][kv.ADAPTIVE] is False and saves[-1][kv.SPLIT] == 6
            assert kv.handshake(service.model(mid))["kv_ram_offload_banks"] == 6
        with session(cfg, browser) as (page, saves, service):
            page.set_default_timeout(5000)
            form = open_form(page, mid, "general")
            auto, count = controls(form)
            expect(auto).not_to_be_checked()
            expect(count).to_have_value("6")
            expect(form.locator("#d10-preset")).to_have_value(saved["id"])
            auto.check()
            expect(count).to_be_hidden()
            form.locator("#long-context-switch").uncheck()
            expect(form.locator("#kv-manual")).to_be_hidden()
            form.locator("#long-context-switch").check()
            expect(auto).to_be_checked()
            auto.uncheck()
            expect(count).to_have_value("6")
            assert not saves
            # A step greater than the current automatic work window must
            # give a reason. Selecting Manual must preserve the edited batch.
            auto.check()
            page.locator("#model-tab-runtime").click()
            batch = form.locator("[name=runtime_max_num_batched_tokens]")
            batch.fill("8192")
            page.locator("#model-tab-general").click()
            expect(form.locator("#kv-mode-warning")).to_contain_text("4096")
            assert not auto.evaluate("(e) => e.validity.valid")
            auto.uncheck()
            expect(form.locator("#kv-mode-warning")).to_be_hidden()
            assert auto.evaluate("(e) => e.validity.valid")
            expect(batch).to_have_value("8192")
            # The preset is a value set. Only the actual chosen target can
            # make Auto unavailable; switch back without re-registering.
            menu = form.locator("#d10-preset")
            auto_recipe = menu.locator('option[value="1"]')
            manual_recipe = menu.locator('option[value="0"]')
            device_note = form.locator("#model-preset-device-note")
            expect(auto_recipe).to_be_enabled()
            for gpu, shared in (("GPU.0", True), ("GPU.1", False)):
                select_gpu(page, form, gpu)
                expect(manual_recipe).to_be_enabled()
                expect(auto).not_to_be_checked()
                expect(count).to_have_value("6")
                if shared:
                    expect(auto_recipe).to_be_disabled()
                    expect(auto).to_be_disabled()
                    expect(form.locator("#kv-mode-help")).to_contain_text("dedicated GPU")
                    expect(device_note).to_contain_text("requires a dedicated GPU")
                    assert "model-preset-device-note" in (menu.get_attribute("aria-describedby") or "")
                else:
                    expect(auto_recipe).to_be_enabled()
                    expect(auto).to_be_enabled()
                    expect(device_note).to_be_hidden()
            # Changing targets cannot silently turn a selected Auto draft into Manual.
            auto.check()
            select_gpu(page, form, "GPU.0")
            expect(auto).to_be_checked()
            expect(form.locator("#kv-mode-warning")).to_contain_text("shares system memory")
            assert not auto.evaluate("(e) => e.validity.valid")
            auto.uncheck()
            expect(auto).to_be_disabled()
            expect(count).to_have_value("6")
            select_gpu(page, form, "GPU.1")
            expect(auto).to_be_enabled()
            expect(auto).not_to_be_checked()
            page.locator("#close-editor").click()
            assert not saves and service.model(mid)[kv.ADAPTIVE] is False
        # A persisted four-bank selection stays usable across the preset change.
        with session(cfg, browser) as (page, saves, service):
            form = open_form(page, mid, "general")
            form.locator("#d10-preset").select_option(label="512K Manual")
            count = controls(form)[1]
            expect(count).to_have_value("5")
            count.press("ArrowLeft")
            save(page)
            assert kv.handshake(service.model(mid))["kv_ram_offload_banks"] == 4
        with session(cfg, browser) as (page, saves, service):
            form = open_form(page, mid, "general")
            menu = form.locator("#d10-preset")
            expect(menu).to_have_value("")
            expect(controls(form)[1]).to_have_value("4")
            assert not saves
            menu.select_option(label="512K Auto")
            save(page)
            assert service.model(mid)[kv.SPLIT] == 4
            assert kv.handshake(service.model(mid))["kv_ram_offload_banks"] == 0
            open_form(page, mid, "general").locator("#d10-preset").select_option(label="512K Manual")
            save(page)
            placement = kv.handshake(service.model(mid))
            assert placement["kv_ram_offload_banks"] == 5 and placement["kv_host_bytes_estimate"] == 3404021760
        print(json.dumps(dict(mode="Automatic (default) / Manual", restarts=4, saved_banks=6,
                              saved_four_reopened=True, manual_preset_banks=5,
                              auto_initial_banks=0, draft_roundtrip=True, synthetic_residency_ui=True, jobs=0)))


if __name__ == "__main__":
    run()
