"""Control plane invariants. No model, installed application or physical device."""
import copy
import ctypes
import json
import math
import multiprocessing as mp
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from lazyrig import live_kv as live, long_context_dev as kv
from lazyrig.scheduler import Scheduler, load_config
from test_experimental_profiles import fixture, selection


class ModeTests(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.stock, self.config, self.layout = fixture(root)
        self.gpu = self.config["devices"][0]
        self.enterContext(patch.object(kv, "ROOT", root))
        self.enterContext(patch.object(kv, "_check_platform"))
        self.enterContext(patch("lazyrig.runtime_overlay.model_status", return_value={"status": "Unverified"}))
        kv._check_generic_model(root, self.layout[1], verify_hashes=True)
        self.enterContext(patch.object(kv, "_registered_layout", return_value=self.layout))

    def configured(self, manual=False, banks=6):
        model = copy.deepcopy(self.stock)
        body = selection(model, kv.CONTEXT_PRESETS[0])
        body[kv.SPLIT] = banks
        if not manual:
            del body[live.FIELD]
        kv.save_dev_settings(model, body, self.config)
        return json.loads(json.dumps(model))

    def test_default_legacy_off_and_explicit_manual(self):
        self.assertFalse(live.active(self.stock))
        self.assertIs(live.launch_model(self.stock, self.gpu), self.stock)
        self.assertIsNone(live.new_view(None, self.stock))
        for old in (False, True):
            saved = self.configured()
            if old:
                del saved[live.FIELD]
                del saved[kv.PREFS]["adaptive"]
            before = copy.deepcopy(saved)
            self.assertTrue(live.active(saved))
            self.assertTrue(kv.profile_ui(saved, self.config)["long_context"]["adaptive"])
            self.assertEqual(kv.handshake(saved)["kv_ram_offload_banks"], 0)
            self.assertEqual(saved[kv.SPLIT], 6)
            self.assertEqual(saved, before)
        manual = self.configured(manual=True)
        auto = dict(manual, kv_adaptive=True)
        self.assertEqual(kv.handshake(manual)["kv_native_placement"], "indexed:10:2:256:u4:6")
        self.assertNotEqual(load_config(manual), load_config(auto))
        self.assertNotEqual(load_config(manual), load_config(dict(manual, kv_ram_offload_banks=2)))
        self.assertEqual(load_config(auto), load_config(dict(auto, kv_ram_offload_banks=2)))
        kv.save_dev_settings(manual, {"model": manual["id"], kv.SWITCH: False}, self.config)
        self.assertFalse(live.active(manual))
        self.assertEqual(manual["context_limit"], self.stock["context_limit"])
        self.assertNotIn(live.FIELD, manual)
        self.assertFalse(manual[kv.PREFS]["adaptive"])
        kv.save_dev_settings(manual, {"model": manual["id"], kv.SWITCH: True}, self.config)
        self.assertFalse(live.active(manual))
        self.assertEqual(manual[kv.SPLIT], 6)

    def test_auto_capability_uses_device_facts_at_save_and_launch(self):
        # The same adapter ID can refer to an iGPU. A stored choice is not a hardware test.
        manual, auto = kv.CONTEXT_PRESETS
        integrated = {**self.gpu, "device_type": "integrated"}
        config = {"devices": [integrated, self.config["devices"][1]]}
        model = copy.deepcopy(self.stock)
        kv.save_dev_settings(model, selection(model, manual), config)
        self.assertIs(live.launch_model(model, integrated), model)
        self.assertEqual(kv.handshake(model)["kv_ram_offload_banks"], 5)
        before = copy.deepcopy(model)
        with self.assertRaisesRegex(ValueError, "shares system memory"):
            kv.save_dev_settings(model, selection(model, auto), config)
        self.assertEqual(model, before)
        # No device allowlist. An unknown device type still gets the native check.
        unknown = {**self.gpu, "device_type": "unknown", "name": "Unlisted adapter"}
        config["devices"][0] = unknown
        kv.save_dev_settings(model, selection(model, auto), config)
        self.assertTrue(live.active(live.launch_model(model, unknown)))
        with self.assertRaisesRegex(ValueError, "shares system memory"):
            live.launch_model(model, integrated)

    def test_budget_wire_and_short_guard(self):
        model = self.configured()
        self.assertNotIn(live.BUDGET, model)
        with self.assertRaisesRegex(ValueError, "planning budget"):
            live.native_wire(model, "unused")
        worker = live.launch_model(model, self.gpu)
        plan = kv.handshake(worker)
        self.assertNotIn(live.BUDGET, model)
        self.assertEqual(plan["kv_native_placement"], f"live1:{int(22.5*2**30)}:indexed:10:2:256:u4:0")
        self.assertEqual(plan["num_kv_blocks"], 32832)
        self.assertEqual(plan["kv_host_max_bytes"], 32832 * (51200 + 10 * 10496))
        self.assertEqual(plan["num_linear_attention_blocks"], 18)
        self.assertEqual(live.limit_gib({"placement": {"mode":"expert_offload"},"memory_gib":17}, 22.5), 17)
        with self.assertRaisesRegex(ValueError, "selected"):
            live.launch_model(model, dict(self.gpu, id="GPU.3"))
        # A short prompt never reserves a maximum-length N-gram result.
        with patch.object(kv, "_guard_generic_cache") as guard:
            import numpy as np
            tokens = list(range(73))
            pipeline = SimpleNamespace(get_tokenizer=lambda: SimpleNamespace(
                encode=lambda *a, **kw: SimpleNamespace(input_ids=SimpleNamespace(data=np.array(tokens)))))
            req = {"action":"text", "max_tokens":34,
                   "prepared":{"text":"fixture","token_ids":tokens,"context":{"input_tokens":len(tokens)}}}
            kv.check_request(worker, req, pipeline)
            self.assertEqual(guard.call_args.kwargs["additional_host_bytes"], len(tokens)*2048*4)

    def test_declared_1m_limit_survives_native_growth_refusal(self):
        # A failed growth step is about the current allocation, not the model limit.
        model = copy.deepcopy(self.stock)
        body = selection(model, kv.CONTEXT_PRESETS[1])
        body["context_limit"] = 1048576
        kv.save_dev_settings(model, body, self.config)
        saved = copy.deepcopy(model)
        worker = live.launch_model(model, self.gpu)
        plan = kv.handshake(worker)
        self.assertEqual(plan["num_kv_blocks"], 65600)
        self.assertEqual(plan["kv_ram_offload_banks"], 0)
        properties = {"MODEL_PROPERTIES": {"language_model": {
            kv.PRIVATE_KV_PLACEMENT: plan["kv_native_placement"]}}}
        native = ("Automatic K/V stopped before dispatch. Additional GPU request 1443921920"
                  " bytes plus 268435456 bytes reserve. Available under the native allocation guard "
                  "999604224, measured GPU headroom 2290602097, additional RAM request 7678074880,"
                  " host headroom 62764474368 bytes. Free memory or use a smaller context. No settings changed.")
        error = RuntimeError("internal build location: " + native)
        report = kv.cache_admission_failure(error, worker, properties)
        self.assertEqual(report["error_code"], "adaptive_kv_stopped")
        self.assertEqual(report["cache_settings"], {"context_limit": 1048576, kv.ADAPTIVE: True})
        self.assertTrue(report["error"].startswith(native))
        self.assertIn("No automatic retry or model switch", report["error"])
        self.assertEqual(kv.cache_admission_failure(error, self.stock, properties), {})
        self.assertEqual(model, saved)
        self.assertEqual(kv.profile_ui(model, self.config)["long_context"]["context_limit"], 1048576)

    def test_reasons_without_fallback(self):
        model = self.configured()
        for key, value, reason in (
            ("mtp", {"enabled": True}, "MTP"),
            ("scheduler_config", {"dynamic_split_fuse": False}, "chunked"),
            ("scheduler_config", {"max_num_batched_tokens": 4097}, "4096"),
            ("plugin_config", {"NUM_STREAMS": 2}, "stream"),
            (live.FIELD, 0, "on or off"),
        ):
            bad = {**model, key: value}
            with self.subTest(key=key, reason=reason):
                with self.assertRaisesRegex(ValueError, reason):
                    live.launch_model(bad, self.gpu)
                manual = {**bad, live.FIELD: False}
                self.assertIs(live.launch_model(manual, self.gpu), manual)
        with self.assertRaisesRegex(ValueError, "shared|shares"):
            live.launch_model(model, dict(self.gpu, device_type="integrated"))
        with self.assertRaisesRegex(ValueError, "Enable"):
            live.validate({live.FIELD:True})
        for n in (0, -1, True, None, "22.5", math.inf, math.nan, 1e-20, 2**23):
            with self.assertRaises(ValueError):
                live.budget_bytes(n)

    def view(self, model):
        return live.new_view(mp.get_context("spawn"), live.launch_model(model, self.gpu))

    def test_atomic_view_and_non_equivalent_drop_metrics(self):
        v = self.view(self.configured())
        self.assertEqual(ctypes.addressof(v) % 8, 0)
        self.assertIsNone(live.snapshot(v))
        v[0], v[1], v[2], v[4], v[5], v[8], v[9] = 1, 1, 10, 4, 1000, 4, 1
        v[21], v[22], v[24], v[25], v[26] = 7, 3786, 2300, 3000, 1
        v[31], v[32], v[36], v[37], v[38], v[39], v[40] = 32832, 50, 1300, 3110, 2700, 2400, 64
        self.assertIsNone(live.snapshot(v))  # writer busy
        v[0] = 2
        state = live.snapshot(v)
        self.assertEqual((state["gpu_banks"], state["host_banks"], state["actual_host_bytes"]), (6, 4, 4050))
        self.assertEqual((state["last_bank"], state["last_stall_us"]), (6, 3786))
        self.assertEqual((state["plugin_drop_bytes"], state["adapter_drop_bytes"], state["process_drop_bytes"]),
                         (1000, -110, 300))
        v[26] = 3
        self.assertEqual(live.snapshot(v)["last_result"], "restored")
        self.assertIsNone(live.snapshot(v)["plugin_drop_bytes"])
        v[4] = 12
        self.assertIsNone(live.snapshot(v))
        v[4], v[9] = 0, 0
        self.assertIsNone(live.snapshot(v)["host_banks"])
        v[live.RECORD_WORDS+1] = 0
        with self.assertRaises(ValueError):
            live.update_budget(v, 20)

    def test_no_hardware_badge_from_base_hash(self):
        from lazyrig import runtime_overlay
        row = {"preview": True}
        self.assertFalse(runtime_overlay._qualified(("id", "pack", True, row, {})))
        self.assertFalse(runtime_overlay._qualified(("id", "pack", False, {}, {})))
        self.assertTrue(runtime_overlay._qualified(("id", "pack", True, {}, {})))

    def test_reconfigure_does_not_reload_compatible_worker(self):
        model = self.configured()
        model["memory_gib"] = 19.5
        mid = model["id"]
        worker = SimpleNamespace(kv_view=self.view(model))
        initial = {**self.config, "models": [model], "mode": "real"}
        s = Scheduler(initial)
        s.resident[mid] = (s._with_cpu_threads(model, initial), worker)
        s.states[mid] = "loaded"
        for value in (21, 22.5):
            candidate = copy.deepcopy(initial)
            candidate["devices"][0]["budget_gib"] = value
            with patch.object(s, "unload", side_effect=AssertionError("unexpected reload")):
                s.reconfigure(candidate, lambda *args, **kwargs: None)
            self.assertIs(s.resident[mid][1], worker)
            self.assertEqual(worker.kv_view[live.RECORD_WORDS], live.budget_bytes(value))
            self.assertEqual(s._reservations(s.resident[mid][0]), {"GPU.1":value})
        # A reservation above the revised budget still trips the normal guard.
        too_low = copy.deepcopy(candidate)
        too_low["devices"][0]["budget_gib"] = 19.0
        with patch.object(s, "unload") as stop:
            s.reconfigure(too_low, lambda *args, **kwargs: None)
            stop.assert_called_once()
        # A real mode change still requires a subsequent deliberate Load.
        candidate = copy.deepcopy(initial)
        candidate["models"][0][live.FIELD] = False
        with patch.object(s, "unload") as stop:
            s.reconfigure(candidate, lambda *args, **kwargs: None)
            stop.assert_called_once()


if __name__ == "__main__":
    unittest.main()
