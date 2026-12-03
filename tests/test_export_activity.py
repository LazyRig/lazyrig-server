import sys
import tempfile
import threading
import unittest
from pathlib import Path
from types import ModuleType
from unittest.mock import Mock, patch

from lazyrig.conversion import run_logged
from lazyrig import conversion, export_model
from lazyrig.export_activity import ExportActivity, ExportStalled


class ExportActivityTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.samples, self.logs = [], []
        self.monitor = ExportActivity(self.root / "converted", self.samples.append,
                                      interval=.05, idle_limit=.75, exit_grace=.4)

    def run_worker(self, code):
        run_logged([sys.executable, "-u", "-c", code, str(self.monitor.receipt), str(self.monitor.output)],
                   self.root / "converter.log", threading.Event(), self.logs.append, timeout=10, monitor=self.monitor)

    def test_frozen_worker_after_100_percent_is_stopped(self):
        with self.assertRaisesRegex(ExportStalled, "without converter CPU or I/O"):
            self.run_worker("import time; print('Applying Weight Compression 100%'); time.sleep(30)")
        self.assertIn("100%", "".join(self.logs))
        self.assertFalse(self.monitor.receipt.exists())
        self.assertEqual(self.samples[-1]["signal"], "quiet")

    def test_silent_cpu_work_can_exceed_idle_limit(self):
        self.run_worker("import time; end=time.monotonic()+1.6\nwhile time.monotonic()<end: pass")
        self.assertIn("cpu", [s["signal"] for s in self.samples])

    def test_output_writes_and_confirmed_completion_during_lingering_shutdown(self):
        self.run_worker("from pathlib import Path\nimport sys,time\n"
                        "folder=Path(sys.argv[2]); folder.mkdir(); weight=folder/'openvino_model.bin'\n"
                        "for _ in range(6):\n with weight.open('ab') as stream: stream.write(b'x'*512)\n time.sleep(.24)\n"
                        "Path(sys.argv[1]).touch(); time.sleep(30)")
        self.assertIn("files", [s["signal"] for s in self.samples])
        self.assertEqual(self.samples[-1]["signal"], "finishing")
        self.assertEqual(self.samples[-1]["output_bytes"], 3072)
        self.assertEqual(self.samples[-1]["last_file"], "openvino_model.bin")
        self.assertIn("confirmed", "".join(self.logs))

    def test_missing_process_counters_never_turn_log_silence_into_a_stall(self):
        with patch("lazyrig.export_activity._process_counters", return_value=None):
            self.run_worker("import time; time.sleep(1.3)")
        self.assertEqual(self.samples[-1]["signal"], "unavailable")

    def test_intermediate_ir_is_reported_before_optimum_moves_it_into_output(self):
        component = self.monitor.work_dir / "tmp123" / "transformer"
        component.mkdir(parents=True)
        (component / "openvino_model.bin").write_bytes(b"1234")
        self.monitor.poll(0, False)
        self.assertEqual(self.samples[-1]["signal"], "files")
        self.assertEqual(self.samples[-1]["output_bytes"], 4)
        self.assertTrue(self.samples[-1]["last_file"].endswith("transformer/openvino_model.bin"))

    def test_exporter_preserves_auto_and_passes_explicit_ratio_with_profile_flags(self):
        cli = ModuleType("optimum.commands.optimum_cli")
        seen = []
        cli.main = Mock(side_effect=lambda: seen.append(sys.argv.copy()))
        arguments = ["export_model", "--source", "src", "--output", "dst", "--precision",
                     "int4", "--profile", "qwen-image-21", "--task", "text-to-image"]
        with patch.dict(sys.modules, {"optimum.commands.optimum_cli": cli}):
            for custom in ([], ["--ratio", "0.8"], ["--ratio", "1"]):
                with patch.object(sys, "argv", arguments + custom):
                    export_model.main()
        self.assertNotIn("--ratio", seen[0])
        self.assertEqual([args[args.index("--ratio") + 1] for args in seen[1:]], ["0.8", "1.0"])
        for args in seen:
            self.assertIn("--group-size-fallback", args)
            self.assertEqual(args[-1], "dst")

    def test_windows_export_places_native_children_and_intermediates_under_job_ownership(self):
        def finish(command, logfile, cancel, report, env, *, monitor):
            self.assertEqual(command[command.index("--windows-job") + 1], "fixture-job")
            self.assertEqual(command[command.index("--ratio") + 1], "0.8")
            for key in ("TMP", "TEMP", "TMPDIR"):
                self.assertEqual(Path(env[key]), self.root.resolve() / "converter-work")
                self.assertTrue(Path(env[key]).is_dir())
            self.assertFalse(monitor.receipt.exists())
            monitor.receipt.touch()

        with patch.object(sys, "platform", "win32"), patch("lazyrig.windows_job.WindowsJob") as make_job, \
             patch.object(conversion, "ensure_profile", return_value=sys.executable), \
             patch.object(conversion, "run_logged", side_effect=finish):
            make_job.return_value.name = "fixture-job"
            conversion.convert(self.root / "source", self.root / "converted", "standard", "text-to-image",
                               "int4", threading.Event(), self.logs.append, self.root / "log", lambda _: None,
                               ratio=.8)
            make_job.return_value.close.assert_called_once()

    def test_clean_process_exit_without_export_confirmation_is_not_success(self):
        with patch.object(conversion, "ensure_profile", return_value=sys.executable), \
             patch.object(conversion, "run_logged"), self.assertRaisesRegex(RuntimeError, "without confirming"):
            conversion.convert(self.root / "source", self.root / "converted", "standard", "text-to-image",
                               "fp16", threading.Event(), self.logs.append, self.root / "log", lambda _: None)
