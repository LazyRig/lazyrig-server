"""Local media contract, real CPU decode, no model/accelerator required."""
import base64
import copy
from io import BytesIO
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image
from lazyrig import attachments as media, video, vision
from lazyrig.long_context_dev import check_media_room
from lazyrig.mtp import model_capabilities
from media_fixtures import BLUE, RED, attach, data_url, fake_video_export, image, movie, pdf, scan
from support import DEFAULT, TokenizerService


class Attachments(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.model = dict(DEFAULT["models"][0], **fake_video_export(self.root / "unrelated-alias"))
        self.images = vision.ImageStore(self.root)
        self.tokens = TokenizerService("openvino", self.images)
        native = patch.object(video, "native_video", return_value=True)
        self.available = native.start()
        self.addCleanup(native.stop)

    def make_video(self, fps=2., frames=None):
        return {"type": "video_frames",
                "video_frames": {"frames": frames or [data_url(image(c)) for c in (RED, RED, BLUE, BLUE)], "fps": fps}}

    def prepare(self, parts):
        captured = self.images.capture([{"role": "user", "content": parts}], self.model)
        return self.tokens.prepare(self.model, captured, 100, False, add_system=False)

    def test_text(self):
        for ext in media.TEXT_TYPES:
            item = attach(self.model, "notes." + ext, "αβ_8\n16".encode("utf-8-sig"))
            self.assertEqual(item["kind"], "document")
            self.assertEqual(item["text"], "αβ_8\n16")
        self.assertFalse(list(self.images.directory.iterdir()))

    def test_text_limits_and_masquerading(self):
        cases = [("bad.exe", b"MZ..."), ("bad.txt", b"MZ\x00bad"), ("x.py", b"print(1)"),
                 ("bad.TXT", b"%PDF-1.7\n"), ("../a.txt", b"Hi"), ("bad.txt", b"\xff"), ("x.md", b" "),
                 ("x.md", b"x" * 65537), ("prog.txt", b"#!/bin/bash"), ("video.md", b"<ov_genai_video_0>"),
                 ("one.txt", b"\x7fELF"), ("x.md", b"x" * 262145)]
        for name, data in cases:
            with self.subTest(name=name), self.assertRaises(ValueError):
                attach(self.model, name, data)
        with self.assertRaises(ValueError):
            media.prepare_attachment(dict(model="test", name="remote.pdf", data="https://example.invalid/"), self.model)

    def test_pdf(self):
        item = attach(self.model, "Ledger.PDF", pdf())
        self.assertEqual(item["pages"], 1)
        self.assertIn("WILLOW-1754", item["text"])
        with self.assertRaisesRegex(ValueError, "OCR"):
            attach(self.model, "scan.pdf", scan())
        with self.assertRaises(ValueError):
            attach(self.model, "bogus.pdf", b"<html></html>")

    def test_mixed_pdf_reports_the_scanned_pages(self):
        import pypdf
        pages = pypdf.PdfWriter()
        for source in (pdf("TANGERINE81"), scan(), pdf("QUARTZ25")):
            pages.add_page(pypdf.PdfReader(BytesIO(source)).pages[0])
        with BytesIO() as stream:
            pages.write(stream)
            item = attach(self.model, "mixed.pdf", stream.getvalue())
        self.assertEqual(item["pages_without_text"], [2])
        self.assertEqual(item["pages"], 3)
        self.assertIn("TANGERINE81", item["text"])
        self.assertIn("QUARTZ25", item["text"])
        self.assertLess(item["text"].index("TANGERINE81"), item["text"].index("OCR"))
        self.assertLess(item["text"].index("OCR"), item["text"].index("QUARTZ25"))

    def test_pdf_page_and_encryption_limits(self):
        import pypdf
        for pages, reason in ((33, "32 pages"), (1, "Encrypted")):
            pdf_file = pypdf.PdfWriter()
            for _ in range(pages):
                pdf_file.add_blank_page(width=100, height=200)
            if pages == 1:
                pdf_file.encrypt("fixture-password")
            with BytesIO() as f:
                pdf_file.write(f)
                with self.assertRaisesRegex(ValueError, reason):
                    attach(self.model, "limited.pdf", f.getvalue())

    def test_decoder_errors_are_bounded_and_release_slot(self):
        with patch.object(media.subprocess, "run", side_effect=subprocess.TimeoutExpired("fixture", 22)):
            with self.assertRaisesRegex(ValueError, "too long"):
                attach(self.model, "limited.pdf", b"%PDF-foo")
        with media._WORKERS, self.assertRaisesRegex(ValueError, "Another"):
            attach(self.model, "limited.pdf", b"%PDF-foo")
        with patch.object(media, "decoders", return_value={"pdf": False, "mp4": False}):
            with self.assertRaisesRegex(ValueError, "setup"):
                attach(self.model, "limited.mp4", b"not a video")
        self.assertIn("WILLOW", attach(self.model, "ok.pdf", pdf())["text"])

    def test_sampling_and_native_order(self):
        import openvino as ov
        import openvino_genai as genai
        import numpy as np
        if not video.has_video_api(genai):
            self.skipTest("GenAI lacks native video metadata")
        results = []
        for colors in ((RED, BLUE), (BLUE, RED)):
            item = attach(self.model, "order.mp4", movie(colors))
            self.assertEqual(item["source_frames"], 32)
            self.assertEqual(item["sample_times"], [i * .5 for i in range(8)])
            self.assertEqual(item["video_frames"]["fps"], 2.)
            prepared = self.prepare([self.make_video(**item["video_frames"])])
            native = video.native_options(prepared["videos"], genai, ov, np)
            self.assertEqual(set(native), {"videos", "videos_metadata"})
            info = native["videos_metadata"][0]
            self.assertEqual(list(info.frames_indices), list(range(8)))
            self.assertEqual(info.fps, 2.)
            self.assertEqual(prepared["images"], [])
            self.assertEqual(prepared["messages"][0]["content"], "<ov_genai_video_0>")
            rgb = native["videos"][0].data
            self.assertEqual(rgb.shape, (8, 128, 160, 3))
            for i in range(8):
                np.testing.assert_allclose(rgb[i, 0, 0, :], colors[i // 4], atol=7)
            results.append(prepared["context"]["prompt_sha256"])
        self.assertNotEqual(*results)

    def test_mp4_failures_and_frame_limits(self):
        for bad in (b"file:///demo.mp4", b"ftyp", b"\0" * 4 + b"ftypisom" + b"\0" * 70):
            with self.assertRaises(ValueError):
                attach(self.model, "bad.mp4", bad)
        with self.assertRaisesRegex(ValueError, "15 seconds"):
            attach(self.model, "long.mp4", movie(seconds=16))
        self.assertEqual(len(attach(self.model, "wide.mp4", movie(seconds=13))["video_frames"]["frames"]), 16)

    def test_no_remote_frames_and_bounded_timing(self):
        with patch("lazyrig.vision.fetch_image", side_effect=AssertionError("no external references")):
            for f in ["http://example.invalid/", "file:///x", "lazyrig-input:" + "0" * 64,
                      "data:image/png;base64,AAAA", "data:image/png;base64," + "A"*710000]:
                with self.subTest(ref=f[:20]), self.assertRaises(ValueError):
                    self.prepare([self.make_video(frames=[f] * 4)])
        for bad in (False, -1, 0, .001, float("nan"), float("inf"), 100, {}, None):
            with self.assertRaises(ValueError):
                self.prepare([self.make_video(fps=bad)])
        for n in (1, 5, 18):
            with self.assertRaises(ValueError):
                self.prepare([self.make_video(frames=[data_url(image())] * n)])
        with self.assertRaises(ValueError):
            self.prepare([self.make_video()] * 3)
        self.assertFalse(list(self.images.directory.iterdir()))

    def test_reject_unequal_frames_and_combined_limit(self):
        with BytesIO() as buf:
            Image.new("RGB", (128, 128), RED).save(buf, "PNG")
            frames = [data_url(image())] * 3 + [data_url(buf.getvalue())]
        with self.assertRaisesRegex(ValueError, "equal RGB PNG"):
            self.prepare([self.make_video(frames=frames)])
        too_many = self.make_video(frames=[data_url(image())] * 14)
        with self.assertRaisesRegex(ValueError, "24 sampled"):
            self.prepare([too_many, too_many])
        self.assertFalse(list(self.images.directory.iterdir()))

    def test_roles_and_transport(self):
        for role in ["system", "assistant", "tool"]:
            with self.assertRaisesRegex(ValueError, "user"):
                vision.check_content([dict(role=role, content=[self.make_video()])], self.model)
        with self.assertRaises(ValueError):
            self.prepare([dict(type="video_url", video_url={"url": "https://example.invalid"})])
        with self.assertRaises(ValueError):
            self.prepare([self.make_video(), dict(type="text", text="<ov_genai_video_0>")])
        with patch("lazyrig.vision.fetch_image", side_effect=AssertionError("no network")):
            with self.assertRaises(ValueError):
                self.prepare([dict(type="video_frames", video_frames={"frames": [], "fps": 2., "url": ""})])

    def test_mixed_context_and_cache_signature(self):
        parts = [dict(type="text", text="View"), self.make_video(),
                 dict(type="image_url", image_url=dict(url=data_url(image()))), self.make_video()]
        a = self.prepare(parts)
        self.assertEqual(a["messages"][0]["content"], "View\n<ov_genai_video_0>\n<ov_genai_image_0>\n<ov_genai_video_1>")
        self.assertEqual((a["context"]["video_count"], a["context"]["video_frames"], a["context"]["image_count"]), (2, 8, 1))
        self.assertEqual(len(list(self.images.directory.iterdir())), 2)
        parts[1] = self.make_video(4.)
        b = self.prepare(parts)
        self.assertNotEqual(a["context"]["prompt_sha256"], b["context"]["prompt_sha256"])
        self.assertEqual(len(list(self.images.directory.iterdir())), 2)
        single = self.prepare([self.make_video()])
        reserve = check_media_room(self.model, single, 1)
        self.assertGreater(reserve, 0)
        exact = single["context"]["input_tokens"] + reserve + 1
        self.assertEqual(check_media_room(dict(self.model, context_limit=exact), single, 1), reserve)
        with self.assertRaisesRegex(ValueError, "visual tokens"):
            check_media_room(dict(self.model, context_limit=exact), single, 2)

    def test_capabilities_and_stale_model_change(self):
        self.assertIn("video", model_capabilities(self.model)["input_modalities"])
        self.available.return_value = False
        self.assertNotIn("video", model_capabilities(self.model)["input_modalities"])
        with self.assertRaisesRegex(ValueError, "GenAI"):
            self.prepare([self.make_video()])
        self.available.return_value = True
        self.assertNotIn("video", model_capabilities(dict(self.model, pipeline="llm"))["input_modalities"])
        decoy = Path(self.model["path"]) / "config.json"
        for wrong in ['{"video_token_id":0}', '{"video_token_id":{}}', 'null', '{"vision_config":[], "video_token_id":3}', "{}"]:
            decoy.write_text(wrong)
            meta = model_capabilities(self.model)
            self.assertNotIn("video", meta["input_modalities"])
            self.assertTrue(meta["capabilities"]["vision"])
            with self.assertRaises(ValueError):
                self.prepare([self.make_video()])
