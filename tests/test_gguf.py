"""Native text GGUF contract tests. Small headers here are not inference weights."""
import copy
import hashlib
import io
import json
from pathlib import Path
import struct
import sys
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from support import DEFAULT, Service
from lazyrig import gguf
from lazyrig.catalog import inspect_export, browse, export_problem
from lazyrig.context import TokenizerService
from lazyrig.downloads import source_spec
from lazyrig.runtime_settings import pipeline_properties


def header(arch="future_arch", *, part=0, parts=1, extra=None, version=3, endian="<", template=True):
    def pack(fmt, *args):
        return struct.pack(endian + fmt, *args)

    def string(s):
        binary = s.encode("utf8")
        return pack("Q", len(binary)) + binary

    fields = {"general.architecture": arch, "general.file_type": 900, arch + ".context_length": 16384}
    if template:
        fields["tokenizer.chat_template"] = "{{ messages[0].content }}"
    if parts > 1:
        fields.update({"split.no": part, "split.count": parts, "split.tensors.count": parts})
    fields.update(extra or {})
    data = b"GGUF" + pack("IQQ", version, 1, len(fields))
    for k, v in fields.items():
        data += string(k) + (pack("I", 8) + string(v) if isinstance(v, str) else pack("II", 4, v))
    data += string("tensor." + str(part)) + pack("IQIQ", 1, 4, 0, 0)
    return data + b"\0" * ((-len(data) % 32) + 16)


class GGUFTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.file = self.root / "odd name.gguf"
        self.file.write_bytes(header())
        self.model = {"path": str(self.file), "pipeline": "llm", "device": "TEST.CPU", "task": "text-generation",
                      "context_limit": 16384, "inspection": inspect_export(self.file)}

    def service(self):
        config = copy.deepcopy(DEFAULT)
        config["data_dir"] = str(self.root / "data")
        service = Service(config)
        self.addCleanup(service.close)
        return service

    def test_register_in_place_generic_metadata_and_budget(self):
        service = self.service()
        p = str(self.file)
        inspection = service.inspect_model_source({"purpose": "register", "path": '"' + p + '"'})
        self.assertEqual((inspection["action"], inspection["format"], inspection["default_context_limit"]),
                         ("register", "gguf", 16384))
        entry = service.register({"id": "native", "path": p, "device": "TEST.CPU"})
        self.assertEqual((entry["path"], entry["pipeline"], entry["context_limit"]), (p, "llm", 16384))
        self.assertEqual(entry["inspection"]["gguf_file_type"], 900)
        self.assertEqual(entry["inspection"]["architecture"], "future_arch")
        self.assertEqual(entry["inspection"]["size_bytes"], len(header()))
        self.assertFalse(export_problem(entry))
        self.assertEqual(self.file.read_bytes(), header())
        self.assertFalse(list(self.root.rglob("*.xml")))
        with self.assertRaisesRegex(ValueError, "LLM"):
            service.register({"id": "bad", "path": p, "pipeline": "vlm"})
        service.remove("native")
        self.assertEqual(self.file.read_bytes(), header())

    def test_browse_and_choose_unambiguous_only(self):
        self.assertEqual(inspect_export(self.root)["path"], str(self.file))
        other = self.root / "alternate.GGUF"
        other.write_bytes(header("another", version=2))
        with self.assertRaisesRegex(ValueError, "Multiple"):
            inspect_export(self.root)
        self.assertNotIn("files", browse(self.root))
        self.assertEqual({x["path"] for x in browse(other, gguf_files=True)["files"]}, {str(other), str(self.file)})
        self.assertEqual(inspect_export(other)["architecture"], "another")
        other.write_bytes(header("big_endian", endian=">"))
        self.assertEqual(inspect_export(other)["architecture"], "big_endian")

    def test_numbered_parts_are_one_atomic_choice(self):
        a, b = (self.root / f"x-0000{i}-of-00002.gguf" for i in [1, 2])
        b.write_bytes(header(parts=2, part=1))
        with self.assertRaisesRegex(ValueError, "Missing GGUF shard"):
            inspect_export(b)
        a.write_bytes(header(parts=2))
        record = inspect_export(b)
        self.assertEqual(record["gguf_tensors"], 2)
        self.assertEqual(record["path"], str(a))
        self.assertEqual(record["size_bytes"], a.stat().st_size + b.stat().st_size)
        b.write_bytes(header(parts=2, part=0))
        with self.assertRaisesRegex(ValueError, "Inconsistent"):
            inspect_export(a)
        b.unlink()
        self.assertIn("Missing", export_problem(dict(self.model, path=str(a), inspection=record)))

    def test_reject_non_language_and_malformed_containers(self):
        for body in (b"GGUF", b"version https://git-lfs.github.com/spec/v1\n" + bytes(300),
                     header()[:-18], header(version=7), header(extra={"general.alignment": 3}),
                     header(extra={"general.type": "adapter"}), header(extra={"general.type": "mmproj"}),
                     header("clip", extra={"clip.vision.projector_type": "mlp"}),
                     header(parts=5000), header(extra={"split.no": 2})):
            with self.subTest(size=len(body)):
                self.file.write_bytes(body)
                with self.assertRaises(ValueError):
                    inspect_export(self.file)

    def test_runtime_reports_native_compatibility_without_fallback(self):
        with self.assertRaisesRegex(ValueError, "lacks the native"):
            gguf.tokenizer(SimpleNamespace(), str(self.file))
        genai = SimpleNamespace(GGUFTokenizer=object, __version__="dev")
        load = Mock(side_effect=RuntimeError("unimplemented tensor family"))
        with self.assertRaisesRegex(RuntimeError, "unimplemented tensor family"):
            gguf.load_pipeline(load, genai, str(self.file), "CPU", {"GGUF_READER": "FRONTEND"})
        load.assert_called_once_with(str(self.file), "CPU", GGUF_READER="FRONTEND")
        self.assertNotIn("GGUF_READER", pipeline_properties(genai, dict(self.model, path="/ir", inspection={})))
        self.assertEqual(pipeline_properties(genai, self.model)["GGUF_READER"], "FRONTEND")
        sdpa = dict(self.model, plugin_config={"ATTENTION_BACKEND": "SDPA", "GGUF_READER": "LEGACY"},
                    scheduler_config={"max_num_batched_tokens": 64})
        kwargs = pipeline_properties(genai, sdpa)
        self.assertNotIn("scheduler_config", kwargs)
        self.assertEqual(kwargs["GGUF_READER"], "LEGACY")

    def test_original_genai_gguf_file_constructor(self):
        initial = SimpleNamespace(Tokenizer=Mock(return_value="tokens"))
        self.assertEqual(gguf.tokenizer(initial, str(self.file)), "tokens")
        initial.Tokenizer.assert_called_once_with(str(self.file))
        self.assertNotIn("GGUF_READER", pipeline_properties(initial, self.model))

    def test_windows_tokenizer_ready_before_load_and_reused_across_settings(self):
        sentinel = SimpleNamespace(input_ids=SimpleNamespace(data=[SimpleNamespace(tolist=lambda: [11, 12])]))
        t = SimpleNamespace(encode=Mock(return_value=sentinel),
                            get_original_chat_template=lambda: "{{messages[-1].content}} {{tools[0].function.name}}")
        runtime = SimpleNamespace(GGUFTokenizer=Mock(return_value=t), Tokenizer=Mock())
        with patch.dict(sys.modules, openvino_genai=runtime):
            tokens = TokenizerService("openvino")
            tokens.prime_native(self.model)
            runtime.GGUFTokenizer.assert_called_once()
            tokens.invalidate([self.model])
            result = tokens.prepare(self.model, [{"role": "user", "content": "measure"}], 16,
                                    tools=[{"function": {"name": "read"}}])
            self.assertEqual((result["text"], result["token_ids"]), ("measure read", [11, 12]))
            t.encode.assert_called_once_with("measure read", add_special_tokens=False)
            runtime.GGUFTokenizer.assert_called_once()
            runtime.Tokenizer.assert_not_called()
            tokens.invalidate([])
            self.assertEqual(tokens.tokenizers, {})

    def test_raw_input_never_drops_history_or_client_tools(self):
        self.file.write_bytes(header(template=False))
        self.model["inspection"] = inspect_export(self.file)
        t = SimpleNamespace(encode=Mock(), get_original_chat_template=lambda: "")
        t.encode.return_value.input_ids.data = [SimpleNamespace(tolist=lambda: [17])]
        user = {"role": "user", "content": "Once upon a time"}
        with patch.dict(sys.modules, openvino_genai=SimpleNamespace(GGUFTokenizer=lambda p: t)):
            tokens = TokenizerService("openvino")
            prepared = tokens.prepare(self.model, [user], 12, tools_enabled=False)
            self.assertEqual(prepared["text"], user["content"])
            t.encode.assert_called_once_with(user["content"], add_special_tokens=True)
            for messages, tools in (([user, user], []), ([user], [{"name": "ask"}])):
                with self.assertRaisesRegex(ValueError, "one plain user"):
                    tokens.prepare(self.model, messages, 12, tools=tools)

    def test_direct_link_and_no_arbitrary_path(self):
        for k in ("resolve", "blob"):
            spec = source_spec(f"https://huggingface.co/a/b/{k}/v1/chat/my%20variant.gguf?download=true")
            self.assertEqual((spec["repo"], spec["revision"], spec["gguf_file"]), ("a/b", "v1", "chat/my variant.gguf"))
        with self.assertRaises(ValueError):
            source_spec("https://huggingface.co/a/b/resolve/main/../file.gguf")
        with self.assertRaises(ValueError):
            self.service().downloads.start({"url": "https://huggingface.co/a/b", "gguf_file": "../file.gguf"})

    def transfer(self, *, corrupt=False, omit=False):
        service = self.service()
        dest = self.root / "new"
        url = "https://huggingface.co/user/source/tree/main/quant"
        commit = "a" * 40
        names = ["quant/s-00001-of-00002.gguf", "quant/s-00002-of-00002.gguf"]
        files = {"quant/discard.gguf": header("other"), "quant/old.safetensors": b"avoid",
                 "quant/run.py": b"avoid", "LICENSE": b"retain", names[0]: header(parts=2)}
        if not omit:
            files[names[1]] = header(parts=2, part=1)
        manifest = {"sha": commit, "siblings": [
            {"rfilename": n, "size": len(b), "lfs": {"sha256": hashlib.sha256(b).hexdigest()}}
            for n, b in files.items()]}
        fetched = []

        def response(request, **kwargs):
            path = request.full_url
            if "/api/models/" in path:
                if fetched:
                    self.assertIn("/revision/" + commit + "?", path)
                data = json.dumps(manifest).encode()
                fetched.append("manifest")
            else:
                self.assertIn("/resolve/" + commit + "/", path)
                name = path.split("/resolve/" + commit + "/")[1].split("?")[0]
                fetched.append(name)
                data = files[name]
                if corrupt and name == names[0]:
                    data = data[:-1] + b"X"
            stream = io.BytesIO(data)
            stream.headers = {"Content-Length": str(len(data))}
            return stream

        with patch("lazyrig.downloads.urllib.request.urlopen", side_effect=response), \
                patch("lazyrig.downloads.conversion.convert") as convert, \
                patch("lazyrig.downloads.conversion.ensure_profile") as setup:
            index = service.inspect_model_source({"url": url, "purpose": "gguf_files"})
            self.assertEqual(fetched, ["manifest"])
            item = next(f for f in index["files"] if f["parts"] == 2)
            self.assertEqual(bool(item["missing"]), omit)
            job = service.downloads.start({"id": "pair", "register": True, "device": "TEST.CPU",
                                           "url": url, "destination": str(dest),
                                           "gguf_file": item["file"], "gguf_revision": index["revision"]})
            end = time.monotonic() + 15
            while job["id"] in service.downloads.running and time.monotonic() < end:
                time.sleep(.01)
            actual = next(j for j in service.downloads.snapshot() if j["id"] == job["id"])
            convert.assert_not_called()
            setup.assert_not_called()
        if corrupt or omit:
            self.assertFalse(dest.exists())
            self.assertEqual(actual["status"], "failed")
            self.assertIn("SHA-256" if corrupt else "Missing GGUF", actual["error"])
            return
        self.assertEqual(actual["status"], "completed", actual.get("error"))
        self.assertCountEqual(fetched, ["manifest", "manifest", "LICENSE", *names])
        self.assertEqual(service.model("pair")["path"], str(dest / Path(names[0]).name))
        meta = json.loads((dest / "lazyrig-export.json").read_text("utf8"))
        self.assertEqual((meta["revision"], meta["precision"], meta["converted"]), (commit, "original", False))
        self.assertEqual(len(meta["gguf_sha256"]), 2)
        self.assertTrue((dest / "lazyrig-source-documents/LICENSE").is_file())
        service.downloads._recover(actual)
        self.assertEqual(actual["model_id"], "pair")
        self.assertNotIn("registration_error", actual)

    def test_explicit_transfer_only_selected_parts(self):
        self.transfer()

    def test_missing_remote_part_never_commits(self):
        self.transfer(omit=True)

    def test_hash_mismatch_never_commits(self):
        self.transfer(corrupt=True)
