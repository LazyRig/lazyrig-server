"""Offline GGUF layout, enrollment, and identity tests. No real weights or DLLs."""
import copy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from test_gguf import header
from lazyrig import gguf, gguf_kv as support, long_context_dev as dev


class OffloadTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name).resolve() / "editable.gguf"
        self.seal = self.path.with_suffix(".proof.json")
        self.bundle = {"adaptive_kv_placement": 1, support.FEATURE: 1,
                       "profiles": {"512k": {"native": {support.FRONTEND: "1" * 64,
                                                          "openvino_genai.dll": "2" * 64,
                                                          "openvino_intel_gpu_plugin.dll": "3" * 64}}}}
        self.write()

    def write(self, arch="sample_unseen_arch", **changes):
        fields = {"block_count": 6, "embedding_length": 4096, "attention.head_count": 32,
                  "attention.head_count_kv": 4}
        fields.update(changes)
        self.path.write_bytes(header(arch, extra={arch+"."+k: v for k, v in fields.items()}))

    def inspect(self):
        return dev._registered_layout(self.path, self.bundle)[1]

    def enroll(self, graph=None, exact=True):
        hint = self.inspect()
        row = {"bundle": self.bundle}
        if graph is None:
            graph = dict(attention=list(range(6)), recurrent=[], heads=4, width=128, state_bytes=0)
        with patch("lazyrig.stock_inventory.select", return_value=("trial", "pack", exact, row, {})), \
             patch.object(support, "_check_reader"), patch.object(support, "_probe", return_value=graph):
            return support.verify(self.path, hint, self.seal, self.bundle, enroll=True)

    def test_installed_frontend_checked_before_launch(self):
        with patch("lazyrig.pair_runtime.check_base", return_value=self.path.parent), \
             patch("lazyrig.pair_runtime.checked_member", return_value=self.path) as checked:
            with self.assertRaisesRegex(ValueError, "frontend does not match"):
                support._check_reader({}, {"frontend": "f"*64})
            checked.assert_called_once_with(self.path.parent, "openvino/libs/" + support.FRONTEND)

    def test_save_never_binds_stale_cached_header(self):
        old_hint = self.inspect()
        self.write(embedding_length=2048)
        identity = support._identity(self.path, old_hint, self.bundle)
        with self.assertRaisesRegex(ValueError, "directory changed"):
            support._check_directory(self.path, identity)

    def test_unseen_architecture_no_weight_allowlist(self):
        hint = self.inspect()
        self.assertEqual((6, 4, 128, 16384), (hint.bank_count, hint.kv_heads, hint.head_dim, hint.max_context))
        self.assertTrue(dev._text(hint))
        self.assertEqual("", hint.language_ir)
        self.assertEqual("", hint.ir_sha256)
        self.assertEqual(64, len(hint.gguf_directory_sha256))
        self.assertEqual(900, gguf.inspect_file(self.path)["gguf_file_type"])
        self.assertFalse(self.seal.exists())

    def test_feature_requires_both_capability_and_verified_module(self):
        for k in (None, True, 0, 2):
            self.bundle[support.FEATURE] = k
            with self.assertRaisesRegex(ValueError, "verified GGUF reader"):
                self.inspect()
        self.bundle[support.FEATURE] = 1
        self.bundle["profiles"]["512k"]["native"].pop(support.FRONTEND)
        with self.assertRaisesRegex(ValueError, "verified GGUF reader"):
            self.inspect()
        self.assertFalse(gguf.problem({"path": str(self.path), "pipeline": "llm"}))

    def test_hybrid_layout_distinguishes_bank_count_from_total(self):
        self.write(**{"ssm.conv_kernel": 5, "ssm.state_size": 64, "ssm.group_count": 3,
                      "ssm.time_step_rank": 11, "ssm.inner_size": 704, "full_attention_interval": 2})
        hint = self.inspect()
        self.assertEqual((1, 3, 5), hint.bank_ids)
        self.assertEqual(3, hint.recurrent_count)
        self.assertEqual(2 * 3 * (64*64*11 + 4*(704 + 6*64)), hint.recurrent_bytes_per_row)
        self.assertFalse(dev._dense_page_reuse("dense", hint))

    def test_unresolved_shape_sliding_and_asymmetry_block_only_experimental_path(self):
        for fields in ({"attention.sliding_window": 1024}, {"attention.value_length": 64},
                       {"attention.head_count": 0}, {"embedding_length": 3999},
                       {"attention.head_count_kv": 0}, {"full_attention_interval": 2},
                       {"attention.key_length": "64"}, {"block_count": 300}):
            with self.subTest(fields=fields):
                self.write(**fields)
                with self.assertRaises(ValueError):
                    self.inspect()
                self.assertEqual(gguf.inspect_file(self.path)["pipeline"], "llm")

    def test_graph_mismatch_or_unknown_base_never_sealed(self):
        with self.assertRaisesRegex(ValueError, "disagrees"):
            self.enroll({"attention": [1, 2, 3]})
        with self.assertRaisesRegex(ValueError, "official wheels"):
            self.enroll(exact=False)
        self.assertFalse(self.seal.exists())

    def test_poll_does_not_verify_full_bytes_or_open_frontend(self):
        with patch.object(support, "_digest", side_effect=AssertionError), \
             patch.object(support, "_probe", side_effect=AssertionError):
            hint = self.inspect()
            with self.assertRaisesRegex(ValueError, "reverify"):
                support.verify(self.path, hint, self.seal, self.bundle)

    def test_native_bundle_identity_is_bound(self):
        self.enroll()
        for name in (support.FRONTEND, "openvino_genai.dll", "openvino_intel_gpu_plugin.dll"):
            changed = copy.deepcopy(self.bundle)
            changed["profiles"]["512k"]["native"][name] = "c" * 64
            with self.assertRaisesRegex(ValueError, "reverify"):
                support.verify(self.path, self.inspect(), self.seal, changed)

    def test_payload_changed_under_same_header_is_not_served(self):
        self.enroll()
        before = support.snapshot(self.path)
        hint = self.inspect()
        self.assertEqual(self.path, support.verify(self.path, hint, self.seal, self.bundle, before_load=True))
        self.path.write_bytes(self.path.read_bytes()[:-1] + b"\x02")
        with patch.object(support, "snapshot", return_value=before):
            with self.assertRaisesRegex(ValueError, "Source bytes changed"):
                support.verify(self.path, hint, self.seal, self.bundle, before_load=True)

    def test_malformed_receipt_does_not_enroll(self):
        self.seal.write_text("[]")
        with self.assertRaisesRegex(ValueError, "reverify"):
            support.verify(self.path, self.inspect(), self.seal, self.bundle)

    def test_multiple_parts_and_projectors_keep_existing_stock_contract(self):
        entries = []
        for k in range(2):
            file = self.path.parent / f"pair-{k+1:05d}-of-00002.gguf"
            file.write_bytes(header(part=k, parts=2))
            entries.append(file)
        self.assertEqual(2, gguf.inspect_file(entries[1])["gguf_parts"])
        with self.assertRaisesRegex(ValueError, "single complete"):
            dev._registered_layout(entries[0], self.bundle)
        self.path.write_bytes(header(extra={"general.type": "mmproj"}))
        with self.assertRaisesRegex(ValueError, "projector"):
            self.inspect()

    def test_graph_verification_busy_does_not_change_previous_receipt(self):
        self.enroll()
        old = self.seal.read_bytes()
        with support._PROBE, self.assertRaisesRegex(ValueError, "in progress"):
            self.enroll()
        self.assertEqual(old, self.seal.read_bytes())

    def test_missing_capability_while_registered_can_restore(self):
        model = {"id": "trial", "task": "text-generation", "path": str(self.path),
                 "device": "GPU.1", "pipeline": "llm", dev.SWITCH: True, dev.SPLIT: 1,
                 dev.PREFS: {"stock": {"device": "GPU.1", "pipeline": "llm"},
                             "owner": ["trial", str(self.path)], "banks": 1}}
        del self.bundle[support.FEATURE]
        with patch.object(dev, "_manifest", return_value=self.bundle):
            dev.validate_registration(model, allow_blocked=True)
            with self.assertRaisesRegex(ValueError, "verified GGUF reader"):
                dev.validate_registration(model)
            dev.save_dev_settings(model, {"model": "trial", dev.SWITCH: False}, {})
        self.assertFalse(dev.active(model))
        self.assertNotIn(dev.SPLIT, model)
        self.assertEqual("GPU.1", model["device"])

    def test_probe_failure_is_bounded_and_does_not_echo_native_logs(self):
        import subprocess
        error = subprocess.TimeoutExpired("probe", 240)
        with patch.object(subprocess, "run", side_effect=error) as run:
            with self.assertRaisesRegex(ValueError, "inspection"):
                support._probe(self.path)
            cmd = run.call_args.args[0]
            opts = run.call_args.kwargs
            self.assertIn("-I", cmd)
            self.assertEqual(str(self.path), cmd[-1])
            self.assertNotIn("PYTHONPATH", opts["env"])
            self.assertNotIn("OPENVINO_LIB_PATHS", opts["env"])
            self.assertEqual(240, opts["timeout"])
        for output in (b'broken', b'[]'*65537):
            with patch.object(subprocess, "run", return_value=subprocess.CompletedProcess([], 0, stdout=output)):
                with self.assertRaises(ValueError):
                    support._probe(self.path)


class GraphTests(unittest.TestCase):
    """Mimic only OpenVINO's public graph inspection methods, without loading its DLLs."""

    class Dim:
        def __init__(self, length):
            self.length = length
            self.is_static = length > 0

        def get_length(self):
            return self.length

    class Shape(list):
        @property
        def rank(self):
            return GraphTests.Dim(len(self))

    class Node:
        def __init__(self, kind, name="", shape=()):
            self.kind, self.name, self.shape = kind, name, shape

        def get_type_name(self):
            return self.kind

        def get_friendly_name(self):
            return self.name

        def get_output_size(self):
            return 1

        def output(self, index):
            return self

        def get_partial_shape(self):
            return GraphTests.Shape(GraphTests.Dim(k) for k in self.shape)

    def get_ops(self):
        return self.nodes

    def setUp(self):
        self.nodes = [self.Node("Parameter", n) for n in
                      ("inp_tokens", "inp_pos", "inp_out_ids", "inp_kv_idx", "token_len_per_seq", "self_kq_mask")]
        self.nodes += [self.Node("Result", "result_output"), self.Node("ScaledDotProductAttention")]
        for port in ("Parameter", "Result"):
            for plane in ("cache_k", "cache_v"):
                self.nodes.append(self.Node(port, plane + "_l0", (1, -1, 2, 64)))

    def test_dense_and_hybrid(self):
        self.assertEqual(support._inventory(self), dict(attention=[0], recurrent=[], heads=2, width=64, state_bytes=0))
        self.nodes += [self.Node("GroupConvolution"), self.Node("GatedDeltaNet")]
        for plane in ("ssm_state", "conv_state"):
            self.nodes += [self.Node("Parameter", plane + "_l1", (1, 2, 32)),
                           self.Node("Result", plane + "_l1_out", (1, 2, 32))]
        self.assertEqual(support._inventory(self), dict(attention=[0], recurrent=[1], heads=2, width=64,
                                                       state_bytes=256))

    def test_paired_endpoints_and_operator_counts_required(self):
        for extra in [self.nodes[-1], self.Node("Result", "another_port"),
                      self.Node("ScaledDotProductAttention"), self.Node("ReadValue")]:
            self.nodes.append(extra)
            with self.assertRaises(ValueError):
                support._inventory(self)
            self.nodes.pop()
        self.nodes[-1].shape = (1, -1, 2, 128)
        with self.assertRaises(ValueError):
            support._inventory(self)
        self.nodes.pop()
        with self.assertRaises(ValueError):
            support._inventory(self)

    def test_equal_totals_do_not_hide_swapped_cache_ids(self):
        # Both sides contain one K and one V, but in different decoder layers.
        for node in self.nodes:
            if node.name == "cache_v_l0":
                node.name = "cache_v_l1"
        with self.assertRaisesRegex(ValueError, "state IDs"):
            support._inventory(self)


class BundledReaderTests(unittest.TestCase):
    """The capability belongs to a reviewed pack, never to a guessed model list."""
    def test_release_and_exact_sdk_member(self):
        from lazyrig import pair_runtime as pr
        row = pr.release(pr.SEED_ID, files=True)
        self.assertEqual(row['features']['gguf_kv_layout'], 1)
        digest = support.require_capability(row['bundle'])
        linked = [(origin, rel, sha) for origin, rel, sha in pr.official_files(row)
                  if origin.endswith('/'+support.FRONTEND)]
        self.assertEqual(linked, [('openvino/libs/'+support.FRONTEND,
                                   'profiles/512k/'+support.FRONTEND, digest)])
        self.assertNotIn(support.FRONTEND, pr.REPLACE)
        self.assertFalse((pr.SEED/support.FRONTEND).exists())

    def test_boolean_swapped_header_or_absent_reader_rejected(self):
        from lazyrig import pair_runtime as pr
        for bad in [False, True, 0, 2, '1', None]:
            row = pr._seed()
            row['bundle']['gguf_kv_layout'] = bad
            with self.subTest(value=bad), self.assertRaises(ValueError):
                pr.validate(row)
        row = pr._seed()
        row['features']['gguf_kv_layout'] = True
        with self.assertRaises(ValueError):
            pr.validate(row)
        row = pr._seed()
        row['bundle']['profiles'][pr.PROFILE]['native'].pop(support.FRONTEND)
        with self.assertRaises(ValueError):
            pr.validate(row)

    def test_qualified_label_is_bound_to_this_contract(self):
        import hashlib
        import json
        from lazyrig import pair_runtime as pr
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder).resolve()
            seed = root/'seed'
            seed.mkdir()
            proof = root/'licenses/RUNTIME-QUALIFICATION.json'
            proof.parent.mkdir()
            contract = pr._seed()
            contract.pop('qualification_sha256', None)
            contract.update(preview=False)
            raw = (json.dumps(contract, sort_keys=True, separators=(',', ':'))+'\n').encode()
            receipt = dict(contract_sha256=hashlib.sha256(raw).hexdigest(), reviewed=True, application_abi=pr.ABI)
            proof.write_text(json.dumps(receipt))
            manifest = dict(contract, qualification_sha256=pr.digest(proof))
            with patch.object(pr,'ROOT',root), patch.object(pr,'SEED',seed):
                path = seed/'manifest.json'
                path.write_text(json.dumps(manifest))
                with patch.object(pr,'SEED_ID',pr.digest(path)):
                    self.assertEqual(pr._seed(), manifest)
                    good = proof.read_bytes()
                    proof.write_bytes(good+b' ')
                    with self.assertRaisesRegex(ValueError,'qualification receipt'):
                        pr._seed()
                    proof.write_bytes(good)
                manifest['revision'] += 1
                path.write_text(json.dumps(manifest))
                with patch.object(pr,'SEED_ID',pr.digest(path)), self.assertRaisesRegex(ValueError,'different runtime'):
                    pr._seed()

    def test_uncertified_base_refuses_before_graph_or_weight_probe(self):
        from lazyrig import stock_inventory
        from types import SimpleNamespace
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            model, proof = root/'sample.gguf', root/'guard.json'
            model.write_bytes(b'local test fixture')
            with patch.object(support,'_identity',return_value={}), \
                    patch.object(stock_inventory,'select',return_value=('test','test',False,{},{})), \
                    patch.object(support,'_probe') as probe, patch.object(support,'_digest') as digest:
                with self.assertRaisesRegex(ValueError,'official wheels'):
                    support.verify(model, SimpleNamespace(), proof, {}, enroll=True)
                self.assertFalse(proof.exists())
                probe.assert_not_called()
                digest.assert_not_called()
