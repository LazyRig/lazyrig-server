"""Prompt-only tool receipt fitting, with a deterministic rendered-token counter."""
import copy
import json
import unittest

from lazyrig.compaction import fit_tool_receipts


def call(*ids):
    return {'role': 'assistant', 'content': '', 'tool_calls': [
        {'id': key, 'type': 'function', 'function': {'name': 'inspect', 'arguments': '{"item":"keep"}'}}
        for key in ids]}


def result(key, content):
    return {'role': 'tool', 'tool_call_id': key, 'content': content}


def tokens(rows):
    rendered = json.dumps(rows, ensure_ascii=False, separators=(',', ':'))
    return (len(rendered.encode()) + 3) // 4


class ToolReceiptViewTests(unittest.TestCase):
    def setUp(self):
        self.preparations = 0

    def prepare(self, rows):
        self.preparations += 1
        return {'context': {'input_tokens': tokens(rows)}}

    def test_large_parallel_json_receipt_and_canonical_history(self):
        command = call('large', 'small')
        short = result('small', '{"ok":true}')
        raw = json.dumps({'object': 'material changes', 'data': 'characters\\\"' * 1800, 'completed': True})
        long = result('large', raw)
        earlier = result('previous', 'unrelated' * 4000)
        rows = [call('previous'), earlier, {'role': 'user', 'content': 'Current goal'}, command, short, long]
        original = copy.deepcopy(rows)
        pinned = rows[2:]
        rendered, stats = fit_tool_receipts(rows, pinned, self.prepare, 600)
        self.assertEqual(rows, original)
        self.assertIsNot(rendered, rows)
        self.assertTrue(all(new is old for old, new in zip(rows[:-1], rendered[:-1])))
        self.assertEqual(rendered[-1]['tool_call_id'], 'large')
        excerpt = json.loads(rendered[-1]['content'])
        self.assertEqual(excerpt['_lazyrig_tool_receipt'], 'EXCERPT: middle omitted')
        self.assertEqual(excerpt['original_chars'], len(raw))
        self.assertEqual(excerpt['omitted_chars'], len(raw) - len(excerpt['head']) - len(excerpt['tail']))
        self.assertTrue(raw.startswith(excerpt['head']) and raw.endswith(excerpt['tail']))
        self.assertGreaterEqual(min(len(excerpt[k]) for k in ('head', 'tail')), 48)
        self.assertEqual(stats, {'tool_receipts_projected': 1,
                                 'tool_receipt_chars_omitted': excerpt['omitted_chars'],
                                 'pinned_tokens_before': tokens(pinned),
                                 'pinned_tokens_after': tokens(rendered[2:])})
        self.assertLessEqual(stats['pinned_tokens_after'], 600)
        self.assertLessEqual(self.preparations, 14)

    def test_preserves_multimodal_and_projects_pure_text_parts(self):
        media = result('media', [{'type': 'text', 'text': 'Small receipt'},
                                 {'type': 'image_url', 'image_url': {'url': 'attached:image'}}])
        text = result('text', [{'type': 'text', 'text': 'A' * 4000}, {'type': 'text', 'text': 'Z' * 1000}])
        rows = [call('media', 'text'), media, text]
        view, stats = fit_tool_receipts(rows, rows, self.prepare, 280)
        self.assertEqual(stats['tool_receipts_projected'], 1)
        self.assertIs(view[1], media)
        self.assertEqual(len(view[2]['content']), 1)
        part = view[2]['content'][0]
        self.assertEqual(part['type'], 'text')
        self.assertEqual(json.loads(part['text'])['original_chars'], 5001)
        self.assertEqual(text['content'][1]['text'], 'Z' * 1000)

    def test_incomplete_ambiguous_or_unpaired_receipts_are_never_projected(self):
        huge = 'important' * 1000
        for rows in ([call('a','b'), result('a', huge)],
                     [result('a', huge), call('a')],
                     [call('a'), result('a', huge), result('a', huge)],
                     [call('a'), result('a', huge), call('a'), result('a', huge)],
                     [call('a', 'a'), result('a', huge)],
                     [call('a', ''), result('a', huge)],
                     [result('orphan', huge)],
                     [call('a'), result('a', [{'type': 'text', 'text': huge}, {'type': 'future-media'}])]):
            with self.subTest(roles=[m['role'] for m in rows]):
                view, stats = fit_tool_receipts(rows, rows, self.prepare, 200)
                self.assertEqual(stats, {})
                self.assertIsNot(view, rows)
                self.assertTrue(all(a is b for a,b in zip(view,rows)))
        self.assertEqual(self.preparations, 0)

    def test_identity_noop_and_immutable_unsatisfiable_floor(self):
        command = call('a')
        receipt = result('a', 'long result ' * 2000)
        rows = [command, receipt]
        for pinned, limit in ((copy.deepcopy(rows), 20), (rows, tokens(rows)), (rows, 1)):
            with self.subTest(limit=limit):
                view, stats = fit_tool_receipts(rows, pinned, self.prepare, limit)
                self.assertIsNot(view, rows)
                self.assertIs(view[0], command)
                self.assertIs(view[1], receipt)
                self.assertEqual(stats, {})

    def test_bounded_work_and_preserves_newer_equal_sized_results(self):
        rows = []
        for i in range(70):
            key = 'call-' + str(i)
            rows.extend([call(key), result(key, 'x' * 2000)])
        view, stats = fit_tool_receipts(rows, rows, self.prepare, tokens(rows) - 800)
        self.assertGreater(stats['tool_receipts_projected'], 0)
        self.assertLessEqual(self.preparations, 14)
        self.assertIs(view[-1], rows[-1])
        self.assertIsNot(view[1], rows[1])
        self.assertLessEqual(tokens(view), tokens(rows) - 800)



class CompactorReceiptIntegrationTests(unittest.TestCase):
    def setUp(self):
        from lazyrig.compaction import ContextCompactor, DEFAULTS
        from support import DEFAULT, TokenizerService
        self.model = {**copy.deepcopy(DEFAULT['models'][0]), 'context_limit': 4096}
        self.options = dict(DEFAULTS)
        self.tokens = TokenizerService('openvino')
        self.compactor = ContextCompactor(self.tokens)

    def compact(self, rows, **kwargs):
        return self.compactor.prepare(self.model, rows, 256, add_system=False, tools=None,
            options=self.options, summarize=lambda *_: ('stored compact summary text', {}), **kwargs)

    def test_strict_retry_checkpoints_canonical_rows_and_only_renders_the_excerpt(self):
        import tempfile
        from lazyrig.compaction import ContextCompactor, SUMMARY_PREFIX, _hash
        from lazyrig.storage import Store
        from test_compaction import conversation
        with tempfile.TemporaryDirectory() as tmp:
            store = Store(tmp)
            try:
                self.compactor = ContextCompactor(self.tokens, store)
                raw = conversation(pairs=28, width=600)
                saved, _, first = self.compact(raw)
                self.assertIn('checkpoint', first)
                tail = [call('t'), result('t', 'HEAD ' + 'A' * 8000 + ' END')]
                canonical = raw + tail
                original = copy.deepcopy(canonical)
                rows, prepared, stats = self.compact(saved + tail, source_history=canonical,
                                                     force=True, retry_input_limit=680)
                self.assertEqual(prepared['context']['input_tokens'], stats['input_tokens_after'])
                self.assertLessEqual(stats['input_tokens_after'], 680)
                self.assertTrue(stats['checkpoint']['merged_previous'])
                self.assertEqual(stats['tool_receipts_projected'], 1)
                self.assertIn('EXCERPT: middle omitted', prepared['messages'][-1]['content'])
                self.assertEqual(rows[-1], tail[-1])
                self.assertEqual(len([r for r in rows if r['content'].startswith(SUMMARY_PREFIX)]), 1)
                candidates = store.saved_context_candidates(len(canonical))
                scope, digest, count = candidates[0]
                self.assertEqual((digest, count), (_hash(canonical), len(canonical)))
                checkpoint_rows, _ = store.context_checkpoint(scope, digest)
                self.assertEqual(checkpoint_rows, rows)
                self.assertEqual(canonical, original)
            finally:
                store.close()

    def test_hard_interval_enclosing_previous_summary_is_never_replaced(self):
        from lazyrig.compaction import ContextOverflow
        self.options.update(protect_first_n=4, protect_last_n=1, target_ratio=.05)
        latest = {'role': 'user', 'content': 'Current user goal must remain verbatim.'}
        raw = [{'role': 'system', 'content': 'Rules'}, {'role': 'user', 'content': 'first'},
               {'role': 'assistant', 'content': 'yes'}, call('pending'),
               {'role': 'user', 'content': 'previous'}, {'role': 'assistant', 'content': 'X' * 18000}, latest]
        saved, _, _ = self.compact(raw)
        returned = result('pending', 'Completed once. ' + 'R' * 2400)
        working = saved + [returned]
        before = copy.deepcopy(working)
        with self.assertRaisesRegex(ContextOverflow, 'protected tool interval'):
            self.compact(working, force=True)
        self.assertEqual(working, before)
        self.assertEqual(working[-2:], [latest, returned])
        # Supplying canonical provenance detects the newly closed interval on
        # replay too. It must not reuse a checkpoint that omitted its interior.
        with self.assertRaises(ContextOverflow):
            self.compact(raw + [returned])

    def test_projection_only_does_not_create_checkpoint_or_change_returned_rows(self):
        rows = [{'role': 'user', 'content': 'Goal'}, call('t'), result('t', 'a' * 6000)]
        returned, prepared, stats = self.compact(rows, force=True, retry_input_limit=500)
        self.assertEqual(returned, rows)
        self.assertLessEqual(prepared['context']['input_tokens'], 500)
        self.assertEqual(stats['tool_receipts_projected'], 1)
        self.assertEqual(stats['summary_calls'], 0)
        self.assertNotIn('checkpoint', stats)
        self.assertFalse(self.compactor.cache)
