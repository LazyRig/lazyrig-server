"""Observed cache capacity applies only to continuations of the same tool exchange."""
import copy
import unittest

from lazyrig.compaction import ContextCompactor


def tool_batch(*ids):
    calls = [{'id': call_id, 'type': 'function',
              'function': {'name': 'inspect', 'arguments': '{}'}} for call_id in ids]
    return [{'role': 'assistant', 'content': '', 'tool_calls': calls}] + [
        {'role': 'tool', 'tool_call_id': call_id, 'content': 'Inspected ' + call_id} for call_id in ids]


class CacheRecoveryTargetTests(unittest.TestCase):
    def setUp(self):
        self.compactor = ContextCompactor(None)
        self.model = {
            'id': 'test-chat', 'path': 'models/test-chat', 'pipeline': 'llm', 'device': 'TEST.CPU',
            'context_limit': 32768, 'plugin_config': {'NUM_STREAMS': '1'},
            'scheduler_config': {'cache_size': 2}, 'template_context': {'enable_thinking': False},
            'response_format': {'type': 'text'},
        }
        self.tools = [{'type': 'function', 'function': {'name': 'inspect', 'parameters': {
            'type': 'object', 'properties': {}, 'additionalProperties': False}}}]
        self.scope = {'model': self.model, 'tools': self.tools, 'budget': 256, 'add_system': False}
        self.base = [{'role': 'system', 'content': 'Use the inspection report.'},
                     {'role': 'user', 'content': 'Inspect the parts.'}]

    def remember(self, history, failed=4800, successful=2000):
        self.compactor.remember_cache_recovery(history=history, failed_count=failed,
                                               successful_count=successful, **self.scope)

    def lookup(self, history, **changes):
        return self.compactor.cache_recovery_target(history=history, **{**self.scope, **changes})

    def assert_hint(self, rows, failed, successful):
        trigger, target = self.lookup(rows)
        self.assertEqual(target, successful)
        self.assertLess(target, trigger)
        self.assertLessEqual(trigger, failed)

    def test_completed_batches_extend_bare_user_or_previous_tool_results(self):
        first = tool_batch('front', 'rear')
        # Parallel results can arrive in either order.
        first[1:] = reversed(first[1:])
        self.remember(self.base)
        self.assertIsNone(self.lookup(self.base))
        self.assert_hint(copy.deepcopy(self.base + first), 4800, 2000)
        self.assert_hint(self.base + first + tool_batch('finish'), 4800, 2000)

        anchor = self.base + first
        self.compactor = ContextCompactor(None)
        self.remember(anchor, 3600, 1200)
        self.assertIsNone(self.lookup(anchor))
        self.assert_hint(anchor + tool_batch('finish'), 3600, 1200)

    def test_new_user_steering_and_incomplete_batches_do_not_inherit_measurements(self):
        self.remember(self.base)
        parallel = tool_batch('a', 'b')
        last = tool_batch('last')
        invalid = {
            'no batch': [],
            'new user': [{'role': 'user', 'content': 'Change direction.'}] + last,
            'steering between batches': parallel + [{'role': 'user', 'content': 'Skip the rear.'}] + last,
            'finished answer': [{'role': 'assistant', 'content': 'All done.'}] + last,
            'unresolved': parallel[:1],
            'missing parallel result': parallel[:-1],
            'unfinished earlier batch': parallel[:-1] + last,
            'wrong result id': parallel[:2] + [dict(parallel[-1], tool_call_id='unknown')],
            'orphan before batch': [parallel[-1]] + last,
            'extra result': parallel + [parallel[-1]],
            'duplicate result': parallel[:2] + [parallel[1]],
            'duplicate declared id': tool_batch('a', 'a'),
        }
        for label, suffix in invalid.items():
            with self.subTest(label=label):
                self.assertIsNone(self.lookup(self.base + suffix))

    def test_original_canonical_rows_and_runtime_scope_must_still_match(self):
        first = tool_batch('first')
        anchor = self.base + first
        self.remember(anchor)
        rows = copy.deepcopy(anchor + tool_batch('next'))
        for index, key, value in ((0, 'content', 'New system policy.'), (1, 'content', 'Inspect other parts.'),
                                  (2, 'tool_calls', tool_batch('changed')[0]['tool_calls']),
                                  (3, 'content', 'Corrected measurement')):
            with self.subTest(prefix_row=index):
                edited = copy.deepcopy(rows)
                edited[index][key] = value
                self.assertIsNone(self.lookup(edited))

        changes = {
            'id': 'another-chat', 'path': 'models/quantized-differently', 'pipeline': 'vlm',
            'device': 'TEST.GPU', 'context_limit': 65536,
            'placement': {'mode': 'manual', 'devices': ['TEST.CPU', 'TEST.GPU']},
            'mtp': {'enabled': True},
            'plugin_config': {'NUM_STREAMS': '2'}, 'scheduler_config': {'cache_size': 4},
            'template_context': {'enable_thinking': True}, 'response_format': {'type': 'json_object'},
        }
        for field, value in changes.items():
            with self.subTest(model_field=field):
                self.assertIsNone(self.lookup(rows, model={**self.model, field: value}))
        modified_tools = copy.deepcopy(self.tools)
        modified_tools[0]['function']['parameters']['properties']['angle'] = {'type': 'integer'}
        for field, value in (('tools', modified_tools), ('tools', []), ('budget', 512), ('add_system', True)):
            with self.subTest(field=field, value=value):
                self.assertIsNone(self.lookup(rows, **{field: value}))
        self.assert_hint(rows, 4800, 2000)

    def test_most_specific_valid_prefix_wins_on_divergent_tool_histories(self):
        left = self.base + tool_batch('left')
        right = self.base + tool_batch('right')
        self.remember(left, 3200, 1200)
        self.remember(right, 4200, 1800)
        # A more recent observation for the shorter prefix must not mask either branch.
        self.remember(self.base, 4800, 2000)
        self.assert_hint(left + tool_batch('next'), 3200, 1200)
        self.assert_hint(right + tool_batch('next'), 4200, 1800)
        self.assert_hint(self.base + tool_batch('independent'), 4800, 2000)

    def test_invalid_counts_never_create_or_replace_a_measurement(self):
        rows = self.base + tool_batch('next')
        bad = ((0, 0), (100, 0), (100, -1), (-1, 50), (100, 100), (100, 101),
               (True, 1), (100, True), (100.5, 50), (100, 50.5), ('100', 50), (100, None))
        for failed, successful in bad:
            with self.subTest(failed=failed, successful=successful):
                self.remember(self.base, failed, successful)
                self.assertIsNone(self.lookup(rows))
        self.remember(self.base)
        for failed, successful in bad:
            self.remember(self.base, failed, successful)
        self.assert_hint(rows, 4800, 2000)

    def test_old_independent_conversations_expire_from_bounded_cache(self):
        histories = [[{'role': 'user', 'content': f'Inspect batch {i}.'}] for i in range(40)]
        for history in histories:
            self.remember(history)
        retained = [self.lookup(history + tool_batch('next')) is not None for history in histories]
        self.assertFalse(retained[0])
        self.assertTrue(retained[-1])
        self.assertGreaterEqual(sum(retained), 16)
        self.assertLessEqual(sum(retained), 32)
