import copy
import tempfile
import unittest
from pathlib import Path

from vibe_bridge.context_handoff import ContextError, prepare_context
from vibe_bridge.vibe_import import HistoryError, import_history, to_vibe_history

try:
    from mistralai_vibe_local_harness.vibe._storage import checkpoint_messages
    from vibe._experimental_harness import create_experimental_harness_host
except ImportError:
    create_experimental_harness_host = None


def hermes_messages():
    return [
        {'role': 'system', 'content': 'identity'},
        {'role': 'user', 'content': 'earlier', 'timestamp': 123.0, 'message_id': 'delivery'},
        {
            'role': 'assistant',
            'content': None,
            'reasoning_content': 'private reasoning',
            'reasoning': 'private reasoning',
            'reasoning_details': [{'type': 'reasoning.text', 'text': 'private reasoning'}],
            'finish_reason': 'tool_calls',
            'tool_calls': [{
                'id': 'call|item',
                'call_id': 'call|item',
                'response_item_id': 'item',
                'type': 'function',
                'extra_content': {'google': {'thought_signature': 'signature'}},
                'function': {
                    'name': 'clock',
                    'arguments': '{"zone":"UTC"}',
                    'thought_signature': 'signature',
                },
            }],
        },
        {
            'role': 'tool',
            'tool_call_id': 'call|item',
            'name': 'clock',
            'content': 'noon',
            'timestamp': 124.0,
        },
        {'role': 'assistant', 'content': 'done', 'reasoning_content': 'done reasoning'},
        {'role': 'user', 'content': 'current'},
    ]


class BoundaryProjectionTests(unittest.TestCase):
    def test_projects_complete_hermes_wire_history_to_vibe_schema(self):
        messages = hermes_messages()
        original = copy.deepcopy(messages)

        context = prepare_context(messages)

        self.assertEqual(messages, original, 'Hermes-owned messages must not be mutated')
        self.assertEqual(context.system, 'identity')
        self.assertEqual(context.current_user, 'current')
        self.assertEqual(context.history, [
            {'role': 'user', 'content': 'earlier'},
            {
                'role': 'assistant',
                'content': None,
                'tool_calls': [{
                    'id': 'call',
                    'type': 'function',
                    'function': {'name': 'clock', 'arguments': '{"zone":"UTC"}'},
                }],
            },
            {'role': 'tool', 'tool_call_id': 'call', 'name': 'clock', 'content': 'noon'},
            {'role': 'assistant', 'content': 'done'},
        ])
        converted = to_vibe_history(context.history)
        self.assertEqual(len(converted), 4)
        self.assertEqual(converted[1].tool_calls[0].id, 'call')
        self.assertEqual(converted[2].tool_call_id, 'call')
        self.assertEqual(converted[2].name, 'clock')

    def test_unknown_semantic_fields_are_rejected_not_silently_dropped(self):
        for key in ('provider_specific_payload', '_unknown_semantic'):
            with self.subTest(key=key):
                messages = hermes_messages()
                messages[1][key] = {'must_not': 'discard'}

                with self.assertRaisesRegex(ContextError, 'unsupported'):
                    prepare_context(messages)

    def test_api_content_is_the_authoritative_model_facing_text(self):
        messages = hermes_messages()
        messages[1]['content'] = 'display text'
        messages[1]['api_content'] = 'exact model text'

        context = prepare_context(messages)

        self.assertEqual(context.history[0], {'role': 'user', 'content': 'exact model text'})
        self.assertEqual(messages[1]['content'], 'display text')

    def test_persisted_replay_bookkeeping_is_removed_explicitly(self):
        messages = hermes_messages()
        messages[1].update({
            'message_uid': 'msg_123',
            'observed': True,
            '_db_persisted': True,
            '_row_id': 42,
            '_tool_call_uid': 'local_123',
        })

        context = prepare_context(messages)

        self.assertEqual(context.history[0], {'role': 'user', 'content': 'earlier'})

    def test_unrepresentable_native_content_is_rejected(self):
        messages = hermes_messages()
        messages[3]['_anthropic_content_blocks'] = [{'type': 'image', 'source': 'private'}]

        with self.assertRaisesRegex(ContextError, 'unsupported'):
            prepare_context(messages)

    def test_response_item_alias_resolves_to_the_same_call(self):
        messages = hermes_messages()
        messages[2]['tool_calls'][0].update({
            'id': 'call_ABC', 'call_id': 'call_ABC', 'response_item_id': 'fc_123',
        })
        messages[3].update({'tool_call_id': 'fc_123', 'name': 'clock'})
        expected = copy.deepcopy(messages)

        context = prepare_context(messages)
        converted = to_vibe_history(context.history)

        self.assertEqual(converted[1].tool_calls[0].id, 'call_ABC')
        self.assertEqual(converted[2].tool_call_id, 'call_ABC')
        self.assertEqual(converted[2].name, 'clock')
        self.assertEqual(messages, expected)

    def test_result_name_is_canonicalized_to_the_called_function(self):
        messages = hermes_messages()
        messages[2]['tool_calls'][0]['function']['name'] = 'tool_call'
        messages[3]['name'] = 'mcp__github__create_issue'

        context = prepare_context(messages)
        converted = to_vibe_history(context.history)

        self.assertEqual(converted[2].name, 'tool_call')
        self.assertEqual(messages[3]['name'], 'mcp__github__create_issue')

    def test_valid_non_object_tool_arguments_use_vibe_empty_object_compatibility(self):
        for arguments in ('null', '[]', '"text"', '123'):
            with self.subTest(arguments=arguments):
                messages = hermes_messages()
                messages[2]['tool_calls'][0]['function']['arguments'] = arguments
                original = copy.deepcopy(messages)

                context = prepare_context(messages)
                converted = to_vibe_history(context.history)
                direct = to_vibe_history(copy.deepcopy(context.history[:1]) + [{
                    'role': 'assistant', 'content': None,
                    'tool_calls': [{'id': 'direct', 'type': 'function', 'function': {'name': 'clock', 'arguments': arguments}}],
                }, {'role': 'tool', 'tool_call_id': 'direct', 'name': 'clock', 'content': 'noon'}])

                self.assertEqual(context.history[1]['tool_calls'][0]['function']['arguments'], '{}')
                self.assertEqual(converted[1].tool_calls[0].function.arguments, '{}')
                self.assertEqual(direct[1].tool_calls[0].function.arguments, '{}')
                self.assertEqual(messages, original)

    def test_object_tool_arguments_remain_byte_for_byte_unchanged(self):
        arguments = '{ "zone" : "UTC", "nested": [1, true] }'
        messages = hermes_messages()
        messages[2]['tool_calls'][0]['function']['arguments'] = arguments

        context = prepare_context(messages)

        self.assertEqual(context.history[1]['tool_calls'][0]['function']['arguments'], arguments)

    def test_hermes_mapped_result_id_is_canonicalized_to_its_unresolved_call(self):
        messages = [
            {'role': 'system', 'content': 'identity'},
            {'role': 'assistant', 'content': None, 'tool_calls': [{
                'id': '3SkuMJz1W', 'type': 'function',
                'function': {'name': 'clock', 'arguments': '{}'},
            }]},
            {'role': 'tool', 'tool_call_id': 'FCRKo3t1M', 'content': 'noon'},
            {'role': 'user', 'content': 'current'},
        ]

        context = prepare_context(messages)
        converted = to_vibe_history(context.history)

        self.assertEqual(converted[0].tool_calls[0].id, '3SkuMJz1W')
        self.assertEqual(converted[1].tool_call_id, '3SkuMJz1W')
        self.assertEqual(converted[1].name, 'clock')

    def test_parallel_results_keep_their_direct_call_pairing(self):
        messages = [
            {'role': 'system', 'content': 'identity'},
            {'role': 'assistant', 'content': None, 'tool_calls': [
                {'id': 'call_A', 'type': 'function', 'function': {'name': 'clock', 'arguments': '{}'}},
                {'id': 'call_B', 'type': 'function', 'function': {'name': 'calendar', 'arguments': '{}'}},
            ]},
            {'role': 'tool', 'tool_call_id': 'call_B', 'content': 'Tuesday'},
            {'role': 'tool', 'tool_call_id': 'call_A', 'content': 'noon'},
            {'role': 'user', 'content': 'current'},
        ]

        context = prepare_context(messages)
        converted = to_vibe_history(context.history)

        self.assertEqual(converted[1].tool_call_id, 'call_B')
        self.assertEqual(converted[1].name, 'calendar')
        self.assertEqual(converted[2].tool_call_id, 'call_A')
        self.assertEqual(converted[2].name, 'clock')

    def test_parallel_hermes_mapped_response_item_results_pair_in_group_order(self):
        messages = [
            {'role': 'system', 'content': 'identity'},
            {'role': 'assistant', 'content': None, 'tool_calls': [
                {'id': 'bgKt9vvXA', 'type': 'function', 'function': {'name': 'clock', 'arguments': '{}'}},
                {'id': '1lpozRczq', 'type': 'function', 'function': {'name': 'calendar', 'arguments': '{}'}},
            ]},
            {'role': 'tool', 'tool_call_id': 'xZTBFuzDJ', 'content': 'noon'},
            {'role': 'tool', 'tool_call_id': 'lEzjtruSx', 'content': 'Tuesday'},
            {'role': 'user', 'content': 'current'},
        ]

        context = prepare_context(messages)
        converted = to_vibe_history(context.history)

        self.assertEqual(converted[1].tool_call_id, 'bgKt9vvXA')
        self.assertEqual(converted[1].name, 'clock')
        self.assertEqual(converted[2].tool_call_id, '1lpozRczq')
        self.assertEqual(converted[2].name, 'calendar')

    def test_parallel_unknown_then_direct_result_keeps_group_order_pairing(self):
        messages = [
            {'role': 'system', 'content': 'identity'},
            {'role': 'assistant', 'content': None, 'tool_calls': [
                {
                    'id': 'call_A', 'call_id': 'call_A', 'response_item_id': 'item_A',
                    'type': 'function',
                    'function': {'name': 'clock', 'arguments': '{}'},
                },
                {
                    'id': 'call_B', 'call_id': 'call_B', 'response_item_id': 'item_B',
                    'type': 'function',
                    'function': {'name': 'calendar', 'arguments': '{}'},
                },
            ]},
            {'role': 'tool', 'tool_call_id': 'hashed_A', 'content': 'noon'},
            {'role': 'tool', 'tool_call_id': 'call_B', 'content': 'Tuesday'},
            {'role': 'user', 'content': 'current'},
        ]

        context = prepare_context(messages)
        converted = to_vibe_history(context.history)

        self.assertEqual([row.tool_call_id for row in converted[1:]], ['call_A', 'call_B'])
        self.assertEqual([row.name for row in converted[1:]], ['clock', 'calendar'])
        self.assertEqual([row.content for row in converted[1:]], ['noon', 'Tuesday'])

    def test_sequential_reused_id_with_different_names_pairs_within_each_group(self):
        messages = [
            {'role': 'system', 'content': 'identity'},
            {'role': 'assistant', 'content': None, 'tool_calls': [
                {'id': 'SharedID9', 'type': 'function', 'function': {'name': 'clock', 'arguments': '{}'}},
            ]},
            {'role': 'tool', 'tool_call_id': 'SharedID9', 'content': 'noon'},
            {'role': 'assistant', 'content': None, 'tool_calls': [
                {'id': 'SharedID9', 'type': 'function', 'function': {'name': 'calendar', 'arguments': '{}'}},
            ]},
            {'role': 'tool', 'tool_call_id': 'SharedID9', 'content': 'Tuesday'},
            {'role': 'user', 'content': 'current'},
        ]

        context = prepare_context(messages)
        converted = to_vibe_history(context.history)

        self.assertEqual(converted[1].tool_call_id, 'SharedID9')
        self.assertEqual(converted[1].name, 'clock')
        self.assertEqual(converted[3].tool_call_id, 'SharedID9')
        self.assertEqual(converted[3].name, 'calendar')

    def test_parallel_unknown_ids_pair_in_order_but_leave_incomplete_group_rejected(self):
        messages = [
            {'role': 'system', 'content': 'identity'},
            {'role': 'assistant', 'content': None, 'tool_calls': [
                {'id': 'call_A', 'type': 'function', 'function': {'name': 'clock', 'arguments': '{}'}},
                {'id': 'call_B', 'type': 'function', 'function': {'name': 'calendar', 'arguments': '{}'}},
            ]},
            {'role': 'tool', 'tool_call_id': 'mapped_X', 'content': 'first'},
            {'role': 'user', 'content': 'current'},
        ]

        with self.assertRaisesRegex(ContextError, 'incomplete'):
            prepare_context(messages)

    def test_parallel_out_of_order_known_results_keep_their_direct_pairing(self):
        messages = [
            {'role': 'system', 'content': 'identity'},
            {'role': 'assistant', 'content': None, 'tool_calls': [
                {'id': 'call_A', 'type': 'function', 'function': {'name': 'clock', 'arguments': '{}'}},
                {'id': 'call_B', 'type': 'function', 'function': {'name': 'calendar', 'arguments': '{}'}},
                {'id': 'call_C', 'type': 'function', 'function': {'name': 'news', 'arguments': '{}'}},
            ]},
            {'role': 'tool', 'tool_call_id': 'call_C', 'content': 'third'},
            {'role': 'tool', 'tool_call_id': 'call_A', 'content': 'first'},
            {'role': 'tool', 'tool_call_id': 'call_B', 'content': 'second'},
            {'role': 'user', 'content': 'current'},
        ]

        context = prepare_context(messages)
        converted = to_vibe_history(context.history)

        self.assertEqual([row.tool_call_id for row in converted[1:]], ['call_C', 'call_A', 'call_B'])
        self.assertEqual([row.name for row in converted[1:]], ['news', 'clock', 'calendar'])
        self.assertEqual([row.content for row in converted[1:]], ['third', 'first', 'second'])

    def test_parallel_out_of_order_unknown_result_is_not_silently_repaired(self):
        messages = [
            {'role': 'system', 'content': 'identity'},
            {'role': 'assistant', 'content': None, 'tool_calls': [
                {'id': 'call_A', 'type': 'function', 'function': {'name': 'clock', 'arguments': '{}'}},
                {'id': 'call_B', 'type': 'function', 'function': {'name': 'calendar', 'arguments': '{}'}},
            ]},
            {'role': 'tool', 'tool_call_id': 'mapped_X', 'content': 'first'},
            {'role': 'tool', 'tool_call_id': 'call_A', 'content': 'late direct match'},
            {'role': 'user', 'content': 'current'},
        ]

        with self.assertRaisesRegex(ContextError, 'incomplete|unmatched|ambiguous'):
            prepare_context(messages)

    def test_conflicting_direct_and_alias_result_identifiers_are_rejected(self):
        for result_id, remaining_id in (
            ('call_A|item_B', 'call_B'),
            ('item_A|call_B', 'call_A'),
        ):
            with self.subTest(result_id=result_id):
                messages = [
                    {'role': 'system', 'content': 'identity'},
                    {'role': 'assistant', 'content': None, 'tool_calls': [
                        {
                            'id': 'call_A', 'call_id': 'call_A', 'response_item_id': 'item_A',
                            'type': 'function',
                            'function': {'name': 'clock', 'arguments': '{}'},
                        },
                        {
                            'id': 'call_B', 'call_id': 'call_B', 'response_item_id': 'item_B',
                            'type': 'function',
                            'function': {'name': 'calendar', 'arguments': '{}'},
                        },
                    ]},
                    {'role': 'tool', 'tool_call_id': result_id, 'content': 'first'},
                    {'role': 'tool', 'tool_call_id': remaining_id, 'content': 'second'},
                    {'role': 'user', 'content': 'current'},
                ]

                with self.assertRaisesRegex(ContextError, 'ambiguous'):
                    prepare_context(messages)

    def test_conflicting_identifiers_are_rejected_after_one_call_is_resolved(self):
        for result_id in ('call_A|item_B', 'item_A|call_B'):
            with self.subTest(result_id=result_id):
                messages = [
                    {'role': 'system', 'content': 'identity'},
                    {'role': 'assistant', 'content': None, 'tool_calls': [
                        {
                            'id': 'call_A', 'call_id': 'call_A', 'response_item_id': 'item_A',
                            'type': 'function',
                            'function': {'name': 'clock', 'arguments': '{}'},
                        },
                        {
                            'id': 'call_B', 'call_id': 'call_B', 'response_item_id': 'item_B',
                            'type': 'function',
                            'function': {'name': 'calendar', 'arguments': '{}'},
                        },
                    ]},
                    {'role': 'tool', 'tool_call_id': 'call_A', 'content': 'first'},
                    {'role': 'tool', 'tool_call_id': result_id, 'content': 'second'},
                    {'role': 'user', 'content': 'current'},
                ]

                with self.assertRaisesRegex(ContextError, 'ambiguous'):
                    prepare_context(messages)

    def test_ambiguous_tool_alias_is_rejected(self):
        messages = hermes_messages()
        second = copy.deepcopy(messages[2]['tool_calls'][0])
        second['id'] = second['call_id'] = 'other'
        second['response_item_id'] = 'item'
        messages[2]['tool_calls'].append(second)

        with self.assertRaisesRegex(ContextError, 'ambiguous'):
            prepare_context(messages)

    def test_malformed_tool_calls_are_rejected_not_repaired(self):
        messages = hermes_messages()
        del messages[2]['tool_calls'][0]['function']['arguments']

        with self.assertRaises((ContextError, HistoryError)):
            prepare_context(messages)
            to_vibe_history(prepare_context(messages).history)


@unittest.skipUnless(create_experimental_harness_host, 'requires pinned Vibe interpreter')
class BoundaryImportTests(unittest.IsolatedAsyncioTestCase):
    async def test_projected_fixture_commits_and_reads_back_through_real_vibe(self):
        messages = hermes_messages()
        messages[2]['tool_calls'][0].update({
            'id': 'call_ABC', 'call_id': 'call_ABC', 'response_item_id': 'fc_123',
        })
        messages[3].update({'tool_call_id': 'fc_123', 'name': 'internal_clock'})
        context = prepare_context(messages)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sid = await import_history(
                context.history,
                source_session_id='boundary-projection-synthetic',
                cwd=str(root),
                save_dir=str(root / 'store'),
            )
            host = create_experimental_harness_host()
            host.configure_storage(root / 'store')
            try:
                stored = host._store(sid).load()
                lock = stored.runtime_state.plugin_lock
                # The minimal 3.2.9 session loads no packaged plugins.
                self.assertEqual([entry.name for entry in lock.plugins], [])
                self.assertIsNone(lock.snapshot_digest)
                persisted = checkpoint_messages(stored.checkpoint)
            finally:
                await host.shutdown()

        serialized = repr(persisted)
        for marker in ('earlier', 'noon', 'done', 'call_ABC', 'clock', '{"zone":"UTC"}'):
            self.assertIn(marker, serialized)
        self.assertNotIn('private reasoning', serialized)
        self.assertNotIn('fc_123', serialized)
        self.assertNotIn('internal_clock', serialized)

    async def test_interrupted_recovery_batch_commits_and_reads_back_through_real_vibe(self):
        rows = [
            {'role': 'system', 'content': 'identity'},
            {'role': 'user', 'content': 'use clocks'},
            {'role': 'assistant', 'content': None, 'tool_calls': [
                {'id': 'call-1', 'type': 'function',
                 'function': {'name': 'clock', 'arguments': '{"zone":"UTC"}'}},
                {'id': 'call-2', 'type': 'function',
                 'function': {'name': 'calendar', 'arguments': '{}'}},
            ]},
            {'role': 'tool', 'tool_call_id': 'call-1', 'content': 'noon'},
            {'role': 'tool', 'tool_call_id': 'call-2', 'content': 'Tuesday'},
        ]
        context = prepare_context(rows)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sid = await import_history(
                context.history,
                source_session_id='interrupted-recovery-synthetic',
                cwd=str(root), save_dir=str(root / 'store'),
            )
            host = create_experimental_harness_host()
            host.configure_storage(root / 'store')
            try:
                persisted = checkpoint_messages(host._store(sid).load().checkpoint)
            finally:
                await host.shutdown()
        tools = [entry['message'] for entry in persisted if entry['message'].get('role') == 'tool']
        self.assertEqual([row['tool_call_id'] for row in tools], ['call-1', 'call-2'])
        self.assertEqual([row['name'] for row in tools], ['clock', 'calendar'])
        self.assertEqual([row['content'][0]['text'] for row in tools], ['noon', 'Tuesday'])

    async def test_parallel_and_reused_id_groups_commit_and_read_back_through_real_vibe(self):
        cases = {
            'parallel': [
                {'role': 'assistant', 'content': None, 'tool_calls': [
                    {'id': 'bgKt9vvXA', 'type': 'function', 'function': {'name': 'clock', 'arguments': '{}'}},
                    {'id': '1lpozRczq', 'type': 'function', 'function': {'name': 'calendar', 'arguments': '{}'}},
                ]},
                {'role': 'tool', 'tool_call_id': 'xZTBFuzDJ', 'content': 'noon'},
                {'role': 'tool', 'tool_call_id': 'lEzjtruSx', 'content': 'Tuesday'},
            ],
            'reused': [
                {'role': 'assistant', 'content': None, 'tool_calls': [
                    {'id': 'SharedID9', 'type': 'function', 'function': {'name': 'clock', 'arguments': '{}'}},
                ]},
                {'role': 'tool', 'tool_call_id': 'SharedID9', 'content': 'noon'},
                {'role': 'assistant', 'content': None, 'tool_calls': [
                    {'id': 'SharedID9', 'type': 'function', 'function': {'name': 'calendar', 'arguments': '{}'}},
                ]},
                {'role': 'tool', 'tool_call_id': 'SharedID9', 'content': 'Tuesday'},
            ],
        }
        for name, history in cases.items():
            with self.subTest(case=name), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                context = prepare_context([{'role': 'system', 'content': 'identity'}, *history, {'role': 'user', 'content': 'next'}])
                sid = await import_history(
                    context.history,
                    source_session_id=f'boundary-{name}-pairing-synthetic',
                    cwd=str(root),
                    save_dir=str(root / 'store'),
                )
                host = create_experimental_harness_host()
                host.configure_storage(root / 'store')
                try:
                    persisted = checkpoint_messages(host._store(sid).load().checkpoint)
                finally:
                    await host.shutdown()
                tools = [entry['message'] for entry in persisted if entry['message'].get('role') == 'tool']
                self.assertEqual([row['tool_call_id'] for row in tools], [row['tool_call_id'] for row in context.history if row['role'] == 'tool'])
                self.assertEqual([row['name'] for row in tools], [row['name'] for row in context.history if row['role'] == 'tool'])
                self.assertEqual([row['content'][0]['text'] for row in tools], ['noon', 'Tuesday'])

    async def test_tool_image_commits_and_reads_back_through_real_vibe(self):
        rows=[
            {'role':'system','content':'identity'},
            {'role':'assistant','content':None,'tool_calls':[{'id':'call_A','type':'function','function':{'name':'browser_screenshot','arguments':'{}'}}]},
            {'role':'tool','tool_call_id':'call_A','content':[{'type':'text','text':'screenshot'},{'type':'image_url','image_url':{'url':'data:image/png;base64,YWJj'}}]},
            {'role':'user','content':'next'},
        ]
        context=prepare_context(rows)

        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            sid=await import_history(
                context.history,
                source_session_id='boundary-tool-image-synthetic',
                cwd=str(root),
                save_dir=str(root/'store'),
            )
            host=create_experimental_harness_host()
            host.configure_storage(root/'store')
            try:
                persisted=checkpoint_messages(host._store(sid).load().checkpoint)
            finally:
                await host.shutdown()

        tool=next(entry['message'] for entry in persisted if entry['message'].get('role') == 'tool')
        self.assertEqual(tool['tool_call_id'],'call_A')
        self.assertEqual(tool['name'],'browser_screenshot')
        self.assertEqual(tool['content'],[
            {'type':'text','text':'screenshot'},
            {'type':'image','data':'YWJj','mimeType':'image/png'},
        ])

    async def test_non_object_arguments_are_normalized_before_real_vibe_import(self):
        from vibe.core.session.session_interop import export_messages_to_interop_history

        messages = hermes_messages()
        messages[2]['tool_calls'][0]['function']['arguments'] = 'null'
        context = prepare_context(messages)
        converted = to_vibe_history(context.history)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            exported = export_messages_to_interop_history(converted, source_root=root)
            sid = await import_history(
                context.history,
                source_session_id='boundary-non-object-arguments-synthetic',
                cwd=str(root),
                save_dir=str(root / 'store'),
            )
            host = create_experimental_harness_host()
            host.configure_storage(root / 'store')
            try:
                persisted = checkpoint_messages(host._store(sid).load().checkpoint)
            finally:
                await host.shutdown()

        self.assertIn("'raw': '{}'", repr(exported))
        self.assertIn("'value': {}", repr(exported))
        self.assertIn('{}', repr(persisted))


if __name__ == '__main__':
    unittest.main()
