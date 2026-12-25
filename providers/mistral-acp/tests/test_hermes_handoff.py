import json
import threading
import unittest

from vibe_bridge.broker import Bridge


class HandoffTests(unittest.TestCase):
    def test_openai_runtime_message_type_accepts_handoff(self):
        from openai.types.chat import ChatCompletionMessage
        from vibe_bridge.hermes_handoff import HermesHandoff
        bridge = Bridge(['read'])
        self.addCleanup(bridge.close)
        results = []
        worker = threading.Thread(target=lambda: results.append(bridge.call('read', {'q': 'x'}, timeout=3)))
        worker.start()
        handoff = HermesHandoff(bridge)
        message = ChatCompletionMessage.model_validate(handoff.next_message(timeout=1))
        self.assertEqual(message.tool_calls[0].function.name, 'read')
        handoff.accept_result({'role': 'tool', 'tool_call_id': message.tool_calls[0].id, 'content': 'done'})
        worker.join(2)
        self.assertEqual(results, ['done'])

    def test_invalid_broker_calls_rejected(self):
        from types import SimpleNamespace
        from vibe_bridge.hermes_handoff import HermesHandoff
        class Broker:
            def __init__(self, call):
                self.call = call
            def next_call(self, *, timeout):
                return self.call
        for call in [SimpleNamespace(id='', name='read', arguments={}),
                     SimpleNamespace(id='id', name='', arguments={}),
                     SimpleNamespace(id='id', name='read', arguments=[]),
                     SimpleNamespace(id='id', name='read', arguments={'x': float('nan')}),
                     SimpleNamespace(id='id', name='read', arguments={'x': object()})]:
            with self.subTest(call=call), self.assertRaises(ValueError):
                HermesHandoff(Broker(call)).next_message(timeout=1)

    def test_broker_call_round_trip(self):
        from vibe_bridge.hermes_handoff import HermesHandoff
        bridge = Bridge(['read'])
        self.addCleanup(bridge.close)
        result = []
        thread = threading.Thread(target=lambda: result.append(bridge.call('read', {'x': [1, True]}, timeout=3)))
        thread.start()
        handoff = HermesHandoff(bridge)
        msg = handoff.next_message(timeout=1)
        self.assertEqual(msg['role'], 'assistant')
        call = msg['tool_calls'][0]
        self.assertEqual(call['type'], 'function')
        self.assertEqual(call['function']['name'], 'read')
        self.assertEqual(json.loads(call['function']['arguments']), {'x': [1, True]})
        handoff.accept_result({'role': 'tool', 'tool_call_id': call['id'], 'content': 'ok'})
        thread.join(2)
        self.assertFalse(thread.is_alive())
        self.assertEqual(result, ['ok'])

    def test_rejects_plain_text_and_invalid_results(self):
        from vibe_bridge.hermes_handoff import HermesHandoff
        bridge = Bridge(['read'])
        self.addCleanup(bridge.close)
        results = []
        worker = threading.Thread(target=lambda: results.append(bridge.call('read', {}, timeout=3)))
        worker.start()
        handoff = HermesHandoff(bridge)
        call = handoff.next_message(timeout=1)['tool_calls'][0]
        for invalid in ['read({})', {}, {'role': 'assistant', 'tool_call_id': call['id'], 'content': 'x'},
                        {'role': 'tool', 'tool_call_id': call['id']},
                        {'role': 'tool', 'tool_call_id': 'unknown', 'content': 'x'},
                        {'role': 'tool', 'tool_call_id': [], 'content': 'x'}]:
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                handoff.accept_result(invalid)
        self.assertTrue(worker.is_alive())
        result = {'role': 'tool', 'tool_call_id': call['id'], 'content': 'safe'}
        handoff.accept_result(result)
        with self.assertRaises(ValueError):
            handoff.accept_result(result)
        worker.join(2)
        self.assertEqual(results, ['safe'])

    def test_results_match_ids_when_returned_out_of_order(self):
        from vibe_bridge.hermes_handoff import HermesHandoff
        bridge = Bridge(['read'])
        self.addCleanup(bridge.close)
        results = {}
        workers = [threading.Thread(target=lambda i=i: results.update({i: bridge.call('read', {'i': i}, timeout=3)})) for i in range(2)]
        for worker in workers:
            worker.start()
        handoff = HermesHandoff(bridge)
        calls = [handoff.next_message(timeout=1)['tool_calls'][0] for _ in workers]
        for call in reversed(calls):
            i = json.loads(call['function']['arguments'])['i']
            handoff.accept_result({'role': 'tool', 'tool_call_id': call['id'], 'content': str(i)})
        for worker in workers:
            worker.join(2)
            self.assertFalse(worker.is_alive())
        self.assertEqual(results, {0: '0', 1: '1'})
