import unittest
from concurrent.futures import ThreadPoolExecutor

from vibe_bridge.broker import Bridge, BridgeError
from vibe_bridge.provider_services import prepare_bridge_tools


class SkillWindow(unittest.TestCase):
    def test_only_advertised_for_skills_without_collisions(self):
        for names, native in [([], []), (['read_file'], []),
                              (['skill_view'], ['acp_read_skill_result']),
                              (['skill_view'], ['hermes_acp_read_skill_result']),
                              (['skill_view', 'acp_read_skill_result'], [])]:
            tools = [{'name': n} for n in names]
            exposed, _ = prepare_bridge_tools(tools, native_names=native)
            self.assertEqual(exposed, tools)

    def test_only_receiving_turn_can_page_the_completed_result(self):
        exposed, mapping = prepare_bridge_tools([{'name': 'skill_view'}], native_names=[])
        self.assertEqual([t['name'] for t in exposed], ['skill_view', 'acp_read_skill_result'])
        broker = Bridge(['skill_view'], advertised=mapping)
        self.addCleanup(broker.close)
        block = 'x' * (4 * 1024 * 1024)
        report = block + 'middle' + block
        with ThreadPoolExecutor(1) as pool:
            def deliver(text, i):
                future = pool.submit(broker.call, 'skill_view', {}, timeout=10,
                                     session='owner', request_id=i)
                call = broker.next_call(timeout=3)
                self.assertEqual(call.name, 'skill_view')
                broker.resolve(call.id, text)
                return future.result()

            self.assertEqual(deliver('ordinary', 1), 'ordinary')
            receipt = deliver(report, 2)
            self.assertIsInstance(receipt, dict)
            self.assertNotIn('middle', str(receipt))
            self.assertEqual(receipt['characters'], len(report))
            args = dict(result_id=receipt['result_id'], offset=len(block), limit=6)

            def read(session='owner', **changes):
                return broker.call('acp_read_skill_result', args | changes, timeout=.1,
                                   session=session, request_id=3)

            self.assertEqual(read()['text'], 'middle')
            # Stock Vibe can negotiate a new MCP session for each nested call.
            self.assertEqual(read(session='fresh')['text'], 'middle')
            other = Bridge(['skill_view'], advertised=mapping)
            self.addCleanup(other.close)
            with self.assertRaises(BridgeError):
                other.call('acp_read_skill_result', args, timeout=.1, session='owner', request_id=3)
            for bad in [dict(session=None), dict(result_id='other'), dict(path='/'),
                        dict(offset=-1), dict(limit=True), dict(limit=8193), dict(offset=len(report))]:
                with self.assertRaises(BridgeError):
                    read(**bad)
            second = deliver(report, 4)
            with self.assertRaises(BridgeError):
                read()
            self.assertEqual(read(result_id=second['result_id'])['text'], 'middle')
            broker.cancel('fresh', 55)
            with self.assertRaises(BridgeError):
                read(result_id=second['result_id'])
            broker.close()
            with self.assertRaises(BridgeError):
                read(result_id=second['result_id'])
