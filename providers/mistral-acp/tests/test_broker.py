import threading
import unittest

from vibe_bridge.broker import Bridge, BridgeError


class BrokerTests(unittest.TestCase):
    def test_structured_call_parks_until_exact_result(self):
        bridge = Bridge({'clock'})
        result = []
        thread = threading.Thread(target=lambda: result.append(bridge.call('clock', {'zone': 'UTC'}, timeout=2)))
        thread.start()
        call = bridge.next_call(timeout=1)
        self.assertEqual((call.name, call.arguments), ('clock', {'zone': 'UTC'}))
        self.assertEqual(result, [])
        bridge.resolve(call.id, 'noon')
        thread.join(1)
        self.assertEqual(result, ['noon'])
        bridge.close()

    def test_replay_boundary_is_registration_not_dequeue(self):
        from concurrent.futures import ThreadPoolExecutor
        bridge = Bridge({'clock'})
        with ThreadPoolExecutor(2) as pool:
            first = pool.submit(bridge.call, 'clock', {}, timeout=3)
            call = bridge.next_call(timeout=1)
            self.assertTrue(bridge.on_cancel(call.id, lambda: None))
            queued = pool.submit(bridge.call, 'clock', {}, timeout=3)
            duplicate = bridge.next_call(timeout=1)
            self.assertFalse(bridge.reject_replay(duplicate.id))
            bridge.resolve(call.id, 'noon')
            self.assertEqual(first.result(), 'noon')
            self.assertTrue(duplicate.before_first_result)
            self.assertTrue(bridge.reject_replay(duplicate.id))
            with self.assertRaises(BridgeError):
                queued.result()
            with self.assertRaisesRegex(BridgeError, 'closed'):
                bridge.call('clock', {}, timeout=1)

    def test_interrupted_broker_cannot_authorize_replay_fallback(self):
        from concurrent.futures import ThreadPoolExecutor
        bridge = Bridge({'clock'})
        with ThreadPoolExecutor(1) as pool:
            pending = pool.submit(bridge.call, 'clock', {}, timeout=3)
            call = bridge.next_call(timeout=1)
            bridge.cancel('session', 7)
            self.assertFalse(bridge.reject_replay(call.id))
            bridge.close()
            with self.assertRaises(BridgeError):
                pending.result()

    def test_unknown_tool_and_result_fail_closed(self):
        bridge = Bridge({'clock'})
        with self.assertRaises(BridgeError):
            bridge.call('shell', {}, timeout=.01)
        with self.assertRaises(BridgeError):
            bridge.resolve('not-a-call', 'oops')
        bridge.close()

    def test_timeout_rejects_late_result(self):
        bridge = Bridge({'clock'})
        errors = []
        def worker():
            try:
                bridge.call('clock', {}, timeout=.05)
            except BridgeError:
                errors.append(True)
        thread = threading.Thread(target=worker)
        thread.start()
        call = bridge.next_call(timeout=1)
        thread.join(1)
        self.assertEqual(errors, [True])
        with self.assertRaises(BridgeError):
            bridge.resolve(call.id, 'late')
        bridge.close()

    def test_close_releases_pending(self):
        bridge = Bridge({'clock'})
        errors = []
        def worker():
            try:
                bridge.call('clock', {}, timeout=2)
            except BridgeError:
                errors.append(True)
        thread = threading.Thread(target=worker)
        thread.start()
        bridge.next_call(timeout=1)
        bridge.close()
        thread.join(1)
        self.assertEqual(errors, [True])

    def test_arguments_must_be_object(self):
        bridge = Bridge({'clock'})
        with self.assertRaises(BridgeError):
            bridge.call('clock', 'not-object', timeout=.01)
        bridge.close()


if __name__ == '__main__':
    unittest.main()
