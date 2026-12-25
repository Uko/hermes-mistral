import threading
import unittest
from concurrent.futures import ThreadPoolExecutor

from vibe_bridge.broker import Bridge, BridgeError


class CancellationTests(unittest.TestCase):
    def test_early_cancellation_is_scoped_and_consumed_once(self):
        bridge=Bridge(['read']); self.addCleanup(bridge.close)
        self.assertFalse(bridge.cancel('a',42))
        with ThreadPoolExecutor(max_workers=2) as pool:
            other=pool.submit(bridge.call,'read',{},timeout=2,session='b',request_id=42)
            string_id=pool.submit(bridge.call,'read',{},timeout=2,session='a',request_id='42')
            first=bridge.next_call(timeout=1); second=bridge.next_call(timeout=1)
            with self.assertRaisesRegex(BridgeError,'cancelled'):
                bridge.call('read',{},timeout=1,session='a',request_id=42)
            bridge.resolve(first.id,'ok'); bridge.resolve(second.id,'ok')
            self.assertEqual(other.result(timeout=1),'ok')
            self.assertEqual(string_id.result(timeout=1),'ok')
            reused=pool.submit(bridge.call,'read',{},timeout=2,session='a',request_id=42)
            third=bridge.next_call(timeout=1); bridge.resolve(third.id,'reused')
            self.assertEqual(reused.result(timeout=1),'reused')

    def test_early_cancellation_capacity_exhaustion_rejects_new_requests(self):
        bridge=Bridge(['read']); self.addCleanup(bridge.close)
        for i in range(4097): bridge.cancel('s',i)
        with self.assertRaisesRegex(BridgeError,'capacity exhausted'):
            bridge.call('read',{},timeout=1,session='s',request_id=4096)
        with self.assertRaises(BridgeError): bridge.next_call(timeout=.01)

    def test_cancel_notifies_active_execution_owner(self):
        bridge=Bridge(['read']); self.addCleanup(bridge.close)
        seen=[]
        with ThreadPoolExecutor(max_workers=1) as pool:
            future=pool.submit(bridge.call,'read',{},timeout=2,session='s',request_id=1)
            call=bridge.next_call(timeout=1)
            self.assertTrue(bridge.on_cancel(call.id,lambda:seen.append('interrupt')))
            self.assertTrue(bridge.cancel('s',1))
            self.assertEqual(seen,['interrupt'])
            with self.assertRaises(BridgeError): future.result(timeout=1)

    def test_timeout_notifies_the_active_execution_owner(self):
        bridge=Bridge(['read']); self.addCleanup(bridge.close)
        notified=threading.Event()
        with ThreadPoolExecutor(max_workers=1) as pool:
            future=pool.submit(bridge.call,'read',{},timeout=0.2,session='s',request_id=1)
            call=bridge.next_call(timeout=1)
            self.assertTrue(bridge.on_cancel(call.id,notified.set))
            with self.assertRaisesRegex(BridgeError,'timed out'):
                future.result(timeout=2)
        self.assertTrue(notified.is_set())
        self.assertFalse(bridge.is_pending(call.id))

    def test_session_isolation_duplicate_and_id_types(self):
        bridge = Bridge(['read'])
        self.addCleanup(bridge.close)
        with ThreadPoolExecutor(max_workers=3) as pool:
            a = pool.submit(bridge.call, 'read', {}, timeout=3, session='a', request_id=1)
            first = bridge.next_call(timeout=1)
            b = pool.submit(bridge.call, 'read', {}, timeout=3, session='b', request_id=1)
            second = bridge.next_call(timeout=1)
            c = pool.submit(bridge.call, 'read', {}, timeout=3, session='a', request_id='1')
            third = bridge.next_call(timeout=1)
            with self.assertRaisesRegex(BridgeError, 'duplicate'):
                bridge.call('read', {}, timeout=1, session='a', request_id=1)
            self.assertFalse(bridge.cancel('a', True))
            self.assertTrue(bridge.cancel('a', 1))
            self.assertFalse(bridge.cancel('a', 1))
            with self.assertRaisesRegex(BridgeError, 'cancelled'):
                a.result(timeout=1)
            self.assertFalse(bridge.is_pending(first.id))
            bridge.resolve(second.id, 'b')
            bridge.resolve(third.id, 'string')
            self.assertEqual(b.result(timeout=1), 'b')
            self.assertEqual(c.result(timeout=1), 'string')

    def test_resolve_cancel_race_has_single_winner(self):
        bridge = Bridge(['read'])
        self.addCleanup(bridge.close)
        with ThreadPoolExecutor(max_workers=3) as pool:
            for i in range(50):
                future = pool.submit(bridge.call, 'read', {}, timeout=3, session='s', request_id=i)
                call = bridge.next_call(timeout=1)
                barrier = threading.Barrier(2)
                def cancel():
                    barrier.wait()
                    return bridge.cancel('s', i)
                def resolve():
                    barrier.wait()
                    try:
                        bridge.resolve(call.id, 'ok')
                        return True
                    except BridgeError:
                        return False
                a, b = pool.submit(cancel), pool.submit(resolve)
                cancelled, resolved = a.result(timeout=1), b.result(timeout=1)
                self.assertNotEqual(cancelled, resolved)
                if cancelled:
                    with self.assertRaisesRegex(BridgeError, 'cancelled'):
                        future.result(timeout=1)
                else:
                    self.assertEqual(future.result(timeout=1), 'ok')

    def test_dequeued_call_reports_cancelled_before_execution(self):
        bridge = Bridge(['read'])
        self.addCleanup(bridge.close)
        with ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(bridge.call, 'read', {}, timeout=2, session='s', request_id=42)
            call = bridge.next_call(timeout=1)
            self.assertTrue(hasattr(bridge, 'is_pending'), 'driver needs a cancellation check')
            self.assertTrue(bridge.is_pending(call.id))
            self.assertTrue(bridge.cancel('s', 42))
            self.assertFalse(bridge.is_pending(call.id))
            with self.assertRaisesRegex(BridgeError, 'cancelled'):
                future.result(timeout=1)
            with self.assertRaises(BridgeError):
                bridge.resolve(call.id, 'late')
