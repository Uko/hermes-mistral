"""Bounded offline probes of the experimental bridge; no inference or services.

Cancellation probes describe MCP notifications, not real Hermes approval UI.
Run: PYTHONDONTWRITEBYTECODE=1 python3 -m unittest discover -s tests -p test_lifecycle_concurrency_probe.py -v
"""
import http.client
import json
import sys
import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor

from vibe_bridge.acp_session import ACPSession, ACPError
from vibe_bridge.broker import Bridge, BridgeError
from vibe_bridge.completion_driver import CompletionDriver, DriverError
from vibe_bridge.mcp_bridge import MCPBridge


class BrokerProbe(unittest.TestCase):
    def test_concurrent_reverse_resolution_preserves_identity(self):
        bridge = Bridge(['read'])
        self.addCleanup(bridge.close)
        with ThreadPoolExecutor(max_workers=8) as pool:
            futures = [pool.submit(bridge.call, 'read', {'i': i}, timeout=3) for i in range(8)]
            calls = [bridge.next_call(timeout=2) for _ in futures]
            self.assertEqual(len({c.id for c in calls}), 8)
            for call in reversed(calls):
                bridge.resolve(call.id, 'result-' + str(call.arguments['i']))
            self.assertEqual([f.result(timeout=2) for f in futures], ['result-' + str(i) for i in range(8)])

    def test_timeout_before_dequeue_skips_expired_and_rejects_late(self):
        bridge = Bridge(['read'])
        self.addCleanup(bridge.close)
        with ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(bridge.call, 'read', {}, timeout=.1)
            with self.assertRaisesRegex(BridgeError, 'timed out'):
                future.result(timeout=2)
            with self.assertRaisesRegex(BridgeError, 'no call available'):
                bridge.next_call(timeout=.05)

    def test_timeout_after_dequeue_rejects_late_result(self):
        bridge = Bridge(['read'])
        self.addCleanup(bridge.close)
        with ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(bridge.call, 'read', {}, timeout=.2)
            call = bridge.next_call(timeout=1)
            with self.assertRaisesRegex(BridgeError, 'timed out'):
                future.result(timeout=2)
            with self.assertRaisesRegex(BridgeError, 'unknown or expired'):
                bridge.resolve(call.id, 'late')


class MCPProbe(unittest.TestCase):
    def setUp(self):
        self.broker = Bridge(['read'])
        self.server = MCPBridge(self.broker, [{'name': 'read', 'inputSchema': {'type': 'object'}}], token='offline-test-token', timeout=3)
        self.server.start()
        self.addCleanup(self.server.close)
        self.addCleanup(self.broker.close)
        _, headers, _ = self.request({'jsonrpc':'2.0', 'id':1, 'method':'initialize'})
        self.sid = headers['Mcp-Session-Id']

    def request(self, body, sid=None):
        conn = http.client.HTTPConnection('127.0.0.1', self.server.port, timeout=4)
        headers = {'Authorization': 'Bearer offline-test-token', 'Content-Type':'application/json'}
        if sid:
            headers['Mcp-Session-Id'] = sid
        try:
            conn.request('POST', '/mcp', json.dumps(body), headers)
            response = conn.getresponse()
            data = response.read()
            return response.status, dict(response.getheaders()), json.loads(data) if data else None
        finally:
            conn.close()

    def wait_pending(self):
        deadline = time.monotonic() + 2
        while time.monotonic() < deadline:
            with self.broker._lock:
                if self.broker._pending:
                    return
            time.sleep(.005)
        self.fail('call not enqueued')

    def cancel(self):
        return self.request({'jsonrpc':'2.0', 'method':'notifications/cancelled', 'params':{'requestId':42, 'reason':'test'}}, self.sid)

    def test_cancellation_before_dequeue_cancels_call(self):
        with ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(self.request, {'jsonrpc':'2.0', 'id':42, 'method':'tools/call', 'params':{'name':'read', 'arguments':{}}}, self.sid)
            self.wait_pending()
            self.assertEqual(self.cancel()[0], 202)
            self.assertTrue(future.result(timeout=2)[2]['result']['isError'])
            with self.assertRaisesRegex(BridgeError, 'no call available'):
                self.broker.next_call(timeout=.05)

    def test_cancellation_after_dequeue_before_simulated_approval_cancels(self):
        with ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(self.request, {'jsonrpc':'2.0', 'id':42, 'method':'tools/call', 'params':{'name':'read', 'arguments':{}}}, self.sid)
            call = self.broker.next_call(timeout=2)
            self.assertEqual(self.cancel()[0], 202)
            self.assertFalse(self.broker.is_pending(call.id))
            with self.assertRaises(BridgeError):
                self.broker.resolve(call.id, {'approved': True})
            self.assertTrue(future.result(timeout=2)[2]['result']['isError'])

    def test_cancellation_after_simulated_approval_cannot_retract_result(self):
        with ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(self.request, {'jsonrpc':'2.0', 'id':42, 'method':'tools/call', 'params':{'name':'read', 'arguments':{}}}, self.sid)
            call = self.broker.next_call(timeout=2)
            self.broker.resolve(call.id, {'approved': True})
            self.assertEqual(future.result(timeout=2)[2]['result']['structuredContent'], {'approved': True})
            self.assertEqual(self.cancel()[0], 202)
            with self.assertRaises(BridgeError):
                self.broker.resolve(call.id, 'duplicate')


class DriverProbe(unittest.TestCase):
    def test_independent_drivers_interleave_without_cross_results(self):
        brokers = [Bridge(['read']), Bridge(['read'])]
        for broker in brokers:
            self.addCleanup(broker.close)
        class Session:
            def __init__(self, broker): self.broker = broker
            def prompt(self, sid, text, *, timeout):
                return self.broker.call('read', {'sid':sid}, timeout=2), 'end_turn'
        drivers = [CompletionDriver(b, Session(b), str(i), timeout=2, interrupt_owner=lambda:None, context_guard=lambda *args:True) for i, b in enumerate(brokers)]
        first = [d.create(model='x', messages=[{'role':'user','content':'go'}]) for d in drivers]
        ids = [r.choices[0].message.tool_calls[0].id for r in first]
        for i in (1, 0):
            result = drivers[i].create(model='x', messages=[{'role':'tool','tool_call_id':ids[i], 'content':f'result-{i}'}])
            self.assertEqual(result.choices[0].message.content, f'result-{i}')

    def test_same_driver_interleaved_result_id_rejected_then_recovers(self):
        broker = Bridge(['read'])
        self.addCleanup(broker.close)
        class Session:
            def prompt(self, sid, text, *, timeout):
                first = broker.call('read', {'step':1}, timeout=2)
                second = broker.call('read', {'step':2}, timeout=2)
                return first + second, 'end_turn'
        driver = CompletionDriver(broker, Session(), 's', timeout=2, interrupt_owner=lambda:None, context_guard=lambda *args:True)
        first = driver.create(model='x', messages=[{'role':'user','content':'go'}])
        id1 = first.choices[0].message.tool_calls[0].id
        second = driver.create(model='x', messages=[{'role':'tool','tool_call_id':id1,'content':'A'}])
        id2 = second.choices[0].message.tool_calls[0].id
        with self.assertRaisesRegex(DriverError, 'missing or ambiguous'):
            driver.create(model='x', messages=[{'role':'tool','tool_call_id':id1,'content':'stale'}])
        final = driver.create(model='x', messages=[{'role':'tool','tool_call_id':id2,'content':'B'}])
        self.assertEqual(final.choices[0].message.content, 'AB')

    def test_concurrent_create_on_same_driver_is_rejected(self):
        broker = Bridge(['read'])
        self.addCleanup(broker.close)
        started, release = threading.Event(), threading.Event()
        class Session:
            def prompt(self, sid, text, *, timeout):
                started.set()
                if not release.wait(2): raise RuntimeError('test deadline')
                return 'done', 'end_turn'
        driver = CompletionDriver(broker, Session(), 's', timeout=2, interrupt_owner=lambda:None, context_guard=lambda *args:True)
        with ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(driver.create, model='x', messages=[{'role':'user','content':'go'}])
            try:
                self.assertTrue(started.wait(1))
                with self.assertRaisesRegex(DriverError, 'unexpected completion request'):
                    driver.create(model='x', messages=[{'role':'user','content':'other'}])
            finally:
                release.set()
            self.assertEqual(future.result(timeout=3).choices[0].message.content, 'done')


# Child is self-contained; release explicitly sends a response to an expired request.
CHILD = r'''
import json, sys
held = None
for line in sys.stdin:
    req = json.loads(line)
    method = req['method']
    if method == 'hold':
        held = req['id']
        continue
    if method == 'release':
        print(json.dumps({'jsonrpc':'2.0','id':held,'result':{'late':True}}), flush=True)
    print(json.dumps({'jsonrpc':'2.0','id':req['id'],'result':{'method':method}}), flush=True)
'''

class ACPProbe(unittest.TestCase):
    def test_same_acp_transport_overlapping_prompts_are_session_isolated(self):
        child = r'''
import json, sys
requests = [json.loads(sys.stdin.readline()) for _ in range(2)]
for req in requests:
    sid = req['params']['sessionId']
    print(json.dumps({'jsonrpc':'2.0','method':'session/update','params':{'sessionId':sid,'update':{'sessionUpdate':'agent_message_chunk','content':{'type':'text','text':sid}}}}), flush=True)
for req in requests:
    print(json.dumps({'jsonrpc':'2.0','id':req['id'],'result':{'stopReason':'end_turn'}}), flush=True)
'''
        session = ACPSession([sys.executable, '-u', '-c', child])
        try:
            with ThreadPoolExecutor(max_workers=2) as pool:
                a = pool.submit(session.prompt, 'A', 'one', timeout=2)
                b = pool.submit(session.prompt, 'B', 'two', timeout=2)
                results = [a.result(timeout=3), b.result(timeout=3)]
            self.assertEqual(results, [('A','end_turn'),('B','end_turn')])
        finally:
            session.close()
        self.assertIsNotNone(session._proc.poll())
        self.assertFalse(session._reader.is_alive())

    def test_timeout_late_reply_ignored_next_request_and_child_cleanup(self):
        session = ACPSession([sys.executable, '-u', '-c', CHILD])
        try:
            with self.assertRaisesRegex(ACPError, 'timed out'):
                session.request('hold', {}, timeout=.1)
            self.assertEqual(session.request('release', {}, timeout=2), {'method':'release'})
            self.assertEqual(session.request('next', {}, timeout=2), {'method':'next'})
            self.assertEqual(session._pending, {})
        finally:
            session.close()
        self.assertIsNotNone(session._proc.poll())
        self.assertFalse(session._reader.is_alive())

    def test_independent_acp_processes_and_cleanup(self):
        a = ACPSession([sys.executable, '-u', '-c', CHILD])
        b = ACPSession([sys.executable, '-u', '-c', CHILD])
        try:
            with ThreadPoolExecutor(max_workers=2) as pool:
                fa = pool.submit(a.request, 'a', {}, timeout=2)
                fb = pool.submit(b.request, 'b', {}, timeout=2)
                self.assertEqual(fa.result(timeout=3), {'method':'a'})
                self.assertEqual(fb.result(timeout=3), {'method':'b'})
        finally:
            a.close(); b.close()
        self.assertIsNotNone(a._proc.poll())
        self.assertIsNotNone(b._proc.poll())
        self.assertFalse(a._reader.is_alive())
        self.assertFalse(b._reader.is_alive())

if __name__ == '__main__':
    unittest.main()
