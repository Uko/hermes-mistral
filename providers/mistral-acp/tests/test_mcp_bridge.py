import http.client
import json
import threading
import unittest

from vibe_bridge.broker import Bridge


class MCPBridgeTests(unittest.TestCase):
    def setUp(self):
        from vibe_bridge.mcp_bridge import MCPBridge
        self.broker = Bridge(['read'])
        self.server = MCPBridge(self.broker, [{'name': 'read', 'inputSchema': {'type': 'object'}}], token='test-secret', timeout=2)
        self.server.start()
        self.addCleanup(self.server.close)
        self.addCleanup(self.broker.close)

    def request(self, body, token=None, session=None):
        conn = http.client.HTTPConnection('127.0.0.1', self.server.port, timeout=4)
        headers = {'Content-Type': 'application/json', 'Accept': 'application/json, text/event-stream'}
        if token is not None:
            headers['Authorization'] = 'Bearer ' + token
        if session:
            headers['Mcp-Session-Id'] = session
        conn.request('POST', '/mcp', json.dumps(body), headers)
        response = conn.getresponse()
        data = response.read()
        result = (response.status, dict(response.getheaders()), json.loads(data) if data else None)
        conn.close()
        return result

    def initialize(self):
        status, headers, body = self.request({'jsonrpc': '2.0', 'id': 1, 'method': 'initialize', 'params': {'protocolVersion': '2025-03-26', 'capabilities': {}, 'clientInfo': {'name': 'test', 'version': '1'}}}, 'test-secret')
        self.assertEqual(status, 200)
        self.assertEqual(body['result']['protocolVersion'], '2025-03-26')
        return headers['Mcp-Session-Id']

    def test_method_counts_after_actual_list(self):
        session = self.initialize()
        self.request({'jsonrpc':'2.0','id':2,'method':'tools/list','params':{}}, 'test-secret', session)
        self.assertEqual(self.server.method_count('tools/list'), 1)

    def test_tools_list_exact(self):
        session = self.initialize()
        status, _, body = self.request({'jsonrpc': '2.0', 'id': 2, 'method': 'tools/list', 'params': {}}, 'test-secret', session)
        self.assertEqual(status, 200)
        self.assertEqual(body['result']['tools'], [{'name': 'read', 'inputSchema': {'type': 'object'}}])

    def test_cancellation_received_before_call_registration_prevents_dispatch(self):
        from vibe_bridge.broker import BridgeError
        session = self.initialize()
        status, _, _ = self.request({'jsonrpc':'2.0','method':'notifications/cancelled','params':{'requestId':42}}, 'test-secret', session)
        self.assertEqual(status, 202)
        result=[]
        request={'jsonrpc':'2.0','id':42,'method':'tools/call','params':{'name':'read','arguments':{}}}
        thread=threading.Thread(target=lambda:result.append(self.request(request,'test-secret',session)))
        thread.start()
        try:
            with self.assertRaises(BridgeError):
                self.broker.next_call(timeout=.3)
        finally:
            thread.join(4)
        self.assertFalse(thread.is_alive())
        self.assertTrue(result[0][2]['result']['isError'])

    def test_peer_cancellation_after_dispatch_releases_only_peer(self):
        from concurrent.futures import ThreadPoolExecutor
        from unittest.mock import Mock
        from vibe_bridge.broker import DetachedWait

        session = self.initialize()
        request = {'jsonrpc':'2.0', 'id':25, 'method':'tools/call',
                   'params':{'name':'read', 'arguments':{}}}
        stop = Mock()
        retire = Mock(return_value=True)
        with ThreadPoolExecutor(1) as pool:
            pending = pool.submit(self.request, request, 'test-secret', session)
            call = self.broker.next_call(timeout=1)
            self.assertTrue(self.broker.on_cancel(call.id, stop, retire_wait=retire))
            status, _, _ = self.request({'jsonrpc':'2.0', 'method':'notifications/cancelled',
                                         'params':{'requestId':25}}, 'test-secret', session)
            self.assertEqual(status, 202)
            self.assertTrue(pending.result(timeout=3)[2]['result']['isError'])
            retire.assert_called_once_with()
            stop.assert_not_called()
            with self.assertRaises(DetachedWait):
                self.broker.resolve(call.id, 'completed')

    def test_unknown_tool_rejected_without_broker_call(self):
        from vibe_bridge.broker import BridgeError
        session = self.initialize()
        status, _, body = self.request({'jsonrpc': '2.0', 'id': 3, 'method': 'tools/call', 'params': {'name': 'other', 'arguments': {}}}, 'test-secret', session)
        self.assertEqual(status, 200)
        self.assertTrue(body.get('error') or body['result'].get('isError'))
        with self.assertRaises(BridgeError):
            self.broker.next_call(timeout=.01)

    def test_unknown_mcp_name_stops_driver(self):
        from types import SimpleNamespace
        from vibe_bridge.completion_driver import CompletionDriver, DriverError
        from vibe_bridge.provider_profile import classify_acp_error
        session = self.initialize()
        def prompt(*args, **kwargs):
            self.request({'jsonrpc':'2.0', 'id':4, 'method':'tools/call',
                          'params':{'name':'misspelled_clock'}}, 'test-secret', session)
            return 'ignore this answer', 'end_turn'
        driver = CompletionDriver(self.broker, SimpleNamespace(prompt=prompt), 's',
                                  context_guard=lambda *args: True)
        with self.assertRaises(DriverError) as error:
            driver.create(model='m', messages=[{'role':'user','content':'hi'}])
        verdict = classify_acp_error(error.exception)
        self.assertIn('`misspelled_clock`', verdict['error_context']['display_message'])
        self.assertFalse(verdict['retryable'] or verdict['should_fallback'])

    def test_structured_call_parked_until_resolved(self):
        session = self.initialize()
        result = []
        request = {'jsonrpc': '2.0', 'id': 4, 'method': 'tools/call', 'params': {'name': 'read', 'arguments': {'path': 'alpha', 'nested': [1, {'x': True}]}}}
        thread = threading.Thread(target=lambda: result.append(self.request(request, 'test-secret', session)))
        thread.start()
        call = self.broker.next_call(timeout=1)
        self.assertTrue(thread.is_alive())
        self.assertEqual((call.name, call.arguments), ('read', request['params']['arguments']))
        self.broker.resolve(call.id, {'value': 42})
        thread.join(3)
        self.assertFalse(thread.is_alive())
        status, _, body = result[0]
        self.assertEqual(status, 200)
        self.assertEqual(body['result']['structuredContent'], {'value': 42})

    def test_real_sdk_list_and_call(self):
        try:
            import asyncio
            import httpx2
            from mcp import ClientSession
            from mcp.client.streamable_http import streamable_http_client
        except ImportError:
            self.skipTest('MCP SDK not installed in this interpreter')

        def resolve():
            call = self.broker.next_call(timeout=5)
            self.broker.resolve(call.id, {'sdk': call.arguments})

        async def exercise():
            headers = {'Authorization': 'Bearer test-secret'}
            async with httpx2.AsyncClient(headers=headers) as client:
                async with streamable_http_client(f'http://127.0.0.1:{self.server.port}/mcp', http_client=client, terminate_on_close=False) as streams:
                    async with ClientSession(streams[0], streams[1]) as session:
                        await session.initialize()
                        tools = await session.list_tools()
                        self.assertEqual([t.name for t in tools.tools], ['read'])
                        result = await session.call_tool('read', {'k': 'v'})
                        self.assertEqual(result.structured_content, {'sdk': {'k': 'v'}})

        worker = threading.Thread(target=resolve, daemon=True)
        worker.start()
        asyncio.run(exercise())
        worker.join(5)
        self.assertFalse(worker.is_alive())

    def test_missing_or_wrong_session_rejected(self):
        self.initialize()
        request = {'jsonrpc': '2.0', 'id': 2, 'method': 'tools/list'}
        self.assertEqual(self.request(request, 'test-secret')[0], 404)
        self.assertEqual(self.request(request, 'test-secret', 'wrong')[0], 404)

    def test_unknown_method_is_jsonrpc_error(self):
        session = self.initialize()
        status, _, body = self.request({'jsonrpc': '2.0', 'id': 5, 'method': 'unknown'}, 'test-secret', session)
        self.assertEqual(status, 200)
        self.assertEqual(body['error']['code'], -32601)

    def test_only_mcp_endpoint_accepted(self):
        conn = http.client.HTTPConnection('127.0.0.1', self.server.port, timeout=4)
        conn.request('POST', '/other', json.dumps({'jsonrpc':'2.0','id':1,'method':'initialize','params':{}}),
                     {'Content-Type':'application/json','Authorization':'Bearer test-secret'})
        response = conn.getresponse()
        self.assertEqual(response.status, 404)
        response.read(); conn.close()

    def test_unauthorized_request_rejected(self):
        message = {'jsonrpc': '2.0', 'id': 1, 'method': 'tools/list'}
        self.assertEqual(self.request(message)[0], 401)
        self.assertEqual(self.request(message, 'wrong')[0], 401)
        with self.assertRaises(Exception):
            self.broker.next_call(timeout=.01)
