"""Request cleanup must not cancel a conversation's parked Vibe turn."""
import unittest

from vibe_bridge.clean_no_tool import CleanNoToolClient


class _Turn:
    def __init__(self):
        self.shutdown_calls = 0

    def shutdown(self):
        self.shutdown_calls += 1


class WireCancelTests(unittest.TestCase):
    def test_cancel_notifies_active_peer_before_eof(self):
        import json, sys, tempfile, time
        from pathlib import Path
        from contextlib import contextmanager
        from concurrent.futures import ThreadPoolExecutor
        from types import SimpleNamespace
        from unittest.mock import patch
        from vibe_bridge.acp_session import ACPSession
        from vibe_bridge.broker import Bridge
        from vibe_bridge.completion_driver import DriverError
        from vibe_bridge.provider_profile import VibeBridgeProfile

        peer = """
import sys, json, pathlib
prompt = json.loads(sys.stdin.readline())
path = pathlib.Path(sys.argv[1])
path.touch()
path.write_text(sys.stdin.read())
"""
        @contextmanager
        def services(tools, **kwargs):
            broker = Bridge([])
            @contextmanager
            def launch(rows, model):
                with ACPSession([sys.executable, '-u', '-c', peer, str(path)]) as session:
                    yield SimpleNamespace(session=session, sid='bound', guard=lambda *args: True)
            try:
                yield SimpleNamespace(broker=broker, session_factory=launch)
            finally:
                broker.close()

        profile = VibeBridgeProfile(name='mistral-vibe-bridge', base_url='https://vibe-bridge.invalid/v1', strict_client=True)
        with tempfile.TemporaryDirectory() as tmp, ThreadPoolExecutor(1) as pool, \
                patch.object(VibeBridgeProfile, 'resolve_api_key_secret', return_value=('synthetic','test')), \
                patch('vibe_bridge.provider_profile.load_settings', return_value={}), \
                patch.object(CleanNoToolClient, '_services', side_effect=services):
            path = Path(tmp)/'wire'
            client = profile.create_client()
            future = pool.submit(client.create, model='m', messages=[{'role':'user','content':'go'}])
            try:
                deadline = time.monotonic()+5
                while not path.exists() and not future.done() and time.monotonic()<deadline:
                    time.sleep(.01)
                if future.done():
                    future.result()
                self.assertTrue(path.exists())
                client.close()
                self.assertFalse(future.done())
            finally:
                client.cancel()
            client.cancel()
            with self.assertRaises(DriverError) as caught:
                future.result(timeout=3)
            self.assertEqual(getattr(caught.exception, 'acp_failure', None), 'cancelled')
            self.assertEqual([json.loads(line) for line in path.read_text().splitlines()],
                [{'jsonrpc':'2.0','method':'session/cancel','params':{'sessionId':'bound'}}])


class RequestCleanupTests(unittest.TestCase):
    def setUp(self):
        self.client = CleanNoToolClient(
            'synthetic', {'vibe': '/vibe', 'python': '/python'})
        self.turn = _Turn()
        self.client._turn = self.turn

    def test_request_close_does_not_shutdown_parked_turn(self):
        self.client.close()
        self.assertIs(self.client._turn, self.turn)
        self.assertEqual(self.turn.shutdown_calls, 0)

    def test_request_close_is_idempotent(self):
        self.client.close()
        self.client.close()
        self.assertIs(self.client._turn, self.turn)
        self.assertEqual(self.turn.shutdown_calls, 0)

    def test_parked_turn_remains_usable_after_request_close(self):
        self.turn.create = lambda **kwargs: _Result('tool_calls')
        self.client.close()
        result = self.client.create(model='m', messages=[])
        self.assertEqual(result.choices[0].finish_reason, 'tool_calls')
        self.assertIs(self.client._turn, self.turn)
        self.assertEqual(self.turn.shutdown_calls, 0)

    def test_explicit_cancel_still_shuts_down_turn(self):
        self.client.cancel()
        self.assertIsNone(self.client._turn)
        self.assertEqual(self.turn.shutdown_calls, 1)

    def test_explicit_cancel_is_idempotent(self):
        self.client.cancel()
        self.client.cancel()
        self.assertIsNone(self.client._turn)
        self.assertEqual(self.turn.shutdown_calls, 1)

    def test_cancel_after_request_close_still_shuts_down_turn(self):
        self.client.close()
        self.client.cancel()
        self.assertIsNone(self.client._turn)
        self.assertEqual(self.turn.shutdown_calls, 1)


class _Result:
    def __init__(self, finish_reason):
        self.choices = [type('Choice', (), {'finish_reason': finish_reason})()]


class RequestCloseSelectionTests(unittest.TestCase):
    def test_real_runtime_close_preserves_selected_client_turn(self):
        import inspect
        import providers
        from agent.agent_runtime_helpers import _provider_supplied_client
        from vibe_bridge.provider_profile import VibeBridgeProfile

        profile = VibeBridgeProfile(
            name='mistral-acp',
            base_url='https://vibe-bridge.invalid/v1',
            strict_client=True,
        )
        agent = type('Agent', (), {'provider': 'mistral-acp'})()
        settings = {'vibe': '/synthetic/vibe', 'python': '/synthetic/python'}
        from unittest.mock import patch
        with patch.object(providers, 'get_provider_profile', return_value=profile), \
                patch('vibe_bridge.provider_profile.load_settings', return_value=settings):
            client = _provider_supplied_client(agent, {'api_key': 'synthetic'})
            turn = _Turn()
            client._turn = turn
            client.close()
            self.assertIs(client._turn, turn)
            self.assertEqual(turn.shutdown_calls, 0)
            client.cancel()
            self.assertIsNone(client._turn)
            self.assertEqual(turn.shutdown_calls, 1)


if __name__ == '__main__':
    unittest.main()
