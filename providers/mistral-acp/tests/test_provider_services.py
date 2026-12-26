import tempfile
from pathlib import Path
import unittest

class SynchronousRoutesTests(unittest.TestCase):
    def test_native_discovery_failure_does_not_read_credential_or_run_turn(self):
        from unittest.mock import patch
        from vibe_bridge.provider_services import turn_services
        credential_calls=[]
        with patch('vibe_bridge.native_catalog.discover_native_tools',side_effect=RuntimeError('failed')):
            with self.assertRaises(RuntimeError):
                with turn_services([],credential_resolver=lambda:credential_calls.append(True),scratch='/unused',project='/unused',vibe='/unused',python='/unused'):
                    self.fail('turn must not start')
        self.assertEqual(credential_calls,[])

    def test_services_own_credentials_routes_broker_and_cleanup(self):
        import os
        from contextlib import contextmanager
        from types import SimpleNamespace
        from unittest.mock import patch
        from vibe_bridge.provider_services import turn_services
        schemas=[{'name':'clock','description':'Synthetic','inputSchema':{'type':'object','properties':{}}}]
        seen=[]
        @contextmanager
        def fake_session(messages,model):
            yield SimpleNamespace(sid='s',session=SimpleNamespace(select_option=lambda *args:seen.append(args)))
        def fake_factory(**kwargs):
            path=Path(kwargs['credential'])
            self.assertEqual(path.read_text(),'synthetic-credential')
            self.assertEqual(path.stat().st_mode & 0o777,0o600)
            self.assertTrue((Path(kwargs['project'])/'vibe_bridge'/'container_runner.py').is_file())
            self.assertNotEqual(Path(kwargs['project']),Path(__file__).resolve().parent.parent)
            self.assertEqual(kwargs['tools'],['clock'])
            self.assertEqual(set(kwargs['native_names']),{'bash','read_file'})
            self.assertTrue((Path(kwargs['sockets'])/'mcp.sock').is_socket())
            seen.append(path)
            return fake_session
        with tempfile.TemporaryDirectory(prefix='v-') as tmp:
            with patch('vibe_bridge.provider_services.container_session_factory',side_effect=fake_factory), patch('vibe_bridge.native_catalog.discover_native_tools',return_value={'bash','read_file'}):
                with turn_services(schemas,credential_resolver=lambda:'synthetic-credential',scratch=tmp,project=str(Path(__file__).resolve().parent.parent),vibe='/vibe',python='/python') as services:
                    with services.session_factory([], 'synthetic'):
                        pass
                    self.assertEqual(seen[1],('s','mode','auto-approve'))
                    self.assertTrue(seen[0].exists())
                self.assertFalse(seen[0].exists())

    def test_both_routes_start_and_are_removed(self):
        from vibe_bridge.provider_services import synchronous_routes
        with tempfile.TemporaryDirectory(prefix='v-') as tmp:
            with synchronous_routes(tmp,mcp_port=1) as directory:
                sockets=Path(directory)
                self.assertTrue((sockets/'inference.sock').is_socket())
                self.assertTrue((sockets/'mcp.sock').is_socket())
            self.assertFalse(sockets.exists())