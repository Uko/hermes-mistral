"""Provision the exact provider services in a real sandbox; no inference."""
import os
from pathlib import Path
import tempfile
import unittest
from vibe_bridge.provider_services import turn_services

@unittest.skipUnless(os.environ.get('VIBE_DOCKER_TESTS')=='1','explicit Docker test only')
class ProviderServicesDocker(unittest.TestCase):
    def test_service_factory_starts_and_closes_a_real_vibe_session(self):
        import vibe_bridge.provider_services as service_module
        root=Path(service_module.__file__).resolve().parent.parent
        expected_root=os.environ.get('VIBE_EXPECT_WHEEL_ROOT')
        if expected_root:
            self.assertEqual(root,Path(expected_root).resolve())
        rows=[{'role':'system','content':'Synthetic identity.'},{'role':'user','content':'Synthetic question.'}]
        tools=[{'name':'clock','description':'Synthetic clock','inputSchema':{'type':'object','properties':{}}}]
        with tempfile.TemporaryDirectory() as tmp:
            with turn_services(tools,credential_resolver=lambda:'synthetic-not-real',scratch=tmp,project=str(root),vibe=os.environ['VIBE_TEST_VENV'],python=os.environ['VIBE_TEST_PYTHON']) as services:
                with services.session_factory(rows,'mistral-large-4-0') as bound:
                    self.assertTrue(bound.guard(bound.session,bound.sid,rows))
            self.assertEqual(list(Path(tmp).iterdir()),[])