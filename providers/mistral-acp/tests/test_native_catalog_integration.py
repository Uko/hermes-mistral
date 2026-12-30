import os
import unittest
from pathlib import Path

class NativeCatalogIntegration(unittest.TestCase):
    def test_installed_vibe_catalog_is_discovered_in_isolated_container(self):
        import shutil
        from vibe_bridge.native_catalog import discover_native_tools
        root=Path(os.environ.get('VIBE_TEST_ROOT',Path.home()/'.hermes/storage/hermes-vibe-bridge'))
        if not shutil.which('docker') or not (root/'runtime/vibe-3.2.9').is_dir() or not (root/'runtime/python-3.14.5').is_dir():
            self.skipTest('installed Vibe runtime and Docker required')
        names=discover_native_tools(project=str(Path(__file__).resolve().parent.parent), vibe=str(root/'runtime/vibe-3.2.9'), python=str(root/'runtime/python-3.14.5'))
        self.assertIn('read_file',names)
        self.assertIn('bash',names)
        self.assertTrue({'self.sleep', 'sleep', 'self.wait', 'wait', 'file_system.read_file'} <= names)
        from vibe_bridge.provider_services import prepare_bridge_tools
        offered=[{'name':'read_file','inputSchema':{'type':'object'}},
                 {'name':'web_search','inputSchema':{'type':'object'}},
                 {'name':'terminal','inputSchema':{'type':'object'}}]
        advertised,mapping=prepare_bridge_tools(offered,native_names=names)
        self.assertEqual([entry['name'] for entry in advertised],['hermes_read_file','hermes_web_search','terminal'])
        self.assertEqual(mapping['hermes_web_search'],'web_search')