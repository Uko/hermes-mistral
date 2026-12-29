import unittest
import os
from pathlib import Path
import select
import subprocess
import tempfile
import json
from vibe_bridge.launcher import config_toml, docker_argv

class LauncherTests(unittest.TestCase):
    def test_discovered_names_reach_container_generated_config(self):
        import tomllib
        from vibe_bridge.container_runner import prepare_vibe_home
        names=['bash','read_file','web_search']
        cmd=docker_argv(project='/project',vibe='/vibe',python='/python',sockets='/sockets',credential='/credential',tools=['hermes_read_file','terminal'],native_names=names)
        env=next(x for x in cmd if x.startswith('VIBE_BRIDGE_NATIVE_TOOLS='))
        conveyed=json.loads(env.split('=',1)[1])
        with tempfile.TemporaryDirectory() as tmp:
            prepare_vibe_home(tmp,['hermes_read_file','terminal'],native_names=conveyed)
            config=tomllib.loads((Path(tmp)/'config.toml').read_text())
        self.assertEqual(config['disabled_tools'],names)
        self.assertEqual(config['enabled_tools'],['hermes_hermes_read_file','hermes_terminal'])

    def test_config_enables_only_exact_bridge_tools(self):
        text = config_toml(['clock'])
        self.assertIn('enabled_tools = ["hermes_clock"]', text)
        self.assertIn('enable_subagents = false', text)
        self.assertIn('enable_background_processes = false', text)
        self.assertIn('enable_connectors = false', text)
        self.assertIn('experimental_target_runtime = false', text)
        self.assertIn('experimental_minimal_harness_prompt = false', text)
        self.assertNotIn('disabled_tools = ["*"]', text)

    def test_docker_isolated_and_no_secrets_in_arguments(self):
        cmd = docker_argv(project='/project', vibe='/vibe', python='/python', sockets='/sockets', credential='/credential')
        self.assertIn('--network', cmd)
        self.assertEqual(cmd[cmd.index('--network') + 1], 'none')
        self.assertIn('--read-only', cmd)
        self.assertIn('--cap-drop', cmd)
        self.assertIn('ALL', cmd)
        self.assertIn('no-new-privileges', cmd)
        self.assertIn('api.mistral.ai:127.0.0.1', cmd)
        self.assertNotIn('MISTRAL_API_KEY', ' '.join(cmd))
        self.assertFalse(any('docker.sock' in arg for arg in cmd))

    @unittest.skipUnless(os.environ.get('VIBE_DOCKER_TESTS') == '1', 'explicit Docker test only')
    def test_stock_vibe_initializes_under_launcher_with_fake_key(self):
        with tempfile.TemporaryDirectory(dir=os.environ.get('TMPDIR')) as tmp:
            fake = Path(tmp) / 'credential'
            fake.write_text('synthetic-not-a-credential')
            fake.chmod(0o600)
            cmd = docker_argv(project=str(Path(__file__).resolve().parent.parent),
                vibe=os.environ['VIBE_TEST_VENV'],
                python=os.environ['VIBE_TEST_PYTHON'],
                sockets=tmp, credential=str(fake), tools=['clock'])
            process = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            try:
                request = {'jsonrpc':'2.0','id':1,'method':'initialize','params':{'protocolVersion':1,'clientCapabilities':{},'clientInfo':{'name':'test','version':'0.1'}}}
                process.stdin.write(json.dumps(request)+'\n'); process.stdin.flush()
                self.assertTrue(select.select([process.stdout], [], [], 25)[0], 'ACP initialization timed out')
                reply = json.loads(process.stdout.readline())
                self.assertEqual(reply.get('id'), 1)
                self.assertIn('result', reply)
            finally:
                process.stdin.close()
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill(); process.wait()
                    self.fail('ACP launcher did not stop on input EOF')
                self.assertEqual(process.returncode, 0, 'ACP launcher exited unsuccessfully')
                process.stdout.close(); process.stderr.close()

    def test_history_mount_requires_system_and_is_readonly(self):
        base=dict(project='/project',vibe='/vibe',python='/python',sockets='/sockets',credential='/credential')
        with self.assertRaises(ValueError): docker_argv(**base,history_file='/private/history')
        cmd=docker_argv(**base,system_prompt_file='/private/system',history_file='/private/history')
        self.assertIn('type=bind,src=/private/history,dst=/history,readonly',cmd)

    def test_system_prompt_is_private_readonly_file_and_configured_natively(self):
        cmd=docker_argv(project='/project', vibe='/vibe', python='/python', sockets='/sockets', credential='/credential',
                        system_prompt_file='/private/hermes-system.md',tools=['clock'])
        self.assertIn('type=bind,src=/private/hermes-system.md,dst=/system-prompt,readonly',cmd)
        self.assertNotIn('system_prompt_id',config_toml(['clock'],system_prompt=True))
        self.assertNotIn('SYSTEM-CONTENT', ' '.join(cmd))

    def test_mount_arguments_reject_commas(self):
        with self.assertRaises(ValueError):
            docker_argv(project='/bad,path', vibe='/vibe', python='/python', sockets='/sockets', credential='/credential')