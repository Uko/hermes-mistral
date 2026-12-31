from pathlib import Path
import os
import sys
import tempfile
import time
from unittest.mock import patch
import unittest
from vibe_bridge.context_session import open_context_session


class Timings(unittest.TestCase):
    def test_refill_after_setup(self):
        import threading
        from vibe_bridge.context_session import container_session_factory
        peer = str(Path(__file__).with_name('fake_acp.py'))
        started = threading.Event()
        with tempfile.TemporaryDirectory() as root, patch.dict(os.environ, {'MISTRAL_ACP_POOL_DIR':root}), \
             patch('vibe_bridge.warm_pool.start', side_effect=lambda *a: started.set()), \
             patch('vibe_bridge.context_session.docker_argv', return_value=[sys.executable, peer, 'with-import']):
            factory = container_session_factory(project=str(Path(__file__).resolve().parent.parent),
                vibe='/vibe', python='/python', sockets='/sockets', credential='/credential', tools=[], mcp_servers=[])
            from vibe_bridge.acp_session import ACPSession
            select = ACPSession.select_model
            def check(session, *args):
                self.assertFalse(started.is_set())
                return select(session, *args)
            with patch.object(ACPSession, 'select_model', check), factory([
                    {'role':'system','content':'identity'}, {'role':'user','content':'x'}], 'synthetic'):
                self.assertTrue(started.wait(2))

    def test_exclusive_claim(self):
        from concurrent.futures import ThreadPoolExecutor
        from vibe_bridge.warm_pool import checkout
        with tempfile.TemporaryDirectory() as directory, patch('vibe_bridge.warm_pool.docker', return_value='a'*64):
            root = Path(directory)
            slot = root/'idle-1'
            (slot/'routes').mkdir(parents=True)
            (slot/'id').write_text('a'*64)
            for name in ('inference.sock', 'mcp.sock'):
                (root/name).touch()
            def attempt(_):
                try:
                    return checkout(root, root)
                except BlockingIOError:
                    return None
            with ThreadPoolExecutor(4) as workers:
                winners = list(filter(None, workers.map(attempt, range(8))))
            self.assertEqual(winners, [(root/'used-1', 'a'*64)])

    def test_standby_timings(self):
        from vibe_bridge.acp_session import ACPSession
        event = {'method':'hermes/context_imported', 'jsonrpc':'2.0', 'params':{
            'sessionId':'test', 'preload_ms':1530, 'idle_ms':403, 'payload':'ignored'}}
        import json
        with ACPSession([sys.executable, '-c', f'print({json.dumps(event)!r})']) as client:
            self.assertEqual(client.wait_imported_session(), 'test')
        self.assertEqual(client.timings['preload_ms'], 1530)
        self.assertEqual(client.timings['idle_ms'], 403)
        self.assertNotIn('payload', client.timings)

    def test_pool_separation(self):
        from vibe_bridge.warm_pool import reserve, ACP, CLI
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {
                'MISTRAL_ACP_POOL_DIR':tmp, 'MISTRAL_CLI_POOL_DIR':tmp}), \
                patch('vibe_bridge.warm_pool.checkout', return_value=None) as checkout:
            root = Path(tmp)
            for package in ('vibe_bridge', 'mistral_cli'):
                (root/package).mkdir()
                (root/package/'runner.py').touch()
            def key(kind):
                with reserve(kind, project=root, vibe='/vibe', python='/python', sockets=root,
                             cold=['cold']) as (args, stats, refill):
                    self.assertEqual((args, stats['pool']), (['cold'], 'cold'))
                    return checkout.call_args.args[0]
            acp, cli = key(ACP), key(CLI)
            self.assertNotEqual(acp, cli)
            (root/'mistral_cli/runner.py').write_text('# update')
            self.assertNotEqual(key(CLI), cli)
            self.assertEqual(key(ACP), acp)
            os.environ['MISTRAL_CLI_POOL_SIZE'] = '0'
            with reserve(CLI, project=root, vibe='/vibe', python='/python', sockets=root,
                         cold=['cold']) as (_, stats, refill):
                self.assertEqual(stats['pool'], 'disabled')
                self.assertIsNone(refill)

    def test_phases(self):
        rows = [{'role':'system','content':'identity'}, {'role':'user','content':'x'}]
        peer = str(Path(__file__).with_name('fake_acp.py'))
        with open_context_session(rows, command_factory=lambda _: [sys.executable, peer, 'with-import'],
                                  cwd='/tmp/work', mcp_servers=[], model='synthetic') as ctx:
            timings = ctx.session.timings
        for phase in ('stage', 'import', 'initialize', 'load', 'agent', 'model', 'total', 'cleanup'):
            self.assertGreaterEqual(timings[phase+'_ms'], 0)


@unittest.skipUnless(os.getenv('VIBE_DOCKER_TESTS') == '1', 'isolated Docker only')
class Warm(unittest.TestCase):
    def test_shared_single_use(self):
        from vibe_bridge.provider_services import turn_services
        import vibe_bridge.context_session as module
        with tempfile.TemporaryDirectory() as root, patch.dict(os.environ, {
            'MISTRAL_ACP_POOL_DIR': root, 'MISTRAL_ACP_POOL_SIZE':'1', 'MISTRAL_ACP_IDLE_SECONDS':'35'}):
            for index in range(2):
                rows = [{'role':'system','content':f'Identity {index}'},
                        {'role':'user','content':'old'}, {'role':'assistant','content':'answer'},
                        {'role':'user','content':'current'}]
                tools = [{'name':f'clock_{index}', 'description':'synthetic',
                          'inputSchema':{'type':'object','properties':{}}}]
                with tempfile.TemporaryDirectory() as scratch, turn_services(tools,
                        credential_resolver=lambda: f'synthetic-{index}', scratch=scratch,
                        project=Path(module.__file__).resolve().parent.parent,
                        vibe=os.environ['VIBE_TEST_VENV'], python=os.environ['VIBE_TEST_PYTHON']) as services:
                    with services.session_factory(rows,'mistral-large-4-0') as bound:
                        self.assertTrue(bound.guard(bound.session,bound.sid,rows))
                        timings = bound.session.timings
                    print(timings, flush=True)
                    self.assertEqual(timings.get('pool'), ['cold','warm'][index])
                if not index:
                    from vibe_bridge.warm_pool import docker
                    import subprocess
                    ids = list(Path(root).glob('*/idle-*/id'))
                    self.assertEqual(len(ids), 1)
                    slot = ids[0].parent
                    self.assertFalse(list((slot/'routes').iterdir()))
                    for _ in range(60):
                        try:
                            docker('exec', ids[0].read_text(), '/usr/bin/test', '-S', '/tmp/claim.sock')
                            break
                        except subprocess.CalledProcessError:
                            time.sleep(1)
                    else:
                        self.fail('standby not ready')
            self.assertFalse(slot.exists())
            ids = list(Path(root).glob('*/idle-*/id'))
            self.assertEqual(len(ids), 1)
            cid = ids[0].read_text()
            self.assertTrue(docker('ps', '-q', '--filter', 'id='+cid))
            for _ in range(80):
                if not docker('ps', '-q', '--filter', 'id='+cid):
                    break
                time.sleep(1)
            else:
                self.fail('unused replacement did not expire')
