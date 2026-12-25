import json, os, pathlib, stat, sys, tempfile, unittest
from vibe_bridge.acp_session import ACPSession

class StderrCaptureTests(unittest.TestCase):
    def test_known_bridge_stack_location_is_preserved_without_text(self):
        from vibe_bridge.stderr_diagnostics import classify
        event=classify('  File "/project/vibe_bridge/vibe_import.py", line 44, in secret_string')
        self.assertEqual(event[4:],('vibe_import.py',44))

    def test_drain_continues_if_diagnostics_write_fails(self):
        from unittest.mock import patch
        script="import sys; sys.stderr.write('x'*2000000); sys.stderr.flush()"
        with patch('vibe_bridge.stderr_diagnostics.DiagnosticSink.record',side_effect=OSError('synthetic')):
            with ACPSession([sys.executable,'-c',script]) as s:
                self.assertEqual(s._proc.wait(timeout=5),0)

    def test_expired_capture_is_removed_when_new_stderr_is_recorded(self):
        import time
        from unittest.mock import patch
        from vibe_bridge.stderr_diagnostics import DiagnosticSink
        with tempfile.TemporaryDirectory() as temp, patch.dict(os.environ,{'HERMES_HOME':temp}):
            folder=pathlib.Path(temp)/'storage/hermes-vibe-bridge/diagnostics'; folder.mkdir(parents=True)
            old=folder/'stderr-00000000000000000000000000000000.jsonl';old.write_text('expired')
            then=time.time()-8*24*60*60;os.utime(old,(then,then))
            DiagnosticSink().record('ValueError: safe synthetic failure')
            self.assertFalse(old.exists())

    def test_child_stderr_is_framed_and_forwarded(self):
        import asyncio, base64
        from vibe_bridge.container_runner import forward_child_stderr
        async def exercise():
            reader=asyncio.StreamReader();reader.feed_data(b'Vibe diagnostic');reader.feed_eof()
            chunks=[]
            await forward_child_stderr(reader,chunks.append)
            self.assertEqual(len(chunks),1)
            self.assertTrue(chunks[0].startswith(b'VIBE_ACP_STDERR:'))
            self.assertEqual(base64.b64decode(chunks[0].split(b':',1)[1]),b'Vibe diagnostic')
        asyncio.run(exercise())

    def test_runner_and_vibe_stderr_retained_without_untrusted_text(self):
        with tempfile.TemporaryDirectory() as temp:
            script="import sys,base64; print('HistoryError: unsupported tool call',file=sys.stderr); print('VIBE_ACP_STDERR:'+base64.b64encode(b'ValueError: SECRET_SENTINEL').decode(),file=sys.stderr)"
            from unittest.mock import patch
            with patch.dict(os.environ,{'HERMES_HOME':temp}):
                with ACPSession([sys.executable,'-c',script]) as s:
                    s._proc.wait(timeout=10)
            files=list((pathlib.Path(temp)/'storage/hermes-vibe-bridge/diagnostics').glob('*.jsonl'))
            self.assertEqual(len(files),1)
            events=[json.loads(x) for x in files[0].read_text().splitlines()]
            self.assertEqual({e['source'] for e in events},{'runner','vibe-acp'})
            self.assertIn('unsupported tool call',[e.get('reason') for e in events])
            self.assertNotIn('SECRET_SENTINEL',files[0].read_text())
            self.assertEqual(stat.S_IMODE(files[0].stat().st_mode),0o600)
