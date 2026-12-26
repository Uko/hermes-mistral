"""Investigate Vibe's internal completed-history import with synthetic data only."""
import tempfile
import unittest
from pathlib import Path

try:
    from vibe._experimental_harness import create_experimental_harness_host
    from vibe.core.types import LLMMessage, Role, ToolCall, FunctionCall
    from vibe.core.session.session_interop import export_messages_to_interop_history
    from mistralai_vibe_local_harness.vibe import ExternalCommittedHistory
    from mistralai_vibe_local_harness.session_protocol import SessionReadParams
except ImportError:
    create_experimental_harness_host = None

@unittest.skipUnless(create_experimental_harness_host, 'requires pinned Vibe interpreter')
class ImportProbe(unittest.IsolatedAsyncioTestCase):
    async def test_import_and_read_synthetic_history(self):
        with tempfile.TemporaryDirectory() as tmp:
            messages=[LLMMessage(role=Role.user,content='OLD_USER'),
                      LLMMessage(role=Role.assistant,content=None,tool_calls=[ToolCall(id='call_1',function=FunctionCall(name='clock',arguments='{}'))]),
                      LLMMessage(role=Role.tool,tool_call_id='call_1',name='clock',content='NOON'),
                      LLMMessage(role=Role.assistant,content='OLD_ASSISTANT')]
            history=export_messages_to_interop_history(messages,source_root=Path(tmp))
            self.assertEqual([m['role'] for m in history],['user','assistant','tool','assistant'])
            host=create_experimental_harness_host()
            host.configure_storage(Path(tmp)/'store')
            try:
                sid=await host.import_committed_history(ExternalCommittedHistory(harness='hermes-test',session_id='unique-synthetic',cwd=tmp,history=history))
                read=await host.read(SessionReadParams(session_id=sid,history_limit=100))
                data=read.snapshot.model_dump(mode='json')
                serialized=repr(data)
                # Public replay intentionally omits tool entries; inspect the private
                # persisted checkpoint as well before claiming model-context parity.
                from mistralai_vibe_local_harness.vibe._storage import checkpoint_messages
                checkpoint=host._store(sid).load().checkpoint
                persisted=checkpoint_messages(checkpoint)
                self.assertIn('OLD_USER',serialized)
                self.assertIn('OLD_ASSISTANT',serialized)
                self.assertNotIn('NOON',serialized)
                for marker in ('OLD_USER','OLD_ASSISTANT','NOON','call_1','clock'):
                    self.assertIn(marker,repr(persisted))
            finally:
                await host.shutdown()
