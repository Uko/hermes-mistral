import asyncio
import threading
import unittest
from unittest.mock import patch

from agent import auxiliary_client as aux
from mistral_cli import CLIError, transport
from mistral_cli.profile import Client

MODEL = "mistral-5-0-flash"
ROWS = [dict(role="user", content="describe")]


class Auxiliary(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.sync = Client("synthetic", {})
        self.client, model = aux._to_async_client(self.sync, MODEL, is_vision=True)
        self.assertEqual(model, MODEL)

    async def test_hermes_vision_and_progress(self):
        loop_thread = threading.get_ident()
        calls = []

        async def respond(job, root):
            calls.append(threading.get_ident())
            job.events.put(dict(delta=dict(content="OK")))
            job.events.put(
                dict(
                    answer=dict(content="OK", tool_calls=None),
                    finish="stop",
                    prompt=10,
                    completion=1,
                    cached=0,
                )
            )

        with patch.object(transport.Job, "invoke", respond):
            for stream in (False, True):
                answer = await aux._acreate_with_progress(
                    self.client,
                    dict(model=MODEL, messages=ROWS),
                    task="vision",
                    force_stream=stream,
                )
                self.assertEqual(answer.choices[0].message.content, "OK")
                self.assertEqual(answer.usage.total_tokens, 11)
        self.assertEqual(len(calls), 2)
        self.assertNotIn(loop_thread, calls)
        self.assertFalse(self.sync._active)

    async def test_cancel_only_own_request(self):
        started = threading.Event()
        sibling = unittest.mock.Mock()
        self.sync._active.add(sibling)

        async def wait(job, root):
            started.set()
            job.cancelled.wait(2)

        with patch.object(transport.Job, "invoke", wait):
            task = asyncio.create_task(
                self.client.chat.completions.create(model=MODEL, messages=ROWS)
            )
            self.assertTrue(await asyncio.to_thread(started.wait, 1))
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task
        self.assertEqual(self.sync._active, {sibling})
        sibling.cancel.assert_not_called()
        self.client.close()
        sibling.cancel.assert_called_once()

    async def test_error_propagates_once(self):
        calls = []

        async def fail(job, root):
            calls.append(job)
            job.events.put(CLIError("synthetic denial"))

        with patch.object(transport.Job, "invoke", fail):
            with self.assertRaisesRegex(CLIError, "synthetic denial"):
                await self.client.chat.completions.create(model=MODEL, messages=ROWS)
        self.assertEqual(len(calls), 1)
