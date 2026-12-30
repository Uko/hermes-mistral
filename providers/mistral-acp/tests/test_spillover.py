"""Offline Hermes spillover → ACP handoff → authorized line read."""
from contextlib import contextmanager
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch


class Spillover(unittest.TestCase):
    def test_read_middle_without_repeating_export(self):
        # Hermes caches paths and file backends at import time. Never write a
        # report or start a file backend in the developer's active profile.
        with tempfile.TemporaryDirectory() as home:
            env = dict(HOME=home, HERMES_HOME=home, TMPDIR=home,
                       PATH=os.environ['PATH'], PYTHONPATH=os.pathsep.join(sys.path))
            subprocess.run([sys.executable, '-B', __file__, 'Spillover.exercise'], env=env, check=True, timeout=90)

    def exercise(self):
        from tools.builtin.files.tool import read_file_tool
        from tools.results import extract_persisted_path, maybe_persist_tool_result
        from vibe_bridge.broker import Bridge
        from vibe_bridge.context_handoff import BoundContext, prepare_context
        from vibe_bridge.provider_profile import VibeBridgeProfile

        marker = 'middle-of-export'
        block = ('x' * 128 + '\n') * 34000
        report = block + marker + '\n' + block
        self.assertGreater(len(report), 8 * 1024 ** 2)
        calls = []
        tools = [{'type': 'function', 'function': {'name': name}}
                 for name in ('export_report', 'read_file')]

        @contextmanager
        def services(definitions, **kwargs):
            broker = Bridge([item['name'] for item in definitions])

            @contextmanager
            def launch(rows, model):
                def prompt(sid, text, *, timeout):
                    stub = broker.call('export_report', {}, timeout=20)
                    path = extract_persisted_path(stub)
                    if not path or marker in stub or len(stub) >= 100000:
                        return 'missing or invalid receipt', 'end_turn'
                    args = {'path': path, 'offset': 34001, 'limit': 1}
                    page = broker.call('read_file', args, timeout=20)
                    return json.loads(page)['content'], 'end_turn'

                session = NS(prompt=prompt)
                guard = BoundContext(prepare_context(rows), session, 's')
                yield NS(session=session, sid='s', guard=guard)

            try:
                yield NS(broker=broker, session_factory=launch)
            finally:
                broker.close()

        self.enterContext(patch('vibe_bridge.provider_profile.load_settings',
                                return_value={'vibe': 'v', 'python': 'p'}))
        self.enterContext(patch('vibe_bridge.provider_profile.turn_services', services))
        profile = VibeBridgeProfile(name='mistral-acp', base_url='https://vibe-bridge.invalid/v1')
        client = profile.create_agent_client(NS(api_key='synthetic', interrupt=self.fail))
        self.addCleanup(client.finish_turn)
        rows = [{'role': 'system', 'content': 'Use Hermes tools.'},
                {'role': 'user', 'content': 'Export once and return line 34001.'}]
        for expected in ('export_report', 'read_file', None):
            choice = client.create(model='m', messages=rows, tools=tools).choices[0]
            if expected is None:
                self.assertEqual(choice.finish_reason, 'stop')
                self.assertIn(marker, choice.message.content)
                break
            call, = choice.message.tool_calls
            self.assertEqual(call.function.name, expected)
            calls.append(expected)
            if expected == 'export_report':
                result = maybe_persist_tool_result(report, expected, call.id)
                path = extract_persisted_path(result)
                self.assertTrue(path)
                self.assertTrue(Path(path).resolve().is_relative_to(Path.home().resolve()))
                self.assertEqual(Path(path).read_text(), report)
            else:
                args = json.loads(call.function.arguments)
                self.assertEqual(args, {'path': path, 'offset': 34001, 'limit': 1})
                result = read_file_tool(**args)
            rows.extend([{'role': 'assistant', 'content': None, 'tool_calls': [
                {'id': call.id, 'type': 'function', 'function': vars(call.function)}]},
                {'role': 'tool', 'tool_call_id': call.id, 'content': result}])
        self.assertEqual(calls, ['export_report', 'read_file'])


if __name__ == '__main__':
    unittest.main()
