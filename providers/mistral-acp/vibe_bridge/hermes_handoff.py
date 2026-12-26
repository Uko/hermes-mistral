"""Scratch-only structured handoff; never dispatches tools or interprets text."""
import json


class HermesHandoff:
    def __init__(self, bridge):
        self.bridge = bridge
        self._pending = set()

    def next_message(self, *, timeout):
        call = self.bridge.next_call(timeout=timeout)
        if (not isinstance(call.id, str) or not call.id or not isinstance(call.name, str)
                or not call.name or not isinstance(call.arguments, dict)):
            raise ValueError('invalid broker call')
        try:
            arguments = json.dumps(call.arguments, ensure_ascii=False, allow_nan=False)
        except (ValueError, TypeError) as exc:
            raise ValueError('arguments must be JSON serializable') from exc
        self._pending.add(call.id)
        return {'role': 'assistant', 'content': None, 'tool_calls': [
            {'id': call.id, 'type': 'function', 'function': {'name': call.name, 'arguments': arguments}}
        ]}

    def accept_result(self, message):
        if (not isinstance(message, dict) or message.get('role') != 'tool'
                or not isinstance(message.get('tool_call_id'), str)
                or not message['tool_call_id'] or 'content' not in message):
            raise ValueError('invalid tool result')
        call_id = message['tool_call_id']
        if call_id not in self._pending:
            raise ValueError('unknown or duplicate call id')
        self.bridge.resolve(call_id, message['content'])
        self._pending.remove(call_id)
