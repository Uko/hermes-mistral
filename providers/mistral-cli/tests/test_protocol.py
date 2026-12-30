import unittest
from mistral_cli import CLIError
from mistral_cli.protocol import request, result


class Protocol(unittest.TestCase):
    def test_round_trip(self):
        messages = [dict(role="user", content="lookup")]
        tools = [dict(type="function", function=dict(name="lookup"))]
        r = request(messages, "mistral-5-0-flash", tools, "auto", "low")
        self.assertEqual(r["tools"][0]["modelAccess"], "direct")
        call = dict(
            tool_name="hermes_lookup", tool_input={"n": 1}, tool_call_id="abc123456"
        )
        answer = result(r, dict(tool_calls=[call]))
        messages.extend(
            [
                dict(role="assistant", **answer),
                dict(role="tool", tool_call_id="abc123456", content="42"),
            ]
        )
        again = request(messages, r["model"], tools, "auto", "low")
        self.assertEqual(again["history"][-1]["content"], "42")
        self.assertEqual(again["history"][-1]["name"], "hermes_lookup")
        with self.assertRaises(CLIError):
            result(again, dict(tool_calls=[dict(call, tool_call_id="fresh1234")]))
        result(again, dict(tool_calls=[dict(call, tool_input={"n": 2})]))
        for calls in ([call, call], [dict(call, tool_name="bash")]):
            with self.assertRaises(CLIError):
                result(r, dict(tool_calls=calls))
