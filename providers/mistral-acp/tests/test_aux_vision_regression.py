import copy
from types import SimpleNamespace
from unittest.mock import patch
import pytest
from vibe_bridge.clean_no_tool import CleanNoToolClient
from vibe_bridge.context_handoff import prepare_context, ContextError


def run_request(messages, **kwargs):
    captured = []
    class Turn:
        def __init__(self, *args, **kwargs): pass
        def create(self, **kwargs):
            captured.append(prepare_context(kwargs['messages']))
            return SimpleNamespace(choices=[SimpleNamespace(finish_reason='stop')])
        def shutdown(self): pass
    with patch('vibe_bridge.clean_no_tool.ProviderTurn', Turn):
        client = CleanNoToolClient('synthetic', {'vibe': '/unused', 'python': '/unused'})
        client.create(model='mistral-5-0-flash', messages=messages, **kwargs)
    return captured[0]


def test_single_user_vision_request_is_forwarded_as_valid_context():
    original = [{'role': 'user', 'content': [{'type': 'text', 'text': 'Describe this image'}, {'type': 'image_url', 'image_url': {'url': 'data:image/png;base64,aGVsbG8='}}]}]
    before = copy.deepcopy(original)
    context = run_request(original)
    assert original == before
    assert context.current_user == before[0]['content']
    assert context.system


def test_auxiliary_async_client_is_awaitable():
    import asyncio
    from agent.auxiliary_client import _to_async_client
    class Turn:
        def __init__(self, *args, **kwargs): pass
        def create(self, **kwargs):
            prepare_context(kwargs['messages'])
            return SimpleNamespace(choices=[SimpleNamespace(finish_reason='stop')])
        def shutdown(self): pass
    async def exercise():
        client, _ = _to_async_client(CleanNoToolClient('synthetic', {'vibe':'/unused', 'python':'/unused'}), 'mistral-5-0-flash', is_vision=True)
        return await client.chat.completions.create(messages=[{'role':'user','content':[{'type':'text','text':'Describe'}, {'type':'image_url','image_url':{'url':'data:image/png;base64,aGVsbG8='}}]}])
    with patch('vibe_bridge.clean_no_tool.ProviderTurn', Turn):
        assert asyncio.run(exercise()).choices[0].finish_reason == 'stop'


def test_existing_system_prompt_is_preserved():
    messages = [{'role':'system','content':'Existing instruction'}, {'role':'user','content':'hello'}]
    assert run_request(messages).system == 'Existing instruction'


def test_single_user_text_and_tool_requests_remain_rejected():
    with pytest.raises(ContextError, match='expected system and user'):
        run_request([{'role':'user','content':'hello'}])
    with pytest.raises(ContextError, match='expected system and user'):
        run_request([{'role':'user','content':[{'type':'image_url','image_url':{'url':'data:image/png;base64,aGVsbG8='}}]}], tools=[{'type':'function'}])
