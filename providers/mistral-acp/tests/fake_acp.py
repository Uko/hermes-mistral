"""Deterministic ACP server for transport tests; no tools or network."""
import json
import sys

if len(sys.argv)>1 and sys.argv[1]=='with-import':
    print(json.dumps({'jsonrpc':'2.0','method':'hermes/context_imported','params':{'sessionId':'imported-session'}}),flush=True)

for line in sys.stdin:
    req = json.loads(line)
    if 'id' not in req:
        continue
    method = req.get('method')
    if method == 'initialize':
        result = {'protocolVersion': 1}
    elif method == 'session/new':
        result = {'sessionId': 'session-test', 'configOptions': [{'id':'model','currentValue':'old'}]}
    elif method == 'session/load':
        result = {'configOptions': []}
    elif method == 'session/set_config_option':
        result = {'configOptions': [{'id':req['params']['configId'],'currentValue': req['params']['value']}]}
    elif method == 'session/prompt':
        if req['params']['prompt'][0]['text'] == 'permission probe':
            print(json.dumps({'jsonrpc':'2.0','id':999,'method':'session/request_permission','params':{'sessionId':'session-test','toolCall':{},'options':[]}}),flush=True)
            answer = json.loads(sys.stdin.readline())
            text = 'permission refused' if answer.get('error',{}).get('code') == -32601 else 'unexpected approval'
            print(json.dumps({'jsonrpc':'2.0','method':'session/update','params':{'sessionId':'session-test','update':{'sessionUpdate':'agent_message_chunk','content':{'type':'text','text':text}}}}),flush=True)
            print(json.dumps({'jsonrpc':'2.0','id':req['id'],'result':{'stopReason':'end_turn'}}),flush=True)
            continue
        update = {'jsonrpc':'2.0','method':'session/update','params':{'sessionId':'session-test','update':{'sessionUpdate':'agent_message_chunk','content':{'type':'text','text':'<tool_call>not a real tool</tool_call>'}}}}
        print(json.dumps(update), flush=True)
        result = {'stopReason':'end_turn'}
    else:
        print(json.dumps({'jsonrpc':'2.0','id':req['id'],'error':{'code':-32601,'message':'unknown'}}), flush=True)
        continue
    print(json.dumps({'jsonrpc':'2.0','id':req['id'],'result':result}), flush=True)
