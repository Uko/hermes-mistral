"""Isolated unresponsive process for ACP teardown test."""
import json
import signal
import sys
import time
signal.signal(signal.SIGTERM,signal.SIG_IGN)
request=json.loads(sys.stdin.readline())
print(json.dumps({'jsonrpc':'2.0','id':request['id'],'result':{'ready':True}}),flush=True)
while True:
    time.sleep(1)
