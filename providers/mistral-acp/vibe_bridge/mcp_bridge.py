"""Experimental loopback MCP transport; never executes tools itself."""
import hmac
import json
import secrets
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from vibe_bridge.broker import BridgeError


class MCPBridge:
    def __init__(self, broker, tools, *, token, timeout=30, tool_names=None):
        if not isinstance(token, str) or not token or '\n' in token or '\r' in token:
            raise ValueError('a nonempty header-safe session token is required')
        names=[tool['name'] for tool in tools]
        mapping=dict(tool_names) if tool_names is not None else {name:name for name in names}
        if set(mapping)!=set(names) or len(set(mapping.values()))!=len(mapping) or not all(isinstance(v,str) and v for v in mapping.values()):
            raise ValueError('invalid bridge tool mapping')
        self.broker, self.tools, self.token, self.timeout = broker, tools, token, timeout
        self.tool_names=mapping
        owner = self
        self._sessions = set()
        self._lock = threading.Lock()
        self._counts = {'initialize': 0, 'tools/list': 0, 'tools/call': 0}

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                if self.path != '/mcp':
                    self.send_response(404)
                    self.end_headers()
                    return
                if not hmac.compare_digest(self.headers.get('Authorization', ''), 'Bearer ' + owner.token):
                    self.send_response(401)
                    self.end_headers()
                    return
                try:
                    length = int(self.headers.get('Content-Length', '0'))
                    if not 0 < length <= 1048576:
                        raise ValueError()
                    request = json.loads(self.rfile.read(length))
                    if not isinstance(request, dict):
                        raise ValueError()
                except (ValueError, json.JSONDecodeError):
                    self.send_response(400)
                    self.end_headers()
                    return
                method = request.get('method')
                error = None
                session = self.headers.get('Mcp-Session-Id')
                if method == 'initialize':
                    session = secrets.token_urlsafe(32)
                    with owner._lock:
                        owner._sessions.add(session)
                        owner._counts['initialize'] += 1
                    result = {'protocolVersion': '2025-03-26', 'capabilities': {'tools': {}}, 'serverInfo': {'name': 'experimental-bridge', 'version': '0.1'}}
                else:
                    with owner._lock:
                        valid = session in owner._sessions
                    if not valid:
                        self.send_response(404)
                        self.end_headers()
                        return
                    with owner._lock:
                        if method in owner._counts:
                            owner._counts[method] += 1
                    if method == 'notifications/cancelled' and 'id' not in request:
                        params = request.get('params')
                        if isinstance(params, dict) and 'requestId' in params:
                            owner.broker.cancel(session, params['requestId'], reason=params.get('reason'))
                        result = {}
                    elif method == 'tools/list':
                        result = {'tools': owner.tools}
                    elif method == 'tools/call':
                        params = request.get('params', {})
                        name = params.get('name') if isinstance(params, dict) else None
                        arguments = params.get('arguments', {}) if isinstance(params, dict) else None
                        if 'id' not in request:
                            self.send_response(400)
                            self.end_headers()
                            return
                        if name not in [tool['name'] for tool in owner.tools] or not isinstance(arguments, dict):
                            owner.broker.reject_unregistered(name)
                            result = {'isError': True, 'content': [{'type': 'text', 'text': 'Unknown tool or invalid arguments'}]}
                        else:
                            try:
                                value = owner.broker.call(owner.tool_names[name], arguments, timeout=owner.timeout, session=session, request_id=request['id'])
                                text = json.dumps(value, ensure_ascii=False)
                                result = {'content': [{'type': 'text', 'text': text}]}
                                if isinstance(value, dict):
                                    result['structuredContent'] = value
                            except (BridgeError, TypeError, ValueError):
                                result = {'isError': True, 'content': [{'type': 'text', 'text': 'Tool call failed'}]}
                    elif method == 'ping':
                        result = {}
                    else:
                        error = {'code': -32601, 'message': 'Method not found'}
                if 'id' not in request:
                    self.send_response(202)
                    self.end_headers()
                    return
                response = {'jsonrpc': '2.0', 'id': request['id']}
                response['error' if error else 'result'] = error if error else result
                payload = json.dumps(response).encode()
                self.send_response(200)
                self.send_header('Content-Type', 'application/json')
                self.send_header('Content-Length', str(len(payload)))
                if method == 'initialize':
                    self.send_header('Mcp-Session-Id', session)
                self.end_headers()
                self.wfile.write(payload)

        self._server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
        self.port = self._server.server_port
        self._thread = None

    def method_count(self, method):
        with self._lock:
            return self._counts.get(method, 0)

    def start(self):
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()

    def close(self):
        if self._thread:
            self._server.shutdown()
            self._thread.join()
        self._server.server_close()
