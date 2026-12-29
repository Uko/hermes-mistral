"""Unofficial community provider for direct Mistral Vibe access."""
from providers.base import ProviderProfile

from agent import reasoning_effort as re_

MODEL = 'mistral-vibe-cli-latest'
BASE = 'https://api.mistral.ai/v1'
SLUG = 'mistral-api'
UA = 'hermes-mistral-vibe/1.0'

CONSOLE = 'https://console.mistral.ai'
_CATALOG_TTL = 3600
_catalog_cache = {}

# Live-verified on all 40 chat-model IDs on 2026-12-21. These exact IDs
# reject non-default explicit temperatures because reasoning_effort manages them;
# temperature=1.0 and omission both succeed. Other tested models accept 0.1.
_SERVER_MANAGED_TEMPERATURE_MODELS = frozenset({
    'mistral-5-flash', 'mistral-5-0-flash',
    'mistral-5-nano', 'mistral-5-0-nano',
})

# Reasoning vocabularies live-verified on the relay (2026-10-03): the top-level
# ``reasoning_effort`` field is validated per model — HTTP 400 code 3051 lists
# the supported set. GLM-5.3/5/latest accept low/high/max ('medium' 400s);
# GLM-5.2 additionally accepts 'medium'. 'none' cannot disable thinking on this
# wire, and the native z.ai scale differs (there GLM-5.3 takes 'medium'), so the
# plugin declares its own relay-verified sets instead of reusing core constants.
_VIBE_GLM_EFFORTS = ('low', 'high', 'max')
_VIBE_GLM_52_EFFORTS = ('low', 'medium', 'high', 'max')
_GLM_5_3_TOKENS = ('glm-5.3', 'glm-5-3', 'glm-5p3')
_GLM_5_2_TOKENS = ('glm-5.2', 'glm-5-2', 'glm-5p2')
_GLM_XHIGH_TO_MAX = {'xhigh': 'max'}  # vendor top-tier mapping, mirrors GLM53_OVERRIDES
# Live-verified on the relay 2026-11-10 (one zero-generation 400 probe per family,
# then one acceptance call per level): mistral-large-4 and mistral-large-4-0
# accept exactly low/medium/high (server default is high); none/minimal/xhigh/
# max 400 with the supported set listed in the body, so 'none' cannot disable
# thinking there. mistral-large-latest, mistral-large-2512, codestral, ministral
# and voxtral reject the field entirely ("not enabled").
_VIBE_LARGE4_EFFORTS = ('low', 'medium', 'high')
_VIBE_LARGE4_TOKENS = ('mistral-large-4',)  # also matches mistral-large-4-0
# Live-verified on the relay 2026-12-23: mistral-5-flash, mistral-5-0-flash,
# mistral-5-nano and mistral-5-0-nano accept exactly low/high/max (same
# vocabulary as GLM-5.3). none/minimal/medium/xhigh 400 with the supported
# set listed in the body. Always-on reasoning; 'none' cannot disable it.
_VIBE_MISTRAL5_EFFORTS = ('low', 'high', 'max')
_VIBE_MISTRAL5_TOKENS = ('mistral-5-flash', 'mistral-5-0-flash',
                         'mistral-5-nano', 'mistral-5-0-nano')


# Additional relay vocabularies reported by nebneo/hermes-mistral-vibe #6.
_HIGH_ONLY_IDS = (MODEL, 'mistral-medium-3', 'mistral-medium-3-5', 'mistral-medium-latest',
                  'mistral-medium-2604', 'mistral-small-latest', 'mistral-small-2603',
                  'magistral-medium-latest', 'magistral-small-latest')
_DEEPSEEK_IDS = ('deepseek-v4', 'deepseek-ai/deepseek-v4', 'deepseek-v4.1-flash',
                 'deepseek-v4-1-flash-1017')


def _relay_effort_set(model):
    """Relay-verified ``reasoning_effort`` vocabulary for *model*, or None.

    Fail-closed: any model whose family was not verified on the relay returns
    None and keeps the relay's own default effort. GLM families and the
    Mistral large/medium/magistral/small/vibe-cli families are disjoint.
    """
    name = (model or '').strip().lower()
    if any(token in name for token in _GLM_5_3_TOKENS):
        return _VIBE_GLM_EFFORTS
    if any(token in name for token in _GLM_5_2_TOKENS):
        return _VIBE_GLM_52_EFFORTS
    if 'glm-5' in name or 'glm-latest' in name:
        # Verified on zai-glm-5 and zai-glm-latest; -900k style suffixes ride along.
        # Future 5.x point releases land here too — if the relay ever 400s the
        # level, Hermes' session-sticky rejection ladder drops the field.
        return _VIBE_GLM_EFFORTS
    if any(token in name for token in _VIBE_LARGE4_TOKENS):
        return _VIBE_LARGE4_EFFORTS
    if any(token in name for token in _VIBE_MISTRAL5_TOKENS):
        return _VIBE_MISTRAL5_EFFORTS
    if name in _HIGH_ONLY_IDS or name.startswith(('mistral-medium-3-', 'mistral-medium-3.',
                                                   'mistral-vibe-cli-')):
        return ('high',)
    if name in _DEEPSEEK_IDS or name.removeprefix('deepseek-ai/').startswith(('deepseek-v4-', 'deepseek-v4.')):
        return ('low', 'high', 'max')
    return None


def _key_fingerprint(key):
    import hashlib
    return hashlib.blake2b(key.encode(), digest_size=16).hexdigest()


def _catalog_scope(key):
    from hermes_constants import get_hermes_home
    return (SLUG, str(get_hermes_home().resolve()), _key_fingerprint(key))


def _catalog(key):
    """One snapshot for discovery and context, scoped to profile and credential."""
    import httpx
    import time
    scope = _catalog_scope(key)
    cached = _catalog_cache.get(scope)
    if cached and time.monotonic() - cached[0] < _CATALOG_TTL:
        return cached[1]
    try:
        with httpx.Client(transport=httpx.HTTPTransport(), follow_redirects=False,
                trust_env=False, timeout=8, headers={'Authorization':'Bearer ' + key,
                'Accept':'application/json', 'User-Agent':UA}) as http:
            response = http.get(BASE + '/models')
            response.raise_for_status()
            data = response.json()
        items = data.get('data') if isinstance(data, dict) else None
        if not isinstance(items, list):
            return None
    except (httpx.HTTPError, ValueError, TypeError):
        return None

    models, windows, aliases, ids = [], {}, {}, set()
    complete = True
    for item in items:
        if not isinstance(item, dict):
            return None
        model = item.get('id')
        if not isinstance(model, str) or not model or model.strip() != model:
            return None
        ids.add(model)
        caps = item.get('capabilities')
        if caps is None:
            # Legacy context-only rows cannot authorize any model for inference.
            complete = False
        elif not isinstance(caps, dict) or not isinstance(caps.get('completion_chat'), bool):
            return None
        elif not caps['completion_chat']:
            continue
        elif model not in models:
            models.append(model)
        size = item.get('max_context_length')
        if type(size) is int and size > 0:
            windows[model] = size
        names = item.get('aliases')
        for alias in names if isinstance(names, list) else ():
            if isinstance(alias, str) and alias and alias.strip() == alias:
                aliases.setdefault(alias, set()).add(model)
    for alias, owners in aliases.items():
        if alias not in ids and len(owners) == 1:
            owner = next(iter(owners))
            if owner in windows:
                windows[alias] = windows[owner]
    snapshot = (tuple(models) if complete else (), windows)
    if snapshot[0] or windows:
        _catalog_cache[scope] = (time.monotonic(), snapshot)
    return snapshot


def dedicated_key():
    from hermes_cli.config import get_env_value_prefer_dotenv
    from hermes_cli.auth import read_credential_pool
    key = (get_env_value_prefer_dotenv('MISTRAL_VIBE_API_KEY') or '').strip()
    if key:
        return key
    for row in read_credential_pool(SLUG):
        if row.get('auth_type') == 'api_key' and row.get('access_token'):
            return row['access_token']
    return ''


def _json_request(http, method, url, **kwargs):
    response = http.request(method, url, **kwargs)
    if not 200 <= response.status_code < 300:
        raise RuntimeError(f'Browser sign-in HTTP {response.status_code}; no retry or redirect')
    data = response.json()
    if not isinstance(data, dict):
        raise ValueError('Invalid payload')
    return data


def login(*, open_browser):
    import httpx
    try:
        return _login(open_browser)
    except KeyboardInterrupt:
        raise RuntimeError('Browser sign-in cancelled') from None
    except (httpx.HTTPError, ValueError, KeyError, TypeError):
        raise RuntimeError('Browser sign-in failed: transport or invalid response') from None


def _login(open_browser):
    import base64, hashlib, secrets, uuid, time, re
    from datetime import datetime
    from urllib.parse import urlsplit
    import httpx
    from agent.credential_pool import PooledCredential, load_pool
    verifier = secrets.token_urlsafe(48)
    challenge = base64.urlsafe_b64encode(hashlib.sha256(verifier.encode()).digest()).decode().rstrip('=')
    with httpx.Client(transport=httpx.HTTPTransport(), follow_redirects=False,
                      trust_env=False, timeout=15, headers={'User-Agent': UA}) as http:
        process = _json_request(http, 'POST', CONSOLE + '/api/vibe/sign-in', json={
            'code_challenge':challenge, 'code_challenge_method':'S256'})
        for field in ('sign_in_url', 'poll_url'):
            value = process.get(field, '')
            parsed = urlsplit(value)
            if (parsed.scheme != 'https' or parsed.netloc != 'console.mistral.ai'
                    or parsed.fragment or any(ord(c) < 33 for c in value) or chr(92) in value):
                raise RuntimeError('Unsafe browser or poll URL')
        if not re.fullmatch(r'[A-Za-z0-9_-]{1,128}', process.get('process_id', '')):
            raise RuntimeError('Unsafe process identifier')
        expires = datetime.fromisoformat(process['expires_at'].replace('Z', '+00:00'))
        if expires.tzinfo is None:
            raise ValueError('Missing expiry timezone')
        deadline = time.monotonic() + min(300, expires.timestamp() - time.time())
        if time.monotonic() >= deadline:
            raise RuntimeError('Browser sign-in expired')
        open_browser(process['sign_in_url'])
        while time.monotonic() < deadline:
            result = _json_request(http, 'GET', process['poll_url'])
            if result.get('status') == 'completed':
                break
            if result.get('status') != 'pending':
                raise RuntimeError('Browser sign-in denied')
            time.sleep(min(2, max(0, deadline-time.monotonic())))
        else:
            raise RuntimeError('Browser sign-in expired')
        if time.monotonic() >= deadline:
            raise RuntimeError('Browser sign-in expired')
        token = result['exchange_token']
        if not isinstance(token, str) or not token:
            raise ValueError('Missing exchange token')
        key = _json_request(http, 'POST', CONSOLE + '/api/vibe/sign-in/' + process['process_id'] + '/exchange',
            json={'exchange_token':token, 'code_verifier':verifier})['api_key']
        if not isinstance(key, str) or not key.strip():
            raise ValueError('Missing API key')
        identity = _json_request(http, 'GET', CONSOLE + '/api/vibe/whoami', headers={'Authorization':'Bearer ' + key})
    load_pool(SLUG).add_entry(PooledCredential(provider=SLUG, id=uuid.uuid4().hex[:8],
        label='Vibe plan key', auth_type='api_key', priority=0, source='manual',
        access_token=key, base_url=BASE))
    return identity


def auth_handler(action, args):
    import webbrowser
    from agent.credential_pool import load_pool
    if action == 'add':
        def browser(url):
            print('Open this Mistral sign-in URL (do not share it): ' + url)
            if not getattr(args, 'no_browser', False):
                webbrowser.open(url)
        login(open_browser=browser)
        print('Mistral Vibe key stored; subscription billing is NOT guaranteed.')
        return True
    if action == 'status':
        print('mistral-api: ' + ('configured (not live-validated)' if dedicated_key() else 'not configured'))
        return True
    if action == 'logout':
        pool = load_pool(SLUG)
        for index in range(len(pool.entries()), 0, -1):
            pool.remove_index(index)
        print('Local Vibe pool cleared. Unset MISTRAL_VIBE_API_KEY separately; remote key is not revoked.')
        return True
    if action == 'refresh':
        raise RuntimeError('No refresh token: run hermes auth add mistral-api again')
    return False


def _is_server_managed_temperature_rejection(error):
    from openai import BadRequestError
    if not isinstance(error, BadRequestError):
        return False
    body = getattr(error, 'body', None)
    detail = body.get('error') if isinstance(body, dict) and isinstance(body.get('error'), dict) else body
    if not isinstance(detail, dict):
        return False
    error_type = detail.get('type') or error.type
    return (error_type == 'invalid_request_invalid_args'
            and 'temperature is controlled by reasoning_effort' in str(detail.get('message', '')))


def _normalize_reply(reply):
    """Hermes expects strings, including when it requests an iteration summary."""
    for choice in getattr(reply, 'choices', ()):
        message = getattr(choice, 'message', None) or getattr(choice, 'delta', None)
        parts = getattr(message, 'content', None)
        if not isinstance(parts, list):
            continue
        visible, reasoning = [], []
        for part in parts:
            if not isinstance(part, dict):
                break
            kind = part.get('type')
            if kind == 'text' and isinstance(part.get('text'), str):
                visible.append(part['text'])
            elif kind == 'thinking':
                thought = part.get('thinking', part.get('text'))
                if isinstance(thought, str):
                    reasoning.append(thought)
                elif isinstance(thought, list) and all(
                        isinstance(item, dict) and item.get('type') == 'text'
                        and isinstance(item.get('text'), str) for item in thought):
                    reasoning.extend(item['text'] for item in thought)
                else:
                    break
            else:
                break  # Leave non-textual or unfamiliar payloads intact.
        else:
            message.content = ''.join(visible)
            if reasoning and not getattr(message, 'reasoning_content', None):
                message.reasoning_content = ''.join(reasoning)
    return reply


class _NormalizedStream:
    """Normalize one SDK chunk at a time without buffering or owning the connection."""
    def __init__(self, stream):
        self._stream = stream
        self._iterator = iter(stream)

    def __iter__(self):
        return self

    def __next__(self):
        return _normalize_reply(next(self._iterator))

    def __enter__(self):
        self._stream.__enter__()
        return self

    def __exit__(self, *args):
        return self._stream.__exit__(*args)

    def __getattr__(self, name):
        return getattr(self._stream, name)


class _StreamCall:
    """Relay iterates on-loop; auxiliary callers await. Dispatch only once."""
    def __init__(self, create, kwargs):
        from concurrent.futures import Future
        from contextvars import copy_context
        from threading import Lock
        self._result = Future()
        self._lock = Lock()
        context = copy_context()
        self._send = lambda: context.run(create, **kwargs)

    def _resolve(self):
        with self._lock:
            if not self._result.done():
                try:
                    self._result.set_result(self._send())
                except Exception as error:
                    self._result.set_exception(error)
        return self._result.result()

    def __iter__(self):
        yield from self._resolve()

    @property
    def response(self):
        return self._resolve().response

    def close(self):
        if self._result.done() and self._result.exception() is None:
            self._result.result().close()

    def __await__(self):
        return self._async_stream().__await__()

    async def _async_stream(self):
        import asyncio
        result = await asyncio.to_thread(self._resolve)

        async def chunks():
            sentinel = object()
            iterator = iter(result)
            try:
                while True:
                    item = await asyncio.to_thread(next, iterator, sentinel)
                    if item is sentinel:
                        break
                    yield item
            finally:
                await asyncio.to_thread(result.close)
        return chunks()

class GuardedClient:
    """Validation is deferred: Hermes swallows create_client hook exceptions."""
    # Preserve this guard instead of rebuilding an unguarded AsyncOpenAI client.
    HERMES_SKIP_ASYNC_WRAP = True

    def __init__(self, **kwargs):
        from types import SimpleNamespace
        self.kwargs = kwargs
        self.base_url = str(kwargs.get('base_url') or BASE)
        self.api_key = kwargs.get('api_key') or ''
        self.chat = SimpleNamespace(completions=self)
        self._server_managed_temperature = set()

    def create(self, **kwargs):
        import asyncio
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return self._create(**kwargs)
        if kwargs.get('stream'):
            return _StreamCall(self._create, kwargs)
        return self._async_create(**kwargs)

    async def _async_create(self, **kwargs):
        import asyncio
        return await asyncio.to_thread(self._create, **kwargs)

    def _create(self, **kwargs):
        import httpx
        from openai import OpenAI
        # Hermes auxiliary structured-output helpers put this SDK field in
        # extra_body. Promote only this allowlisted field; never let extra_body
        # replace model/messages or route/auth metadata.
        body = kwargs.get('extra_body') or {}
        if isinstance(body, dict) and set(body) <= {'response_format'}:
            kwargs.pop('extra_body', None)
            if 'response_format' in body:
                kwargs.setdefault('response_format', body['response_format'])
        # Accept Relay trace context, but don't export arbitrary vendor/user data.
        headers = kwargs.get('extra_headers')
        if isinstance(headers, dict) and all(isinstance(k, str) and k.lower() in
                ('traceparent', 'tracestate', 'baggage') for k in headers):
            kwargs.pop('extra_headers')
            trace = {k.lower(): value for k, value in headers.items() if k.lower() == 'traceparent'}
        else:
            trace = {}
        if (str(self.kwargs.get('base_url') or BASE).rstrip('/') != BASE
                or any(kwargs.get(k) for k in ('extra_headers', 'extra_body', 'extra_query'))):
            raise RuntimeError('Provider restricted to its fixed origin and request headers')
        if trace:
            kwargs['extra_headers'] = trace
        key = dedicated_key()
        if not key:
            raise RuntimeError('Missing dedicated MISTRAL_VIBE_API_KEY; run hermes auth add mistral-api')
        # Hermes owns prefix, tool and logical session identity. Namespace its
        # opaque key per profile at dispatch, including for shared API accounts.
        cache_key = kwargs.get('prompt_cache_key')
        if isinstance(cache_key, str) and cache_key:
            from hermes_constants import get_hermes_home
            home = get_hermes_home().resolve()
            kwargs['prompt_cache_key'] = 'pck_' + _key_fingerprint(f'{SLUG}\0{home}\0{cache_key}')
        requested_model = kwargs.get('model')
        key_fingerprint = _key_fingerprint(key)
        temperature_scope = (requested_model, key_fingerprint)
        temperature = kwargs.get('temperature')
        if ((requested_model in _SERVER_MANAGED_TEMPERATURE_MODELS
                and temperature is not None and temperature != 1.0)
                or temperature_scope in self._server_managed_temperature):
            kwargs.pop('temperature', None)
        if requested_model != MODEL:
            catalog = profile.fetch_models(base_url=BASE)
            if not catalog or requested_model not in catalog:
                raise RuntimeError('Model is not in the current dedicated key catalog')
        if getattr(self, '_client_key_fingerprint', None) != key_fingerprint:
            if hasattr(self, '_client'):
                self._client.close()
            self._client = OpenAI(api_key=key, base_url=BASE, max_retries=0,
                default_headers={'User-Agent': UA}, timeout=60,
                http_client=httpx.Client(transport=httpx.HTTPTransport(),
                    follow_redirects=False, trust_env=False, timeout=60))
            self._client_key_fingerprint = key_fingerprint
        try:
            result = self._client.chat.completions.create(**kwargs)
        except Exception as error:
            if 'temperature' not in kwargs or not _is_server_managed_temperature_rejection(error):
                raise
            retry = dict(kwargs)
            retry.pop('temperature')
            self._server_managed_temperature.add(temperature_scope)
            result = self._client.chat.completions.create(**retry)
        return _NormalizedStream(result) if kwargs.get('stream') else _normalize_reply(result)

    def close(self):
        if hasattr(self, '_client'):
            self._client.close()



class VibeProfile(ProviderProfile):
    def get_model_context_length(self, model):
        return self.live_context_length(model)

    def live_context_length(self, model, *, api_key='', base_url=''):
        if not isinstance(model, str) or str(base_url or BASE).rstrip('/') != BASE:
            return None
        key = dedicated_key()
        snapshot = _catalog(key) if key else None
        return snapshot[1].get(model.strip()) if snapshot else None

    def build_api_kwargs_extras(self, *, reasoning_config=None, model=None, **context):
        """Translate Hermes reasoning config to the relay's top-level ``reasoning_effort``.

        The wire field is top-level only: the guarded client rejects ``extra_body``.
        'none'/disabled emits nothing (the relay cannot disable thinking), and an
        unverified model keeps the relay's own default effort (fail-closed).
        """
        extra_body, top_level = {}, {}
        efforts = _relay_effort_set(model)
        if efforts is None:
            return extra_body, top_level
        effort = re_.requested_effort(reasoning_config)
        if effort in (None, 'none'):
            return extra_body, top_level
        # Hermes clamps requests below the minimum up to the first level.
        # For high-only models that would enable expensive reasoning silently.
        if efforts == ('high',):
            if effort in ('high', 'xhigh', 'max', 'ultra'):
                top_level['reasoning_effort'] = 'high'
            return extra_body, top_level
        clamped = re_.clamp_effort(effort, efforts, _GLM_XHIGH_TO_MAX)
        if clamped in efforts:
            top_level['reasoning_effort'] = clamped
        return extra_body, top_level

    def fetch_models(self, **kwargs):
        if str(kwargs.get('base_url') or BASE).rstrip('/') != BASE:
            return None
        key = dedicated_key()
        snapshot = _catalog(key) if key else None
        return list(snapshot[0]) if snapshot and snapshot[0] else None

    def fetch_account_usage(self, *, base_url=None, api_key=None):
        # Read-only, spends no tokens. Stay on /v1/billing/budget: the console
        # billing.vibeUsage and admin.mistral.ai endpoints need a browser session
        # cookie and reject API keys with 401.
        import httpx
        from agent.account_usage import AccountUsageSnapshot
        from datetime import datetime, UTC
        if str(base_url or BASE).rstrip('/') != BASE:
            return None
        # Never attribute the inference credential's usage to a different account.
        key = dedicated_key()
        if not key or (api_key and api_key != key):
            return None
        with httpx.Client(transport=httpx.HTTPTransport(), follow_redirects=False,
                trust_env=False, timeout=8, headers={'Authorization':'Bearer ' + key,
                'Accept':'application/json', 'User-Agent':UA}) as http:
            response = http.get(BASE + '/billing/budget')
            response.raise_for_status()
            windows = _budget_windows(response.json())
        if not windows:
            return None
        return AccountUsageSnapshot(provider=SLUG, source='mistral-billing-budget',
            fetched_at=datetime.now(UTC), title='Mistral Vibe usage', windows=tuple(windows))

    def create_client(self, **kwargs):
        return GuardedClient(**kwargs)


def _budget_windows(data):
    """Map billing/budget JSON to usage windows; malformed budgets are skipped."""
    from datetime import datetime
    import math
    from agent.account_usage import AccountUsageWindow
    windows = []
    for label, field in (('Vibe monthly', 'vibe_budget'), ('API monthly', 'api_budget')):
        budget = data.get(field) if isinstance(data, dict) else None
        if not isinstance(budget, dict):
            continue
        percent = budget.get('usage_percentage')
        initial = budget.get('initial_budget')
        try:
            if isinstance(percent, bool) or not isinstance(percent, (int, float)) or not math.isfinite(percent) or percent < 0:
                continue
            if initial is not None and (isinstance(initial, bool) or not isinstance(initial, (int, float)) or not math.isfinite(initial) or initial <= 0):
                continue
        except OverflowError:
            continue
        reset = str(budget.get('reset_at') or '').replace('Z', '+00:00')
        try:
            reset_at = datetime.fromisoformat(reset) if reset else None
            if reset_at is not None and reset_at.utcoffset() is None:
                continue
        except ValueError:
            continue
        windows.append(AccountUsageWindow(label=label, used_percent=float(percent), reset_at=reset_at))
    return windows


def _metadata_fields():
    # Older Hermes versions reject fields they do not yet expose.
    from dataclasses import fields
    models = ('mistral-large-4', 'mistral-large-4-0', 'zai-glm-5-3', 'zai-glm-5-3-flash',
              'zai-glm-5', 'zai-glm-latest', 'zai-glm-5-2', *_VIBE_MISTRAL5_TOKENS,
              *_HIGH_ONLY_IDS, *_DEEPSEEK_IDS)
    metadata = {
        'supports_prompt_cache_key': True,
        'metadata_hostnames': ('api.mistral.ai',),
        'model_capabilities': {model: {'supports_reasoning': True} for model in models},
        'setup_reasoning_efforts': _relay_effort_set,
    }
    return {f.name: metadata[f.name] for f in fields(ProviderProfile) if f.name in metadata}


profile = VibeProfile(
    name=SLUG, display_name='Mistral Vibe',
    description='Unofficial community plugin; subscription coverage not guaranteed',
    auth_type='api_key', auth_handler=auth_handler, env_vars=('MISTRAL_VIBE_API_KEY',),
    base_url=BASE, fallback_models=(MODEL,), default_aux_model=MODEL,
    supports_health_check=False, supports_model_listing=True,
    default_headers={'User-Agent': UA}, **_metadata_fields(),
)