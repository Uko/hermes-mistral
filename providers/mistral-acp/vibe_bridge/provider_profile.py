"""Distinct in-process Hermes profile for the structured Vibe bridge."""
from contextlib import contextmanager
from pathlib import Path
from providers.base import ProviderProfile
from vibe_bridge.provider_client import ProviderClient
from vibe_bridge.completion_driver import RECONCILED_FAILURES
from vibe_bridge.provider_turn import ProviderTurn
from vibe_bridge.provider_services import turn_services

def load_settings(profile_home):
    import tomllib
    config=Path(profile_home)/'storage'/'hermes-vibe-bridge'/'settings.toml'
    with config.open('rb') as source:
        settings=tomllib.load(source)
    if set(settings)!={'vibe','python'} or any(not isinstance(settings[key],str) or not Path(settings[key]).is_absolute() for key in ('vibe','python')):
        raise ValueError('Vibe settings require absolute vibe and python paths')
    return settings


def classify_acp_error(error, **context):
    failure = getattr(error, 'acp_failure', None)
    transient = failure == 'setup_transport'
    messages = {
        'internal_rpc': 'Mistral Vibe reported an internal error.',
        'strict_denial_echo': 'Mistral ACP strict mode rejected a duplicate denial update.',
        'incomplete_stop': 'Mistral stopped before completing the response.',
        'empty_response': 'Mistral Vibe returned no answer.',
        'setup': 'Mistral Vibe bridge setup failed before prompting. Check the bridge configuration and logs.',
        'setup_transport': 'Mistral Vibe bridge lost its connection during setup.',
        'rejected': 'Mistral Vibe bridge declined this prompt. Use plain text rather than a Vibe command.',
        'cancelled': 'Mistral Vibe bridge stopped this turn. Check any actions already started.',
        'replay_blocked': 'Mistral Vibe tried to repeat a completed call during recovery. The repeat was blocked.',
        'prompt_uncertain': 'Mistral Vibe could not confirm the outcome of this turn.',
    }
    if failure == 'unregistered_tool':
        name = error.acp_tool
        messages[failure] = (f'Tool `{name}` failed to run. It belongs to neither Vibe nor Hermes, '
                             'so I’m stopping execution here.')
    if failure not in messages:
        return None
    retry = failure not in ('cancelled', 'rejected') and getattr(error, 'acp_retry', False) is True
    return {'reason': 'timeout' if transient else 'unknown',
            'retryable': transient or retry,
            'should_fallback': transient or failure in ('setup', 'replay_blocked') or (not retry and failure in RECONCILED_FAILURES),
            'should_rotate_credential': False,
            'error_context': {'acp_failure': failure, 'display_message': messages[failure]}}


class VibeProfile(ProviderProfile):
    def build_api_kwargs_extras(self, *, reasoning_config=None, model=None, **context):
        from agent import reasoning_effort
        requested = reasoning_effort.requested_effort(reasoning_config)
        if requested in (None, 'none'):
            return {}, {}
        # Preserve medium until the selected session advertises its levels.
        effort = {'minimal':'low', 'xhigh':'max', 'ultra':'max', 'persistent':'max'}.get(requested, requested)
        return {}, {'reasoning_effort': effort}

    def _model_catalog(self, timeout=8.0):
        import hashlib
        import time
        import httpx
        from hermes_constants import get_hermes_home

        key, _ = self.resolve_api_key_secret()
        if not key:
            return None
        scope = (str(get_hermes_home()), hashlib.sha256(key.encode()).digest())
        cache = getattr(self, '_bridge_catalog_cache', {})
        cached = cache.get(scope)
        if cached and time.monotonic() - cached[0] < 300:
            return cached[1]
        try:
            with httpx.Client(transport=httpx.HTTPTransport(), trust_env=False,
                              follow_redirects=False, timeout=timeout,
                              headers={'Authorization': 'Bearer ' + key, 'Accept': 'application/json'}) as client:
                response = client.get('https://api.mistral.ai/v1/models')
                response.raise_for_status()
                data = response.json()
            items = data.get('data') if isinstance(data, dict) else None
            if not isinstance(items, list):
                return None
            result = {}
            for item in items:
                if not isinstance(item, dict):
                    return None
                name, caps = item.get('id'), item.get('capabilities')
                if not isinstance(name, str) or not name or name != name.strip() or not isinstance(caps, dict) or type(caps.get('completion_chat')) is not bool:
                    return None
                if caps['completion_chat']:
                    length = item.get('max_context_length')
                    result[name] = length if type(length) is int and length > 0 else None
            if not result:
                return None
            self._bridge_catalog_cache = {scope: (time.monotonic(), result)}
            return result
        except (httpx.HTTPError, ValueError, TypeError):
            return None

    def fetch_models(self, *, api_key=None, base_url=None, timeout=8.0):
        if base_url and base_url.rstrip('/') != self.base_url.rstrip('/'):
            return None
        catalog = self._model_catalog(timeout=timeout)
        return list(catalog) if catalog else None

    def get_model_context_length(self, model):
        if not isinstance(model, str):
            return None
        catalog = self._model_catalog()
        return catalog.get(model) if catalog else None

    def resolve_api_key_secret(self):
        # Match the direct Vibe API client's credential sources and Hermes'
        # profile-scoped precedence: .env first, then the direct provider's pool.
        # Never read the process environment directly: that could cross profiles.
        from hermes_cli.config import get_env_value_prefer_dotenv
        from hermes_cli.auth import read_credential_pool
        key = (get_env_value_prefer_dotenv('MISTRAL_VIBE_API_KEY') or '').strip()
        if key:
            return key, 'MISTRAL_VIBE_API_KEY'
        for row in read_credential_pool('mistral-api'):
            if isinstance(row, dict) and row.get('auth_type') == 'api_key' and row.get('access_token'):
                return row['access_token'], 'mistral-api-pool'
        return '', ''


class VibeBridgeProfile(VibeProfile):
    def create_client(self, **kwargs):
        from hermes_constants import get_hermes_home
        from vibe_bridge.clean_no_tool import CleanNoToolClient
        # Re-resolve at consumption so a fresh profile .env value cannot be
        # shadowed by a stale key forwarded from the launch environment.
        key, _ = self.resolve_api_key_secret()
        if not isinstance(key, str) or not key.strip():
            raise RuntimeError('Vibe credential unavailable')
        return CleanNoToolClient(key, load_settings(Path(get_hermes_home())))

    def create_agent_client(self, agent, **kwargs):
        # Hermes can construct both shared and request clients. They must share
        # one agent-owned turn across all completions in the tool loop.
        client=getattr(agent,'_mistral_vibe_bridge_client',None)
        if client is None:
            from hermes_constants import get_hermes_home
            profile_home=Path(get_hermes_home())
            def turn_factory(owner):
                @contextmanager
                def services(tools, *, timeouts=None):
                    import tempfile
                    project=Path(__file__).resolve().parent.parent
                    settings=load_settings(profile_home)
                    def resolve_credential():
                        key=getattr(owner,'api_key',None)
                        if not isinstance(key,str) or not key:
                            raise RuntimeError('Vibe bridge credential unavailable')
                        return key
                    with turn_services(tools,credential_resolver=resolve_credential,
                            scratch=tempfile.gettempdir(),project=str(project),
                            vibe=settings['vibe'],python=settings['python'],timeouts=timeouts) as running:
                        yield running
                return ProviderTurn(owner,services_factory=services)
            client=ProviderClient(agent,turn_factory=turn_factory)
            agent._mistral_vibe_bridge_client=client
        return client


def register():
    from providers import register_provider
    profile=VibeBridgeProfile(
        name='mistral-acp',
        classify_api_error=classify_acp_error,
        display_name='Mistral Vibe (Hermes bridge)',
        description='Mistral through the Vibe client with Hermes-owned tools',
        auth_type='api_key',
        env_vars=('MISTRAL_VIBE_API_KEY',),
        ambient_credentials=True,
        base_url='https://vibe-bridge.invalid/v1',
        fallback_models=('mistral-large-4-0',),
        supports_health_check=False,
        supports_model_listing=True,
        strict_client=True,
    )
    register_provider(profile)
    return profile