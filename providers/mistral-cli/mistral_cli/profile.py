"""Independent programmatic Vibe provider; Hermes owns all tool calls."""

from types import SimpleNamespace
from threading import Lock

from vibe_bridge.provider_profile import VibeProfile, load_settings

from . import CLIError


def classify(error, **kwargs):
    if isinstance(error, CLIError):
        return dict(
            reason="unknown",
            retryable=False,
            should_fallback=False,
            should_rotate_credential=False,
            error_context={"display_message": str(error)},
        )


class AsyncClient:
    """Hermes auxiliary adapter; the sync client still owns the running jobs."""

    HERMES_SKIP_TRANSPORT_WRAP = True

    def __init__(self, sync_client):
        self._sync_client = sync_client
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    async def create(self, **kwargs):
        from .transport import async_complete

        return await async_complete(self._sync_client, **kwargs)

    def close(self):
        self._sync_client.close()


class Client:
    HERMES_ASYNC_CLIENT = AsyncClient
    HERMES_SKIP_TRANSPORT_WRAP = True
    HERMES_SKIP_ASYNC_WRAP = True

    def __init__(self, key, settings):
        self._key = key
        self.settings = settings
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))
        self._lock = Lock()
        self._active = set()

    def cancel(self, *args, **kwargs):
        with self._lock:
            for job in self._active:
                job.cancel()

    close = cancel

    def create(self, **kwargs):
        from .transport import complete

        return complete(self, **kwargs)


class Profile(VibeProfile):
    def create_client(self, **kwargs):
        from hermes_constants import get_hermes_home

        key, _ = self.resolve_api_key_secret()
        if not key:
            raise CLIError("Missing Vibe credential")
        return Client(key, load_settings(get_hermes_home()))

    def create_agent_client(self, agent, **kwargs):
        return self.create_client(**kwargs)


def register():
    from providers import register_provider

    profile = Profile(
        name="mistral-cli",
        display_name="Mistral Vibe (programmatic)",
        description="Stock Vibe app-server, Hermes-owned tools",
        base_url="https://mistral-cli.invalid/v1",
        env_vars=("MISTRAL_VIBE_API_KEY",),
        supports_health_check=False,
        fallback_models=("mistral-5-0-flash",),
        classify_api_error=classify,
    )
    profile.strict_client = True
    profile.ambient_credentials = True
    profile.supports_streaming = True
    register_provider(profile)
    return profile
