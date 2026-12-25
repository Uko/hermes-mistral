"""Session-local fixed routes for the experimental Vibe sandbox."""
from pathlib import Path
import tempfile
from vibe_bridge.fixed_relay import FixedRelay


class SandboxRoutes:
    def __init__(self, scratch, *, mcp_port, _inference_target_for_test=None):
        if not isinstance(mcp_port, int) or isinstance(mcp_port, bool) or not 1 <= mcp_port <= 65535:
            raise ValueError('invalid MCP port')
        self._scratch = Path(scratch)
        self._mcp_port = mcp_port
        self._inference_target = _inference_target_for_test or ('api.mistral.ai', 443)
        self._temp = None
        self._relays = []
        self.directory = None

    async def __aenter__(self):
        self._temp = tempfile.TemporaryDirectory(prefix='v-', dir=self._scratch)
        self.directory = Path(self._temp.name)
        try:
            for name, target in (('inference.sock', self._inference_target), ('mcp.sock', ('127.0.0.1', self._mcp_port))):
                relay = FixedRelay(self.directory / name, *target)
                await relay.start()
                self._relays.append(relay)
            return self
        except BaseException:
            await self.__aexit__(None, None, None)
            raise

    async def __aexit__(self, *exc):
        for relay in reversed(self._relays):
            await relay.close()
        self._relays.clear()
        if self._temp:
            self._temp.cleanup()
            self._temp = None
