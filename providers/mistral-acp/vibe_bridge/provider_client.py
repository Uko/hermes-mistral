"""One Hermes-owned client, with an explicitly bounded provider turn."""
from types import SimpleNamespace
import threading

class ProviderClient:
    HERMES_SKIP_TRANSPORT_WRAP = True
    HERMES_SKIP_ASYNC_WRAP = True
    def __init__(self,agent,*,turn_factory):
        self.agent=agent
        self._factory=turn_factory
        self._turn=None
        self._lock=threading.Lock()
        self.chat=SimpleNamespace(completions=SimpleNamespace(create=self.create))
    def create(self,**kwargs):
        with self._lock:
            if self._turn is None:
                self._turn=self._factory(self.agent)
            turn=self._turn
        try:
            return turn.create(**kwargs)
        except Exception as exc:
            # A host retry must bind a new session to the supplied history.
            # Never detach a replacement turn or a parked tool on request close.
            if getattr(exc, 'acp_retry', False) or getattr(exc, 'acp_failure', None) == 'setup_transport':
                with self._lock:
                    owned = self._turn is turn
                    if owned:
                        self._turn = None
                if owned:
                    turn.shutdown()
            raise
    def close(self):
        pass
    def finish_turn(self):
        with self._lock:
            turn,self._turn=self._turn,None
        if turn is not None:
            turn.shutdown()
