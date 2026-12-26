"""Independent timeout budgets for model work, Hermes tools and turn lifetime."""
from dataclasses import dataclass
import math


@dataclass(frozen=True)
class TurnTimeouts:
    model_idle: float = 180.0
    tool_wait: float = 1800.0
    turn: float = 3600.0

    def __post_init__(self):
        values = (self.model_idle, self.tool_wait, self.turn)
        if any(isinstance(value, bool) or not isinstance(value, (int, float))
               or not math.isfinite(value) or value <= 0 for value in values):
            raise ValueError('timeout budgets must be positive finite numbers')
        if self.model_idle > self.turn or self.tool_wait > self.turn:
            raise ValueError('component timeout cannot exceed overall turn timeout')

    def expired(self, *, model_elapsed, tool_elapsed, turn_elapsed=0):
        return self.failure(
            model_elapsed=model_elapsed, tool_elapsed=tool_elapsed,
            turn_elapsed=turn_elapsed) is not None

    def failure(self, *, cancelled=False, model_elapsed=0.0, tool_elapsed=0.0, turn_elapsed=0.0):
        if cancelled:
            return 'cancelled'
        if turn_elapsed >= self.turn:
            return 'turn timeout'
        if tool_elapsed >= self.tool_wait:
            return 'tool timeout'
        if model_elapsed >= self.model_idle:
            return 'model timeout'
        return None

    @staticmethod
    def legacy(timeout):
        """Preserve the old single-budget behavior for existing direct callers."""
        return TurnTimeouts(model_idle=timeout, tool_wait=timeout, turn=timeout)
