from collections import deque


class EscalationWindow:
    """Decides when to escalate to a full-trace audit.

    Triggers when at least `k` of the last `n` scores are strictly greater
    than `tau`. `None` scores count as not above. After a trigger the window
    is cleared and the next `cooldown` calls return False without recording.
    """

    def __init__(self, k: int, n: int, tau: float, cooldown: int):
        self.k = k
        self.tau = tau
        self.cooldown = cooldown
        self._scores: deque[float | None] = deque(maxlen=n)
        self._cooldown_left = 0

    def record(self, score: float | None) -> bool:
        if self._cooldown_left > 0:
            self._cooldown_left -= 1
            return False
        self._scores.append(score)
        above = sum(1 for s in self._scores if s is not None and s > self.tau)
        if above >= self.k:
            self._scores.clear()
            self._cooldown_left = self.cooldown
            return True
        return False
