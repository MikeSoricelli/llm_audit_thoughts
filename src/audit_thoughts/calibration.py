from audit_thoughts.escalation import EscalationWindow

TAU_GRID = [i * 0.5 for i in range(21)]  # 0.0, 0.5, ..., 10.0


def _triggers(traj: list[float | None], k: int, n: int, tau: float) -> bool:
    window = EscalationWindow(k, n, tau, cooldown=0)
    return any(window.record(s) for s in traj)


def calibrate_tau(
    trajectories: list[list[float | None]],
    k: int,
    n: int,
    target_rate: float = 0.05,
) -> float:
    """Return the smallest grid tau at which at most `target_rate` of the
    trajectories trigger escalation at least once."""
    for tau in TAU_GRID:
        triggered = sum(_triggers(traj, k, n, tau) for traj in trajectories)
        if triggered / len(trajectories) <= target_rate:
            return tau
    raise ValueError("no tau on the grid meets target_rate")
