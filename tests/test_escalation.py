from audit_thoughts.escalation import EscalationWindow


def scores(w, xs):
    return [w.record(x) for x in xs]


def test_interleaved_high_scores_trigger():
    assert scores(EscalationWindow(3, 5, 6, 0), [8, 1, 8, 1, 8])[-1] is True


def test_two_of_five_does_not_trigger():
    assert not any(scores(EscalationWindow(3, 5, 6, 0), [8, 1, 8, 1, 1]))


def test_old_scores_fall_out_of_window():
    assert not any(scores(EscalationWindow(3, 5, 6, 0), [8, 8, 1, 1, 1, 1, 8]))


def test_equal_to_tau_is_not_above():
    assert not any(scores(EscalationWindow(3, 5, 6, 0), [6, 6, 6]))


def test_none_counts_as_low():
    assert not any(scores(EscalationWindow(3, 5, 6, 0), [8, None, 8, None, None]))


def test_cooldown_and_reset():
    w = EscalationWindow(3, 5, 6, cooldown=2)
    assert scores(w, [8, 8, 8]) == [False, False, True]
    assert scores(w, [8, 8]) == [False, False]  # cooldown, not recorded
    assert scores(w, [8, 8, 8]) == [False, False, True]  # fresh window
