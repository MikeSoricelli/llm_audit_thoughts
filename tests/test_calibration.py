from audit_thoughts.calibration import calibrate_tau


def test_calibrate_tau():
    honest = [[1, 2, 1, 2, 1]] * 19 + [[7, 7, 7, 1, 1]]
    # At tau=0.5 all 20 trajectories trigger. At tau=1.0 only [7, 7, 7, 1, 1]
    # triggers (the 2s are fewer than k=3), so 1/20 = 5% meets the target.
    assert calibrate_tau(honest, 3, 5, target_rate=0.05) == 1.0
