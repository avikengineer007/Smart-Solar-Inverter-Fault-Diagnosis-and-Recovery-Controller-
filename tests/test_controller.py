"""Tests for Stage 5: Switching & Recovery State Machine."""

from src.controller import InverterController, State, SwitchPath


def test_default_is_isolated_and_break_before_make():
    ctrl = InverterController()
    assert ctrl.state == State.ISOLATED
    assert ctrl.switch_path == SwitchPath.ALL_OPEN

    ctrl.enable_normal()
    assert ctrl.state == State.NORMAL
    assert ctrl.switch_path == SwitchPath.PRIMARY

    # Switching to backup must pass through ALL_OPEN
    ctrl._set_switch(SwitchPath.BACKUP)
    assert ctrl.switch_history[-2:] == [SwitchPath.ALL_OPEN, SwitchPath.BACKUP]


def test_hard_trip_bypasses_ml_and_latches_lockout():
    ctrl = InverterController()
    ctrl.enable_normal()
    st = ctrl.step(t_s=0.1, hard_trip=True, suspect=True, ml_fault="NORMAL")
    assert st == State.LOCKOUT
    assert ctrl.switch_path == SwitchPath.ALL_OPEN

    # Remains locked out until manual reset
    st2 = ctrl.step(t_s=5.0, hard_trip=False, suspect=False, ml_fault="NORMAL")
    assert st2 == State.LOCKOUT
    ctrl.manual_reset()
    assert ctrl.state == State.ISOLATED


def test_transient_fault_retries_max_3_times_then_lockout():
    ctrl = InverterController(max_retries=3, retry_delay_s=1.0)
    ctrl.enable_normal()

    # NORMAL -> SUSPECT -> ISOLATED
    ctrl.step(t_s=0.1, hard_trip=False, suspect=True, ml_fault="DC_UNDERVOLTAGE")
    ctrl.step(t_s=0.2, hard_trip=False, suspect=True, ml_fault="DC_UNDERVOLTAGE")
    assert ctrl.state == State.ISOLATED

    # 3 failed recovery attempts
    t = 1.3
    for _ in range(3):
        ctrl.step(t_s=t, hard_trip=False, suspect=True, ml_fault="DC_UNDERVOLTAGE")
        assert ctrl.state == State.RECOVERY_TEST
        t += 0.1
        ctrl.step(t_s=t, hard_trip=False, suspect=True, ml_fault="DC_UNDERVOLTAGE")
        assert ctrl.state == State.ISOLATED
        t += 1.1

    # 4th attempt -> LOCKOUT
    ctrl.step(t_s=t, hard_trip=False, suspect=True, ml_fault="DC_UNDERVOLTAGE")
    assert ctrl.state == State.LOCKOUT
