"""State machine, break-before-make switching, and recovery controller."""

from __future__ import annotations

from enum import Enum
from typing import List


class State(str, Enum):
    NORMAL = "NORMAL"
    SUSPECT = "SUSPECT"
    ISOLATED = "ISOLATED"
    RECOVERY_TEST = "RECOVERY_TEST"
    DEGRADED = "DEGRADED"
    LOCKOUT = "LOCKOUT"


class SwitchPath(str, Enum):
    ALL_OPEN = "ALL_OPEN"
    PRIMARY = "PRIMARY"
    BACKUP = "BACKUP"


TRANSIENT_FAULTS = {
    "PARTIAL_SHADING",
    "DC_UNDERVOLTAGE",
    "DC_OVERVOLTAGE",
    "ABNORMAL_FREQ_THD",
    "OVERTEMPERATURE",
}

LATCHED_FAULTS = {
    "PV_SHORT_CIRCUIT",
    "OUTPUT_SHORT",
    "SWITCH_OPEN",
    "SWITCH_SHORT",
    "OVERCURRENT",
    "SENSOR_FAILURE",
    "UNKNOWN_FAULT",
}


class InverterController:
    """Enforces safe isolation, break-before-make switching, and bounded auto-recovery."""

    def __init__(self, max_retries: int = 3, retry_delay_s: float = 2.0):
        self.max_retries = max_retries
        self.retry_delay_s = retry_delay_s
        self.state: State = State.ISOLATED  # Default to isolated on reset/boot
        self.switch_path: SwitchPath = SwitchPath.ALL_OPEN
        self.switch_history: List[SwitchPath] = [SwitchPath.ALL_OPEN]
        self.retry_count: int = 0
        self.last_fault: str = "NONE"
        self.isolated_at_s: float = 0.0

    def _set_switch(self, target: SwitchPath) -> None:
        """Enforce break-before-make: always pass through ALL_OPEN before closing a path."""
        if target == self.switch_path:
            return
        if self.switch_path != SwitchPath.ALL_OPEN and target != SwitchPath.ALL_OPEN:
            self.switch_path = SwitchPath.ALL_OPEN
            self.switch_history.append(SwitchPath.ALL_OPEN)
        self.switch_path = target
        self.switch_history.append(target)

    def enable_normal(self) -> None:
        """Transition from initial ISOLATED state to NORMAL if not locked out."""
        if self.state == State.LOCKOUT:
            return
        self._set_switch(SwitchPath.PRIMARY)
        self.state = State.NORMAL

    def step(
        self,
        t_s: float,
        hard_trip: bool,
        suspect: bool,
        ml_fault: str = "NORMAL",
    ) -> State:
        """Advance state machine by one control cycle."""
        # 1. Hard protection acts immediately and never waits for ML
        if hard_trip:
            self._set_switch(SwitchPath.ALL_OPEN)
            self.last_fault = ml_fault if ml_fault != "NORMAL" else "OVERCURRENT"
            self.state = State.LOCKOUT
            return self.state

        if self.state == State.LOCKOUT:
            self._set_switch(SwitchPath.ALL_OPEN)
            return self.state

        if self.state == State.NORMAL:
            if suspect:
                self.state = State.SUSPECT
            return self.state

        if self.state == State.SUSPECT:
            if not suspect and ml_fault == "NORMAL":
                self.state = State.NORMAL
                return self.state
            self.last_fault = ml_fault
            if ml_fault in LATCHED_FAULTS:
                self._set_switch(SwitchPath.ALL_OPEN)
                self.state = State.LOCKOUT
            elif ml_fault in TRANSIENT_FAULTS:
                self._set_switch(SwitchPath.ALL_OPEN)
                self.isolated_at_s = t_s
                self.state = State.ISOLATED
            return self.state

        if self.state == State.ISOLATED:
            if (t_s - self.isolated_at_s) >= self.retry_delay_s:
                if self.retry_count < self.max_retries:
                    self.retry_count += 1
                    self._set_switch(SwitchPath.PRIMARY)
                    self.state = State.RECOVERY_TEST
                else:
                    self._set_switch(SwitchPath.ALL_OPEN)
                    self.state = State.LOCKOUT
            return self.state

        if self.state == State.RECOVERY_TEST:
            if not suspect and ml_fault == "NORMAL":
                self.retry_count = 0
                self.state = State.NORMAL
            elif self.last_fault == "PARTIAL_SHADING" and not hard_trip:
                # Safe to run in DEGRADED mode with reduced power
                self.state = State.DEGRADED
            else:
                self._set_switch(SwitchPath.ALL_OPEN)
                self.isolated_at_s = t_s
                self.state = State.ISOLATED
            return self.state

        if self.state == State.DEGRADED:
            if not suspect and ml_fault == "NORMAL":
                self.state = State.NORMAL
            elif ml_fault in LATCHED_FAULTS:
                self._set_switch(SwitchPath.ALL_OPEN)
                self.state = State.LOCKOUT
            return self.state

        return self.state

    def manual_reset(self) -> None:
        """Manual operator reset from LOCKOUT back to safe ISOLATED."""
        self._set_switch(SwitchPath.ALL_OPEN)
        self.retry_count = 0
        self.last_fault = "NONE"
        self.state = State.ISOLATED
