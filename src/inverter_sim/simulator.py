"""Time-domain bench-scale (12-24V DC) solar inverter simulator with fault injection.

All outputs are explicitly tagged as [SIMULATED] and structured with run_id
so train/val/test splits can be performed strictly by experiment run.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import numpy as np

FAULT_CLASSES: List[str] = [
    "NORMAL",
    "PV_OPEN_CIRCUIT",
    "PV_SHORT_CIRCUIT",
    "PARTIAL_SHADING",
    "DC_OVERVOLTAGE",
    "DC_UNDERVOLTAGE",
    "OVERCURRENT",
    "OUTPUT_SHORT",
    "SWITCH_OPEN",
    "SWITCH_SHORT",
    "OVERTEMPERATURE",
    "ABNORMAL_FREQ_THD",
    "SENSOR_FAILURE",
]


@dataclass
class SimulationConfig:
    fs: float = 10_000.0          # 10 kHz synchronized sampling
    f_ac: float = 50.0            # 50 Hz AC output
    v_pv_nom: float = 18.0        # Nominal PV MPP voltage (V)
    i_pv_nom: float = 4.0         # Nominal PV MPP current (A)
    v_dc_nom: float = 24.0        # Nominal DC link voltage (V)
    v_ac_rms_nom: float = 12.0    # Nominal AC output RMS voltage (V)
    r_load_nom: float = 6.0       # Nominal load resistance (Ohm)
    t_ambient: float = 25.0       # Ambient temperature (C)
    noise_std_v: float = 0.08     # Voltage sensor noise (V)
    noise_std_i: float = 0.03     # Current sensor noise (A)
    noise_std_t: float = 0.15     # Temperature sensor noise (C)


class InverterSimulator:
    """Generates synchronized multi-channel waveforms for a 12-24V bench inverter."""

    def __init__(self, config: Optional[SimulationConfig] = None, seed: int = 42):
        self.cfg = config or SimulationConfig()
        self.rng = np.random.default_rng(seed)

    def simulate_run(
        self,
        fault_type: str = "NORMAL",
        duration_s: float = 0.4,
        fault_start_s: float = 0.1,
        severity: float = 1.0,
        run_id: str = "sim_run_000",
    ) -> Dict[str, np.ndarray | str | float]:
        """Simulate a single experiment run with optional fault injection."""
        if fault_type not in FAULT_CLASSES:
            raise ValueError(f"Unknown fault_type: {fault_type}")

        n = int(round(duration_s * self.cfg.fs))
        t = np.arange(n) / self.cfg.fs
        fault_mask = t >= fault_start_s

        # Nominal baselines
        v_pv = np.full(n, self.cfg.v_pv_nom, dtype=np.float64)
        i_pv = np.full(n, self.cfg.i_pv_nom, dtype=np.float64)
        v_dc = self.cfg.v_dc_nom + 0.25 * np.sin(2 * np.pi * 2 * self.cfg.f_ac * t)
        i_dc = np.full(n, (self.cfg.v_ac_rms_nom ** 2 / self.cfg.r_load_nom) / (0.9 * self.cfg.v_dc_nom))

        f_ac = np.full(n, self.cfg.f_ac)
        phase = 2 * np.pi * self.cfg.f_ac * t
        v_ac = (self.cfg.v_ac_rms_nom * np.sqrt(2)) * np.sin(phase)
        i_ac = v_ac / self.cfg.r_load_nom

        t_sw = np.full(n, self.cfg.t_ambient + 18.0)
        t_hs = np.full(n, self.cfg.t_ambient + 12.0)

        # Inject fault on fault_mask
        idx = fault_mask
        if fault_type == "PV_OPEN_CIRCUIT":
            v_pv[idx] = 21.8
            i_pv[idx] = 0.0
            v_dc[idx] = np.maximum(12.0, v_dc[idx] - 6.0 * severity)
        elif fault_type == "PV_SHORT_CIRCUIT":
            v_pv[idx] = 0.3
            i_pv[idx] = 4.8 * severity
            v_dc[idx] = np.maximum(8.0, v_dc[idx] - 10.0 * severity)
        elif fault_type == "PARTIAL_SHADING":
            drop = 0.4 + 0.3 * np.clip(severity, 0.2, 1.0)
            i_pv[idx] *= (1.0 - drop)
            v_pv[idx] *= 0.92
            v_dc[idx] -= 2.0 * drop
        elif fault_type == "DC_OVERVOLTAGE":
            v_dc[idx] = 29.5 + 3.0 * severity + 0.3 * np.sin(2 * np.pi * 100 * t[idx])
        elif fault_type == "DC_UNDERVOLTAGE":
            v_dc[idx] = 14.0 - 2.0 * severity + 0.4 * np.sin(2 * np.pi * 100 * t[idx])
        elif fault_type == "OVERCURRENT":
            i_ac[idx] *= (3.2 + 0.8 * severity)
            i_dc[idx] *= (3.0 + 0.8 * severity)
        elif fault_type == "OUTPUT_SHORT":
            v_ac[idx] *= 0.05
            i_ac[idx] = (8.5 + 1.5 * severity) * np.sin(phase[idx])
            i_dc[idx] = 6.5 + 1.5 * severity
            v_dc[idx] -= 4.0
        elif fault_type == "SWITCH_OPEN":
            # Positive half-cycle missing
            neg_half = np.sin(phase) > 0
            v_ac[idx & neg_half] = 0.0
            i_ac[idx & neg_half] = 0.0
        elif fault_type == "SWITCH_SHORT":
            v_dc[idx] = 10.0
            i_dc[idx] = 9.0 + 2.0 * severity
            v_ac[idx] *= 0.1
            i_ac[idx] *= 0.1
        elif fault_type == "OVERTEMPERATURE":
            ramp = np.linspace(0, 48.0 * severity, np.sum(idx))
            t_sw[idx] = 43.0 + ramp
            t_hs[idx] = 37.0 + 0.85 * ramp
        elif fault_type == "ABNORMAL_FREQ_THD":
            f_bad = self.cfg.f_ac + (6.5 if severity >= 0.5 else -5.5)
            phase_bad = 2 * np.pi * f_bad * t[idx]
            v_ac[idx] = (self.cfg.v_ac_rms_nom * np.sqrt(2)) * (
                np.sin(phase_bad) + 0.28 * np.sin(3 * phase_bad) + 0.15 * np.sin(5 * phase_bad)
            )
            i_ac[idx] = v_ac[idx] / self.cfg.r_load_nom
        elif fault_type == "SENSOR_FAILURE":
            # Stuck-at-rail on v_dc sensor
            v_dc[idx] = 0.0

        # Add realistic measurement noise
        v_pv += self.rng.normal(0, self.cfg.noise_std_v, n)
        i_pv += self.rng.normal(0, self.cfg.noise_std_i, n)
        v_dc += self.rng.normal(0, self.cfg.noise_std_v, n)
        i_dc += self.rng.normal(0, self.cfg.noise_std_i, n)
        v_ac += self.rng.normal(0, self.cfg.noise_std_v, n)
        i_ac += self.rng.normal(0, self.cfg.noise_std_i, n)
        t_sw += self.rng.normal(0, self.cfg.noise_std_t, n)
        t_hs += self.rng.normal(0, self.cfg.noise_std_t, n)

        return {
            "source": "SIMULATED",
            "run_id": run_id,
            "fault_type": fault_type,
            "fault_start_s": fault_start_s,
            "t": t,
            "v_pv": v_pv,
            "i_pv": i_pv,
            "v_dc": v_dc,
            "i_dc": i_dc,
            "v_ac": v_ac,
            "i_ac": i_ac,
            "t_sw": t_sw,
            "t_hs": t_hs,
        }


def generate_dataset(
    runs_per_class: int = 12,
    duration_s: float = 0.3,
    fault_start_s: float = 0.1,
    seed: int = 42,
) -> List[Dict[str, np.ndarray | str | float]]:
    """Generate a multi-run simulated dataset for all fault classes."""
    sim = InverterSimulator(seed=seed)
    runs: List[Dict[str, np.ndarray | str | float]] = []
    for cls_idx, fault in enumerate(FAULT_CLASSES):
        for r in range(runs_per_class):
            sev = float(sim.rng.uniform(0.7, 1.2))
            run_id = f"sim_{fault.lower()}_{r:03d}"
            runs.append(
                sim.simulate_run(
                    fault_type=fault,
                    duration_s=duration_s,
                    fault_start_s=fault_start_s,
                    severity=sev,
                    run_id=run_id,
                )
            )
    return runs
