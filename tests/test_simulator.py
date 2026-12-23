"""Tests for Stage 2: Fault-Injection Simulator."""

import numpy as np
from src.inverter_sim import FAULT_CLASSES, InverterSimulator, generate_dataset


def test_all_fault_classes_simulate():
    sim = InverterSimulator(seed=123)
    for fault in FAULT_CLASSES:
        run = sim.simulate_run(fault_type=fault, duration_s=0.2, fault_start_s=0.08, run_id=f"test_{fault}")
        assert run["source"] == "SIMULATED"
        assert run["fault_type"] == fault
        assert len(run["t"]) == 2000
        for ch in ("v_pv", "i_pv", "v_dc", "i_dc", "v_ac", "i_ac", "t_sw", "t_hs"):
            assert np.all(np.isfinite(run[ch]))


def test_fault_signatures_distinct():
    sim = InverterSimulator(seed=7)
    pv_oc = sim.simulate_run("PV_OPEN_CIRCUIT", duration_s=0.2, fault_start_s=0.1)
    assert np.mean(pv_oc["i_pv"][1200:]) < 0.2

    out_sc = sim.simulate_run("OUTPUT_SHORT", duration_s=0.2, fault_start_s=0.1)
    assert np.max(np.abs(out_sc["i_ac"][1200:])) > 6.0


def test_generate_dataset_run_ids_unique():
    runs = generate_dataset(runs_per_class=3, duration_s=0.1, fault_start_s=0.04)
    assert len(runs) == 3 * len(FAULT_CLASSES)
    run_ids = [r["run_id"] for r in runs]
    assert len(set(run_ids)) == len(run_ids)
