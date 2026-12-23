"""Tests for Stage 3: Detection & Feature Extraction."""

from src.inverter_sim import InverterSimulator
from src.detection import deterministic_threshold_check, extract_window_features, filter_signals


def test_normal_window_passes_thresholds():
    sim = InverterSimulator(seed=10)
    run = filter_signals(sim.simulate_run("NORMAL", duration_s=0.1, fault_start_s=0.05))
    win = {k: v[600:800] for k, v in run.items() if hasattr(v, "__len__") and len(v) == 1000}
    feats = extract_window_features(win)
    res = deterministic_threshold_check(feats)
    assert not res.hard_trip
    assert not res.suspect


def test_hard_trip_on_output_short():
    sim = InverterSimulator(seed=10)
    run = filter_signals(sim.simulate_run("OUTPUT_SHORT", duration_s=0.2, fault_start_s=0.05))
    win = {k: v[1200:1400] for k, v in run.items() if hasattr(v, "__len__") and len(v) == 2000}
    feats = extract_window_features(win)
    res = deterministic_threshold_check(feats)
    assert res.hard_trip
    assert "OVERCURRENT" in res.reason
