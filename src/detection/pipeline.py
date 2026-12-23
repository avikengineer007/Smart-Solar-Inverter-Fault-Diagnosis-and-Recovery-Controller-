"""Synchronized filtering, feature extraction, and deterministic threshold detection."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List
import numpy as np
from scipy.signal import butter, filtfilt

FEATURE_NAMES: List[str] = [
    "v_pv_rms",
    "i_pv_rms",
    "v_dc_mean",
    "v_dc_ripple",
    "i_dc_mean",
    "v_ac_rms",
    "i_ac_rms",
    "p_pv",
    "p_ac",
    "efficiency",
    "freq_hz",
    "thd_pct",
    "dv_dc_dt",
    "di_ac_dt",
    "t_sw_max",
    "t_hs_max",
]


@dataclass
class ThresholdResult:
    hard_trip: bool
    suspect: bool
    reason: str


def filter_signals(run: Dict[str, np.ndarray], fs: float = 10_000.0, cutoff_hz: float = 1000.0) -> Dict[str, np.ndarray]:
    """Apply zero-phase 2nd-order Butterworth low-pass filter to electrical channels."""
    b, a = butter(2, cutoff_hz / (0.5 * fs), btype="low")
    filtered = dict(run)
    for ch in ("v_pv", "i_pv", "v_dc", "i_dc", "v_ac", "i_ac"):
        filtered[ch] = filtfilt(b, a, run[ch])
    return filtered


def _estimate_freq_and_thd(v_ac: np.ndarray, fs: float) -> tuple[float, float]:
    n = len(v_ac)
    spec = np.abs(np.fft.rfft(v_ac - np.mean(v_ac)))
    freqs = np.fft.rfftfreq(n, d=1.0 / fs)
    if len(spec) < 3:
        return 50.0, 0.0
    # Ignore DC bin
    spec[0] = 0.0
    fund_idx = int(np.argmax(spec))
    f0 = float(freqs[fund_idx])
    v1 = float(spec[fund_idx])
    if v1 < 1e-6:
        return f0, 0.0
    # Harmonics 2..7
    harm_sq = 0.0
    for h in range(2, 8):
        target_f = h * f0
        idx = int(np.argmin(np.abs(freqs - target_f)))
        if idx < len(spec):
            harm_sq += float(spec[idx]) ** 2
    thd_pct = 100.0 * np.sqrt(harm_sq) / v1
    return f0, float(thd_pct)


def extract_window_features(
    window: Dict[str, np.ndarray],
    fs: float = 10_000.0,
) -> np.ndarray:
    """Extract 16 physical features from a single synchronized window (e.g. 20ms)."""
    v_pv = window["v_pv"]
    i_pv = window["i_pv"]
    v_dc = window["v_dc"]
    i_dc = window["i_dc"]
    v_ac = window["v_ac"]
    i_ac = window["i_ac"]
    t_sw = window["t_sw"]
    t_hs = window["t_hs"]

    v_pv_rms = float(np.sqrt(np.mean(v_pv ** 2)))
    i_pv_rms = float(np.sqrt(np.mean(i_pv ** 2)))
    v_dc_mean = float(np.mean(v_dc))
    v_dc_ripple = float(np.max(v_dc) - np.min(v_dc))
    i_dc_mean = float(np.mean(i_dc))
    v_ac_rms = float(np.sqrt(np.mean(v_ac ** 2)))
    i_ac_rms = float(np.sqrt(np.mean(i_ac ** 2)))

    p_pv = float(np.mean(v_pv * i_pv))
    p_ac = float(np.mean(v_ac * i_ac))
    efficiency = float(np.clip(p_ac / max(p_pv, 1e-3), 0.0, 1.5))

    freq_hz, thd_pct = _estimate_freq_and_thd(v_ac, fs)
    dt = 1.0 / fs
    dv_dc_dt = float(np.max(np.abs(np.diff(v_dc))) / dt) if len(v_dc) > 1 else 0.0
    di_ac_dt = float(np.max(np.abs(np.diff(i_ac))) / dt) if len(i_ac) > 1 else 0.0
    t_sw_max = float(np.max(t_sw))
    t_hs_max = float(np.max(t_hs))

    return np.array(
        [
            v_pv_rms,
            i_pv_rms,
            v_dc_mean,
            v_dc_ripple,
            i_dc_mean,
            v_ac_rms,
            i_ac_rms,
            p_pv,
            p_ac,
            efficiency,
            freq_hz,
            thd_pct,
            dv_dc_dt,
            di_ac_dt,
            t_sw_max,
            t_hs_max,
        ],
        dtype=np.float64,
    )


def deterministic_threshold_check(features: np.ndarray) -> ThresholdResult:
    """Layer 1: Fast deterministic protection thresholds (never waits for ML)."""
    f = dict(zip(FEATURE_NAMES, features))

    # Hard trips (immediate isolation)
    if f["i_ac_rms"] > 5.0 or f["i_dc_mean"] > 5.5:
        return ThresholdResult(True, True, "HARD_OVERCURRENT")
    if f["v_dc_mean"] > 28.5:
        return ThresholdResult(True, True, "HARD_DC_OVERVOLTAGE")
    if f["v_dc_mean"] < 1.5 and f["v_pv_rms"] > 5.0:
        return ThresholdResult(True, True, "HARD_SENSOR_OR_BUS_COLLAPSE")
    if f["t_sw_max"] > 85.0 or f["t_hs_max"] > 75.0:
        return ThresholdResult(True, True, "HARD_OVERTEMPERATURE")

    # Soft / suspect anomalies (trigger ML diagnosis)
    if f["v_dc_mean"] < 18.0:
        return ThresholdResult(False, True, "SUSPECT_DC_UNDERVOLTAGE")
    if f["thd_pct"] > 12.0 or abs(f["freq_hz"] - 50.0) > 2.5:
        return ThresholdResult(False, True, "SUSPECT_FREQ_OR_THD")
    if f["p_pv"] < 40.0 and f["v_pv_rms"] > 10.0:
        return ThresholdResult(False, True, "SUSPECT_LOW_PV_POWER")
    if f["v_ac_rms"] < 8.0:
        return ThresholdResult(False, True, "SUSPECT_LOW_AC_OUTPUT")

    return ThresholdResult(False, False, "NORMAL")
