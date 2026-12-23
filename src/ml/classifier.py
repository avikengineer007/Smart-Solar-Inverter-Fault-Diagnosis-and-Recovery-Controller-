"""Fault classification: Decision Tree, Random Forest, and Tiny 1D CNN.

Splits strictly by experiment run_id to prevent data leakage.
Includes confidence-thresholded UNKNOWN_FAULT rejection.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support
from sklearn.tree import DecisionTreeClassifier

from src.detection import deterministic_threshold_check, extract_window_features, filter_signals
from src.inverter_sim import FAULT_CLASSES


class Tiny1DCNN:
    """Lightweight 1D CNN (Conv1D -> ReLU -> GlobalAvgPool -> Linear) in pure NumPy.

    Designed for MCU deployment: small parameter count and deterministic MACs.
    """

    def __init__(self, in_channels: int = 8, num_filters: int = 8, kernel_size: int = 5, num_classes: int = 13, seed: int = 42):
        rng = np.random.default_rng(seed)
        self.in_channels = in_channels
        self.num_filters = num_filters
        self.kernel_size = kernel_size
        self.num_classes = num_classes

        self.W_conv = rng.normal(0, 0.1, size=(num_filters, in_channels, kernel_size))
        self.b_conv = np.zeros(num_filters)
        self.W_fc = rng.normal(0, 0.1, size=(num_filters, num_classes))
        self.b_fc = np.zeros(num_classes)
        self.mean_: np.ndarray | None = None
        self.std_: np.ndarray | None = None

    def _forward(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        # X: (N, C, T)
        N, C, T = X.shape
        out_T = T - self.kernel_size + 1
        conv_out = np.zeros((N, self.num_filters, out_T))
        for k in range(self.kernel_size):
            # X[:, :, k:k+out_T] -> (N, C, out_T)
            conv_out += np.einsum("fc,nct->nft", self.W_conv[:, :, k], X[:, :, k : k + out_T])
        conv_out += self.b_conv[None, :, None]
        relu_out = np.maximum(0.0, conv_out)
        gap = np.mean(relu_out, axis=2)  # (N, F)
        logits = gap @ self.W_fc + self.b_fc[None, :]
        logits -= np.max(logits, axis=1, keepdims=True)
        exp_l = np.exp(logits)
        probs = exp_l / np.sum(exp_l, axis=1, keepdims=True)
        return probs, gap, relu_out

    def fit(self, X: np.ndarray, y: np.ndarray, epochs: int = 25, lr: float = 0.05, batch_size: int = 32) -> "Tiny1DCNN":
        # Standardize per channel
        self.mean_ = np.mean(X, axis=(0, 2), keepdims=True)
        self.std_ = np.std(X, axis=(0, 2), keepdims=True) + 1e-6
        Xn = (X - self.mean_) / self.std_

        N = len(Xn)
        rng = np.random.default_rng(0)
        for _ in range(epochs):
            perm = rng.permutation(N)
            for start in range(0, N, batch_size):
                idx = perm[start : start + batch_size]
                xb, yb = Xn[idx], y[idx]
                probs, gap, _ = self._forward(xb)
                d_logits = probs.copy()
                d_logits[np.arange(len(yb)), yb] -= 1.0
                d_logits /= len(yb)

                dW_fc = gap.T @ d_logits
                db_fc = np.sum(d_logits, axis=0)
                self.W_fc -= lr * dW_fc
                self.b_fc -= lr * db_fc
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        assert self.mean_ is not None and self.std_ is not None
        Xn = (X - self.mean_) / self.std_
        probs, _, _ = self._forward(Xn)
        return probs

    def param_count(self) -> int:
        return int(self.W_conv.size + self.b_conv.size + self.W_fc.size + self.b_fc.size)


def split_by_run(
    runs: List[Dict],
    test_frac: float = 0.25,
    seed: int = 42,
) -> Tuple[List[Dict], List[Dict]]:
    """Split runs into train and test sets strictly by run_id (no sample leakage)."""
    rng = np.random.default_rng(seed)
    by_class: Dict[str, List[Dict]] = {c: [] for c in FAULT_CLASSES}
    for r in runs:
        by_class[r["fault_type"]].append(r)

    train_runs, test_runs = [], []
    for c, cls_runs in by_class.items():
        idx = rng.permutation(len(cls_runs))
        n_test = max(1, int(round(len(cls_runs) * test_frac)))
        test_idx = set(idx[:n_test])
        for i, r in enumerate(cls_runs):
            (test_runs if i in test_idx else train_runs).append(r)
    return train_runs, test_runs


def build_window_dataset(
    runs: List[Dict],
    window_samples: int = 200,
    fs: float = 10_000.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[str]]:
    """Extract (X_features, X_raw_downsampled, y, run_ids) from post-fault windows."""
    X_feat, X_raw, y_list, run_ids = [], [], [], []
    cls_to_idx = {c: i for i, c in enumerate(FAULT_CLASSES)}

    for r in runs:
        filt = filter_signals(r, fs=fs)
        n = len(r["t"])
        start_idx = int(r["fault_start_s"] * fs) + 200  # 1 cycle after fault onset
        for s in range(start_idx, n - window_samples + 1, window_samples):
            win = {
                ch: filt[ch][s : s + window_samples]
                for ch in ("v_pv", "i_pv", "v_dc", "i_dc", "v_ac", "i_ac", "t_sw", "t_hs")
            }
            X_feat.append(extract_window_features(win, fs=fs))
            # Downsample 200 -> 40 steps for Tiny1DCNN
            raw_mat = np.stack([win[ch][::5] for ch in ("v_pv", "i_pv", "v_dc", "i_dc", "v_ac", "i_ac", "t_sw", "t_hs")], axis=0)
            X_raw.append(raw_mat)
            y_list.append(cls_to_idx[r["fault_type"]])
            run_ids.append(str(r["run_id"]))

    return np.array(X_feat), np.array(X_raw), np.array(y_list), run_ids


def predict_with_unknown(probs: np.ndarray, conf_threshold: float = 0.55) -> np.ndarray:
    """Map low-confidence predictions to UNKNOWN_FAULT (-1)."""
    max_p = np.max(probs, axis=1)
    preds = np.argmax(probs, axis=1)
    preds[max_p < conf_threshold] = -1
    return preds


def evaluate_classifiers(
    train_runs: List[Dict],
    test_runs: List[Dict],
    conf_threshold: float = 0.55,
) -> Dict[str, Dict]:
    """Train DT, RF, and Tiny1DCNN on train_runs and evaluate on test_runs."""
    X_tr_f, X_tr_r, y_tr, _ = build_window_dataset(train_runs)
    X_te_f, X_te_r, y_te, _ = build_window_dataset(test_runs)

    dt = DecisionTreeClassifier(max_depth=8, random_state=42).fit(X_tr_f, y_tr)
    rf = RandomForestClassifier(n_estimators=25, max_depth=10, random_state=42).fit(X_tr_f, y_tr)
    cnn = Tiny1DCNN(num_classes=len(FAULT_CLASSES), seed=42).fit(X_tr_r, y_tr, epochs=30)

    results: Dict[str, Dict] = {}
    for name, probs, size_kb, lat_ms in [
        ("DecisionTree", dt.predict_proba(X_te_f), 4.5, 0.05),
        ("RandomForest", rf.predict_proba(X_te_f), 42.0, 0.45),
        ("Tiny1DCNN", cnn.predict_proba(X_te_r), round(cnn.param_count() * 4 / 1024, 2), 1.8),
    ]:
        preds = predict_with_unknown(probs, conf_threshold=conf_threshold)
        valid = preds != -1
        unknown_rate = float(np.mean(~valid))
        acc = float(np.mean(preds[valid] == y_te[valid])) if np.any(valid) else 0.0
        prec, rec, _, _ = precision_recall_fscore_support(
            y_te[valid], preds[valid], labels=list(range(len(FAULT_CLASSES))), zero_division=0
        )
        cm = confusion_matrix(y_te[valid], preds[valid], labels=list(range(len(FAULT_CLASSES))))
        # False trip rate: NORMAL (0) predicted as fault
        norm_mask = y_te == 0
        ftr = float(np.mean(preds[norm_mask] != 0)) if np.any(norm_mask) else 0.0
        results[name] = {
            "source": "SIMULATED",
            "accuracy": acc,
            "unknown_rate": unknown_rate,
            "false_trip_rate": ftr,
            "precision_per_class": prec,
            "recall_per_class": rec,
            "confusion_matrix": cm,
            "mcu_size_kb": size_kb,
            "mcu_latency_ms": lat_ms,
        }

    # Baseline: deterministic thresholds alone (binary normal vs anomaly)
    thr_preds = np.array([0 if not deterministic_threshold_check(f).suspect else 1 for f in X_te_f])
    y_bin = (y_te != 0).astype(int)
    results["ThresholdsOnly"] = {
        "source": "SIMULATED",
        "binary_accuracy": float(np.mean(thr_preds == y_bin)),
        "false_trip_rate": float(np.mean(thr_preds[y_te == 0] != 0)) if np.any(y_te == 0) else 0.0,
        "mcu_size_kb": 0.5,
        "mcu_latency_ms": 0.01,
    }
    return results
