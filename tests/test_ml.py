"""Tests for Stage 4: ML Classification & Run-Based Evaluation."""

from src.inverter_sim import generate_dataset
from src.ml import evaluate_classifiers, split_by_run


def test_run_split_has_no_leakage():
    runs = generate_dataset(runs_per_class=4, duration_s=0.2, fault_start_s=0.06, seed=1)
    tr, te = split_by_run(runs, test_frac=0.25, seed=1)
    tr_ids = {r["run_id"] for r in tr}
    te_ids = {r["run_id"] for r in te}
    assert tr_ids.isdisjoint(te_ids)


def test_evaluate_classifiers_reports_all_models():
    runs = generate_dataset(runs_per_class=6, duration_s=0.2, fault_start_s=0.06, seed=2)
    tr, te = split_by_run(runs, test_frac=0.33, seed=2)
    res = evaluate_classifiers(tr, te, conf_threshold=0.4)
    for model_name in ("DecisionTree", "RandomForest", "Tiny1DCNN", "ThresholdsOnly"):
        assert model_name in res
        assert res[model_name]["source"] == "SIMULATED"
    assert res["RandomForest"]["accuracy"] > 0.70
