#!/usr/bin/env python3
"""Deterministic stage runner for JHTDB-Wind TDA Protocol v1.0."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from jhtdb_tda_pipeline import regime_support  # noqa: E402  LIVE-E4-004
from jhtdb_tda_pipeline import (  # noqa: E402
    TopologySettings,
    cluster_bootstrap_delta,
    few_shot_recalibration,
    filter_diurnal_yaw,
    make_qc_figure,
    make_windows,
    ood_bootstrap_contrasts,
    ph_crosscheck,
    run_crossed_experiment,
    run_e2_common_support,
    run_e3_e4,
    run_e5_depth,
    run_e6_robustness,
    run_within_diurnal_transfer,
    validate_raw_cache,
    write_json,
)


def load_config(path: Path) -> dict[str, Any]:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def environment_manifest() -> dict[str, Any]:
    packages = ["numpy", "pandas", "scipy", "scikit-learn", "matplotlib", "seaborn", "PyYAML", "pyarrow", "ripser", "persim", "gudhi", "joblib"]
    versions = {}
    for package in packages:
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = "MISSING"
    for client in ("giverny", "givernylocal"):
        try:
            versions[client] = importlib.metadata.version(client)
        except importlib.metadata.PackageNotFoundError:
            pass
    return {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "python": sys.version, "platform": platform.platform(), "packages": versions,
        "cpu_count": os.cpu_count(),
    }


def settings_from_config(config: dict[str, Any]) -> TopologySettings:
    embedding = config["features"]["topology"]["embedding"]
    return TopologySettings(
        signal="u_fluctuation", tau=None, dimension=None, scaling="training_global",
        homology_dimensions=(0, 1), fallback_tau=int(embedding["fallback_tau"]),
        fallback_dimension=int(embedding["fallback_m"]),
        coeff=int(config["features"]["topology"]["coefficient_field"]),
    )


def require_file(path: Path, message: str) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"{message}: {path}")


def run_neutral(args: argparse.Namespace, config: dict[str, Any]) -> int:
    raw_path = Path(args.raw_dir) / "neutral_velocity.parquet"
    require_file(raw_path, "Retrieve the neutral cache first")
    raw = pd.read_parquet(raw_path)
    stage = Path(args.results_dir) / "neutral_core"
    stage.mkdir(parents=True, exist_ok=True)
    neutral_spec = config["datasets"]["neutral"]
    g1 = validate_raw_cache(raw, int(neutral_spec["expected_times"]))
    primary = raw[np.isclose(raw.offset_D, -1.0) & raw.row.isin([1, 6])]
    row_means = primary.groupby("row").u.mean().to_dict()
    wake_deficit = float(row_means.get(1, np.nan) - row_means.get(6, np.nan))
    g1["row1_minus_row6_mean_u"] = wake_deficit
    g1["wake_deficit_direction_plausible"] = bool(np.isfinite(wake_deficit) and wake_deficit > 0)
    if not g1["wake_deficit_direction_plausible"]:
        g1["status"] = "FAIL"
    write_json(stage / "G1_physics_qc.json", g1)
    make_qc_figure(raw, stage / "G1_row_qc.png")
    if g1["status"] != "PASS":
        write_json(stage / "neutral_gate.json", {"status": "STOP", "reason": "G1 failed", "G1": g1})
        return 1

    settings = settings_from_config(config)
    e1_windows = make_windows(raw, 1, 6, -1.0, window_seconds=120, overlap=0.0, sampling_dt_s=0.5)
    expected_windows = (
        2 * int(neutral_spec["columns"])
        * (int(neutral_spec["expected_times"]) // int(120 / float(config["physics"]["native_dt_s"])))
    )
    if len(e1_windows) != expected_windows:
        raise ValueError(f"E1 expected {expected_windows} windows, received {len(e1_windows)}")
    g2 = ph_crosscheck(
        e1_windows, settings, fraction=float(config["features"]["topology"]["crosscheck_fraction"]),
        tolerance=float(config["features"]["topology"]["crosscheck_tolerance"]),
        seed=20260827, output_path=stage / "G2_ripser_gudhi.csv",
    )
    write_json(stage / "G2_ph_numerics.json", g2)
    if g2["status"] != "PASS":
        write_json(stage / "neutral_gate.json", {"status": "STOP", "reason": "G2 failed", "G1": g1, "G2": g2})
        return 1

    model_kinds = ("logistic_l2",) if args.skip_secondary else ("logistic_l2", "rbf_svm", "random_forest")
    e1_predictions, e1_metrics = run_crossed_experiment(
        e1_windows, config, stage / "E1", "E1_neutral_row1_vs_row6", 0.5, settings, model_kinds=model_kinds,
    )
    h1 = cluster_bootstrap_delta(
        e1_predictions, "C+T", "C", int(config["statistics"]["bootstrap_replicates"]),
        seed=20260825, model="logistic_l2",
    )
    h1["practical_threshold"] = float(config["statistics"]["h1_practical_delta_ba"])
    h1["strong_support"] = bool(h1["observed_delta_ba"] >= h1["practical_threshold"] and h1["ci95"][0] > 0)
    write_json(stage / "E1" / "H1_incremental_value.json", h1)

    e2 = run_e2_common_support(e1_windows, config, stage / "E2", 0.5, settings)
    e2_tke = run_e2_common_support(
        e1_windows, config, stage / "E2" / "tke_sensitivity", 0.5, settings,
        matching_variables=("mean_u", "ti_u", "tke_proxy"),
    )

    e3_windows = make_windows(raw, 1, 4, -1.0, window_seconds=120, overlap=0.0, sampling_dt_s=0.5)
    if len(e3_windows) != expected_windows:
        raise ValueError(f"E3 expected {expected_windows} windows, received {len(e3_windows)}")
    _, e3_metrics = run_crossed_experiment(
        e3_windows, config, stage / "E3", "E3_neutral_row1_vs_row4", 0.5, settings,
        model_kinds=("logistic_l2",),
    )
    gate = {
        "status": "PROCEED", "meaning": "G1 and G2 passed; neutral E1-E3 completed. Diurnal extraction may begin.",
        "G1": g1, "G2": g2, "H1": h1,
        "H2_status": e2["status"], "H2_not_estimable_is_admissible": True,
        "H2_tke_sensitivity_status": e2_tke["status"],
        "E1_metrics_file": str(stage / "E1" / "E1_neutral_row1_vs_row6_metrics.json"),
        "E3_metrics_file": str(stage / "E3" / "E3_neutral_row1_vs_row4_metrics.json"),
        "depth_matched_transfer": [1, 4],
    }
    write_json(stage / "neutral_gate.json", gate)
    return 0


def run_diurnal(args: argparse.Namespace, config: dict[str, Any]) -> int:
    neutral_gate_path = Path(args.results_dir) / "neutral_core" / "neutral_gate.json"
    require_file(neutral_gate_path, "Neutral core must complete before diurnal analysis")
    neutral_gate = json.loads(neutral_gate_path.read_text(encoding="utf-8"))
    if neutral_gate.get("status") != "PROCEED":
        raise RuntimeError("Neutral gate does not permit diurnal extraction/analysis")
    raw_neutral_path = Path(args.raw_dir) / "neutral_velocity.parquet"
    raw_diurnal_path = Path(args.raw_dir) / "diurnal_velocity.parquet"
    yaw_path = Path(args.raw_dir) / "diurnal_yaw_label_validation.csv"
    for path in (raw_neutral_path, raw_diurnal_path, yaw_path):
        require_file(path, "Missing diurnal-stage input")
    neutral = pd.read_parquet(raw_neutral_path)
    diurnal = pd.read_parquet(raw_diurnal_path)
    stage = Path(args.results_dir) / "diurnal_zero_shot"
    stage.mkdir(parents=True, exist_ok=True)
    qc = validate_raw_cache(diurnal, int(config["datasets"]["diurnal"]["expected_times"]))
    write_json(stage / "diurnal_cache_qc.json", qc)
    if qc["status"] != "PASS":
        return 1
    regimes = config["diurnal_regimes"]
    source = make_windows(neutral, 1, 4, -1.0, 120, 0.0, 0.5)
    target_all = make_windows(diurnal, 1, 4, -1.0, 120, 0.0, 0.5, regimes=regimes)
    target = filter_diurnal_yaw(target_all, yaw_path, threshold=10)
    minimum = int(config["tasks"]["e4_diurnal_transfer_target"]["minimum_windows_per_class_per_regime"])
    required_regimes = set(regimes)
    target, support = regime_support(target, sorted(required_regimes), minimum)  # LIVE-E4-004
    support = {"yaw_threshold_deg": 10, **support}
    write_json(stage / "E4_target_support.json", support)
    if not support["estimable_regimes"]:
        write_json(stage / "diurnal_gate.json", {"status": "STOP", "reason": "No regime has sufficient yaw-aligned windows", **support})
        return 1
    settings = settings_from_config(config)
    result = run_e3_e4(source, target, config, stage, 0.5, settings)
    predictions = pd.read_csv(stage / "E4_zero_shot_predictions.csv")
    replicates = int(config["statistics"]["bootstrap_replicates"])
    result["bootstrap_30min"] = ood_bootstrap_contrasts(predictions, result["source_grouped_oof"], replicates, 20260825, "macroblock_30m")
    result["bootstrap_60min_sensitivity"] = ood_bootstrap_contrasts(predictions, result["source_grouped_oof"], replicates, 20260835, "macroblock_60m")
    threshold = float(config["statistics"]["h3_practical_ood_advantage"])
    h3_rows = []
    for regime, contrasts in result["bootstrap_30min"].items():
        for feature, contrast in contrasts.items():
            h3_rows.append({
                "regime": regime, "feature_set": feature,
                "advantage": contrast["observed_classical_loss_minus_feature_loss"],
                "ci95_low": contrast["ci95"][0], "ci95_high": contrast["ci95"][1],
                "practical_threshold": threshold,
                "practical_support": contrast["observed_classical_loss_minus_feature_loss"] >= threshold,
            })
    pd.DataFrame(h3_rows).to_csv(stage / "H3_transfer_robustness.csv", index=False)
    result["H3"] = h3_rows
    few_shot_predictions, few_shot_registry = few_shot_recalibration(
        predictions,
        fraction=float(config["secondary_ood"]["few_shot_recalibration_fraction"]),
        seed=20260828,
    )
    few_shot_predictions.to_csv(stage / "few_shot_recalibration_predictions.csv", index=False)
    write_json(stage / "few_shot_recalibration_metrics.json", few_shot_registry)
    result["few_shot_recalibration"] = few_shot_registry
    result["within_diurnal"] = run_within_diurnal_transfer(
        target, config, stage / "within_diurnal", 0.5, settings,
    )

    yaw_sensitivity = {}
    for threshold_sensitivity in (5, 15):
        target_sensitivity = filter_diurnal_yaw(target_all, yaw_path, threshold=threshold_sensitivity)
        target_sensitivity, support_s = regime_support(target_sensitivity, sorted(required_regimes), minimum)  # LIVE-E4-004
        if not support_s["estimable_regimes"]:
            yaw_sensitivity[str(threshold_sensitivity)] = {"status": "NOT_ESTIMABLE", **support_s}
        else:
            sensitivity_result = run_e3_e4(
                source, target_sensitivity, config, stage / "yaw_sensitivity" / f"{threshold_sensitivity}deg",
                0.5, settings,
            )
            yaw_sensitivity[str(threshold_sensitivity)] = {
                "status": "COMPLETED", **support_s,
                "target_by_regime": sensitivity_result["target_by_regime"],
            }
    result["yaw_threshold_sensitivity"] = yaw_sensitivity
    write_json(stage / "yaw_threshold_sensitivity.json", yaw_sensitivity)
    write_json(stage / "E3_E4_zero_shot_metrics.json", result)
    write_json(stage / "diurnal_gate.json", {
        "status": "PROCEED", "meaning": "Depth-matched zero-shot E4 completed; proceed to registered E5-E6.",
        "negative_outcomes_admissible": True, "target_support": support,
    })
    return 0


def results_summary(results_dir: Path) -> str:
    e1 = json.loads((results_dir / "neutral_core" / "E1" / "E1_neutral_row1_vs_row6_metrics.json").read_text())
    e2 = json.loads((results_dir / "neutral_core" / "E2" / "E2_common_support.json").read_text())
    e4 = json.loads((results_dir / "diurnal_zero_shot" / "E3_E4_zero_shot_metrics.json").read_text())
    lines = [
        "# Automatically generated results synopsis", "",
        "This file reports the frozen analyses without selecting claims from robustness outcomes.", "",
        "## E1 neutral crossed holdout", "",
        "| Feature set | Balanced accuracy | ROC-AUC | Brier | ECE |", "|---|---:|---:|---:|---:|",
    ]
    for feature in ("C", "T", "C+T"):
        metric = e1["models"]["logistic_l2"][feature]
        lines.append(f"| {feature} | {metric['balanced_accuracy']:.3f} | {metric['roc_auc']:.3f} | {metric['brier']:.3f} | {metric['ece']:.3f} |")
    lines += ["", "## E2 common support", "", f"Status: **{e2['status']}**", "", "## E4 depth-matched zero-shot transfer", ""]
    lines += ["| Feature set | Regime | Balanced accuracy | ROC-AUC | OOD loss |", "|---|---|---:|---:|---:|"]
    for feature in ("C", "T", "C+T"):
        for regime, metric in e4["target_by_regime"][feature].items():
            lines.append(f"| {feature} | {regime} | {metric['balanced_accuracy']:.3f} | {metric['roc_auc']:.3f} | {metric['ood_loss_ba']:.3f} |")
    lines += ["", "All negative and null results remain in the record. Window counts are not interpreted as independent physical experiments.", ""]
    return "\n".join(lines)


def run_robustness(args: argparse.Namespace, config: dict[str, Any]) -> int:
    diurnal_gate_path = Path(args.results_dir) / "diurnal_zero_shot" / "diurnal_gate.json"
    require_file(diurnal_gate_path, "E4 must complete before E5-E6")
    if json.loads(diurnal_gate_path.read_text()).get("status") != "PROCEED":
        raise RuntimeError("Diurnal gate does not permit E5-E6")
    neutral_path = Path(args.raw_dir) / "neutral_velocity.parquet"
    require_file(neutral_path, "Neutral raw cache missing")
    neutral = pd.read_parquet(neutral_path)
    stage = Path(args.results_dir) / "robustness"
    stage.mkdir(parents=True, exist_ok=True)
    settings = settings_from_config(config)
    depth_windows = []
    for downstream in (2, 4, 6, 8, 10):
        pair = make_windows(neutral, 1, downstream, -1.0, 120, 0.0, 0.5)
        if downstream == 2:
            depth_windows.extend([w for w in pair if w.row == 1])
        depth_windows.extend([w for w in pair if w.row == downstream])
    run_e5_depth(depth_windows, config, stage / "E5", settings)
    run_e6_robustness(neutral, config, stage / "E6", settings)
    summary = results_summary(Path(args.results_dir))
    manuscript_path = ROOT / "manuscript" / "AUTO_RESULTS_SUMMARY.md"
    manuscript_path.write_text(summary, encoding="utf-8")
    write_json(stage / "final_execution_status.json", {
        "status": "COMPLETED", "experiments": ["E0", "E1", "E2", "E3", "E4", "E5", "E6"],
        "negative_results_retained": True, "unregistered_feature_mining": False,
    })
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("neutral", "diurnal", "robustness"))
    parser.add_argument("--config", default=str(ROOT / "config" / "protocol_v1.yaml"))
    parser.add_argument("--raw-dir", default=str(ROOT / "data" / "raw"))
    parser.add_argument("--results-dir", default=str(ROOT / "results"))
    parser.add_argument("--skip-secondary", action="store_true", help="Diagnostic only. Full protocol includes SVM and RF checks.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config = load_config(Path(args.config))
    results_dir = Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    write_json(results_dir / "environment_manifest.json", environment_manifest())
    write_json(results_dir / "frozen_protocol_snapshot.json", config)
    if args.stage == "neutral":
        return run_neutral(args, config)
    if args.stage == "diurnal":
        return run_diurnal(args, config)
    return run_robustness(args, config)


if __name__ == "__main__":
    raise SystemExit(main())
