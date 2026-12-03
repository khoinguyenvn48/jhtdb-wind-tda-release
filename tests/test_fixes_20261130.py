"""Regression tests for the 2026-11-30 technical fixes (review G-01).

FIX-A: E2 test-time propensity uses the registered matching variables (TKE sensitivity crash).
FIX-B: LIVE-E2-003 gate counts matched pairs inside every training fold.
FIX-C: E3/E4 source out-of-fold scores refit topology preprocessing inside each fold.
FIX-D: crossed temporal split requires training windows to END before 2,400 s.
"""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import jhtdb_tda_pipeline as pipeline


def overlapping_raw(times=7197, dt=0.5, seed=7) -> pd.DataFrame:
    """Rows 1 and 6 with overlapping mean-u/TI so propensity matching finds pairs."""
    rng = np.random.default_rng(seed)
    t = np.arange(times, dtype=float) * dt
    frames = []
    for row in (1, 6):
        for column in range(1, 7):
            u = 8.0 + 0.6 * rng.standard_normal(times) + 0.3 * np.sin(2 * np.pi * t / 600.0 + column)
            v = 0.3 * rng.standard_normal(times)
            w = 0.2 * rng.standard_normal(times)
            frames.append(pd.DataFrame({
                "dataset": "nbl_windfarm", "sensor_id": f"ov_r{row}_c{column}", "row": row, "column": column,
                "offset_D": -1.0, "time": t, "u": u, "v": v, "w": w,
            }))
    return pd.concat(frames, ignore_index=True)


def fake_persistence(points: np.ndarray, coeff: int = 2):
    scale = float(np.std(points))
    return [np.array([[0.0, max(scale, 0.01)], [0.0, np.inf]]), np.array([[0.1 * scale, 0.6 * scale]])]


class FixTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw = overlapping_raw()
        cls.config = yaml.safe_load((ROOT / "config" / "protocol_v1.yaml").read_text())
        cls.config["models"]["primary"]["C"] = [0.1, 1.0]
        cls.config["statistics"]["permutation_replicates"] = 20
        cls.original = pipeline.persistence_diagrams
        pipeline.persistence_diagrams = fake_persistence
        cls.windows = pipeline.make_windows(cls.raw, 1, 6, -1.0, 120, 0.0, 0.5)
        cls.settings = pipeline.TopologySettings(tau=4, dimension=4)

    @classmethod
    def tearDownClass(cls):
        pipeline.persistence_diagrams = cls.original

    def test_fix_d_primary_split_unchanged_and_180s_train_ends_before_holdout(self):
        self.assertEqual(len(self.windows), 348)  # LIVE-E0-001: 29 windows x 12 sensors
        by_id = {w.window_id: w for w in self.windows}
        for fold in pipeline.crossed_splits(self.windows):
            self.assertEqual(len(fold["train_ids"]), 200)
            self.assertEqual(len(fold["test_ids"]), 18)
            self.assertTrue(all(by_id[i].start_s < 2400.0 for i in fold["train_ids"]))
        w180 = pipeline.make_windows(self.raw, 1, 6, -1.0, 180, 0.0, 0.5)
        by180 = {w.window_id: w for w in w180}
        for fold in pipeline.crossed_splits(w180):
            self.assertTrue(all(by180[i].end_s < 2400.0 for i in fold["train_ids"]))
            self.assertTrue(all(by180[i].start_s >= 2400.0 for i in fold["test_ids"]))

    def test_fix_a_tke_sensitivity_runs_when_training_matches_exist(self):
        with tempfile.TemporaryDirectory() as tmp:
            res = pipeline.run_e2_common_support(self.windows, self.config, Path(tmp), 0.5, self.settings,
                                                 matching_variables=("mean_u", "ti_u", "tke_proxy"))
        fitted = [r for r in res["matching_registry"] if r.get("status") == "FIT"]
        self.assertTrue(fitted, "synthetic overlap must produce at least one FIT fold to exercise FIX-A")
        self.assertEqual(res["matching_variables"], ["mean_u", "ti_u", "tke_proxy"])

    def test_fix_b_gate_uses_training_fold_pairs(self):
        strict = json.loads(json.dumps(self.config))
        strict["tasks"]["e2_common_support"]["minimum_pairs"] = 10_000
        with tempfile.TemporaryDirectory() as tmp:
            res = pipeline.run_e2_common_support(self.windows, strict, Path(tmp), 0.5, self.settings)
        self.assertEqual(res["status"], "NOT_ESTIMABLE")
        self.assertFalse(res["sample_size_pass"])
        self.assertIn("LIVE-E2-003", res["gate_rule"])
        loose = json.loads(json.dumps(self.config))
        loose["tasks"]["e2_common_support"]["minimum_pairs"] = 2
        loose["tasks"]["e2_common_support"]["maximum_absolute_smd"] = 100.0
        with tempfile.TemporaryDirectory() as tmp:
            res2 = pipeline.run_e2_common_support(self.windows, loose, Path(tmp), 0.5, self.settings)
        if res2["all_folds_fit"]:
            self.assertTrue(res2["sample_size_pass"])
            self.assertEqual(res2["status"], "ESTIMABLE" if res2["complete_test_pairs"] >= 2 else "NOT_ESTIMABLE")
        if res2["status"] == "ESTIMABLE":
            self.assertIn("h2_strong_support", res2)

    def test_fix_c_source_oof_refits_topology_per_fold(self):
        sizes = []
        original_fit = pipeline.TopologyExtractor.fit

        def spy(self_, windows):
            sizes.append(len(windows))
            return original_fit(self_, windows)

        pipeline.TopologyExtractor.fit = spy
        try:
            target = [replace(w, dataset="diurnal_windfarm", regime="synthetic_regime") for w in self.windows]
            with tempfile.TemporaryDirectory() as tmp:
                pipeline.run_e3_e4(self.windows, target, self.config, Path(tmp), 0.5, self.settings)
        finally:
            pipeline.TopologyExtractor.fit = original_fit
        n = len(self.windows)
        self.assertIn(n, sizes)  # final frozen source model still fit on all source windows
        self.assertTrue(any(s < n for s in sizes), "per-fold topology refits expected for source OOF")


class G2CrosscheckTests(unittest.TestCase):
    def test_fix_e_zero_length_intervals_ignored_real_ripser_gudhi(self):
        """FIX-E: real Ripser vs GUDHI on synthetic windows must agree once zero-length bars are dropped."""
        raw = overlapping_raw(times=7197)
        windows = pipeline.make_windows(raw, 1, 6, -1.0, 120, 0.0, 0.5)
        settings = pipeline.TopologySettings(tau=4, dimension=4)
        with tempfile.TemporaryDirectory() as tmp:
            res = pipeline.ph_crosscheck(windows, settings, 0.03, 1e-5, 20260827, Path(tmp) / "g2.csv")
            frame = pd.read_csv(Path(tmp) / "g2.csv")
        self.assertEqual(res["status"], "PASS", frame.to_string())
        self.assertLessEqual(res["maximum_observed_difference"], 1e-5)


class E4RegimeSupportTests(unittest.TestCase):
    def test_live_e4_004_insufficient_regime_excluded_not_stopping(self):
        """LIVE-E4-004: a regime below the minimum is NOT_ESTIMABLE and removed; other regimes are kept."""
        raw = overlapping_raw(times=7197)
        windows = pipeline.make_windows(raw, 1, 6, -1.0, 120, 0.0, 0.5)
        tagged = []
        for w in windows:
            regime = "big" if w.start_s < 2400 else "small"
            tagged.append(replace(w, regime=regime))
        kept, support = pipeline.regime_support(tagged, ["big", "small"], minimum=60)
        self.assertEqual(support["insufficient_regimes"], ["small"])   # 9 windows x 6 columns = 54 < 60 per class
        self.assertEqual(support["estimable_regimes"], ["big"])
        self.assertTrue(kept and all(w.regime == "big" for w in kept))
        self.assertEqual(support["counts_by_regime_and_class"]["big"], {"0": 120, "1": 120})
        self.assertEqual(support["minimum"], 60)
        kept_all, support_all = pipeline.regime_support(tagged, ["big", "small"], minimum=10)
        self.assertEqual(support_all["insufficient_regimes"], [])
        self.assertEqual(len(kept_all), len(tagged))


if __name__ == "__main__":
    unittest.main()
