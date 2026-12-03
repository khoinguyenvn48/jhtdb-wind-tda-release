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
sys.path.insert(0, str(ROOT / "scripts"))

import jhtdb_tda_pipeline as pipeline
import query_jhtdb as retrieval


def synthetic_raw(rows=(1, 6), columns=6, times=7200, dt=0.5) -> pd.DataFrame:
    records = []
    t = np.arange(times, dtype=float) * dt
    for row in rows:
        for column in range(1, columns + 1):
            base = 9.0 if row == 1 else 6.8
            amplitude = 0.4 if row == 1 else 0.9
            u = base + amplitude * np.sin(2 * np.pi * t / 24.0 + column * 0.1)
            v = 0.25 * np.cos(2 * np.pi * t / 31.0 + row * 0.05)
            w = 0.12 * np.sin(2 * np.pi * t / 11.0 + column * 0.2)
            sensor_id = f"synthetic_r{row}_c{column}_om1p0"
            frame = pd.DataFrame({
                "dataset": "nbl_windfarm", "sensor_id": sensor_id, "row": row,
                "column": column, "offset_D": -1.0, "time": t, "u": u, "v": v, "w": w,
            })
            records.append(frame)
    return pd.concat(records, ignore_index=True)


def fake_persistence(points: np.ndarray, coeff: int = 2):
    scale = float(np.std(points))
    h0 = np.array([[0.0, max(scale, 0.01)], [0.0, np.inf]])
    h1 = np.array([[0.1 * scale, 0.6 * scale]]) if scale > 0 else np.empty((0, 2))
    return [h0, h1]


class PipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw = synthetic_raw()
        cls.config = yaml.safe_load((ROOT / "config" / "protocol_v1.yaml").read_text())
        cls.config["models"]["primary"]["C"] = [0.1, 1.0]

    def test_exact_primary_windows_and_crossed_splits(self):
        windows = pipeline.make_windows(self.raw, 1, 6, -1.0, 120, 0.0, 0.5)
        self.assertEqual(len(windows), 360)
        splits = pipeline.crossed_splits(windows)
        self.assertEqual(len(splits), 6)
        by_id = {w.window_id: w for w in windows}
        for fold in splits:
            self.assertEqual(len(fold["train_ids"]), 200)
            self.assertEqual(len(fold["test_ids"]), 20)
            self.assertTrue(all(by_id[i].column != fold["held_column"] and by_id[i].start_s < 2400 for i in fold["train_ids"]))
            self.assertTrue(all(by_id[i].column == fold["held_column"] and by_id[i].start_s >= 2400 for i in fold["test_ids"]))

    def test_classical_registry_contains_matching_variables(self):
        windows = pipeline.make_windows(self.raw, 1, 6, -1.0, 120, 0.0, 0.5)[:4]
        features = pipeline.classical_features(windows, 0.5)
        self.assertIn("mean_u", features)
        self.assertIn("ti_u", features)
        self.assertIn("tke_proxy", features)
        self.assertIn("reynolds_uv", features)
        self.assertTrue(np.isfinite(features.to_numpy()).all())

    def test_temporal_chunks_join_without_gaps(self):
        sensors = pd.DataFrame([
            {"dataset": "nbl_windfarm", "sensor_id": "a", "row": 1, "column": 1,
             "offset_D": -1.0, "x": 0.0, "y": 0.0, "z": 90.0, "label_primary": 0},
            {"dataset": "nbl_windfarm", "sensor_id": "b", "row": 6, "column": 1,
             "offset_D": -1.0, "x": 1.0, "y": 0.0, "z": 90.0, "label_primary": 1},
        ])
        calls = []

        def fake_get_data(cube, variable, start, temporal, spatial, mode, points,
                          option, return_times, verbose):
            times = np.arange(start, option[0] + 0.25, option[1])
            calls.append((start, option[0], len(times)))
            values = np.zeros((len(times), len(points), 3), dtype=np.float32)
            values[:, :, 0] = times[:, None]
            return values, times

        frame, manifest = retrieval.query_dataset(
            object(), fake_get_data, sensors, last_time=3.5, expected_times=8, chunk_samples=3,
        )
        self.assertEqual(calls, [(0.0, 1.0, 3), (1.5, 2.5, 3), (3.0, 3.5, 2)])
        self.assertEqual(manifest["array_shape"], [8, 2, 3])
        self.assertEqual(manifest["temporal_chunk_samples"], 3)
        for _, part in frame.groupby("sensor_id"):
            self.assertTrue(np.allclose(part.sort_values("time")["time"], np.arange(8) * 0.5))

    def test_topology_and_crossed_model_path(self):
        original = pipeline.persistence_diagrams
        pipeline.persistence_diagrams = fake_persistence
        try:
            windows = pipeline.make_windows(self.raw, 1, 6, -1.0, 120, 0.0, 0.5)
            settings = pipeline.TopologySettings(tau=4, dimension=4)
            with tempfile.TemporaryDirectory() as temporary:
                out = Path(temporary)
                predictions, metrics = pipeline.run_crossed_experiment(
                    windows, self.config, out, "synthetic_E1", 0.5, settings,
                    model_kinds=("logistic_l2",),
                )
                self.assertEqual(len(predictions), 360)
                self.assertEqual(set(predictions.feature_set), {"C", "T", "C+T"})
                self.assertEqual(set(metrics["models"]["logistic_l2"]), {"C", "T", "C+T"})
                manifest = json.loads((out / "synthetic_E1_split_manifest.json").read_text())
                self.assertTrue(manifest["frozen_before_model_fit"])
        finally:
            pipeline.persistence_diagrams = original

    def test_h2_non_estimable_and_zero_shot_paths(self):
        original = pipeline.persistence_diagrams
        pipeline.persistence_diagrams = fake_persistence
        try:
            windows = pipeline.make_windows(self.raw, 1, 6, -1.0, 120, 0.0, 0.5)
            settings = pipeline.TopologySettings(tau=4, dimension=4)
            local_config = json.loads(json.dumps(self.config))
            local_config["statistics"]["permutation_replicates"] = 20
            with tempfile.TemporaryDirectory() as temporary:
                out = Path(temporary)
                e2 = pipeline.run_e2_common_support(windows, local_config, out / "E2", 0.5, settings)
                self.assertIn(e2["status"], {"ESTIMABLE", "NOT_ESTIMABLE"})
                target = [replace(window, dataset="diurnal_windfarm", regime="synthetic_regime") for window in windows]
                e4 = pipeline.run_e3_e4(windows, target, local_config, out / "E4", 0.5, settings)
                self.assertTrue(e4["depth_matched"])
                self.assertTrue(e4["zero_shot"])
                self.assertEqual(set(e4["target_by_regime"]), {"C", "T", "C+T"})
                e4_predictions = pd.read_csv(out / "E4" / "E4_zero_shot_predictions.csv")
                recalibrated, registry = pipeline.few_shot_recalibration(e4_predictions, fraction=0.10)
                self.assertFalse(recalibrated.empty)
                self.assertTrue(registry)

                within_windows = []
                for window in windows:
                    if window.start_s < 1200:
                        regime = "afternoon_convective"
                    elif window.start_s < 2400:
                        regime = "stable_night"
                    else:
                        regime = "post_transition_convective"
                    within_windows.append(replace(window, dataset="diurnal_windfarm", regime=regime))
                within = pipeline.run_within_diurnal_transfer(
                    within_windows, local_config, out / "within", 0.5, settings,
                )
                self.assertEqual(set(within["directions"]), {"convective_to_stable", "stable_to_convective"})
        finally:
            pipeline.persistence_diagrams = original


if __name__ == "__main__":
    unittest.main()
