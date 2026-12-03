#!/usr/bin/env python3
"""Retrieve the frozen JHTDB-Wind slices after, and only after, E0 passes."""

from __future__ import annotations

import argparse
import hashlib
import importlib
import importlib.metadata
import json
import os
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml


PUBLIC_TEST_TOKEN = "edu.jhu.pha.turbulence.testing-201406"
DEFAULT_TEMPORAL_CHUNK_SAMPLES = 3600


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def load_client() -> tuple[str, str, Any, Any]:
    layouts = (
        ("givernylocal", "givernylocal.turbulence_dataset", "givernylocal.turbulence_toolkit"),
        ("giverny", "giverny.turbulence_dataset", "giverny.turbulence_toolkit"),
    )
    errors = []
    for distribution, dataset_module, toolkit_module in layouts:
        try:
            dm = importlib.import_module(dataset_module)
            tm = importlib.import_module(toolkit_module)
            version = importlib.metadata.version(distribution)
            return distribution, version, dm.turb_dataset, tm.getData
        except Exception as exc:
            errors.append(f"{distribution}: {type(exc).__name__}: {exc}")
    raise RuntimeError("No Giverny client could be loaded. " + " | ".join(errors))


def make_cube(factory: Any, dataset: str, cache_dir: Path, token: str) -> Any:
    output = cache_dir / dataset
    output.mkdir(parents=True, exist_ok=True)
    try:
        return factory(dataset_title=dataset, output_path=str(output), auth_token=token)
    except TypeError:
        return factory(dataset, str(output), token)


def stack_result(result: Any, n_points: int) -> tuple[np.ndarray, np.ndarray | None]:
    times = None
    data = result
    if isinstance(result, tuple) and len(result) == 2:
        data, times = result
    if isinstance(data, list):
        arr = np.stack([np.asarray(x.to_numpy() if hasattr(x, "to_numpy") else x) for x in data])
    else:
        arr = np.asarray(data.to_numpy() if hasattr(data, "to_numpy") else data)
        if arr.ndim == 2 and arr.shape[0] == n_points:
            arr = arr[None, :, :]
    if arr.ndim != 3 or arr.shape[1] != n_points or arr.shape[2] < 3:
        raise ValueError(f"Unexpected velocity result shape: {arr.shape}")
    return arr[:, :, :3].astype(np.float32, copy=False), None if times is None else np.asarray(times, dtype=float)


def require_e0_pass(e0_dir: Path) -> dict[str, Any]:
    report_path = e0_dir / "e0_gate_report.json"
    if not report_path.is_file():
        raise FileNotFoundError(f"Missing {report_path}")
    report = json.loads(report_path.read_text(encoding="utf-8"))
    if report.get("mode") != "full-e0":
        raise RuntimeError("Only a full-e0 live report can authorize extraction")
    if report.get("gate_status") != "PASS":
        raise RuntimeError(f"E0 gate is {report.get('gate_status')!r}; extraction is prohibited until PASS")
    required = {
        "client_version", "neutral_60s_smoke", "nbl_windfarm_endpoint",
        "diurnal_windfarm_endpoint", "coordinate_force_centroids", "diurnal_yaw_label",
    }
    passed = {c.get("name") for c in report.get("checks", []) if c.get("status") == "PASS"}
    missing = sorted(required - passed)
    if missing:
        raise RuntimeError(f"E0 report says PASS but lacks required passing checks: {missing}")
    evidence_map = {
        "neutral_60s_smoke": "neutral_smoke_velocity.csv",
        "coordinate_force_centroids": "coordinate_force_validation.csv",
        "diurnal_yaw_label": "diurnal_yaw_label_validation.csv",
    }
    by_name = {c.get("name"): c for c in report.get("checks", [])}
    for check_name, filename in evidence_map.items():
        record = by_name[check_name].get("evidence", {})
        if record.get("csv") != filename:
            raise RuntimeError(f"E0 {check_name}: inconsistent evidence filename")
        f = e0_dir / filename
        if not f.is_file() or not f.stat().st_size:
            raise RuntimeError(f"E0 {check_name}: missing/empty evidence file {filename}")
        if record.get("sha256") != sha256(f):
            raise RuntimeError(f"E0 {check_name}: SHA256 mismatch for {filename}")
    return report


def neutral_sensors(D: float, z: float, y_values: list[float]) -> pd.DataFrame:
    rows = []
    for row in (1, 6):
        turbine_x = 12348.0 + 882.0 * (row - 1)
        for offset_D in (-0.5, -1.0, -2.0):
            for column, y in enumerate(y_values, start=1):
                rows.append({
                    "dataset": "nbl_windfarm", "row": row, "column": column,
                    "offset_D": offset_D, "x": turbine_x + offset_D * D, "y": y, "z": z,
                })
    for row in (2, 4, 8, 10):
        turbine_x = 12348.0 + 882.0 * (row - 1)
        for column, y in enumerate(y_values, start=1):
            rows.append({
                "dataset": "nbl_windfarm", "row": row, "column": column,
                "offset_D": -1.0, "x": turbine_x - D, "y": y, "z": z,
            })
    frame = pd.DataFrame(rows)
    frame["sensor_id"] = frame.apply(
        lambda r: f"nbl_r{int(r.row)}_c{int(r.column)}_o{str(r.offset_D).replace('-', 'm').replace('.', 'p')}", axis=1
    )
    frame["label_primary"] = np.where(frame.row == 1, 0, np.where(frame.row == 6, 1, np.nan))
    frame["label_transfer"] = np.where(frame.row == 1, 0, np.where(frame.row == 4, 1, np.nan))
    return frame


def diurnal_sensors(D: float, z: float, y_values: list[float]) -> pd.DataFrame:
    rows = []
    for row in (1, 4):
        turbine_x = 7717.5 + 882.0 * (row - 1)
        for column, y in enumerate(y_values, start=1):
            rows.append({
                "dataset": "diurnal_windfarm", "row": row, "column": column,
                "offset_D": -1.0, "x": turbine_x - D, "y": y, "z": z,
                "label_transfer": 0 if row == 1 else 1,
            })
    frame = pd.DataFrame(rows)
    frame["sensor_id"] = frame.apply(lambda r: f"diurnal_r{int(r.row)}_c{int(r.column)}_om1p0", axis=1)
    return frame


def to_long(arr: np.ndarray, times: np.ndarray, sensors: pd.DataFrame) -> pd.DataFrame:
    n_times, n_sensors, _ = arr.shape
    if n_sensors != len(sensors):
        raise ValueError("Sensor metadata length does not match returned array")
    meta = sensors.loc[sensors.index.repeat(n_times)].reset_index(drop=True)
    meta["time"] = np.tile(times, n_sensors)
    sensor_major = arr.transpose(1, 0, 2).reshape(n_sensors * n_times, 3)
    meta[["u", "v", "w"]] = sensor_major
    ordered = ["dataset", "sensor_id", "row", "column", "offset_D", "x", "y", "z", "time", "u", "v", "w"]
    ordered += [c for c in ("label_primary", "label_transfer") if c in meta.columns]
    return meta[ordered]


def query_dataset(cube: Any, get_data: Any, sensors: pd.DataFrame, last_time: float,
                  expected_times: int, chunk_samples: int) -> tuple[pd.DataFrame, dict[str, Any]]:
    if expected_times < 1 or not np.isclose((expected_times - 1) * 0.5, last_time, rtol=0.0, atol=1e-6):
        raise ValueError("Frozen endpoint and expected-times count disagree")
    points = sensors[["x", "y", "z"]].to_numpy(dtype=np.float64)
    arrays = []
    time_parts = []
    for start_index in range(0, expected_times, chunk_samples):
        stop_index = min(start_index + chunk_samples, expected_times)
        expected = np.arange(start_index, stop_index, dtype=float) * 0.5
        raw = get_data(
            cube, "velocity", float(expected[0]), "none", "lag8", "field", points,
            option=[float(expected[-1]), 0.5], return_times=True, verbose=False,
        )
        chunk, chunk_times = stack_result(raw, len(points))
        if chunk.shape != (len(expected), len(points), 3):
            raise ValueError(f"Chunk {start_index}:{stop_index} returned shape {chunk.shape}")
        if chunk_times is None:
            raise ValueError(f"Chunk {start_index}:{stop_index} returned no time vector")
        if len(chunk_times) != len(expected) or not np.allclose(chunk_times, expected, rtol=0.0, atol=1e-6):
            raise ValueError(f"Chunk {start_index}:{stop_index} returned an unexpected time vector")
        arrays.append(chunk)
        time_parts.append(chunk_times)
    arr = np.concatenate(arrays, axis=0)
    times = np.concatenate(time_parts)
    if arr.shape != (expected_times, len(points), 3):
        raise ValueError(f"Expected {(expected_times, len(points), 3)}, received {arr.shape}")
    if len(times) != expected_times or not np.allclose(times, np.arange(expected_times) * 0.5, rtol=0.0, atol=1e-6):
        raise ValueError("Returned time vector differs from the frozen native 0.5 s vector")
    if not np.isfinite(arr).all() or np.isclose(arr, -999.9).any():
        raise ValueError("Invalid or sentinel velocity values detected")
    return to_long(arr, times, sensors), {
        "array_shape": list(arr.shape), "dtype": str(arr.dtype), "first_time": float(times[0]),
        "last_time": float(times[-1]), "sensor_count": len(points),
        "temporal_chunk_samples": chunk_samples,
    }


def write_parquet(frame: pd.DataFrame, path: Path) -> dict[str, Any]:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(path, index=False, compression="zstd")
    return {"path": str(path), "rows": len(frame), "bytes": path.stat().st_size, "sha256": sha256(path)}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default="config/protocol_v1.yaml")
    p.add_argument("--e0-dir", required=True)
    p.add_argument("--output-dir", default="data/raw")
    p.add_argument("--dataset", choices=("neutral", "diurnal"), default="neutral")
    p.add_argument("--neutral-gate", help="Required for diurnal retrieval; path to neutral_core/neutral_gate.json")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    config = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    e0_dir = Path(args.e0_dir)
    e0_report = require_e0_pass(e0_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    distribution, version, factory, get_data = load_client()
    required_version = str(config["environment"]["giverny"])
    if version != required_version:
        raise RuntimeError(f"Frozen client version is {required_version}, installed {distribution} is {version}")
    token = os.environ.get("JHTDB_TOKEN", PUBLIC_TEST_TOKEN)
    D = float(config["physics"]["rotor_diameter_m"])
    z = float(config["physics"]["hub_height_m"])
    cache_dir = output_dir / "giverny_cache"
    chunk_samples = int(config.get("retrieval", {}).get("temporal_chunk_samples", DEFAULT_TEMPORAL_CHUNK_SAMPLES))
    if chunk_samples < 120:
        raise ValueError("retrieval.temporal_chunk_samples must be at least 120")
    manifest: dict[str, Any] = {
        "retrieved_at_utc": datetime.now(timezone.utc).isoformat(),
        "client": {"distribution": distribution, "version": version},
        "e0_report_sha256": sha256(e0_dir / "e0_gate_report.json"),
        "files": {}, "queries": {},
    }
    if args.dataset == "diurnal":
        if not args.neutral_gate:
            raise ValueError("--neutral-gate is required before diurnal retrieval")
        neutral_gate_path = Path(args.neutral_gate)
        neutral_gate = json.loads(neutral_gate_path.read_text(encoding="utf-8"))
        if neutral_gate.get("status") != "PROCEED":
            raise RuntimeError("Neutral gate does not permit diurnal retrieval")
        manifest["neutral_gate_sha256"] = sha256(neutral_gate_path)
    if args.dataset == "neutral":
        spec = config["datasets"]["neutral"]
        sensors = neutral_sensors(D, z, list(config["datasets"]["neutral"]["y_m"]))
        cube = make_cube(factory, "nbl_windfarm", cache_dir, token)
        frame, query = query_dataset(cube, get_data, sensors, float(spec["last_time_s"]), int(spec["expected_times"]), chunk_samples)
        manifest["queries"]["neutral"] = query
        manifest["files"]["neutral"] = write_parquet(frame, output_dir / "neutral_velocity.parquet")
        sensors.to_csv(output_dir / "neutral_sensors.csv", index=False)
    if args.dataset == "diurnal":
        spec = config["datasets"]["diurnal"]
        sensors = diurnal_sensors(D, z, list(config["datasets"]["diurnal"]["y_m"]))
        cube = make_cube(factory, "diurnal_windfarm", cache_dir, token)
        frame, query = query_dataset(cube, get_data, sensors, float(spec["last_time_s"]), int(spec["expected_times"]), chunk_samples)
        manifest["queries"]["diurnal"] = query
        manifest["files"]["diurnal"] = write_parquet(frame, output_dir / "diurnal_velocity.parquet")
        sensors.to_csv(output_dir / "diurnal_sensors.csv", index=False)
        yaw_source = e0_dir / "diurnal_yaw_label_validation.csv"
        if not yaw_source.is_file():
            raise FileNotFoundError("E0 passed but its diurnal yaw evidence CSV is missing")
        yaw_target = output_dir / "diurnal_yaw_label_validation.csv"
        shutil.copy2(yaw_source, yaw_target)
        manifest["files"]["diurnal_yaw"] = {
            "path": str(yaw_target), "rows": sum(1 for _ in yaw_target.open(encoding="utf-8")) - 1,
            "bytes": yaw_target.stat().st_size, "sha256": sha256(yaw_target),
        }
    manifest_path = output_dir / "data_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"status": "PASS", "manifest": str(manifest_path.resolve())}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
