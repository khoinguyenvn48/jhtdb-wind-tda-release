#!/usr/bin/env python3
"""Reproducible G0/E0 gate runner for the JHTDB-Wind TDA protocol v1.0.

Dry-run mode validates the frozen design without network access. Full mode performs
the live JHTDB queries needed to decide whether E1/E2 may begin. A blocked query is
never reported as a pass.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib
import importlib.metadata
import json
import math
import os
import platform
import re
import sys
import traceback
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable


PINNED_CLIENT_VERSION = "3.6.2"
PUBLIC_TEST_TOKEN = "edu.jhu.pha.turbulence.testing-201406"
D = 126.0
HUB_Z = 90.0
DT = 0.5
WINDOW_SECONDS = 120.0
SAMPLES_PER_WINDOW = int(WINDOW_SECONDS / DT)
TEMPORAL_CHUNK_SAMPLES = 3600

DATASETS = {
    # Live Giverny 3.6.2 metadata and endpoint probes expose these inclusive
    # maxima.  The final 237 samples do not form a complete 120 s window.
    "nbl_windfarm": {"last_time": 3598.0, "n_times": 7197},
    "diurnal_windfarm": {"last_time": 86398.0, "n_times": 172797},
}


@dataclass(frozen=True)
class Sensor:
    dataset: str
    role: str
    row: int
    column: int
    turbine: int
    turbine_x: float
    x: float
    y: float
    z: float = HUB_Z
    coordinate_status: str = "protocol-derived; live force-centroid validation required"

    @property
    def sensor_id(self) -> str:
        return f"{self.dataset}_r{self.row}_c{self.column}"


@dataclass
class Check:
    name: str
    status: str
    evidence: dict[str, Any]
    message: str = ""


def frozen_sensors() -> list[Sensor]:
    sensors: list[Sensor] = []
    neutral_roles = {1: "upstream_primary_and_transfer", 4: "waked_transfer", 6: "waked_primary"}
    for row, role in neutral_roles.items():
        turbine_x = 12348.0 + 882.0 * (row - 1)
        for column, y in enumerate((315, 945, 1575, 2205, 2835, 3465), start=1):
            turbine = (row - 1) * 6 + column
            sensors.append(Sensor("nbl_windfarm", role, row, column, turbine, turbine_x, turbine_x - D, y))

    diurnal_roles = {1: "upstream_transfer", 4: "waked_transfer"}
    for row, role in diurnal_roles.items():
        turbine_x = 7717.5 + 882.0 * (row - 1)
        for column, y in enumerate((315, 945), start=1):
            turbine = (row - 1) * 2 + column
            sensors.append(Sensor("diurnal_windfarm", role, row, column, turbine, turbine_x, turbine_x - D, y))
    return sensors


def expected_counts() -> dict[str, Any]:
    def task_counts(n_sensors: int, n_times: int) -> dict[str, Any]:
        windows_per_sensor = n_times // SAMPLES_PER_WINDOW
        return {
            "sensors": n_sensors,
            "time_samples_per_sensor": n_times,
            "sensor_times": n_sensors * n_times,
            "velocity_component_values": n_sensors * n_times * 3,
            "windows": n_sensors * windows_per_sensor,
            "matched_column_time_pairs": (n_sensors // 2) * windows_per_sensor,
            "raw_mib_float32": round(n_sensors * n_times * 3 * 4 / 2**20, 3),
            "raw_mib_float64": round(n_sensors * n_times * 3 * 8 / 2**20, 3),
        }

    return {
        "native_dt_seconds": DT,
        "window_seconds": WINDOW_SECONDS,
        "samples_per_window": SAMPLES_PER_WINDOW,
        "smoke_60s_two_sensors": {
            "time_samples": 120,
            "sensors": 2,
            "velocity_component_values": 720,
            "inclusive_end": 59.5,
        },
        "neutral_primary_row1_vs_row6": task_counts(12, DATASETS["nbl_windfarm"]["n_times"]),
        "neutral_transfer_row1_vs_row4": task_counts(12, DATASETS["nbl_windfarm"]["n_times"]),
        "neutral_cache_registered_sensors": task_counts(60, DATASETS["nbl_windfarm"]["n_times"]),
        "diurnal_transfer_row1_vs_row4": task_counts(4, DATASETS["diurnal_windfarm"]["n_times"]),
    }


def now_utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")


def write_coordinates(path: Path, sensors: Iterable[Sensor]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for sensor in sensors:
        row = asdict(sensor)
        row["sensor_id"] = sensor.sensor_id
        rows.append(row)
    fields = [
        "sensor_id", "dataset", "role", "row", "column", "turbine", "turbine_x",
        "x", "y", "z", "coordinate_status",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def static_design_check(sensors: list[Sensor]) -> Check:
    errors: list[str] = []
    by_dataset_row: dict[tuple[str, int], list[Sensor]] = {}
    for sensor in sensors:
        by_dataset_row.setdefault((sensor.dataset, sensor.row), []).append(sensor)
        if not math.isclose(sensor.turbine_x - sensor.x, D):
            errors.append(f"{sensor.sensor_id}: sensor is not exactly 1D upstream")
        if not math.isclose(sensor.z, HUB_Z):
            errors.append(f"{sensor.sensor_id}: hub height differs from 90 m")
    expected_group_sizes = {
        ("nbl_windfarm", 1): 6, ("nbl_windfarm", 4): 6, ("nbl_windfarm", 6): 6,
        ("diurnal_windfarm", 1): 2, ("diurnal_windfarm", 4): 2,
    }
    for key, size in expected_group_sizes.items():
        if len(by_dataset_row.get(key, [])) != size:
            errors.append(f"{key}: expected {size} sensors")
    evidence = {
        "diameter_m": D,
        "hub_height_m": HUB_Z,
        "neutral_primary_rows": [1, 6],
        "equal_depth_transfer_rows": [1, 4],
        "sensor_count": len(sensors),
        "errors": errors,
    }
    return Check("static_design", "PASS" if not errors else "FAIL", evidence,
                 "Frozen coordinate formulas and task row pairings are internally consistent." if not errors else "Static design errors found.")


def load_client() -> tuple[str, str, Any, Any, Any]:
    candidates = (
        ("givernylocal", "givernylocal.turbulence_dataset", "givernylocal.turbulence_toolkit"),
        ("giverny", "giverny.turbulence_dataset", "giverny.turbulence_toolkit"),
    )
    errors = []
    for distribution, dataset_module, toolkit_module in candidates:
        try:
            dataset_mod = importlib.import_module(dataset_module)
            toolkit_mod = importlib.import_module(toolkit_module)
            try:
                version = importlib.metadata.version(distribution)
            except importlib.metadata.PackageNotFoundError:
                version = getattr(importlib.import_module(distribution), "__version__", "unknown")
            return distribution, version, dataset_mod.turb_dataset, toolkit_mod.getData, toolkit_mod.getTurbineData
        except Exception as exc:  # both package layouts are intentionally attempted
            errors.append(f"{distribution}: {type(exc).__name__}: {exc}")
    raise RuntimeError("No usable Giverny client found. " + " | ".join(errors))


def make_cube(turb_dataset: Any, dataset: str, output_dir: Path, token: str) -> Any:
    dataset_output = output_dir / "giverny_cache" / dataset
    dataset_output.mkdir(parents=True, exist_ok=True)
    try:
        return turb_dataset(dataset_title=dataset, output_path=str(dataset_output), auth_token=token)
    except TypeError:
        return turb_dataset(dataset, str(dataset_output), token)


def stack_field_result(result: Any, expected_points: int) -> tuple[Any, Any | None]:
    """Return ndarray shaped (time, point, component), plus optional time array."""
    import numpy as np

    times = None
    data = result
    if isinstance(result, tuple) and len(result) == 2:
        data, times = result
    if isinstance(data, list):
        arrays = [np.asarray(frame.to_numpy() if hasattr(frame, "to_numpy") else frame) for frame in data]
        arr = np.stack(arrays, axis=0)
    else:
        arr = np.asarray(data.to_numpy() if hasattr(data, "to_numpy") else data)
        if arr.ndim == 2 and arr.shape[0] == expected_points:
            arr = arr[None, :, :]
        elif arr.ndim == 2 and expected_points == 1:
            arr = arr[:, None, :]
    if arr.ndim != 3 or arr.shape[1] != expected_points:
        raise ValueError(f"Unexpected field-result shape {arr.shape}; expected (time,{expected_points},component)")
    return arr, None if times is None else np.asarray(times, dtype=float)


def finite_field(arr: Any) -> bool:
    import numpy as np
    return bool(np.isfinite(arr).all() and not np.isclose(arr, -999.9).any())


def get_velocity_series(cube: Any, get_data: Any, points: Any, n_times: int) -> tuple[Any, Any]:
    """Retrieve a native series in bounded time chunks and verify exact joins."""
    import numpy as np

    arrays = []
    time_parts = []
    for start_index in range(0, n_times, TEMPORAL_CHUNK_SAMPLES):
        stop_index = min(start_index + TEMPORAL_CHUNK_SAMPLES, n_times)
        expected = np.arange(start_index, stop_index, dtype=float) * DT
        raw = get_data(
            cube, "velocity", float(expected[0]), "none", "lag8", "field", points,
            option=[float(expected[-1]), DT], return_times=True, verbose=False,
        )
        arr, times = stack_field_result(raw, expected_points=len(points))
        if arr.shape != (len(expected), len(points), 3):
            raise ValueError(f"Chunk {start_index}:{stop_index} returned shape {arr.shape}")
        if times is None:
            raise ValueError(f"Chunk {start_index}:{stop_index} returned no timestamps despite return_times=True")
        if len(times) != len(expected) or not np.allclose(times, expected, rtol=0.0, atol=1e-6):
            raise ValueError(f"Chunk {start_index}:{stop_index} returned an unexpected time vector")
        arrays.append(arr[:, :, :3])
        time_parts.append(times)
    return np.concatenate(arrays, axis=0), np.concatenate(time_parts)


def run_smoke(cube: Any, get_data: Any, output_dir: Path) -> Check:
    import numpy as np

    points = np.array([[12222.0, 315.0, 90.0], [16632.0, 315.0, 90.0]], dtype=np.float64)
    try:
        raw = get_data(cube, "velocity", 0.0, "none", "lag8", "field", points,
                       option=[59.5, 0.5], return_times=True, verbose=False)
        arr, times = stack_field_result(raw, expected_points=2)
        if arr.shape != (120, 2, 3):
            return Check("neutral_60s_smoke", "FAIL", {"shape": list(arr.shape)}, "Expected shape (120,2,3).")
        if not finite_field(arr):
            return Check("neutral_60s_smoke", "FAIL", {"shape": list(arr.shape)}, "Non-finite or sentinel values detected.")
        expected_times = np.arange(0.0, 60.0, 0.5)
        if times is None:
            return Check("neutral_60s_smoke", "BLOCKED", {"shape": list(arr.shape)},
                         "getData(return_times=True) returned no time vector; sample alignment cannot be verified.")
        if len(times) != 120 or not np.allclose(times, expected_times, rtol=0.0, atol=1e-6):
            return Check("neutral_60s_smoke", "FAIL", {"times": times.tolist()}, "Returned times do not equal 0..59.5 at 0.5 s.")

        csv_path = output_dir / "neutral_smoke_velocity.csv"
        with csv_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(["time", "sensor_id", "x", "y", "z", "u", "v", "w"])
            for ti, time_value in enumerate(expected_times if times is None else times):
                for pi, sensor_id in enumerate(("nbl_windfarm_r1_c1", "nbl_windfarm_r6_c1")):
                    writer.writerow([float(time_value), sensor_id, *points[pi].tolist(), *arr[ti, pi, :3].tolist()])
        return Check("neutral_60s_smoke", "PASS", {
            "shape": list(arr.shape), "first_time": 0.0, "last_time": 59.5,
            "csv": csv_path.name, "sha256": sha256_file(csv_path),
        }, "Two-sensor 60 s neutral velocity query passed.")
    except Exception as exc:
        return Check("neutral_60s_smoke", "BLOCKED", {"exception": f"{type(exc).__name__}: {exc}"},
                     "Live JHTDB smoke query could not be completed.")


def run_endpoint_checks(turb_dataset: Any, get_data: Any, output_dir: Path, token: str) -> list[Check]:
    import numpy as np

    checks: list[Check] = []
    for dataset, spec in DATASETS.items():
        point = [12222.0, 315.0, 90.0] if dataset == "nbl_windfarm" else [7591.5, 315.0, 90.0]
        points = np.array([point], dtype=np.float64)
        cube = make_cube(turb_dataset, dataset, output_dir, token)
        last_time = spec["last_time"]
        evidence: dict[str, Any] = {"expected_last_time": last_time, "expected_n_times": spec["n_times"]}
        try:
            raw = get_data(cube, "velocity", last_time, "none", "lag8", "field", points, verbose=False)
            arr, _ = stack_field_result(raw, expected_points=1)
            evidence["last_time_shape"] = list(arr.shape)
            # A successful query must have the expected dimensions as well as finite values.
            if arr.shape != (1, 1, 3) or not finite_field(arr):
                checks.append(Check(f"{dataset}_endpoint", "FAIL", evidence,
                                    "Last valid endpoint has wrong dimensions or invalid values."))
                continue
            # Verify both the dataset metadata and the actual upper-end query.
            tlims = cube.metadata["datasets"][dataset]["simulation"]["tlims"]
            evidence["metadata_time_limits"] = tlims
            if (not math.isclose(float(tlims["upper"]), float(last_time), abs_tol=1e-9)
                    or int(tlims["n"]) != int(spec["n_times"])):
                checks.append(Check(f"{dataset}_endpoint", "FAIL", evidence,
                                    "Metadata time limits disagree with the frozen protocol; investigate before extraction."))
                continue
            try:
                get_data(cube, "velocity", last_time + DT, "none", "lag8", "field", points, verbose=False)
            except Exception as exc:
                rejection_message = f"{type(exc).__name__}: {exc}"
                evidence["next_time_message"] = rejection_message
                # Official Giverny check_timepoint raises a specific validation error.
                # A timeout, HTTP 504, missing file or any other error is NOT proof
                # that the next timestamp is beyond the supported range.
                valid_rejection = ("not a valid time for" in str(exc).lower()
                                   and "inclusive range" in str(exc).lower())
                evidence["next_time_rejected_by_range_validation"] = valid_rejection
                checks.append(Check(f"{dataset}_endpoint", "PASS" if valid_rejection else "BLOCKED",
                                    evidence,
                                    "The next 0.5 s timestamp was rejected by Giverny's range validation."
                                    if valid_rejection else
                                    "Upper endpoint negative control was inconclusive; not a confirmed time-range rejection."))
            else:
                evidence["next_time_rejected_by_range_validation"] = False
                checks.append(Check(f"{dataset}_endpoint", "FAIL", evidence,
                                    "Out-of-range timestamp was unexpectedly accepted."))
        except Exception as exc:
            evidence["exception"] = f"{type(exc).__name__}: {exc}"
            checks.append(Check(f"{dataset}_endpoint", "BLOCKED", evidence, "Endpoint check could not be completed."))
    return checks


def force_scan_points(sensor: Sensor) -> Any:
    import numpy as np
    xs = np.linspace(sensor.turbine_x - 0.20 * D, sensor.turbine_x + 0.20 * D, 5)
    ys = np.linspace(sensor.y - 0.60 * D, sensor.y + 0.60 * D, 17)
    zs = np.linspace(sensor.z - 0.60 * D, sensor.z + 0.60 * D, 17)
    return np.array([(x, y, z) for x in xs for y in ys for z in zs], dtype=np.float64)


def run_coordinate_checks(turb_dataset: Any, get_data: Any, output_dir: Path, token: str,
                          sensors: list[Sensor]) -> Check:
    import numpy as np

    representatives: dict[tuple[str, int, int], Sensor] = {
        (s.dataset, s.row, s.column): s for s in sensors
    }
    rows: list[dict[str, Any]] = []
    blocked = False
    failed = False
    cubes: dict[str, Any] = {}
    for key in sorted(representatives):
        sensor = representatives[key]
        cubes.setdefault(sensor.dataset, make_cube(turb_dataset, sensor.dataset, output_dir, token))
        points = force_scan_points(sensor)
        record: dict[str, Any] = {
            "sensor_id": sensor.sensor_id, "dataset": sensor.dataset, "row": sensor.row,
            "column": sensor.column, "target_x": sensor.turbine_x, "target_y": sensor.y,
            "target_z": sensor.z, "scan_points": len(points),
        }
        try:
            raw = get_data(cubes[sensor.dataset], "force", 600.0, "none", "none", "field", points, verbose=False)
            arr, _ = stack_field_result(raw, expected_points=len(points))
            vectors = arr[0]
            weights = np.linalg.norm(vectors, axis=1) if vectors.shape[1] > 1 else np.abs(vectors[:, 0])
            if not np.isfinite(weights).all() or float(weights.max(initial=0.0)) <= 0.0:
                failed = True
                record.update(status="FAIL", message="No positive finite turbine-force magnitude in validation box.")
            else:
                threshold = float(np.quantile(weights, 0.75))
                selected = weights >= threshold
                if float(weights[selected].sum()) <= 0.0:
                    selected = weights > 0.0
                centroid = np.average(points[selected], axis=0, weights=weights[selected])
                error = centroid - np.array([sensor.turbine_x, sensor.y, sensor.z])
                within = bool(np.all(np.abs(error) <= 0.20 * D))
                failed = failed or not within
                record.update(
                    status="PASS" if within else "FAIL",
                    centroid_x=float(centroid[0]), centroid_y=float(centroid[1]), centroid_z=float(centroid[2]),
                    error_x=float(error[0]), error_y=float(error[1]), error_z=float(error[2]),
                    max_force_magnitude=float(weights.max()),
                    message="Force centroid lies within 0.20D on every axis." if within else "Force centroid misses the frozen turbine center by more than 0.20D.",
                )
        except Exception as exc:
            blocked = True
            record.update(status="BLOCKED", message=f"{type(exc).__name__}: {exc}")
        rows.append(record)

    csv_path = output_dir / "coordinate_force_validation.csv"
    fieldnames = sorted({field for row in rows for field in row})
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    status = "FAIL" if failed else ("BLOCKED" if blocked else "PASS")
    return Check("coordinate_force_centroids", status, {
        "targets": len(rows), "passed": sum(r["status"] == "PASS" for r in rows),
        "blocked": sum(r["status"] == "BLOCKED" for r in rows),
        "failed": sum(r["status"] == "FAIL" for r in rows),
        "csv": csv_path.name, "sha256": sha256_file(csv_path),
        "acceptance_tolerance_each_axis_m": 0.20 * D,
    }, "All frozen turbine centers are checked against the live force field; no coordinate is accepted from formula alone.")


def recursive_strings(value: Any) -> list[str]:
    found: list[str] = []
    if isinstance(value, dict):
        for key, child in value.items():
            found.append(str(key))
            found.extend(recursive_strings(child))
    elif isinstance(value, (list, tuple)):
        for child in value:
            found.extend(recursive_strings(child))
    elif isinstance(value, str):
        found.append(value)
    return found


def yaw_candidates(metadata: Any) -> list[str]:
    tokens: set[str] = set()
    for text in recursive_strings(metadata):
        for token in re.findall(r"[A-Za-z][A-Za-z0-9_]*", text):
            if "yaw" in token.lower():
                tokens.add(token)
    preferred = ["yaw", "yaw_angle", "nacelle_yaw", "turbine_yaw"]
    return sorted(tokens, key=lambda item: (preferred.index(item.lower()) if item.lower() in preferred else 99, item.lower()))


def circular_difference_deg(a: Any, b: Any) -> Any:
    return (a - b + 180.0) % 360.0 - 180.0


def run_yaw_label_check(cube: Any, get_data: Any, get_turbine_data: Any, output_dir: Path) -> Check:
    import numpy as np

    candidates = yaw_candidates(getattr(cube, "metadata", {}))
    # Xiao et al. (2025), diurnal-windfarm turbine-level variable table:
    # data column 'Yaw' is the yaw angle gamma in RADIANS. Do not infer units
    # from the magnitude of observed angles: small degree values are ambiguous.
    candidates = [candidate for candidate in candidates if candidate.lower() == "yaw"]
    evidence: dict[str, Any] = {
        "metadata_yaw_candidates": candidates,
        "yaw_unit_source": "Xiao et al. (2025), turbine-level variable table: Yaw (gamma), unit rad",
    }
    if not candidates:
        return Check("diurnal_yaw_label", "BLOCKED", evidence,
                     "The documented diurnal turbine variable 'Yaw' is absent from client metadata; no unit inference allowed.")

    n_times = int(DATASETS["diurnal_windfarm"]["n_times"])
    n_windows = n_times // SAMPLES_PER_WINDOW
    used_samples = n_windows * SAMPLES_PER_WINDOW
    window_starts = np.arange(n_windows, dtype=float) * WINDOW_SECONDS
    yaw_times = window_starts + 59.5
    yaw_frame = None
    chosen = None
    errors = []
    for candidate in candidates:
        try:
            yaw_frame = get_turbine_data(cube, np.array([1, 2]), candidate, yaw_times, verbose=False)
            chosen = candidate
            break
        except Exception as exc:
            errors.append(f"{candidate}: {type(exc).__name__}: {exc}")
    evidence["candidate_errors"] = errors
    if yaw_frame is None or chosen is None:
        return Check("diurnal_yaw_label", "BLOCKED", evidence, "Yaw variable candidates could not be queried.")

    points = np.array([[7591.5, 315.0, 90.0], [7591.5, 945.0, 90.0]], dtype=np.float64)
    try:
        velocity, times = get_velocity_series(cube, get_data, points, n_times)
        if velocity.shape != (n_times, 2, 3) or not finite_field(velocity):
            return Check("diurnal_yaw_label", "FAIL", {**evidence, "velocity_shape": list(velocity.shape)},
                         "Full row-1 upstream velocity series has an unexpected shape or invalid values.")
        expected_times = np.arange(n_times, dtype=float) * DT
        if times is None or len(times) != n_times or not np.allclose(times, expected_times, rtol=0.0, atol=1e-6):
            return Check("diurnal_yaw_label", "FAIL", {**evidence, "returned_times": len(times)},
                         "Full row-1 time vector differs from the live native 0.5 s vector.")

        uv = velocity[:used_samples, :, :2].reshape(n_windows, SAMPLES_PER_WINDOW, 2, 2).mean(axis=1)
        flow_deg = np.degrees(np.arctan2(uv[:, :, 1], uv[:, :, 0]))
        yaw_values = np.empty((n_windows, 2), dtype=float)
        for turbine_index, turbine in enumerate((1, 2)):
            part = yaw_frame[yaw_frame["turbine"] == turbine].sort_values("time")
            if len(part) != n_windows:
                return Check("diurnal_yaw_label", "FAIL", {**evidence, "turbine": turbine, "rows": len(part)},
                             "Yaw query did not return one value per 120 s window and turbine.")
            yaw_values[:, turbine_index] = part[chosen].to_numpy(dtype=float)
        if not np.isfinite(yaw_values).all():
            return Check("diurnal_yaw_label", "FAIL", evidence, "Yaw time series contains non-finite values.")
        unit = "radian"  # explicitly documented for the diurnal dataset
        yaw_deg = np.degrees(yaw_values)
        diff = np.abs(circular_difference_deg(yaw_deg, flow_deg))
        eligible = {threshold: np.all(diff <= threshold, axis=1) for threshold in (5, 10, 15)}
        counts = {str(threshold): int(mask.sum()) for threshold, mask in eligible.items()}

        csv_path = output_dir / "diurnal_yaw_label_validation.csv"
        with csv_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(["window", "yaw_time", "flow_deg_c1", "flow_deg_c2", "yaw_deg_t1", "yaw_deg_t2",
                             "abs_diff_deg_t1", "abs_diff_deg_t2", "eligible_5deg", "eligible_10deg", "eligible_15deg"])
            for index in range(n_windows):
                writer.writerow([index, yaw_times[index], *flow_deg[index].tolist(), *yaw_deg[index].tolist(),
                                 *diff[index].tolist(), bool(eligible[5][index]), bool(eligible[10][index]), bool(eligible[15][index])])
        evidence.update({
            "chosen_yaw_variable": chosen, "inferred_unit": unit,
            "windows": n_windows, "eligible_windows": counts,
            "native_samples": n_times, "used_samples": used_samples,
            "discarded_tail_samples": n_times - used_samples,
            "temporal_chunk_samples": TEMPORAL_CHUNK_SAMPLES,
            "median_abs_difference_deg": float(np.median(diff)),
            "csv": csv_path.name, "sha256": sha256_file(csv_path),
            "time_vector_present": True,
        })
        if counts["10"] < 60:
            return Check("diurnal_yaw_label", "FAIL", evidence,
                         "Fewer than 60 windows satisfy the primary two-turbine |yaw-flow| <= 10 degree gate.")
        return Check("diurnal_yaw_label", "PASS", evidence,
                     "Yaw is queryable and at least 60 windows satisfy the primary two-turbine yaw gate.")
    except Exception as exc:
        evidence["exception"] = f"{type(exc).__name__}: {exc}"
        return Check("diurnal_yaw_label", "BLOCKED", evidence, "Yaw-label validation could not be completed.")


def summarize_status(checks: list[Check]) -> str:
    statuses = {check.status for check in checks}
    if "FAIL" in statuses:
        return "FAIL"
    if "BLOCKED" in statuses:
        return "BLOCKED"
    return "PASS"


def build_report(mode: str, checks: list[Check], client: dict[str, Any], output_dir: Path) -> dict[str, Any]:
    return {
        "schema_version": "1.0",
        "generated_at_utc": now_utc(),
        "protocol": "JHTDB-Wind TDA Protocol v1.0",
        "mode": mode,
        "gate_status": summarize_status(checks),
        "meaning": {
            "PASS": "G0/E0 evidence complete; E1/E2 may begin.",
            "BLOCKED": "Evidence incomplete because execution could not finish; this is not a scientific failure and E1/E2 must not begin.",
            "FAIL": "A gate criterion was tested and failed; revise or stop before E1/E2.",
        },
        "client": client,
        "runtime": {"python": sys.version, "platform": platform.platform()},
        "checks": [asdict(check) for check in checks],
        "expected_counts_file": "expected_counts.json",
        "coordinates_file": "coordinates.csv",
        "output_directory": str(output_dir.resolve()),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="Validate manifests only; produces BLOCKED, never PASS.")
    mode.add_argument("--smoke", action="store_true", help="Run client/version plus the 60 s two-sensor smoke query.")
    mode.add_argument("--full-e0", action="store_true", help="Run every live G0/E0 check required before E1/E2.")
    parser.add_argument("--output-dir", default="results_e0", help="Directory for evidence files.")
    parser.add_argument("--allow-version-mismatch", action="store_true",
                        help="Record but do not fail a client version other than 3.6.2. Not recommended for protocol v1.0.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    mode = "full-e0" if args.full_e0 else ("smoke" if args.smoke else "dry-run")
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    sensors = frozen_sensors()
    write_coordinates(output_dir / "coordinates.csv", sensors)
    write_json(output_dir / "expected_counts.json", expected_counts())
    checks = [static_design_check(sensors)]
    client_info: dict[str, Any] = {"required_version": PINNED_CLIENT_VERSION, "loaded": False}

    if mode == "dry-run":
        checks.append(Check("live_execution", "BLOCKED", {
            "reason": "dry-run selected", "required_command": "python jhtdb_e0_runner.py --full-e0 --output-dir results_e0",
        }, "Live JHTDB evidence has not been collected."))
    else:
        try:
            distribution, version, turb_dataset, get_data, get_turbine_data = load_client()
            client_info.update({"loaded": True, "distribution": distribution, "version": version})
            version_ok = version == PINNED_CLIENT_VERSION
            version_status = "PASS" if version_ok else ("BLOCKED" if args.allow_version_mismatch else "FAIL")
            checks.append(Check("client_version", version_status, {
                "distribution": distribution, "installed": version, "required": PINNED_CLIENT_VERSION,
                "override_used": bool(args.allow_version_mismatch and not version_ok),
            }, "Pinned client version is active." if version_ok else "Installed client differs from the frozen protocol; override cannot make G0 pass."))

            token = os.environ.get("JHTDB_TOKEN", PUBLIC_TEST_TOKEN)
            neutral_cube = make_cube(turb_dataset, "nbl_windfarm", output_dir, token)
            checks.append(run_smoke(neutral_cube, get_data, output_dir))
            if mode == "full-e0":
                checks.extend(run_endpoint_checks(turb_dataset, get_data, output_dir, token))
                checks.append(run_coordinate_checks(turb_dataset, get_data, output_dir, token, sensors))
                diurnal_cube = make_cube(turb_dataset, "diurnal_windfarm", output_dir, token)
                checks.append(run_yaw_label_check(diurnal_cube, get_data, get_turbine_data, output_dir))
        except Exception as exc:
            client_info["load_exception"] = f"{type(exc).__name__}: {exc}"
            checks.append(Check("client_load", "BLOCKED", {
                "exception": client_info["load_exception"], "traceback": traceback.format_exc(),
            }, "The pinned Giverny client could not be loaded."))

    report = build_report(mode, checks, client_info, output_dir)
    report_path = output_dir / "e0_gate_report.json"
    write_json(report_path, report)
    manifest = {}
    for path in sorted(output_dir.glob("*")):
        if path.is_file():
            manifest[path.name] = {"bytes": path.stat().st_size, "sha256": sha256_file(path)}
    write_json(output_dir / "sha256_manifest.json", manifest)
    print(json.dumps({"gate_status": report["gate_status"], "report": str(report_path.resolve())}, indent=2))
    if mode == "dry-run":
        return 0
    return 0 if report["gate_status"] == "PASS" else (1 if report["gate_status"] == "FAIL" else 2)


if __name__ == "__main__":
    raise SystemExit(main())
