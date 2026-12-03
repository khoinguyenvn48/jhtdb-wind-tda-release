"""Leakage-safe E1-E6 pipeline for JHTDB-Wind TDA Protocol v1.0."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
import pandas as pd
from scipy import signal, stats
from scipy.spatial import cKDTree
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    balanced_accuracy_score,
    brier_score_loss,
    roc_auc_score,
)
from sklearn.model_selection import GroupKFold, ParameterGrid
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


@dataclass(frozen=True)
class Window:
    window_id: str
    dataset: str
    sensor_id: str
    row: int
    column: int
    offset_D: float
    start_s: float
    end_s: float
    label: int
    uvw: np.ndarray
    regime: str = "neutral"


@dataclass(frozen=True)
class TopologySettings:
    signal: str = "u_fluctuation"
    tau: int | None = None
    dimension: int | None = None
    scaling: str = "training_global"
    homology_dimensions: tuple[int, ...] = (0, 1)
    fallback_tau: int = 4
    fallback_dimension: int = 4
    coeff: int = 2


def _json_safe(value: Any) -> Any:
    """Convert NumPy values and non-finite floats to strict JSON values."""
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.generic):
        return _json_safe(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(_json_safe(payload), indent=2, sort_keys=True, allow_nan=False, default=str) + "\n",
        encoding="utf-8",
    )


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def regime_for_time(start_s: float, regimes: dict[str, Sequence[float]]) -> str:
    for name, (lower, upper) in regimes.items():
        if float(lower) <= start_s < float(upper):
            return name
    return "excluded"


def make_windows(
    frame: pd.DataFrame,
    upstream_row: int,
    downstream_row: int,
    offset_D: float,
    window_seconds: int = 120,
    overlap: float = 0.0,
    sampling_dt_s: float = 0.5,
    regimes: dict[str, Sequence[float]] | None = None,
) -> list[Window]:
    required = {"dataset", "sensor_id", "row", "column", "offset_D", "time", "u", "v", "w"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Raw cache lacks columns: {sorted(missing)}")
    chosen = frame[
        frame["row"].isin([upstream_row, downstream_row])
        & np.isclose(frame["offset_D"].astype(float), offset_D)
    ].copy()
    if chosen.empty:
        raise ValueError(f"No records for rows {upstream_row}/{downstream_row} at {offset_D}D")
    native_dt = 0.5
    stride = int(round(sampling_dt_s / native_dt))
    if stride not in (1, 2) or not math.isclose(stride * native_dt, sampling_dt_s):
        raise ValueError("Only frozen 0.5 s and 1.0 s sampling are allowed")
    samples = int(round(window_seconds / sampling_dt_s))
    step = int(round(samples * (1.0 - overlap)))
    if samples < 8 or step < 1:
        raise ValueError("Invalid window specification")
    windows: list[Window] = []
    for sensor_id, group in chosen.groupby("sensor_id", sort=True):
        group = group.sort_values("time").iloc[::stride].reset_index(drop=True)
        times = group["time"].to_numpy(dtype=float)
        if len(times) > 1 and not np.allclose(np.diff(times), sampling_dt_s):
            raise ValueError(f"Nonuniform time vector for {sensor_id}")
        row = int(group["row"].iloc[0])
        label = 0 if row == upstream_row else 1
        uvw = group[["u", "v", "w"]].to_numpy(dtype=float)
        for start_index in range(0, len(group) - samples + 1, step):
            stop_index = start_index + samples
            start_s = float(times[start_index])
            end_s = float(times[stop_index - 1])
            expected_end = start_s + window_seconds - sampling_dt_s
            if not math.isclose(end_s, expected_end, abs_tol=1e-8):
                continue
            regime = regime_for_time(start_s, regimes) if regimes else "neutral"
            column = int(group["column"].iloc[0])
            window_id = (
                f"{group['dataset'].iloc[0]}:{sensor_id}:w{window_seconds}:dt{sampling_dt_s}:"
                f"t{start_s:.1f}"
            )
            windows.append(Window(
                window_id=window_id, dataset=str(group["dataset"].iloc[0]), sensor_id=str(sensor_id),
                row=row, column=column, offset_D=float(offset_D), start_s=start_s, end_s=end_s,
                label=label, uvw=uvw[start_index:stop_index].copy(), regime=regime,
            ))
    return windows


def validate_raw_cache(frame: pd.DataFrame, expected_times: int, expected_dt: float = 0.5) -> dict[str, Any]:
    invalid = int((~np.isfinite(frame[["u", "v", "w"]].to_numpy(dtype=float))).sum())
    sentinels = int(np.isclose(frame[["u", "v", "w"]].to_numpy(dtype=float), -999.9).sum())
    sensor_counts = frame.groupby("sensor_id")["time"].size()
    count_ok = bool((sensor_counts == expected_times).all())
    dt_ok = True
    for _, group in frame.groupby("sensor_id"):
        if not np.allclose(np.diff(np.sort(group["time"].to_numpy(dtype=float))), expected_dt):
            dt_ok = False
            break
    row_summary = frame.groupby("row").agg(mean_u=("u", "mean"), sd_u=("u", "std"), n=("u", "size")).reset_index()
    status = "PASS" if invalid == 0 and sentinels == 0 and count_ok and dt_ok else "FAIL"
    return {
        "status": status, "invalid_values": invalid, "sentinel_values": sentinels,
        "sensor_count": int(frame["sensor_id"].nunique()), "expected_times_per_sensor": expected_times,
        "counts_exact": count_ok, "time_step_exact": dt_ok,
        "row_summary": row_summary.to_dict(orient="records"),
    }


def _acf_features(x: np.ndarray, dt: float) -> tuple[float, float]:
    x = x - np.mean(x)
    denom = float(np.dot(x, x))
    if denom <= 1e-15:
        return 0.0, 0.0
    acf = signal.correlate(x, x, mode="full", method="fft")[len(x)-1:] / denom
    lag1 = float(acf[1]) if len(acf) > 1 else 0.0
    nonpositive = np.flatnonzero(acf[1:] <= 0)
    end = int(nonpositive[0] + 1) if len(nonpositive) else min(len(acf), int(round(30.0 / dt)))
    integral = float(dt * np.sum(acf[:end]))
    return lag1, max(0.0, integral)


def _spectral_features(x: np.ndarray, dt: float) -> tuple[float, float, float, float, float]:
    fs = 1.0 / dt
    nperseg = min(128, len(x))
    f, pxx = signal.welch(x - np.mean(x), fs=fs, nperseg=nperseg, detrend="constant")
    total = float(np.trapezoid(pxx, f)) if len(f) > 1 else 0.0
    if total <= 1e-15:
        return 0.0, 0.0, 0.0, 0.0, 0.0
    positive = f > 0
    peak = float(f[positive][np.argmax(pxx[positive])]) if positive.any() else 0.0
    centroid = float(np.sum(f * pxx) / np.sum(pxx))
    nyquist = fs / 2.0
    powers = []
    for lower, upper in ((0.0, nyquist / 3), (nyquist / 3, 2 * nyquist / 3), (2 * nyquist / 3, nyquist + 1e-12)):
        mask = (f >= lower) & (f < upper)
        power = float(np.trapezoid(pxx[mask], f[mask])) if mask.sum() > 1 else 0.0
        powers.append(power / total)
    return peak, centroid, powers[0], powers[1], powers[2]


def classical_feature_row(window: Window, dt: float) -> dict[str, float]:
    values: dict[str, float] = {}
    centered = window.uvw - window.uvw.mean(axis=0, keepdims=True)
    for index, name in enumerate(("u", "v", "w")):
        x = window.uvw[:, index]
        fluct = centered[:, index]
        values[f"mean_{name}"] = float(np.mean(x))
        values[f"sd_{name}"] = float(np.std(x, ddof=1))
        values[f"rms_{name}_fluct"] = float(np.sqrt(np.mean(fluct**2)))
        values[f"skew_{name}"] = float(np.nan_to_num(stats.skew(x, bias=False)))
        values[f"kurtosis_{name}"] = float(np.nan_to_num(stats.kurtosis(x, fisher=True, bias=False)))
        values[f"min_{name}"] = float(np.min(x))
        values[f"max_{name}"] = float(np.max(x))
        values[f"p01_{name}"] = float(np.quantile(x, 0.01))
        values[f"p99_{name}"] = float(np.quantile(x, 0.99))
        lag1, integral = _acf_features(x, dt)
        values[f"acf1_{name}"] = lag1
        values[f"integral_time_{name}"] = integral
        peak, centroid, low, middle, high = _spectral_features(x, dt)
        values[f"welch_peak_{name}"] = peak
        values[f"welch_centroid_{name}"] = centroid
        values[f"welch_low_{name}"] = low
        values[f"welch_mid_{name}"] = middle
        values[f"welch_high_{name}"] = high
    mean_u = values["mean_u"]
    values["ti_u"] = values["sd_u"] / max(abs(mean_u), 1e-8)
    values["tke_proxy"] = 0.5 * float(np.sum(np.var(window.uvw, axis=0, ddof=1)))
    covariance = np.cov(window.uvw, rowvar=False, ddof=1)
    values["reynolds_uv"] = float(covariance[0, 1])
    values["reynolds_uw"] = float(covariance[0, 2])
    values["reynolds_vw"] = float(covariance[1, 2])
    speed = np.linalg.norm(window.uvw, axis=1)
    values["mean_speed"] = float(np.mean(speed))
    values["sd_speed"] = float(np.std(speed, ddof=1))
    return values


def classical_features(windows: Sequence[Window], dt: float) -> pd.DataFrame:
    return pd.DataFrame([classical_feature_row(window, dt) for window in windows], index=[w.window_id for w in windows])


def _ami_delay(series_collection: Sequence[np.ndarray], maximum: int = 20) -> int | None:
    curves = []
    for x in series_collection[: min(60, len(series_collection))]:
        x = np.asarray(x, dtype=float)
        bins = max(8, min(32, int(np.sqrt(len(x)))))
        curve = []
        for lag in range(1, maximum + 1):
            a, b = x[:-lag], x[lag:]
            hist, _, _ = np.histogram2d(a, b, bins=bins)
            pxy = hist / max(hist.sum(), 1.0)
            px = pxy.sum(axis=1, keepdims=True)
            py = pxy.sum(axis=0, keepdims=True)
            product = px @ py
            mask = pxy > 0
            curve.append(float(np.sum(pxy[mask] * np.log(pxy[mask] / product[mask]))))
        curves.append(curve)
    if not curves:
        return None
    ami = np.nanmedian(np.asarray(curves), axis=0)
    for index in range(1, len(ami) - 1):
        if ami[index] < ami[index - 1] and ami[index] <= ami[index + 1]:
            return index + 1
    return None


def delay_embedding(signal_values: np.ndarray, tau: int, dimension: int) -> np.ndarray:
    x = np.asarray(signal_values, dtype=float)
    if x.ndim == 1:
        x = x[:, None]
    n = len(x) - (dimension - 1) * tau
    if n < 8:
        raise ValueError("Window is too short for the requested delay embedding")
    return np.concatenate([x[(dimension - 1 - lag) * tau:(dimension - 1 - lag) * tau + n] for lag in range(dimension)], axis=1)


def _fnn_dimension(series_collection: Sequence[np.ndarray], tau: int, lower: int = 3, upper: int = 8) -> int | None:
    univariate = [np.asarray(x, dtype=float) for x in series_collection[: min(30, len(series_collection))]]
    for dimension in range(lower, upper + 1):
        ratios = []
        for x in univariate:
            if x.ndim != 1 or len(x) - dimension * tau < 10:
                continue
            emb_m = delay_embedding(x, tau, dimension)
            emb_next = delay_embedding(x, tau, dimension + 1)
            emb_m = emb_m[: len(emb_next)]
            tree = cKDTree(emb_m)
            distances, indices = tree.query(emb_m, k=2)
            base = np.maximum(distances[:, 1], 1e-12)
            extra = np.abs(emb_next[:, -1] - emb_next[indices[:, 1], -1])
            ratios.extend((extra / base > 10.0).astype(float).tolist())
        if ratios and float(np.mean(ratios)) < 0.05:
            return dimension
    return None


def window_signal(window: Window, signal_name: str) -> np.ndarray:
    if signal_name == "u_fluctuation":
        x = window.uvw[:, 0]
        return x - np.mean(x)
    if signal_name == "speed_fluctuation":
        x = np.linalg.norm(window.uvw, axis=1)
        return x - np.mean(x)
    if signal_name == "multivariate_uvw":
        return window.uvw - window.uvw.mean(axis=0, keepdims=True)
    raise ValueError(f"Unregistered topology signal: {signal_name}")


def persistence_diagrams(points: np.ndarray, coeff: int = 2) -> list[np.ndarray]:
    try:
        from ripser import ripser
    except ImportError as exc:
        raise RuntimeError("ripser==0.6.15 is required for PH execution") from exc
    return ripser(points, maxdim=1, coeff=coeff)["dgms"]


def _diagram_summary(diagram: np.ndarray, dimension: int) -> dict[str, float]:
    diagram = np.asarray(diagram, dtype=float)
    finite = diagram[np.isfinite(diagram[:, 1])] if diagram.size else np.empty((0, 2))
    persistence = finite[:, 1] - finite[:, 0] if len(finite) else np.array([], dtype=float)
    prefix = f"H{dimension}"
    if len(persistence) == 0:
        return {
            f"{prefix}_count": 0.0, f"{prefix}_total": 0.0, f"{prefix}_mean": 0.0,
            f"{prefix}_std": 0.0, f"{prefix}_max": 0.0, f"{prefix}_entropy": 0.0,
            f"{prefix}_q25": 0.0, f"{prefix}_q50": 0.0, f"{prefix}_q75": 0.0,
            f"{prefix}_empty": 1.0,
        }
    total = float(np.sum(persistence))
    probabilities = persistence / total if total > 0 else np.ones_like(persistence) / len(persistence)
    entropy = float(-np.sum(probabilities * np.log(np.maximum(probabilities, 1e-15))))
    return {
        f"{prefix}_count": float(len(persistence)), f"{prefix}_total": total,
        f"{prefix}_mean": float(np.mean(persistence)), f"{prefix}_std": float(np.std(persistence)),
        f"{prefix}_max": float(np.max(persistence)), f"{prefix}_entropy": entropy,
        f"{prefix}_q25": float(np.quantile(persistence, 0.25)),
        f"{prefix}_q50": float(np.quantile(persistence, 0.50)),
        f"{prefix}_q75": float(np.quantile(persistence, 0.75)), f"{prefix}_empty": 0.0,
    }


class TopologyExtractor:
    def __init__(self, settings: TopologySettings):
        self.settings = settings
        self.tau_: int | None = None
        self.dimension_: int | None = None
        self.scale_: np.ndarray | None = None

    def fit(self, windows: Sequence[Window]) -> "TopologyExtractor":
        signals = [window_signal(w, self.settings.signal) for w in windows]
        if self.settings.scaling == "training_global":
            stacked = np.concatenate([x if x.ndim == 2 else x[:, None] for x in signals], axis=0)
            self.scale_ = np.std(stacked, axis=0, ddof=1)
            self.scale_[self.scale_ < 1e-12] = 1.0
        elif self.settings.scaling == "per_window":
            self.scale_ = None
        else:
            raise ValueError(f"Unregistered scaling: {self.settings.scaling}")
        univariate = [x for x in signals if x.ndim == 1]
        self.tau_ = self.settings.tau or _ami_delay(univariate) or self.settings.fallback_tau
        self.dimension_ = self.settings.dimension or _fnn_dimension(univariate, self.tau_) or self.settings.fallback_dimension
        return self

    def _scaled(self, values: np.ndarray) -> np.ndarray:
        if self.settings.scaling == "per_window":
            scale = np.std(values, axis=0, ddof=1)
            scale = np.asarray(scale)
            scale = np.where(scale < 1e-12, 1.0, scale)
            return values / scale
        if self.scale_ is None:
            raise RuntimeError("TopologyExtractor must be fitted")
        return values / self.scale_

    def diagram(self, window: Window) -> list[np.ndarray]:
        if self.tau_ is None or self.dimension_ is None:
            raise RuntimeError("TopologyExtractor must be fitted")
        values = self._scaled(window_signal(window, self.settings.signal))
        points = delay_embedding(values, self.tau_, self.dimension_)
        return persistence_diagrams(points, coeff=self.settings.coeff)

    def transform(self, windows: Sequence[Window]) -> pd.DataFrame:
        rows = []
        for window in windows:
            diagrams = self.diagram(window)
            row: dict[str, float] = {}
            for dimension in self.settings.homology_dimensions:
                row.update(_diagram_summary(diagrams[dimension], dimension))
            rows.append(row)
        return pd.DataFrame(rows, index=[w.window_id for w in windows]).fillna(0.0)

    def metadata(self) -> dict[str, Any]:
        return {
            "signal": self.settings.signal, "tau": self.tau_, "dimension": self.dimension_,
            "scaling": self.settings.scaling, "homology_dimensions": list(self.settings.homology_dimensions),
            "scale": None if self.scale_ is None else self.scale_.tolist(),
        }


def metadata_frame(windows: Sequence[Window]) -> pd.DataFrame:
    return pd.DataFrame([{
        "window_id": w.window_id, "dataset": w.dataset, "sensor_id": w.sensor_id, "row": w.row,
        "column": w.column, "offset_D": w.offset_D, "start_s": w.start_s, "end_s": w.end_s,
        "label": w.label, "regime": w.regime,
    } for w in windows]).set_index("window_id")


def crossed_splits(windows: Sequence[Window]) -> list[dict[str, Any]]:
    meta = metadata_frame(windows)
    splits = []
    for column in sorted(meta["column"].unique()):
        # Training windows must END before the registered 2,400 s holdout (FIX-2026-11-30-D).
        # For the primary 120 s windows this is identical to start_s < 2400 (last end 2399.5 s).
        train_ids = meta[(meta.column != column) & (meta.end_s < 2400.0)].index.tolist()
        test_ids = meta[(meta.column == column) & (meta.start_s >= 2400.0)].index.tolist()
        splits.append({"held_column": int(column), "train_ids": train_ids, "test_ids": test_ids})
    return splits


def save_split_manifest(path: Path, splits: Sequence[dict[str, Any]], task: str) -> None:
    payload = {"task": task, "frozen_before_model_fit": True, "folds": list(splits)}
    write_json(path, payload)


def _metric(y: np.ndarray, score: np.ndarray) -> dict[str, float]:
    pred = (score >= 0.5).astype(int)
    return {
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "roc_auc": float(roc_auc_score(y, score)) if len(np.unique(y)) == 2 else float("nan"),
        "brier": float(brier_score_loss(y, score)),
        "ece": expected_calibration_error(y, score),
    }


def expected_calibration_error(y: np.ndarray, score: np.ndarray, bins: int = 10) -> float:
    edges = np.linspace(0, 1, bins + 1)
    total = len(y)
    result = 0.0
    for lower, upper in zip(edges[:-1], edges[1:]):
        mask = (score >= lower) & (score < upper if upper < 1 else score <= upper)
        if mask.any():
            result += float(mask.mean()) * abs(float(np.mean(y[mask])) - float(np.mean(score[mask])))
    return result if total else float("nan")


def calibration_slope_intercept(y: np.ndarray, score: np.ndarray) -> dict[str, float]:
    clipped = np.clip(score, 1e-6, 1 - 1e-6)
    logit = np.log(clipped / (1 - clipped)).reshape(-1, 1)
    model = LogisticRegression(C=1e6, solver="lbfgs").fit(logit, y)
    return {"calibration_intercept": float(model.intercept_[0]), "calibration_slope": float(model.coef_[0, 0])}


def grouped_splits(groups: np.ndarray, maximum: int = 4) -> list[tuple[np.ndarray, np.ndarray]]:
    unique = np.unique(groups)
    n_splits = min(maximum, len(unique))
    if n_splits < 2:
        raise ValueError("At least two training groups are required")
    dummy = np.zeros(len(groups))
    return list(GroupKFold(n_splits=n_splits).split(dummy, groups=groups))


def model_candidates(kind: str, seed: int, config: dict[str, Any]) -> Iterable[tuple[dict[str, Any], Any]]:
    if kind == "logistic_l2":
        for C in config["models"]["primary"]["C"]:
            params = {"C": float(C)}
            model = Pipeline([
                ("scale", StandardScaler()),
                ("model", LogisticRegression(C=float(C), solver="liblinear", class_weight="balanced", max_iter=5000, random_state=seed)),
            ])
            yield params, model
    elif kind == "rbf_svm":
        grid = config["models"]["secondary"]["rbf_svm"]
        for params in ParameterGrid(grid):
            model = Pipeline([
                ("scale", StandardScaler()),
                ("model", SVC(C=float(params["C"]), gamma=params["gamma"], kernel="rbf", class_weight="balanced", probability=True, random_state=seed)),
            ])
            yield dict(params), model
    elif kind == "random_forest":
        grid = config["models"]["secondary"]["random_forest"]
        for params in ParameterGrid(grid):
            model = RandomForestClassifier(**params, class_weight="balanced", random_state=seed, n_jobs=-1)
            yield dict(params), model
    else:
        raise ValueError(f"Unknown model kind: {kind}")


def tune_model(X: np.ndarray, y: np.ndarray, groups: np.ndarray, kind: str, seed: int,
               config: dict[str, Any]) -> tuple[Any, dict[str, Any], float]:
    splits = grouped_splits(groups)
    best: tuple[float, str, dict[str, Any], Any] | None = None
    for params, candidate in model_candidates(kind, seed, config):
        scores = []
        for train_index, valid_index in splits:
            fitted = clone(candidate).fit(X[train_index], y[train_index])
            probability = fitted.predict_proba(X[valid_index])[:, 1]
            scores.append(balanced_accuracy_score(y[valid_index], probability >= 0.5))
        mean_score = float(np.mean(scores))
        key = json.dumps(params, sort_keys=True)
        if best is None or (mean_score, -len(key), key) > (best[0], -len(best[1]), best[1]):
            best = (mean_score, key, params, candidate)
    assert best is not None
    fitted = clone(best[3]).fit(X, y)
    return fitted, best[2], best[0]


def feature_matrix(feature_set: str, classical: pd.DataFrame, topology: pd.DataFrame) -> np.ndarray:
    if feature_set == "C":
        return classical.to_numpy(dtype=float)
    if feature_set == "T":
        return topology.to_numpy(dtype=float)
    if feature_set == "C+T":
        return np.concatenate([classical.to_numpy(dtype=float), topology.to_numpy(dtype=float)], axis=1)
    raise ValueError(feature_set)


def run_crossed_experiment(
    windows: Sequence[Window],
    config: dict[str, Any],
    output_dir: Path,
    task: str,
    dt: float,
    topology_settings: TopologySettings,
    model_kinds: Sequence[str] = ("logistic_l2",),
) -> tuple[pd.DataFrame, dict[str, Any]]:
    output_dir.mkdir(parents=True, exist_ok=True)
    by_id = {w.window_id: w for w in windows}
    splits = crossed_splits(windows)
    split_path = output_dir / f"{task}_split_manifest.json"
    save_split_manifest(split_path, splits, task)
    predictions = []
    fold_registry = []
    seed = int(config["environment"]["seed"])
    for fold in splits:
        train_windows = [by_id[i] for i in fold["train_ids"]]
        test_windows = [by_id[i] for i in fold["test_ids"]]
        if not train_windows or not test_windows:
            raise ValueError(f"Empty crossed fold for column {fold['held_column']}")
        classical_train = classical_features(train_windows, dt)
        classical_test = classical_features(test_windows, dt)
        topo = TopologyExtractor(topology_settings).fit(train_windows)
        topology_train = topo.transform(train_windows)
        topology_test = topo.transform(test_windows)
        y_train = np.array([w.label for w in train_windows], dtype=int)
        groups = np.array([f"c{w.column}_b{int(w.start_s // 600)}" for w in train_windows])
        y_test = np.array([w.label for w in test_windows], dtype=int)
        for model_kind in model_kinds:
            for feature_set in ("C", "T", "C+T"):
                X_train = feature_matrix(feature_set, classical_train, topology_train)
                X_test = feature_matrix(feature_set, classical_test, topology_test)
                model, params, cv_score = tune_model(X_train, y_train, groups, model_kind, seed + int(fold["held_column"]), config)
                probability = model.predict_proba(X_test)[:, 1]
                for window, true, score in zip(test_windows, y_test, probability):
                    predictions.append({
                        "task": task, "model": model_kind, "feature_set": feature_set,
                        "window_id": window.window_id, "column": window.column, "start_s": window.start_s,
                        "cluster": f"c{window.column}_t{window.start_s:.1f}",
                        "y_true": int(true), "probability": float(score),
                    })
                fold_registry.append({
                    "held_column": fold["held_column"], "model": model_kind, "feature_set": feature_set,
                    "selected_parameters": params, "inner_cv_balanced_accuracy": cv_score,
                    "topology": topo.metadata(), "train_n": len(train_windows), "test_n": len(test_windows),
                })
    prediction_frame = pd.DataFrame(predictions)
    prediction_frame.to_csv(output_dir / f"{task}_predictions.csv", index=False)
    metrics: dict[str, Any] = {"task": task, "split_manifest_sha256": sha256(split_path), "models": {}, "fold_registry": fold_registry}
    for (model_kind, feature_set), part in prediction_frame.groupby(["model", "feature_set"]):
        y = part.y_true.to_numpy(dtype=int)
        score = part.probability.to_numpy(dtype=float)
        metrics["models"].setdefault(model_kind, {})[feature_set] = {**_metric(y, score), **calibration_slope_intercept(y, score), "n": len(part)}
    write_json(output_dir / f"{task}_metrics.json", metrics)
    return prediction_frame, metrics


def cluster_bootstrap_delta(predictions: pd.DataFrame, feature_a: str, feature_b: str,
                            replicates: int, seed: int, model: str = "logistic_l2") -> dict[str, Any]:
    chosen = predictions[predictions.model == model]
    a = chosen[chosen.feature_set == feature_a].set_index("window_id")
    b = chosen[chosen.feature_set == feature_b].set_index("window_id")
    common = a.index.intersection(b.index)
    a, b = a.loc[common], b.loc[common]
    clusters = sorted(a.cluster.unique())
    rng = np.random.default_rng(seed)
    deltas = []
    for _ in range(replicates):
        sampled = rng.choice(clusters, size=len(clusters), replace=True)
        ia = np.concatenate([np.flatnonzero(a.cluster.to_numpy() == cluster) for cluster in sampled])
        ib = np.concatenate([np.flatnonzero(b.cluster.to_numpy() == cluster) for cluster in sampled])
        ba_a = balanced_accuracy_score(a.y_true.to_numpy()[ia], a.probability.to_numpy()[ia] >= 0.5)
        ba_b = balanced_accuracy_score(b.y_true.to_numpy()[ib], b.probability.to_numpy()[ib] >= 0.5)
        deltas.append(float(ba_a - ba_b))
    observed = (
        balanced_accuracy_score(a.y_true, a.probability >= 0.5)
        - balanced_accuracy_score(b.y_true, b.probability >= 0.5)
    )
    return {
        "contrast": f"{feature_a}-{feature_b}", "observed_delta_ba": float(observed),
        "ci95": [float(np.quantile(deltas, 0.025)), float(np.quantile(deltas, 0.975))],
        "replicates": replicates, "cluster_count": len(clusters),
    }


def standardized_mean_difference(a: np.ndarray, b: np.ndarray) -> float:
    pooled = math.sqrt((float(np.var(a, ddof=1)) + float(np.var(b, ddof=1))) / 2.0)
    return 0.0 if pooled < 1e-12 else float((np.mean(a) - np.mean(b)) / pooled)


def propensity_match(classical: pd.DataFrame, windows: Sequence[Window], caliper_factor: float = 0.20,
                     variables: Sequence[str] = ("mean_u", "ti_u")) -> dict[str, Any]:
    X = classical[list(variables)].to_numpy(dtype=float)
    y = np.array([w.label for w in windows], dtype=int)
    scaler = StandardScaler().fit(X)
    z = scaler.transform(X)
    model = LogisticRegression(C=1.0, solver="liblinear").fit(z, y)
    p = np.clip(model.predict_proba(z)[:, 1], 1e-6, 1 - 1e-6)
    logits = np.log(p / (1 - p))
    lower = max(float(np.min(p[y == 0])), float(np.min(p[y == 1])))
    upper = min(float(np.max(p[y == 0])), float(np.max(p[y == 1])))
    support = (p >= lower) & (p <= upper)
    control = list(np.flatnonzero((y == 0) & support))
    treated = list(np.flatnonzero((y == 1) & support))
    if len(control) < 2 or len(treated) < 2:
        return {
            "pairs": [], "matched_indices": [], "propensity": p, "support": [lower, upper],
            "caliper": float("nan"), "smd": {name: float("nan") for name in variables},
            "model": model, "scaler": scaler,
        }
    pooled_sd = math.sqrt((float(np.var(logits[control], ddof=1)) + float(np.var(logits[treated], ddof=1))) / 2.0)
    caliper = caliper_factor * pooled_sd
    candidates = []
    for i in control:
        for j in treated:
            distance = abs(float(logits[i] - logits[j]))
            if distance <= caliper:
                candidates.append((distance, i, j))
    used_control: set[int] = set()
    used_treated: set[int] = set()
    pairs = []
    for distance, i, j in sorted(candidates):
        if i not in used_control and j not in used_treated:
            used_control.add(i); used_treated.add(j)
            pairs.append((i, j, distance))
    indices = [item for pair in pairs for item in pair[:2]]
    matched = classical.iloc[indices] if indices else classical.iloc[[]]
    matched_y = y[indices] if indices else np.array([], dtype=int)
    smd = {}
    for name in variables:
        values = matched[name].to_numpy(dtype=float)
        smd[name] = standardized_mean_difference(values[matched_y == 0], values[matched_y == 1]) if len(values) else float("nan")
    return {
        "pairs": pairs, "matched_indices": indices, "propensity": p, "support": [lower, upper],
        "caliper": caliper, "smd": smd, "model": model, "scaler": scaler,
    }


def run_e2_common_support(windows: Sequence[Window], config: dict[str, Any], output_dir: Path,
                          dt: float, settings: TopologySettings,
                          matching_variables: Sequence[str] = ("mean_u", "ti_u")) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    by_id = {w.window_id: w for w in windows}
    splits = crossed_splits(windows)
    pooled = []
    matching_registry = []
    seed = int(config["environment"]["seed"])
    for fold in splits:
        train = [by_id[i] for i in fold["train_ids"]]
        test = [by_id[i] for i in fold["test_ids"]]
        c_train = classical_features(train, dt)
        match = propensity_match(c_train, train, caliper_factor=0.20, variables=matching_variables)
        matched_train = [train[i] for i in match["matched_indices"]]
        registry = {
            "held_column": fold["held_column"], "training_pairs": len(match["pairs"]),
            "training_smd": match["smd"], "support": match["support"], "caliper": match["caliper"],
        }
        matched_groups = {f"c{w.column}_b{int(w.start_s // 600)}" for w in matched_train}
        if len(match["pairs"]) < 2 or len(matched_groups) < 2:
            registry["status"] = "INSUFFICIENT_TRAINING_MATCHES"
            matching_registry.append(registry)
            continue
        topo = TopologyExtractor(settings).fit(matched_train)
        t_train = topo.transform(matched_train)
        y_train = np.array([w.label for w in matched_train], dtype=int)
        groups = np.array([f"c{w.column}_b{int(w.start_s // 600)}" for w in matched_train])
        model, params, cv_score = tune_model(t_train.to_numpy(), y_train, groups, "logistic_l2", seed + int(fold["held_column"]), config)
        c_test = classical_features(test, dt)
        X_test_match = c_test[list(matching_variables)].to_numpy(dtype=float)  # FIX-2026-11-30-A
        p_test = match["model"].predict_proba(match["scaler"].transform(X_test_match))[:, 1]
        support_mask = (p_test >= match["support"][0]) & (p_test <= match["support"][1])
        test_supported = [w for w, keep in zip(test, support_mask) if keep]
        if test_supported:
            t_test = topo.transform(test_supported)
            probability = model.predict_proba(t_test.to_numpy())[:, 1]
            for window, score in zip(test_supported, probability):
                pooled.append({
                    "window_id": window.window_id, "column": window.column, "start_s": window.start_s,
                    "pair_id": f"c{window.column}_t{window.start_s:.1f}", "y_true": window.label,
                    "probability": float(score),
                })
        registry.update(status="FIT", selected_parameters=params, inner_cv_balanced_accuracy=cv_score,
                        test_supported=len(test_supported), topology=topo.metadata())
        matching_registry.append(registry)
    pred = pd.DataFrame(pooled)
    pred.to_csv(output_dir / "E2_predictions.csv", index=False)
    complete_pairs = []
    if not pred.empty:
        complete_pairs = [name for name, group in pred.groupby("pair_id") if len(group) == 2 and set(group.y_true) == {0, 1}]
        pred = pred[pred.pair_id.isin(complete_pairs)].copy()
    minimum_pairs = int(config["tasks"]["e2_common_support"]["minimum_pairs"])
    maximum_smd = float(config["tasks"]["e2_common_support"]["maximum_absolute_smd"])
    # Amendment LIVE-E2-003 (PI-approved 2026-11-30, recorded before any E2 output existed):
    # the >= minimum_pairs requirement applies to propensity-matched U-W pairs inside EVERY
    # training fold (where matching is performed), not to held-out test pairs (max 6 x 9 = 54).
    fit_rows = [row for row in matching_registry if row.get("status") == "FIT"]
    all_folds_fit = len(fit_rows) == len(splits) and len(splits) > 0
    sample_size_pass = all_folds_fit and all(int(row["training_pairs"]) >= minimum_pairs for row in fit_rows)
    balance_pass = all_folds_fit and all(
        all(abs(float(value)) < maximum_smd for value in row.get("training_smd", {}).values())
        for row in fit_rows
    )
    gate_pass = sample_size_pass and balance_pass and len(complete_pairs) >= 2
    result: dict[str, Any] = {
        "status": "ESTIMABLE" if gate_pass else "NOT_ESTIMABLE",
        "gate_rule": "LIVE-E2-003: every training fold FIT with >= minimum_pairs matched pairs and all |SMD| < maximum_absolute_smd",
        "matching_variables": list(matching_variables),
        "minimum_training_pairs_per_fold": min((int(r["training_pairs"]) for r in matching_registry), default=0),
        "complete_test_pairs": len(complete_pairs), "minimum_pairs": minimum_pairs,
        "all_folds_fit": all_folds_fit, "sample_size_pass": sample_size_pass,
        "balance_pass": balance_pass, "maximum_absolute_smd": maximum_smd,
        "matching_registry": matching_registry,
    }
    if gate_pass:
        y = pred.y_true.to_numpy(dtype=int)
        score = pred.probability.to_numpy(dtype=float)
        result["metrics"] = _metric(y, score)
        result["permutation"] = paired_permutation_test(pred, int(config["statistics"]["permutation_replicates"]), seed + 2)
        strong_ba = float(config["statistics"]["h2_strong_ba"])
        result["h2_strong_support"] = bool(result["metrics"]["balanced_accuracy"] >= strong_ba
                                           and result["permutation"]["p_value"] < float(config["statistics"]["alpha"]))
    write_json(output_dir / "E2_common_support.json", result)
    return result


def paired_permutation_test(pred: pd.DataFrame, replicates: int, seed: int) -> dict[str, Any]:
    observed = balanced_accuracy_score(pred.y_true, pred.probability >= 0.5)
    rng = np.random.default_rng(seed)
    null = []
    groups = [group.copy() for _, group in pred.groupby("pair_id")]
    for _ in range(replicates):
        ys = []; scores = []
        for group in groups:
            y = group.y_true.to_numpy(dtype=int).copy()
            if rng.random() < 0.5:
                y = y[::-1]
            ys.extend(y.tolist()); scores.extend(group.probability.tolist())
        null.append(balanced_accuracy_score(ys, np.asarray(scores) >= 0.5))
    p_value = (1 + sum(value >= observed for value in null)) / (replicates + 1)
    return {"observed_ba": float(observed), "p_value": float(p_value), "replicates": replicates}


def ph_crosscheck(windows: Sequence[Window], settings: TopologySettings, fraction: float,
                  tolerance: float, seed: int, output_path: Path) -> dict[str, Any]:
    try:
        import gudhi
    except ImportError as exc:
        raise RuntimeError("gudhi is required for the registered G2 cross-implementation check") from exc
    extractor = TopologyExtractor(settings).fit(windows)
    rng = np.random.default_rng(seed)
    count = max(1, int(round(len(windows) * fraction)))
    selected = rng.choice(len(windows), size=count, replace=False)
    rows = []
    for index in selected:
        window = windows[int(index)]
        values = extractor._scaled(window_signal(window, settings.signal))
        points = delay_embedding(values, int(extractor.tau_), int(extractor.dimension_))
        ripser_diagrams = persistence_diagrams(points, coeff=settings.coeff)
        complex_ = gudhi.RipsComplex(points=points).create_simplex_tree(max_dimension=2)
        complex_.persistence(homology_coeff_field=settings.coeff, min_persistence=-1.0)
        row = {"window_id": window.window_id, "pass": True, "max_abs_difference": 0.0}
        for dimension in (0, 1):
            a = ripser_diagrams[dimension]
            a = a[np.isfinite(a[:, 1])]
            b = complex_.persistence_intervals_in_dimension(dimension)
            b = b[np.isfinite(b[:, 1])]
            # FIX-2026-11-30-E: compare only positive-persistence intervals. GUDHI with
            # min_persistence=-1 also lists zero-length pairs (birth == death) that Ripser omits;
            # they carry no topological information. Tolerance (1e-5) unchanged.
            row[f"H{dimension}_zero_length_ripser"] = int(np.sum(a[:, 1] <= a[:, 0])) if len(a) else 0
            row[f"H{dimension}_zero_length_gudhi"] = int(np.sum(b[:, 1] <= b[:, 0])) if len(b) else 0
            a = a[a[:, 1] > a[:, 0]] if len(a) else a
            b = b[b[:, 1] > b[:, 0]] if len(b) else b
            a = a[np.lexsort((a[:, 1], a[:, 0]))] if len(a) else a
            b = b[np.lexsort((b[:, 1], b[:, 0]))] if len(b) else b
            if a.shape != b.shape:
                row["pass"] = False
                row[f"H{dimension}_shape_ripser"] = list(a.shape)
                row[f"H{dimension}_shape_gudhi"] = list(b.shape)
            elif a.size:
                difference = float(np.max(np.abs(a - b)))
                row["max_abs_difference"] = max(row["max_abs_difference"], difference)
                row["pass"] = bool(row["pass"] and difference <= tolerance)
        rows.append(row)
    frame = pd.DataFrame(rows)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output_path, index=False)
    return {
        "status": "PASS" if bool(frame["pass"].all()) else "FAIL", "checked_windows": len(frame),
        "fraction": fraction, "tolerance": tolerance,
        "maximum_observed_difference": float(frame.max_abs_difference.max()),
        "csv": str(output_path), "sha256": sha256(output_path), "topology": extractor.metadata(),
    }


def filter_diurnal_yaw(windows: Sequence[Window], yaw_csv: Path, threshold: int = 10) -> list[Window]:
    yaw = pd.read_csv(yaw_csv)
    column = f"eligible_{threshold}deg"
    if column not in yaw.columns:
        raise ValueError(f"Yaw evidence lacks {column}")
    eligible_starts = set((yaw.loc[yaw[column].astype(str).str.lower().isin(["true", "1"]), "window"] * 120.0).astype(float))
    return [w for w in windows if w.start_s in eligible_starts and w.regime != "excluded"]


def grouped_oof_predictions(X: np.ndarray, y: np.ndarray, groups: np.ndarray, config: dict[str, Any],
                            kind: str, seed: int) -> tuple[np.ndarray, list[dict[str, Any]]]:
    scores = np.zeros(len(y), dtype=float)
    registry = []
    for fold, (train, test) in enumerate(grouped_splits(groups, maximum=6)):
        model, params, cv = tune_model(X[train], y[train], groups[train], kind, seed + fold, config)
        scores[test] = model.predict_proba(X[test])[:, 1]
        registry.append({"fold": fold, "parameters": params, "inner_cv_ba": cv, "train_n": len(train), "test_n": len(test)})
    return scores, registry


def regime_support(windows: Sequence[Window], regimes: Sequence[str], minimum: int
                   ) -> tuple[list[Window], dict[str, Any]]:
    """Amendment LIVE-E4-004: keep regimes with >= minimum windows per class; others are NOT_ESTIMABLE."""
    counts: dict[str, dict[str, int]] = {}
    for regime in sorted(regimes):
        counts[regime] = {str(label): sum(1 for w in windows if w.regime == regime and w.label == label) for label in (0, 1)}
    insufficient = [regime for regime, values in counts.items() if min(values.values()) < minimum]
    estimable = [regime for regime in sorted(regimes) if regime not in insufficient]
    kept = [w for w in windows if w.regime in estimable]
    return kept, {"counts_by_regime_and_class": counts, "minimum": int(minimum),
                  "insufficient_regimes": insufficient, "estimable_regimes": estimable,
                  "rule": "LIVE-E4-004: regimes below minimum are NOT_ESTIMABLE and excluded; others analysed"}


def grouped_oof_predictions_refit_topology(source: Sequence[Window], source_c: pd.DataFrame, feature_set: str,
                                           y: np.ndarray, groups: np.ndarray, config: dict[str, Any],
                                           kind: str, seed: int, settings: TopologySettings
                                           ) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """Source out-of-fold scores with topology scaling/AMI/FNN fit on each training fold only (FIX-2026-11-30-C)."""
    scores = np.zeros(len(y), dtype=float)
    registry = []
    for fold, (train, test) in enumerate(grouped_splits(groups, maximum=6)):
        train_w = [source[i] for i in train]
        test_w = [source[i] for i in test]
        if feature_set == "C":
            X_train = source_c.iloc[train].to_numpy(dtype=float)
            X_test = source_c.iloc[test].to_numpy(dtype=float)
            topo_meta = None
        else:
            topo_f = TopologyExtractor(settings).fit(train_w)
            X_train = feature_matrix(feature_set, source_c.iloc[train], topo_f.transform(train_w))
            X_test = feature_matrix(feature_set, source_c.iloc[test], topo_f.transform(test_w))
            topo_meta = topo_f.metadata()
        model, params, cv = tune_model(X_train, y[train], groups[train], kind, seed + fold, config)
        scores[test] = model.predict_proba(X_test)[:, 1]
        registry.append({"fold": fold, "parameters": params, "inner_cv_ba": cv, "train_n": len(train),
                         "test_n": len(test), "topology": topo_meta})
    return scores, registry


def run_e3_e4(source: Sequence[Window], target: Sequence[Window], config: dict[str, Any],
              output_dir: Path, dt: float, settings: TopologySettings) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    source_c = classical_features(source, dt)
    target_c = classical_features(target, dt)
    topo = TopologyExtractor(settings).fit(source)
    source_t = topo.transform(source)
    target_t = topo.transform(target)
    y_source = np.array([w.label for w in source], dtype=int)
    y_target = np.array([w.label for w in target], dtype=int)
    source_groups = np.array([f"c{w.column}_b{int(w.start_s // 600)}" for w in source])
    seed = int(config["environment"]["seed"])
    predictions = []
    registry = []
    source_metrics = {}
    target_metrics = {}
    for feature_set in ("C", "T", "C+T"):
        X_source = feature_matrix(feature_set, source_c, source_t)
        X_target = feature_matrix(feature_set, target_c, target_t)
        oof, oof_registry = grouped_oof_predictions_refit_topology(
            source, source_c, feature_set, y_source, source_groups, config, "logistic_l2", seed + 30, settings)
        source_metrics[feature_set] = _metric(y_source, oof)
        model, params, cv_score = tune_model(X_source, y_source, source_groups, "logistic_l2", seed + 40, config)
        probability = model.predict_proba(X_target)[:, 1]
        for window, truth, score in zip(target, y_target, probability):
            predictions.append({
                "feature_set": feature_set, "window_id": window.window_id, "column": window.column,
                "start_s": window.start_s, "regime": window.regime,
                "macroblock_30m": f"{window.regime}:c{window.column}:b{int(window.start_s // 1800)}",
                "macroblock_60m": f"{window.regime}:c{window.column}:b{int(window.start_s // 3600)}",
                "y_true": int(truth), "probability": float(score),
            })
        registry.append({"feature_set": feature_set, "parameters": params, "inner_cv_ba": cv_score, "source_oof": oof_registry})
        target_metrics[feature_set] = {}
        for regime in sorted({w.regime for w in target}):
            mask = np.array([w.regime == regime for w in target])
            target_metrics[feature_set][regime] = {
                **_metric(y_target[mask], probability[mask]),
                **calibration_slope_intercept(y_target[mask], probability[mask]),
            }
            target_metrics[feature_set][regime]["ood_loss_ba"] = float(
                source_metrics[feature_set]["balanced_accuracy"] - target_metrics[feature_set][regime]["balanced_accuracy"]
            )
    prediction_frame = pd.DataFrame(predictions)
    prediction_frame.to_csv(output_dir / "E4_zero_shot_predictions.csv", index=False)
    result = {
        "source_task": "neutral_row1_vs_row4", "target_task": "diurnal_row1_vs_row4",
        "depth_matched": True, "zero_shot": True, "topology": topo.metadata(),
        "source_grouped_oof": source_metrics, "target_by_regime": target_metrics,
        "fit_registry": registry, "target_windows": len(target),
    }
    write_json(output_dir / "E3_E4_zero_shot_metrics.json", result)
    return result


def ood_bootstrap_contrasts(predictions: pd.DataFrame, source_metrics: dict[str, Any],
                            replicates: int, seed: int, cluster_column: str) -> dict[str, Any]:
    result: dict[str, Any] = {}
    regimes = sorted(predictions["regime"].unique())
    rng = np.random.default_rng(seed)
    for regime in regimes:
        part = predictions[predictions.regime == regime]
        pivots = {
            feature: data.set_index("window_id")
            for feature, data in part.groupby("feature_set")
        }
        common = pivots["C"].index
        for feature in ("T", "C+T"):
            common = common.intersection(pivots[feature].index)
        clusters = sorted(pivots["C"].loc[common, cluster_column].unique())
        draws: dict[str, list[float]] = {"T": [], "C+T": []}
        for _ in range(replicates):
            sampled = rng.choice(clusters, size=len(clusters), replace=True)
            indices = np.concatenate([
                np.flatnonzero(pivots["C"].loc[common, cluster_column].to_numpy() == cluster)
                for cluster in sampled
            ])
            c = pivots["C"].loc[common]
            c_ba = balanced_accuracy_score(c.y_true.to_numpy()[indices], c.probability.to_numpy()[indices] >= 0.5)
            c_loss = source_metrics["C"]["balanced_accuracy"] - c_ba
            for feature in ("T", "C+T"):
                other = pivots[feature].loc[common]
                other_ba = balanced_accuracy_score(other.y_true.to_numpy()[indices], other.probability.to_numpy()[indices] >= 0.5)
                other_loss = source_metrics[feature]["balanced_accuracy"] - other_ba
                draws[feature].append(float(c_loss - other_loss))
        result[regime] = {}
        for feature, values in draws.items():
            c = pivots["C"].loc[common]
            other = pivots[feature].loc[common]
            c_ba = balanced_accuracy_score(c.y_true, c.probability >= 0.5)
            other_ba = balanced_accuracy_score(other.y_true, other.probability >= 0.5)
            observed = (
                source_metrics["C"]["balanced_accuracy"] - c_ba
                - (source_metrics[feature]["balanced_accuracy"] - other_ba)
            )
            result[regime][feature] = {
                "observed_classical_loss_minus_feature_loss": float(observed),
                "ci95": [float(np.quantile(values, 0.025)), float(np.quantile(values, 0.975))],
                "replicates": replicates, "clusters": len(clusters), "cluster_definition": cluster_column,
            }
    return result


def few_shot_recalibration(predictions: pd.DataFrame, fraction: float = 0.10,
                           seed: int = 20260828) -> tuple[pd.DataFrame, dict[str, Any]]:
    rows = []
    registry: dict[str, Any] = {}
    for (feature_set, regime), part in predictions.groupby(["feature_set", "regime"]):
        starts = np.array(sorted(part.start_s.unique()), dtype=float)
        calibration_count = max(1, int(math.ceil(len(starts) * fraction)))
        calibration_starts = set(starts[:calibration_count].tolist())
        calibration = part[part.start_s.isin(calibration_starts)]
        test = part[~part.start_s.isin(calibration_starts)]
        if calibration.y_true.nunique() < 2 or test.y_true.nunique() < 2:
            registry[f"{feature_set}:{regime}"] = {"status": "NOT_ESTIMABLE"}
            continue
        cal_score = np.clip(calibration.probability.to_numpy(dtype=float), 1e-6, 1 - 1e-6)
        test_score = np.clip(test.probability.to_numpy(dtype=float), 1e-6, 1 - 1e-6)
        cal_logit = np.log(cal_score / (1 - cal_score)).reshape(-1, 1)
        test_logit = np.log(test_score / (1 - test_score)).reshape(-1, 1)
        calibrator = LogisticRegression(C=1e6, solver="lbfgs", random_state=seed).fit(cal_logit, calibration.y_true)
        recalibrated = calibrator.predict_proba(test_logit)[:, 1]
        for (_, record), score in zip(test.iterrows(), recalibrated):
            item = record.to_dict()
            item["probability_zero_shot"] = item.pop("probability")
            item["probability"] = float(score)
            rows.append(item)
        registry[f"{feature_set}:{regime}"] = {
            "status": "COMPLETED", "calibration_fraction": fraction,
            "calibration_time_blocks": calibration_count, "calibration_n": len(calibration), "test_n": len(test),
            "metrics": _metric(test.y_true.to_numpy(dtype=int), recalibrated),
            "label": "few-shot recalibration; not zero-shot",
        }
    return pd.DataFrame(rows), registry


def run_within_diurnal_transfer(windows: Sequence[Window], config: dict[str, Any], output_dir: Path,
                                dt: float, settings: TopologySettings) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    transfer_config = config["secondary_ood"]["within_diurnal"]
    convective = set(transfer_config["convective_regimes"])
    stable = set(transfer_config["stable_regimes"])
    directions = {
        "convective_to_stable": (convective, stable),
        "stable_to_convective": (stable, convective),
    }
    seed = int(config["environment"]["seed"])
    predictions = []
    result: dict[str, Any] = {"label": "secondary within-diurnal transfer", "directions": {}}
    for direction, (train_regimes, test_regimes) in directions.items():
        train = [w for w in windows if w.regime in train_regimes]
        test = [w for w in windows if w.regime in test_regimes]
        c_train = classical_features(train, dt)
        c_test = classical_features(test, dt)
        topo = TopologyExtractor(settings).fit(train)
        t_train = topo.transform(train)
        t_test = topo.transform(test)
        y_train = np.array([w.label for w in train], dtype=int)
        y_test = np.array([w.label for w in test], dtype=int)
        groups = np.array([f"c{w.column}_b{int(w.start_s // 1800)}" for w in train])
        result["directions"][direction] = {"train_regimes": sorted(train_regimes), "test_regimes": sorted(test_regimes), "features": {}}
        for feature_set in ("C", "T", "C+T"):
            X_train = feature_matrix(feature_set, c_train, t_train)
            X_test = feature_matrix(feature_set, c_test, t_test)
            model, params, cv_score = tune_model(X_train, y_train, groups, "logistic_l2", seed + 50, config)
            probability = model.predict_proba(X_test)[:, 1]
            feature_result = {"overall": _metric(y_test, probability), "parameters": params, "inner_cv_ba": cv_score, "by_regime": {}}
            for regime in sorted(test_regimes):
                mask = np.array([w.regime == regime for w in test])
                feature_result["by_regime"][regime] = _metric(y_test[mask], probability[mask])
            result["directions"][direction]["features"][feature_set] = feature_result
            for window, truth, score in zip(test, y_test, probability):
                predictions.append({
                    "direction": direction, "feature_set": feature_set, "window_id": window.window_id,
                    "regime": window.regime, "column": window.column, "start_s": window.start_s,
                    "y_true": int(truth), "probability": float(score),
                })
        result["directions"][direction]["topology"] = topo.metadata()
    pd.DataFrame(predictions).to_csv(output_dir / "within_diurnal_predictions.csv", index=False)
    write_json(output_dir / "within_diurnal_metrics.json", result)
    return result


def bootstrap_ci(values: np.ndarray, clusters: np.ndarray, replicates: int, seed: int,
                 statistic: Any = np.median) -> tuple[float, float, float]:
    unique = np.unique(clusters)
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(replicates):
        sampled = rng.choice(unique, size=len(unique), replace=True)
        indices = np.concatenate([np.flatnonzero(clusters == cluster) for cluster in sampled])
        draws.append(float(statistic(values[indices])))
    return float(statistic(values)), float(np.quantile(draws, 0.025)), float(np.quantile(draws, 0.975))


def run_e5_depth(windows: Sequence[Window], config: dict[str, Any], output_dir: Path,
                 settings: TopologySettings) -> pd.DataFrame:
    output_dir.mkdir(parents=True, exist_ok=True)
    extractor = TopologyExtractor(settings).fit(windows)
    topology = extractor.transform(windows)
    meta = metadata_frame(windows)
    joined = meta.join(topology)
    rows = []
    seed = int(config["environment"]["seed"])
    for row, part in joined.groupby("row"):
        clusters = np.array([f"c{c}_t{t}" for c, t in zip(part.column, part.start_s)])
        estimate, lower, upper = bootstrap_ci(part["H1_total"].to_numpy(), clusters, 2000, seed + int(row))
        rows.append({"row": int(row), "median_H1_total": estimate, "ci95_low": lower, "ci95_high": upper, "n_windows": len(part)})
    result = pd.DataFrame(rows).sort_values("row")
    result.to_csv(output_dir / "E5_wake_depth.csv", index=False)
    write_json(output_dir / "E5_metadata.json", {"topology": extractor.metadata(), "status": "COMPLETED"})
    return result


def run_e6_robustness(raw_neutral: pd.DataFrame, config: dict[str, Any], output_dir: Path,
                      base_settings: TopologySettings) -> pd.DataFrame:
    output_dir.mkdir(parents=True, exist_ok=True)
    registered = config["robustness_registered"]
    rows = []
    for experiment in registered:
        experiment_id = str(experiment["id"])
        for value in experiment["values"]:
            settings = base_settings
            window_seconds = 120
            sampling_dt = 0.5
            offset_D = -1.0
            if experiment_id == "homology_dimension":
                settings = replace(settings, homology_dimensions=(0,) if value == "H0_only" else (1,))
            elif experiment_id == "signal":
                settings = replace(settings, signal=str(value))
            elif experiment_id == "window_seconds":
                window_seconds = int(value)
            elif experiment_id == "tau_samples":
                settings = replace(settings, tau=int(value))
            elif experiment_id == "embedding_dimension":
                settings = replace(settings, dimension=int(value))
            elif experiment_id == "scaling":
                settings = replace(settings, scaling=str(value))
            elif experiment_id == "sampling_dt_s":
                sampling_dt = float(value)
            elif experiment_id == "sensor_offset_D":
                offset_D = float(value)
            else:
                raise ValueError(f"Unregistered robustness experiment: {experiment_id}")
            windows = make_windows(
                raw_neutral, 1, 6, offset_D, window_seconds=window_seconds,
                overlap=0.0, sampling_dt_s=sampling_dt,
            )
            slug = str(value).replace("-", "m").replace(".", "p").replace("+", "plus")
            variant_dir = output_dir / experiment_id / slug
            _, metrics = run_crossed_experiment(
                windows, config, variant_dir, f"E6_{experiment_id}_{slug}", sampling_dt,
                settings, model_kinds=("logistic_l2",),
            )
            for feature_set, metric in metrics["models"]["logistic_l2"].items():
                rows.append({
                    "experiment": experiment_id, "value": value, "feature_set": feature_set,
                    "balanced_accuracy": metric["balanced_accuracy"], "roc_auc": metric["roc_auc"],
                    "brier": metric["brier"], "ece": metric["ece"], "n": metric["n"],
                })
    result = pd.DataFrame(rows)
    result.to_csv(output_dir / "E6_registered_robustness.csv", index=False)
    write_json(output_dir / "E6_registry.json", {
        "status": "COMPLETED", "registered_experiments": registered,
        "rows": len(result), "no_claim_selection": True,
    })
    return result


def benjamini_hochberg(p_values: Sequence[float]) -> list[float]:
    p = np.asarray(p_values, dtype=float)
    order = np.argsort(p)
    ranked = p[order]
    adjusted = np.minimum.accumulate((ranked * len(p) / np.arange(1, len(p) + 1))[::-1])[::-1]
    adjusted = np.clip(adjusted, 0, 1)
    result = np.empty_like(adjusted)
    result[order] = adjusted
    return result.tolist()


def make_qc_figure(frame: pd.DataFrame, output_path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    summary = frame[np.isclose(frame.offset_D, -1.0)].groupby("row").agg(mean_u=("u", "mean"), sd_u=("u", "std")).reset_index()
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
    axes[0].plot(summary.row, summary.mean_u, marker="o")
    axes[0].set(xlabel="Turbine row", ylabel="Mean u (m/s)", title="Mean streamwise velocity")
    axes[1].plot(summary.row, summary.sd_u, marker="o", color="#c44e52")
    axes[1].set(xlabel="Turbine row", ylabel="SD u (m/s)", title="Streamwise variability")
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=180)
    plt.close(fig)
