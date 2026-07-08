#!/usr/bin/env python3
"""
Minimal raw-to-label pipeline for dog activity tasks.

What this script does:
1. Loads raw IMU, Polar and Temperature logs.
2. Cleans and time-aligns sensor streams.
3. Builds windowed TSFEL features for sensors.
4. Optionally loads pre-windowed visual features (visual_* columns).
5. Builds modality tables: sensors, visual, multimodal.
6. Picks the best saved model per task from model_registry.csv.
7. Produces labeled window outputs.

This script intentionally stays small and explicit so it is easy to read.
"""

from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path
from typing import Any, Dict, Iterator, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import tsfel


EPS = 1e-9
WINDOW_COLS = ["window_index", "window_start_sec", "window_end_sec", "window_length_sec"]


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for raw inputs, model registry, and output options."""
    p = argparse.ArgumentParser(description="Minimal raw-data preprocessing + labeling pipeline.")
    p.add_argument("--imu-csv", type=Path, default=None, help="Raw IMU CSV with timestamp, acc*, giro* columns.")
    p.add_argument("--polar-csv", type=Path, default=None, help="Raw Polar CSV with Timestamp and Heart Rate (BPM).")
    p.add_argument("--temperature-csv", type=Path, default=None, help="Raw temperature CSV with timestamp and temp_*.")
    p.add_argument(
        "--visual-window-csv",
        type=Path,
        default=None,
        help="Optional pre-windowed visual features CSV containing visual_* columns.",
    )
    p.add_argument(
        "--registry-csv",
        type=Path,
        default=Path("inference_runtime") / "model_registry.csv",
        help="Model registry CSV with task/dataset/macro_f1/pt_file columns.",
    )
    p.add_argument(
        "--tasks",
        type=str,
        default="activity,activity_level",
        help="Comma-separated tasks to run (e.g. activity,activity_level).",
    )
    p.add_argument("--window-seconds", type=float, default=3.0, help="Window length in seconds.")
    p.add_argument("--step-seconds", type=float, default=1.0, help="Window step in seconds.")
    p.add_argument("--merge-tolerance-seconds", type=float, default=2.0, help="Polar-temp nearest merge tolerance.")
    p.add_argument(
        "--output-dir",
        type=Path,
        default=Path("analysis_outputs") / "minimal_raw_to_labels",
        help="Output root folder.",
    )
    p.add_argument("--run-name", type=str, default="run_001", help="Subfolder name under output-dir.")
    return p.parse_args()


def require_columns(df: pd.DataFrame, required: list[str], path: Path) -> None:
    """Validate that a DataFrame contains all required columns."""
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns {missing} in {path}")


def sampling_rate_from_time(seconds: pd.Series) -> float:
    """Estimate sampling frequency (Hz) from a seconds timeline."""
    diffs = seconds.diff().dropna()
    diffs = diffs[(diffs > 0) & (diffs < 60)]
    if diffs.empty:
        return 1.0
    median_step = float(diffs.median())
    if median_step <= 0:
        return 1.0
    return 1.0 / median_step


def iter_windows(start_sec: float, end_sec: float, window_sec: float, step_sec: float) -> Iterator[Tuple[float, float]]:
    """Yield [start,end) window boundaries for a sliding-window configuration."""
    cur = start_sec
    while cur + window_sec <= end_sec + EPS:
        yield cur, cur + window_sec
        cur += step_sec


def sanitize_feature_name(name: str) -> str:
    """Convert TSFEL feature names to safe snake-like column names."""
    clean = re.sub(r"[^0-9a-zA-Z_]+", "_", str(name)).strip("_")
    clean = re.sub(r"_+", "_", clean)
    return clean


def tsfel_features(config: dict[str, Any], series_by_name: Dict[str, pd.Series], fs: float, prefix: str) -> Dict[str, float]:
    """Extract TSFEL features for one window and return a prefixed flat dictionary."""
    frame = pd.DataFrame(series_by_name).dropna(axis=1, how="all")
    if frame.empty:
        return {}
    frame = frame.dropna(axis=0, how="any")
    if frame.shape[0] < 2:
        return {}
    try:
        ext = tsfel.time_series_features_extractor(config, frame, fs=fs, verbose=0)
    except Exception:
        return {}
    if ext.empty:
        return {}
    out: Dict[str, float] = {}
    for key, value in ext.iloc[0].to_dict().items():
        out[f"{prefix}{sanitize_feature_name(key)}"] = value
    return out


def build_tsfel_stat_temporal_config() -> dict[str, Any]:
    """Build a TSFEL config restricted to statistical + temporal domains."""
    cfg = tsfel.get_features_by_domain("statistical")
    cfg.update(tsfel.get_features_by_domain("temporal"))
    return cfg


def basic_stats(series: pd.Series, prefix: str, base: str) -> Dict[str, float]:
    """Compute simple fallback statistics when TSFEL cannot extract a window."""
    vals = pd.to_numeric(series, errors="coerce").dropna()
    if vals.empty:
        return {}
    return {
        f"{prefix}{base}_mean": float(vals.mean()),
        f"{prefix}{base}_std": float(vals.std(ddof=0)),
    }


def load_imu_stream(path: Path) -> tuple[pd.DataFrame, float]:
    """Load and clean IMU CSV, then compute acc/gyro magnitude and sampling rate."""
    df = pd.read_csv(path)
    require_columns(df, ["timestamp", "accx", "accy", "accz", "girox", "giroy", "giroz"], path)
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    for col in ["accx", "accy", "accz", "girox", "giroy", "giroz"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["timestamp"]).sort_values("timestamp").reset_index(drop=True)
    df["acc_mag"] = np.sqrt(df["accx"] ** 2 + df["accy"] ** 2 + df["accz"] ** 2)
    df["gyro_mag"] = np.sqrt(df["girox"] ** 2 + df["giroy"] ** 2 + df["giroz"] ** 2)
    df = df.dropna(subset=["acc_mag", "gyro_mag"]).reset_index(drop=True)
    if df.empty:
        raise RuntimeError(f"No usable IMU rows in {path}")
    rel = (df["timestamp"] - df["timestamp"].iloc[0]).dt.total_seconds()
    fs = sampling_rate_from_time(rel)
    return df, fs


def load_polar(path: Path) -> pd.DataFrame:
    """Load and clean Polar heart-rate CSV."""
    df = pd.read_csv(path)
    require_columns(df, ["Timestamp", "Heart Rate (BPM)"], path)
    df["timestamp"] = pd.to_datetime(df["Timestamp"], errors="coerce")
    df["Heart Rate (BPM)"] = pd.to_numeric(df["Heart Rate (BPM)"], errors="coerce")
    df = df.dropna(subset=["timestamp"]).sort_values("timestamp").reset_index(drop=True)
    return df[["timestamp", "Heart Rate (BPM)"]]


def load_temperature(path: Path) -> pd.DataFrame:
    """Load and clean temperature CSV, keeping timestamp and available temperature columns."""
    df = pd.read_csv(path)
    require_columns(df, ["timestamp"], path)
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    for col in ["temp_objeto", "temp_ambiente"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["timestamp"]).sort_values("timestamp").reset_index(drop=True)
    keep = ["timestamp"] + [c for c in ["temp_objeto", "temp_ambiente"] if c in df.columns]
    return df[keep]


def build_physio_stream(
    polar_df: Optional[pd.DataFrame],
    temp_df: Optional[pd.DataFrame],
    tolerance_sec: float,
) -> tuple[Optional[pd.DataFrame], float]:
    """Align Polar and temperature streams by nearest timestamp and estimate sampling rate."""
    if polar_df is None and temp_df is None:
        return None, 1.0

    if polar_df is not None and temp_df is not None:
        merged = pd.merge_asof(
            polar_df.sort_values("timestamp"),
            temp_df.sort_values("timestamp"),
            on="timestamp",
            direction="nearest",
            tolerance=pd.Timedelta(seconds=float(tolerance_sec)),
        )
    elif polar_df is not None:
        merged = polar_df.copy()
        merged["temp_objeto"] = np.nan
        merged["temp_ambiente"] = np.nan
    else:
        merged = temp_df.copy()  # type: ignore[assignment]
        merged["Heart Rate (BPM)"] = np.nan

    if "temp_objeto" in merged.columns and "temp_ambiente" in merged.columns:
        merged["temp_value"] = merged["temp_objeto"].combine_first(merged["temp_ambiente"])
    elif "temp_objeto" in merged.columns:
        merged["temp_value"] = merged["temp_objeto"]
    elif "temp_ambiente" in merged.columns:
        merged["temp_value"] = merged["temp_ambiente"]
    else:
        merged["temp_value"] = np.nan

    merged = merged.dropna(subset=["timestamp"]).sort_values("timestamp").reset_index(drop=True)
    merged = merged.drop_duplicates(subset=["timestamp"], keep="first").reset_index(drop=True)
    merged = merged.dropna(subset=["Heart Rate (BPM)", "temp_value"], how="all").reset_index(drop=True)
    if merged.empty:
        return None, 1.0

    rel = (merged["timestamp"] - merged["timestamp"].iloc[0]).dt.total_seconds()
    fs = sampling_rate_from_time(rel)
    return merged, fs


def add_relative_seconds(df: pd.DataFrame, time_col: str, anchor: pd.Timestamp) -> pd.DataFrame:
    """Add a relative-seconds column using a shared anchor timestamp."""
    out = df.copy()
    out["rel_sec"] = (out[time_col] - anchor).dt.total_seconds()
    return out.sort_values("rel_sec").reset_index(drop=True)


def build_sensor_windows(
    imu_df: Optional[pd.DataFrame],
    imu_fs: float,
    phys_df: Optional[pd.DataFrame],
    phys_fs: float,
    window_sec: float,
    step_sec: float,
) -> pd.DataFrame:
    """Build windowed sensor feature table with imu_* + physio_* columns."""
    if imu_df is None or phys_df is None or imu_df.empty or phys_df.empty:
        return pd.DataFrame()

    tsfel_all = build_tsfel_stat_temporal_config()
    rows: list[Dict[str, Any]] = []

    start = max(float(imu_df["rel_sec"].min()), float(phys_df["rel_sec"].min()))
    end = min(float(imu_df["rel_sec"].max()), float(phys_df["rel_sec"].max()))
    idx = 0

    for w_start, w_end in iter_windows(start, end, window_sec, step_sec):
        imu_win = imu_df[(imu_df["rel_sec"] >= w_start) & (imu_df["rel_sec"] < w_end)]
        phys_win = phys_df[(phys_df["rel_sec"] >= w_start) & (phys_df["rel_sec"] < w_end)]
        if imu_win.empty or phys_win.empty:
            continue

        imu_feats = tsfel_features(
            tsfel_all,
            {"acc_mag": imu_win["acc_mag"], "gyro_mag": imu_win["gyro_mag"]},
            fs=imu_fs,
            prefix="imu_",
        )
        phys_feats = tsfel_features(
            tsfel_all,
            {"bpm": phys_win["Heart Rate (BPM)"], "temp": phys_win["temp_value"]},
            fs=phys_fs,
            prefix="physio_",
        )

        if not imu_feats:
            imu_feats.update(basic_stats(imu_win["acc_mag"], prefix="imu_", base="acc_mag"))
            imu_feats.update(basic_stats(imu_win["gyro_mag"], prefix="imu_", base="gyro_mag"))
        if not phys_feats:
            phys_feats.update(basic_stats(phys_win["Heart Rate (BPM)"], prefix="physio_", base="bpm"))
            phys_feats.update(basic_stats(phys_win["temp_value"], prefix="physio_", base="temp"))
        if not imu_feats or not phys_feats:
            continue

        rows.append(
            {
                "window_index": idx,
                "window_start_sec": float(w_start),
                "window_end_sec": float(w_end),
                "window_length_sec": float(window_sec),
                **imu_feats,
                **phys_feats,
            }
        )
        idx += 1

    return pd.DataFrame(rows)


def load_visual_windows(path: Path, window_sec: float, step_sec: float) -> pd.DataFrame:
    """Load visual window features and keep only metadata + visual_* columns."""
    df = pd.read_csv(path)
    visual_cols = [c for c in df.columns if str(c).startswith("visual_")]
    if not visual_cols:
        raise RuntimeError(f"No visual_* columns found in {path}")

    out = pd.DataFrame(index=df.index)
    if "window_index" in df.columns:
        out["window_index"] = pd.to_numeric(df["window_index"], errors="coerce").fillna(0).astype(int)
    else:
        out["window_index"] = np.arange(len(df), dtype=int)

    if "window_start_sec" in df.columns:
        out["window_start_sec"] = pd.to_numeric(df["window_start_sec"], errors="coerce")
    else:
        out["window_start_sec"] = out["window_index"].astype(float) * float(step_sec)

    if "window_end_sec" in df.columns:
        out["window_end_sec"] = pd.to_numeric(df["window_end_sec"], errors="coerce")
    else:
        out["window_end_sec"] = out["window_start_sec"] + float(window_sec)

    if "window_length_sec" in df.columns:
        out["window_length_sec"] = pd.to_numeric(df["window_length_sec"], errors="coerce").fillna(float(window_sec))
    else:
        out["window_length_sec"] = float(window_sec)

    for col in visual_cols:
        out[col] = pd.to_numeric(df[col], errors="coerce")

    return out


def fuse_sensor_visual(sensor_df: pd.DataFrame, visual_df: pd.DataFrame) -> pd.DataFrame:
    """Fuse sensors and visual windows by nearest window_start_sec."""
    if sensor_df.empty or visual_df.empty:
        return pd.DataFrame()
    left = sensor_df.sort_values("window_start_sec").reset_index(drop=True)
    right = visual_df.sort_values("window_start_sec").reset_index(drop=True)
    merged = pd.merge_asof(left, right, on="window_start_sec", direction="nearest", tolerance=0.51)
    drop_cols = [c for c in merged.columns if c.endswith("_y")]
    if drop_cols:
        merged = merged.drop(columns=drop_cols)
    rename_map = {c: c[:-2] for c in merged.columns if c.endswith("_x")}
    if rename_map:
        merged = merged.rename(columns=rename_map)
    return merged


def load_payload(pt_path: Path) -> Dict[str, Any]:
    """Load a .pt payload that contains pipeline + selected_features."""
    try:
        return torch.load(pt_path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(pt_path, map_location="cpu")


def choose_best_model(registry: pd.DataFrame, task: str, datasets: list[str]) -> pd.Series:
    """Pick the highest-macro_f1 model for a task among available modality datasets."""
    cand = registry[(registry["task"] == task) & (registry["dataset"].isin(datasets))].copy()
    if cand.empty:
        raise RuntimeError(f"No registry model available for task={task} and datasets={datasets}")
    cand["macro_f1"] = pd.to_numeric(cand["macro_f1"], errors="coerce")
    cand = cand.sort_values("macro_f1", ascending=False)
    return cand.iloc[0]


def predict_with_payload(df: pd.DataFrame, payload: Dict[str, Any], label_col: str) -> pd.DataFrame:
    """Run one payload model on a feature table and return labeled window predictions."""
    selected = [str(c) for c in payload.get("selected_features", [])]
    if not selected:
        raise RuntimeError("Payload does not include selected_features.")

    x = df.reindex(columns=selected, fill_value=np.nan).apply(pd.to_numeric, errors="coerce")
    has_any_signal = x.notna().any(axis=1)

    out = df[WINDOW_COLS].copy()
    out[label_col] = "unlabeled_no_features"
    out["confidence"] = np.nan

    if has_any_signal.any():
        pipe = payload["pipeline"]
        valid_idx = out.index[has_any_signal]
        x_valid = x.loc[valid_idx]
        pred = pd.Series(pipe.predict(x_valid), index=valid_idx, dtype="object").astype(str)
        out.loc[valid_idx, label_col] = pred

        if hasattr(pipe, "predict_proba"):
            try:
                probs = np.asarray(pipe.predict_proba(x_valid))
                if probs.ndim == 2 and probs.shape[0] == len(valid_idx):
                    out.loc[valid_idx, "confidence"] = probs.max(axis=1)
            except Exception:
                pass

    return out


def main() -> None:
    """Execute full minimal preprocessing + labeling workflow."""
    args = parse_args()

    if args.imu_csv is None and args.polar_csv is None and args.temperature_csv is None and args.visual_window_csv is None:
        raise ValueError("Provide at least raw sensors and/or --visual-window-csv.")
    if not args.registry_csv.exists():
        raise FileNotFoundError(args.registry_csv)

    out_dir = args.output_dir / args.run_name
    (out_dir / "features").mkdir(parents=True, exist_ok=True)
    (out_dir / "labels").mkdir(parents=True, exist_ok=True)

    registry = pd.read_csv(args.registry_csv)
    for col in ["task", "dataset", "macro_f1", "pt_file"]:
        if col not in registry.columns:
            raise RuntimeError(f"Registry is missing required column: {col}")

    imu_df: Optional[pd.DataFrame] = None
    imu_fs = 1.0
    if args.imu_csv is not None:
        if not args.imu_csv.exists():
            raise FileNotFoundError(args.imu_csv)
        imu_df, imu_fs = load_imu_stream(args.imu_csv)

    polar_df = load_polar(args.polar_csv) if args.polar_csv is not None else None
    temp_df = load_temperature(args.temperature_csv) if args.temperature_csv is not None else None
    phys_df, phys_fs = build_physio_stream(polar_df, temp_df, args.merge_tolerance_seconds)

    if imu_df is not None or phys_df is not None:
        starts = []
        if imu_df is not None and not imu_df.empty:
            starts.append(imu_df["timestamp"].iloc[0])
        if phys_df is not None and not phys_df.empty:
            starts.append(phys_df["timestamp"].iloc[0])
        if starts:
            anchor = min(starts)
            if imu_df is not None and not imu_df.empty:
                imu_df = add_relative_seconds(imu_df, "timestamp", anchor)
            if phys_df is not None and not phys_df.empty:
                phys_df = add_relative_seconds(phys_df, "timestamp", anchor)

    sensors_df = build_sensor_windows(
        imu_df=imu_df,
        imu_fs=imu_fs,
        phys_df=phys_df,
        phys_fs=phys_fs,
        window_sec=args.window_seconds,
        step_sec=args.step_seconds,
    )
    sensors_df.to_csv(out_dir / "features" / "sensors_features.csv", index=False)

    visual_df = pd.DataFrame()
    if args.visual_window_csv is not None:
        if not args.visual_window_csv.exists():
            raise FileNotFoundError(args.visual_window_csv)
        visual_df = load_visual_windows(args.visual_window_csv, args.window_seconds, args.step_seconds)
    visual_df.to_csv(out_dir / "features" / "visual_features.csv", index=False)

    multimodal_df = fuse_sensor_visual(sensors_df, visual_df)
    multimodal_df.to_csv(out_dir / "features" / "multimodal_features.csv", index=False)

    frames: Dict[str, pd.DataFrame] = {
        "sensors_features": sensors_df,
        "visual_features": visual_df,
        "multimodal_features": multimodal_df,
    }
    available = [name for name, frame in frames.items() if not frame.empty]
    if not available:
        raise RuntimeError("No feature windows were generated from provided inputs.")

    tasks = [t.strip() for t in str(args.tasks).split(",") if t.strip()]
    summaries: list[dict[str, Any]] = []

    for task in tasks:
        best_row = choose_best_model(registry, task=task, datasets=available)
        model_path = Path(str(best_row["pt_file"]))
        if not model_path.is_absolute():
            model_path = (args.registry_csv.parent / model_path).resolve()
        payload = load_payload(model_path)

        dataset = str(best_row["dataset"])
        frame = frames[dataset]
        label_col = f"predicted_{task}"
        labeled = predict_with_payload(frame, payload, label_col=label_col)
        labeled["model_dataset"] = dataset
        labeled["model_family"] = str(best_row.get("family", ""))
        labeled["model_macro_f1"] = float(best_row["macro_f1"])
        labeled["model_file"] = str(model_path)

        label_csv = out_dir / "labels" / f"{task}_labels.csv"
        labeled.to_csv(label_csv, index=False)

        summaries.append(
            {
                "task": task,
                "selected_dataset": dataset,
                "selected_family": str(best_row.get("family", "")),
                "selected_macro_f1": float(best_row["macro_f1"]),
                "model_file": str(model_path),
                "rows_labeled": int(len(labeled)),
                "output_csv": str(label_csv),
            }
        )

    summary = {
        "inputs": {
            "imu_csv": str(args.imu_csv) if args.imu_csv else None,
            "polar_csv": str(args.polar_csv) if args.polar_csv else None,
            "temperature_csv": str(args.temperature_csv) if args.temperature_csv else None,
            "visual_window_csv": str(args.visual_window_csv) if args.visual_window_csv else None,
            "registry_csv": str(args.registry_csv),
        },
        "config": {
            "tasks": tasks,
            "window_seconds": float(args.window_seconds),
            "step_seconds": float(args.step_seconds),
            "merge_tolerance_seconds": float(args.merge_tolerance_seconds),
        },
        "feature_rows": {k: int(len(v)) for k, v in frames.items()},
        "task_runs": summaries,
    }
    with (out_dir / "run_summary.json").open("w", encoding="utf-8") as h:
        json.dump(summary, h, indent=2)

    print(f"Saved outputs to: {out_dir}")
    print(f"Summary: {out_dir / 'run_summary.json'}")


if __name__ == "__main__":
    main()
