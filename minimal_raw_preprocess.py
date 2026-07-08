#!/usr/bin/env python3
"""
Minimal raw preprocessing script (no model selection, no inference).

Scope:
1. Load raw signals (IMU, Polar, Temperature) and optional visual windows.
2. Preprocess and export windowed feature tables.
3. Optionally assign ground-truth labels per window from an interval label CSV.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any, Dict, Iterator, Optional, Tuple

import numpy as np
import pandas as pd
import tsfel


EPS = 1e-9
INVALID_LABEL_TOKENS = {"", "nan", "none", "null", "na", "n/a"}


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for raw inputs, windowing, and output paths."""
    p = argparse.ArgumentParser(description="Minimal preprocessing from raw logs to windowed feature CSVs.")
    p.add_argument("--imu-csv", type=Path, default=None, help="Raw IMU CSV: timestamp, accx/y/z, girox/y/z.")
    p.add_argument("--polar-csv", type=Path, default=None, help="Raw Polar CSV: Timestamp, Heart Rate (BPM).")
    p.add_argument("--temperature-csv", type=Path, default=None, help="Raw temperature CSV: timestamp, temp_*.")
    p.add_argument(
        "--visual-window-csv",
        type=Path,
        default=None,
        help="Optional pre-windowed visual CSV with visual_* columns.",
    )
    p.add_argument("--window-seconds", type=float, default=3.0, help="Window length in seconds.")
    p.add_argument("--step-seconds", type=float, default=1.0, help="Window step in seconds.")
    p.add_argument("--merge-tolerance-seconds", type=float, default=2.0, help="Nearest merge tolerance for physio.")
    p.add_argument(
        "--labels-sensor-csv",
        type=Path,
        default=None,
        help=(
            "Optional sensor-time labels CSV. Supported schemas: "
            "[video_id, activity_type, start_sensor_sec, end_sensor_sec] or legacy "
            "[Video_ID, Activity_Type, Start_Sensor_Time, End_Sensor_Time]."
        ),
    )
    p.add_argument(
        "--labels-visual-csv",
        type=Path,
        default=None,
        help=(
            "Optional visual-time labels CSV with columns: "
            "video_id, activity_type, start_video_sec, end_video_sec."
        ),
    )
    p.add_argument(
        "--labels-csv",
        type=Path,
        default=None,
        help="Legacy alias for --labels-sensor-csv using old schema.",
    )
    p.add_argument(
        "--labels-video-id",
        type=str,
        default=None,
        help="Video_ID to filter labels-csv. Required when labels file has multiple videos.",
    )
    p.add_argument(
        "--drop-unlabeled-windows",
        dest="drop_unlabeled_windows",
        action="store_true",
        help="Drop windows that do not match any label interval.",
    )
    p.add_argument(
        "--keep-unlabeled-windows",
        dest="drop_unlabeled_windows",
        action="store_false",
        help="Keep windows that do not match any label interval (default).",
    )
    p.set_defaults(drop_unlabeled_windows=False)
    p.add_argument(
        "--min-label-overlap-ratio",
        type=float,
        default=0.0,
        help="Minimum overlap ratio (0-1) between window and label interval to assign a label.",
    )
    p.add_argument(
        "--output-dir",
        type=Path,
        default=Path("analysis_outputs") / "minimal_raw_preprocess",
        help="Output root folder.",
    )
    p.add_argument("--run-name", type=str, default="run_001", help="Subfolder name under output-dir.")
    return p.parse_args()


def require_columns(df: pd.DataFrame, required: list[str], path: Path) -> None:
    """Raise an error if any required column is missing from the DataFrame."""
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns {missing} in {path}")


def sampling_rate_from_seconds(seconds: pd.Series) -> float:
    """Estimate sampling frequency (Hz) from a monotonic seconds timeline."""
    diffs = seconds.diff().dropna()
    diffs = diffs[(diffs > 0) & (diffs < 60)]
    if diffs.empty:
        return 1.0
    step = float(diffs.median())
    if step <= 0:
        return 1.0
    return 1.0 / step


def iter_windows(start_sec: float, end_sec: float, window_sec: float, step_sec: float) -> Iterator[Tuple[float, float]]:
    """Generate [start, end) intervals for sliding windows."""
    current = start_sec
    while current + window_sec <= end_sec + EPS:
        yield current, current + window_sec
        current += step_sec


def sanitize_feature_name(name: str) -> str:
    """Normalize feature names to safe ASCII column strings."""
    txt = re.sub(r"[^0-9a-zA-Z_]+", "_", str(name)).strip("_")
    txt = re.sub(r"_+", "_", txt)
    return txt


def clean_label_value(value: Any) -> Optional[str]:
    """Normalize label text and convert invalid tokens to None."""
    if value is None:
        return None
    txt = str(value).strip()
    if txt.lower() in INVALID_LABEL_TOKENS:
        return None
    return txt


def map_activity_to_level(activity_label: Optional[str]) -> Optional[str]:
    """Map activity labels to intensity levels (low/moderate/high), or None if unknown."""
    if activity_label is None:
        return None
    s = activity_label.lower()
    if "lying" in s or "sitting" in s or "standing" in s:
        return "low_activity"
    if "walking" in s or "exploring" in s:
        return "moderate_activity"
    if "trot" in s or "whirling" in s:
        return "high_activity"
    return None


def choose_label_schema(df: pd.DataFrame, schemas: list[dict[str, str]], path: Path) -> dict[str, str]:
    """Pick the first matching schema definition for a label CSV."""
    for schema in schemas:
        if all(col in df.columns for col in schema.values()):
            return schema
    raise RuntimeError(f"Could not match supported label schema for file: {path}")


def load_label_intervals_with_schema(
    path: Path,
    video_id: Optional[str],
    schemas: list[dict[str, str]],
) -> tuple[pd.DataFrame, Optional[str], dict[str, str]]:
    """Load interval labels using one of several schema variants."""
    df = pd.read_csv(path)
    schema = choose_label_schema(df, schemas, path)

    vcol = schema["video"]
    lcol = schema["label"]
    scol = schema["start"]
    ecol = schema["end"]

    work = df.copy()
    work[lcol] = work[lcol].map(clean_label_value)
    work[scol] = pd.to_numeric(work[scol], errors="coerce")
    work[ecol] = pd.to_numeric(work[ecol], errors="coerce")
    work = work.dropna(subset=[lcol, scol, ecol]).copy()
    work = work.loc[work[ecol] > work[scol]].copy()

    selected_video_id: Optional[str] = None
    if video_id is not None:
        selected_video_id = str(video_id)
        work = work.loc[work[vcol].astype(str) == selected_video_id].copy()
    else:
        unique_videos = sorted(work[vcol].astype(str).unique().tolist())
        if len(unique_videos) == 1:
            selected_video_id = unique_videos[0]
            work = work.loc[work[vcol].astype(str) == selected_video_id].copy()
        elif len(unique_videos) > 1:
            raise RuntimeError(
                f"{path.name} contains multiple videos. Please set --labels-video-id."
            )

    intervals = work.rename(
        columns={
            scol: "start_sec",
            ecol: "end_sec",
            lcol: "activity_type",
        }
    )[["start_sec", "end_sec", "activity_type"]]
    intervals = intervals.sort_values(["start_sec", "end_sec"]).reset_index(drop=True)
    return intervals, selected_video_id, schema


def assign_labels_to_windows(
    windows_df: pd.DataFrame,
    intervals_df: pd.DataFrame,
    start_col: str = "window_start_sec",
    end_col: str = "window_end_sec",
    min_overlap_ratio: float = 0.0,
) -> pd.DataFrame:
    """Assign labels by maximum interval overlap for each window."""
    out = windows_df.copy()
    if out.empty:
        out["activity_type"] = pd.Series(dtype="object")
        out["activity_level"] = pd.Series(dtype="object")
        return out

    if intervals_df.empty:
        out["activity_type"] = np.nan
        out["activity_level"] = np.nan
        return out

    if start_col not in out.columns or end_col not in out.columns:
        out["activity_type"] = np.nan
        out["activity_level"] = np.nan
        return out

    starts = pd.to_numeric(out[start_col], errors="coerce")
    ends = pd.to_numeric(out[end_col], errors="coerce")
    assigned: list[Optional[str]] = []
    interval_rows = intervals_df.to_dict("records")

    for ws, we in zip(starts.tolist(), ends.tolist()):
        label: Optional[str] = None
        if pd.notna(ws) and pd.notna(we) and float(we) > float(ws):
            w_start = float(ws)
            w_end = float(we)
            w_len = w_end - w_start
            best_overlap = 0.0
            best_label: Optional[str] = None
            for row in interval_rows:
                i_start = float(row["start_sec"])
                i_end = float(row["end_sec"])
                overlap = min(w_end, i_end) - max(w_start, i_start)
                if overlap > best_overlap:
                    best_overlap = overlap
                    best_label = str(row["activity_type"])
            if best_label is not None and best_overlap > 0:
                overlap_ratio = best_overlap / max(w_len, EPS)
                if overlap_ratio >= float(min_overlap_ratio):
                    label = best_label
        label = clean_label_value(label)
        assigned.append(label)

    out["activity_type"] = assigned
    out["activity_level"] = [map_activity_to_level(v) for v in assigned]
    return out


def extract_tsfel_features(config: dict[str, Any], series_map: Dict[str, pd.Series], fs: float, prefix: str) -> Dict[str, float]:
    """Extract TSFEL features for one window and return a prefixed flat dictionary."""
    frame = pd.DataFrame(series_map).dropna(axis=1, how="all")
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
    for k, v in ext.iloc[0].to_dict().items():
        out[f"{prefix}{sanitize_feature_name(k)}"] = v
    return out


def build_tsfel_stat_temporal_config() -> dict[str, Any]:
    """Build a TSFEL config restricted to statistical + temporal domains."""
    cfg = tsfel.get_features_by_domain("statistical")
    cfg.update(tsfel.get_features_by_domain("temporal"))
    return cfg


def fallback_stats(series: pd.Series, prefix: str, base: str) -> Dict[str, float]:
    """Compute mean/std as a small fallback when TSFEL extraction fails."""
    vals = pd.to_numeric(series, errors="coerce").dropna()
    if vals.empty:
        return {}
    return {
        f"{prefix}{base}_mean": float(vals.mean()),
        f"{prefix}{base}_std": float(vals.std(ddof=0)),
    }


def load_imu(path: Path) -> tuple[pd.DataFrame, float]:
    """Load IMU raw CSV, clean types, compute magnitudes, and estimate IMU sampling rate."""
    df = pd.read_csv(path)
    require_columns(df, ["timestamp", "accx", "accy", "accz", "girox", "giroy", "giroz"], path)
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    for c in ["accx", "accy", "accz", "girox", "giroy", "giroz"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.dropna(subset=["timestamp"]).sort_values("timestamp").reset_index(drop=True)
    df["acc_mag"] = np.sqrt(df["accx"] ** 2 + df["accy"] ** 2 + df["accz"] ** 2)
    df["gyro_mag"] = np.sqrt(df["girox"] ** 2 + df["giroy"] ** 2 + df["giroz"] ** 2)
    df = df.dropna(subset=["acc_mag", "gyro_mag"]).reset_index(drop=True)
    if df.empty:
        raise RuntimeError(f"No usable IMU rows in {path}")
    rel = (df["timestamp"] - df["timestamp"].iloc[0]).dt.total_seconds()
    fs = sampling_rate_from_seconds(rel)
    return df, fs


def load_polar(path: Path) -> pd.DataFrame:
    """Load Polar CSV and standardize timestamp/value columns."""
    df = pd.read_csv(path)
    require_columns(df, ["Timestamp", "Heart Rate (BPM)"], path)
    df["timestamp"] = pd.to_datetime(df["Timestamp"], errors="coerce")
    df["Heart Rate (BPM)"] = pd.to_numeric(df["Heart Rate (BPM)"], errors="coerce")
    df = df.dropna(subset=["timestamp"]).sort_values("timestamp").reset_index(drop=True)
    return df[["timestamp", "Heart Rate (BPM)"]]


def load_temperature(path: Path) -> pd.DataFrame:
    """Load temperature CSV and keep timestamp + available temperature columns."""
    df = pd.read_csv(path)
    require_columns(df, ["timestamp"], path)
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    for c in ["temp_objeto", "temp_ambiente"]:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.dropna(subset=["timestamp"]).sort_values("timestamp").reset_index(drop=True)
    keep_cols = ["timestamp"] + [c for c in ["temp_objeto", "temp_ambiente"] if c in df.columns]
    return df[keep_cols]


def align_physio(
    polar_df: Optional[pd.DataFrame],
    temp_df: Optional[pd.DataFrame],
    tolerance_sec: float,
) -> tuple[Optional[pd.DataFrame], float]:
    """Align Polar and temperature streams and return a unified physio DataFrame + sampling rate."""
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
    fs = sampling_rate_from_seconds(rel)
    return merged, fs


def add_relative_seconds(df: pd.DataFrame, time_col: str, anchor: pd.Timestamp) -> pd.DataFrame:
    """Add a rel_sec timeline anchored to a shared timestamp."""
    out = df.copy()
    out["rel_sec"] = (out[time_col] - anchor).dt.total_seconds()
    return out.sort_values("rel_sec").reset_index(drop=True)


def build_sensor_feature_windows(
    imu_df: Optional[pd.DataFrame],
    imu_fs: float,
    phys_df: Optional[pd.DataFrame],
    phys_fs: float,
    window_sec: float,
    step_sec: float,
) -> pd.DataFrame:
    """Create a sensors feature table with imu_* and physio_* columns per window."""
    if imu_df is None or phys_df is None or imu_df.empty or phys_df.empty:
        return pd.DataFrame()

    cfg = build_tsfel_stat_temporal_config()
    rows: list[Dict[str, Any]] = []

    start = max(float(imu_df["rel_sec"].min()), float(phys_df["rel_sec"].min()))
    end = min(float(imu_df["rel_sec"].max()), float(phys_df["rel_sec"].max()))
    idx = 0

    for w_start, w_end in iter_windows(start, end, window_sec, step_sec):
        imu_win = imu_df[(imu_df["rel_sec"] >= w_start) & (imu_df["rel_sec"] < w_end)]
        phys_win = phys_df[(phys_df["rel_sec"] >= w_start) & (phys_df["rel_sec"] < w_end)]
        if imu_win.empty or phys_win.empty:
            continue

        imu_feats = extract_tsfel_features(
            cfg,
            {"acc_mag": imu_win["acc_mag"], "gyro_mag": imu_win["gyro_mag"]},
            fs=imu_fs,
            prefix="imu_",
        )
        phys_feats = extract_tsfel_features(
            cfg,
            {"bpm": phys_win["Heart Rate (BPM)"], "temp": phys_win["temp_value"]},
            fs=phys_fs,
            prefix="physio_",
        )

        if not imu_feats:
            imu_feats.update(fallback_stats(imu_win["acc_mag"], prefix="imu_", base="acc_mag"))
            imu_feats.update(fallback_stats(imu_win["gyro_mag"], prefix="imu_", base="gyro_mag"))
        if not phys_feats:
            phys_feats.update(fallback_stats(phys_win["Heart Rate (BPM)"], prefix="physio_", base="bpm"))
            phys_feats.update(fallback_stats(phys_win["temp_value"], prefix="physio_", base="temp"))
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
    """Load visual windows and preserve both video-time and sensor-time columns when present."""
    df = pd.read_csv(path)
    visual_cols = [c for c in df.columns if str(c).startswith("visual_")]
    if not visual_cols:
        raise RuntimeError(f"No visual_* columns found in {path}")

    out = pd.DataFrame(index=df.index)
    if "video_id" in df.columns:
        out["video_id"] = df["video_id"].astype(str)
    elif "Video_ID" in df.columns:
        out["video_id"] = df["Video_ID"].astype(str)

    if "window_index" in df.columns:
        out["window_index"] = pd.to_numeric(df["window_index"], errors="coerce").fillna(0).astype(int)
    else:
        out["window_index"] = np.arange(len(df), dtype=int)

    if "window_start_sec" in df.columns:
        out["video_window_start_sec"] = pd.to_numeric(df["window_start_sec"], errors="coerce")
    if "window_end_sec" in df.columns:
        out["video_window_end_sec"] = pd.to_numeric(df["window_end_sec"], errors="coerce")
    if "sensor_window_start_sec" in df.columns:
        out["sensor_window_start_sec"] = pd.to_numeric(df["sensor_window_start_sec"], errors="coerce")
    if "sensor_window_end_sec" in df.columns:
        out["sensor_window_end_sec"] = pd.to_numeric(df["sensor_window_end_sec"], errors="coerce")

    # Canonical window_* defaults to sensor-time if available.
    if "sensor_window_start_sec" in out.columns:
        out["window_start_sec"] = out["sensor_window_start_sec"]
    elif "video_window_start_sec" in out.columns:
        out["window_start_sec"] = out["video_window_start_sec"]
    else:
        out["window_start_sec"] = out["window_index"].astype(float) * float(step_sec)

    if "sensor_window_end_sec" in out.columns:
        out["window_end_sec"] = out["sensor_window_end_sec"]
    elif "video_window_end_sec" in out.columns:
        out["window_end_sec"] = out["video_window_end_sec"]
    else:
        out["window_end_sec"] = out["window_start_sec"] + float(window_sec)
    if "window_length_sec" in df.columns:
        out["window_length_sec"] = pd.to_numeric(df["window_length_sec"], errors="coerce").fillna(float(window_sec))
    else:
        out["window_length_sec"] = float(window_sec)

    visual_numeric = df[visual_cols].apply(pd.to_numeric, errors="coerce")
    out = pd.concat([out, visual_numeric], axis=1)
    return out


def fuse_multimodal(sensor_df: pd.DataFrame, visual_df: pd.DataFrame) -> pd.DataFrame:
    """Fuse sensors and visual feature tables by nearest window_start_sec."""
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


def main() -> None:
    """Run the minimal preprocessing pipeline and export feature CSV outputs."""
    args = parse_args()
    if args.imu_csv is None and args.polar_csv is None and args.temperature_csv is None and args.visual_window_csv is None:
        raise ValueError("Provide at least raw sensors and/or --visual-window-csv.")

    run_dir = args.output_dir / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    imu_df: Optional[pd.DataFrame] = None
    imu_fs = 1.0
    if args.imu_csv is not None:
        if not args.imu_csv.exists():
            raise FileNotFoundError(args.imu_csv)
        imu_df, imu_fs = load_imu(args.imu_csv)

    polar_df = load_polar(args.polar_csv) if args.polar_csv is not None else None
    temp_df = load_temperature(args.temperature_csv) if args.temperature_csv is not None else None
    phys_df, phys_fs = align_physio(polar_df, temp_df, args.merge_tolerance_seconds)

    if (imu_df is not None and not imu_df.empty) or (phys_df is not None and not phys_df.empty):
        anchors = []
        if imu_df is not None and not imu_df.empty:
            anchors.append(imu_df["timestamp"].iloc[0])
        if phys_df is not None and not phys_df.empty:
            anchors.append(phys_df["timestamp"].iloc[0])
        if anchors:
            anchor = min(anchors)
            if imu_df is not None and not imu_df.empty:
                imu_df = add_relative_seconds(imu_df, "timestamp", anchor)
            if phys_df is not None and not phys_df.empty:
                phys_df = add_relative_seconds(phys_df, "timestamp", anchor)

    sensors_df = build_sensor_feature_windows(
        imu_df=imu_df,
        imu_fs=imu_fs,
        phys_df=phys_df,
        phys_fs=phys_fs,
        window_sec=args.window_seconds,
        step_sec=args.step_seconds,
    )

    visual_df = pd.DataFrame()
    if args.visual_window_csv is not None:
        if not args.visual_window_csv.exists():
            raise FileNotFoundError(args.visual_window_csv)
        visual_df = load_visual_windows(args.visual_window_csv, args.window_seconds, args.step_seconds)
        if args.labels_video_id is not None and "video_id" in visual_df.columns:
            visual_df = (
                visual_df.loc[visual_df["video_id"].astype(str) == str(args.labels_video_id)]
                .copy()
                .reset_index(drop=True)
            )

    multimodal_df = fuse_multimodal(sensors_df, visual_df)

    selected_video_id_sensor: Optional[str] = None
    selected_video_id_visual: Optional[str] = None
    sensor_schema: Optional[dict[str, str]] = None
    visual_schema: Optional[dict[str, str]] = None
    visual_label_timebase_used: Optional[str] = None
    visual_label_counts_by_timebase: dict[str, int] = {}
    sensor_intervals_df = pd.DataFrame(columns=["start_sec", "end_sec", "activity_type"])
    visual_intervals_df = pd.DataFrame(columns=["start_sec", "end_sec", "activity_type"])

    sensor_labels_path = args.labels_sensor_csv if args.labels_sensor_csv is not None else args.labels_csv
    if sensor_labels_path is not None:
        if not sensor_labels_path.exists():
            raise FileNotFoundError(sensor_labels_path)
        sensor_schemas = [
            {"video": "video_id", "label": "activity_type", "start": "start_sensor_sec", "end": "end_sensor_sec"},
            {"video": "Video_ID", "label": "Activity_Type", "start": "Start_Sensor_Time", "end": "End_Sensor_Time"},
        ]
        sensor_intervals_df, selected_video_id_sensor, sensor_schema = load_label_intervals_with_schema(
            sensor_labels_path,
            args.labels_video_id,
            sensor_schemas,
        )

    if args.labels_visual_csv is not None:
        if not args.labels_visual_csv.exists():
            raise FileNotFoundError(args.labels_visual_csv)
        visual_schemas = [
            {"video": "video_id", "label": "activity_type", "start": "start_video_sec", "end": "end_video_sec"},
            {"video": "Video_ID", "label": "Activity_Type", "start": "Start_Video_Time", "end": "End_Video_Time"},
        ]
        visual_intervals_df, selected_video_id_visual, visual_schema = load_label_intervals_with_schema(
            args.labels_visual_csv,
            args.labels_video_id,
            visual_schemas,
        )

    if not sensor_intervals_df.empty:
        sensors_df = assign_labels_to_windows(
            sensors_df,
            sensor_intervals_df,
            min_overlap_ratio=float(args.min_label_overlap_ratio),
        )
        multimodal_df = assign_labels_to_windows(
            multimodal_df,
            sensor_intervals_df,
            min_overlap_ratio=float(args.min_label_overlap_ratio),
        )

    if not visual_intervals_df.empty:
        candidates: list[tuple[int, str, pd.DataFrame]] = []
        for start_col, end_col, tag in [
            ("video_window_start_sec", "video_window_end_sec", "video_time"),
            ("sensor_window_start_sec", "sensor_window_end_sec", "sensor_time"),
            ("window_start_sec", "window_end_sec", "canonical_time"),
        ]:
            if start_col in visual_df.columns and end_col in visual_df.columns:
                tmp_df = assign_labels_to_windows(
                    visual_df,
                    visual_intervals_df,
                    start_col=start_col,
                    end_col=end_col,
                    min_overlap_ratio=float(args.min_label_overlap_ratio),
                )
                count = int(tmp_df["activity_type"].notna().sum()) if "activity_type" in tmp_df.columns else 0
                visual_label_counts_by_timebase[f"{tag}:{start_col}/{end_col}"] = count
                candidates.append((count, f"{start_col}/{end_col}", tmp_df))

        if candidates:
            candidates.sort(key=lambda x: x[0], reverse=True)
            _, visual_label_timebase_used, visual_df = candidates[0]
        else:
            visual_df = assign_labels_to_windows(
                visual_df,
                visual_intervals_df,
                min_overlap_ratio=float(args.min_label_overlap_ratio),
            )
            visual_label_timebase_used = "window_start_sec/window_end_sec"

        # Safety fallback: if visual labels fail entirely, try sensor intervals on sensor-time columns.
        if (
            int(visual_df["activity_type"].notna().sum()) == 0
            and not sensor_intervals_df.empty
            and "sensor_window_start_sec" in visual_df.columns
            and "sensor_window_end_sec" in visual_df.columns
        ):
            fallback_df = assign_labels_to_windows(
                visual_df,
                sensor_intervals_df,
                start_col="sensor_window_start_sec",
                end_col="sensor_window_end_sec",
                min_overlap_ratio=float(args.min_label_overlap_ratio),
            )
            fallback_count = int(fallback_df["activity_type"].notna().sum())
            visual_label_counts_by_timebase[
                "fallback_sensor_intervals:sensor_window_start_sec/sensor_window_end_sec"
            ] = fallback_count
            if fallback_count > 0:
                visual_df = fallback_df
                visual_label_timebase_used = (
                    "fallback_sensor_intervals:sensor_window_start_sec/sensor_window_end_sec"
                )
    elif not sensor_intervals_df.empty:
        # Fallback for old workflows where only sensor-time labels are provided.
        if "sensor_window_start_sec" in visual_df.columns and "sensor_window_end_sec" in visual_df.columns:
            visual_df = assign_labels_to_windows(
                visual_df,
                sensor_intervals_df,
                start_col="sensor_window_start_sec",
                end_col="sensor_window_end_sec",
                min_overlap_ratio=float(args.min_label_overlap_ratio),
            )
            visual_label_timebase_used = "sensor_window_start_sec/sensor_window_end_sec (fallback_sensor_labels)"
        else:
            visual_df = assign_labels_to_windows(
                visual_df,
                sensor_intervals_df,
                min_overlap_ratio=float(args.min_label_overlap_ratio),
            )
            visual_label_timebase_used = "window_start_sec/window_end_sec (fallback_sensor_labels)"

    if args.drop_unlabeled_windows:
        if "activity_type" in sensors_df.columns:
            sensors_df = sensors_df.dropna(subset=["activity_type"]).reset_index(drop=True)
        if "activity_type" in visual_df.columns:
            visual_df = visual_df.dropna(subset=["activity_type"]).reset_index(drop=True)
        if "activity_type" in multimodal_df.columns:
            multimodal_df = multimodal_df.dropna(subset=["activity_type"]).reset_index(drop=True)

    sensors_csv = run_dir / "sensors_features.csv"
    visual_csv = run_dir / "visual_features.csv"
    multimodal_csv = run_dir / "multimodal_features.csv"
    summary_json = run_dir / "preprocessing_summary.json"

    sensors_df.to_csv(sensors_csv, index=False)
    visual_df.to_csv(visual_csv, index=False)
    multimodal_df.to_csv(multimodal_csv, index=False)

    summary = {
        "inputs": {
            "imu_csv": str(args.imu_csv) if args.imu_csv else None,
            "polar_csv": str(args.polar_csv) if args.polar_csv else None,
            "temperature_csv": str(args.temperature_csv) if args.temperature_csv else None,
            "visual_window_csv": str(args.visual_window_csv) if args.visual_window_csv else None,
            "labels_sensor_csv": str(sensor_labels_path) if sensor_labels_path else None,
            "labels_visual_csv": str(args.labels_visual_csv) if args.labels_visual_csv else None,
            "labels_video_id_sensor": selected_video_id_sensor,
            "labels_video_id_visual": selected_video_id_visual,
        },
        "config": {
            "window_seconds": float(args.window_seconds),
            "step_seconds": float(args.step_seconds),
            "merge_tolerance_seconds": float(args.merge_tolerance_seconds),
            "min_label_overlap_ratio": float(args.min_label_overlap_ratio),
            "drop_unlabeled_windows": bool(args.drop_unlabeled_windows),
        },
        "rows": {
            "sensors_features": int(len(sensors_df)),
            "visual_features": int(len(visual_df)),
            "multimodal_features": int(len(multimodal_df)),
        },
        "labeled_rows": {
            "sensors_labeled": int(sensors_df["activity_type"].notna().sum()) if "activity_type" in sensors_df.columns else 0,
            "visual_labeled": int(visual_df["activity_type"].notna().sum()) if "activity_type" in visual_df.columns else 0,
            "multimodal_labeled": int(multimodal_df["activity_type"].notna().sum()) if "activity_type" in multimodal_df.columns else 0,
        },
        "visual_feature_density": {
            "visual_feature_columns": int(len([c for c in visual_df.columns if str(c).startswith("visual_")])),
            "rows_with_any_visual_value": int(
                (
                    visual_df[[c for c in visual_df.columns if str(c).startswith("visual_")]].notna().sum(axis=1) > 0
                ).sum()
            )
            if any(str(c).startswith("visual_") for c in visual_df.columns)
            else 0,
        },
        "label_intervals": {
            "sensor_intervals_count": int(len(sensor_intervals_df)),
            "sensor_unique_labels": sorted(
                [str(v) for v in sensor_intervals_df["activity_type"].dropna().astype(str).unique().tolist()]
            )
            if not sensor_intervals_df.empty
            else [],
            "visual_intervals_count": int(len(visual_intervals_df)),
            "visual_unique_labels": sorted(
                [str(v) for v in visual_intervals_df["activity_type"].dropna().astype(str).unique().tolist()]
            )
            if not visual_intervals_df.empty
            else [],
            "sensor_schema": sensor_schema if sensor_schema is not None else {},
            "visual_schema": visual_schema if visual_schema is not None else {},
            "visual_label_timebase_used": visual_label_timebase_used,
            "visual_label_counts_by_timebase": visual_label_counts_by_timebase,
        },
        "outputs": {
            "sensors_features_csv": str(sensors_csv),
            "visual_features_csv": str(visual_csv),
            "multimodal_features_csv": str(multimodal_csv),
            "summary_json": str(summary_json),
        },
    }
    with summary_json.open("w", encoding="utf-8") as h:
        json.dump(summary, h, indent=2)

    print(f"Saved sensors features: {sensors_csv}")
    print(f"Saved visual features: {visual_csv}")
    print(f"Saved multimodal features: {multimodal_csv}")
    print(f"Saved summary: {summary_json}")


if __name__ == "__main__":
    main()
