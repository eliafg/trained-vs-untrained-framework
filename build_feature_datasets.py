#!/usr/bin/env python3
"""
Build inertial, physiological, and fused feature datasets from labeled windows.

Rules implemented from the request:
- Read activity labels from Aligned_Labels_Cleaned.csv.
- Discard any labeled activity whose duration is shorter than the user-defined
  window length.
- For 1-second windows:
  - Inertial: TSFEL over inertial magnitudes only (accelerometer + gyroscope).
  - Physiological: keep BPM + temperature as raw values (no TSFEL).
- For non-1-second windows:
  - Inertial: TSFEL over inertial magnitudes.
  - Physiological: TSFEL over BPM + temperature.
- Export 3 CSV files:
  - inertial_features.csv
  - physiological_features.csv
  - multimodal_features.csv

Dependencies:
  pip install pandas numpy tsfel
"""

from __future__ import annotations

import argparse
import dataclasses
import difflib
import math
import re
from pathlib import Path
from typing import Dict, Iterable, Iterator, List, Optional, Sequence, Tuple


@dataclasses.dataclass(frozen=True)
class TrialInfo:
    group: str
    dog: str
    activity: str
    trial_path: Path
    imu_path: Path
    physio_paths: Tuple[Path, ...]


@dataclasses.dataclass
class TrialData:
    imu_df: "pd.DataFrame"
    physio_df: "pd.DataFrame"
    imu_fs: float
    physio_fs: float


def normalize_token(value: str) -> str:
    return re.sub(r"[^a-z0-9]", "", value.lower())


def canonical_activity_from_video(video_id: str) -> Optional[str]:
    stem = Path(video_id).stem
    parts = stem.split("_")
    if len(parts) < 2:
        return None
    raw = parts[1].lower()
    if "juguete" in raw:
        return "Jueguete"
    if "caricias" in raw:
        return "Caricias"
    if "ovalo" in raw:
        return "Ovalo"
    return None


def parse_video_dog_token(video_id: str) -> str:
    stem = Path(video_id).stem
    parts = stem.split("_")
    return parts[0] if parts else stem


def select_physio_files(folder: Path) -> Tuple[Path, ...]:
    exact = folder / "Physiological_Master.csv"
    if exact.exists():
        return (exact,)
    candidates = sorted(folder.glob("Physiological_Master*.csv"))
    if not candidates:
        return tuple()
    part_files = [p for p in candidates if re.search(r"part\d+", p.stem.lower())]
    if part_files:
        return tuple(sorted(part_files))
    non_original = [p for p in candidates if "original" not in p.stem.lower()]
    if non_original:
        return tuple(sorted(non_original))
    return tuple(candidates)


def discover_trials(data_root: Path) -> Dict[Tuple[str, str], List[TrialInfo]]:
    index: Dict[Tuple[str, str], List[TrialInfo]] = {}
    for imu_path in data_root.rglob("Inertial_Master.csv"):
        trial_path = imu_path.parent
        if len(trial_path.parts) < 4:
            continue
        activity = trial_path.name
        dog = trial_path.parent.name
        group = trial_path.parent.parent.name
        physio_paths = select_physio_files(trial_path)
        if not physio_paths:
            continue
        trial = TrialInfo(
            group=group,
            dog=dog,
            activity=activity,
            trial_path=trial_path,
            imu_path=imu_path,
            physio_paths=physio_paths,
        )
        key = (normalize_token(dog), normalize_token(activity))
        index.setdefault(key, []).append(trial)
    return index


def resolve_trial(
    video_id: str,
    dog_name: str,
    activity: str,
    trial_index: Dict[Tuple[str, str], List[TrialInfo]],
) -> Optional[TrialInfo]:
    activity_key = normalize_token(activity)
    dog_candidates = [parse_video_dog_token(video_id), dog_name]
    all_dogs = sorted({k[0] for k in trial_index.keys()})

    for candidate in dog_candidates:
        dog_key = normalize_token(candidate)
        direct = trial_index.get((dog_key, activity_key))
        if direct:
            return direct[0]
        if dog_key:
            fuzzy = difflib.get_close_matches(dog_key, all_dogs, n=3, cutoff=0.65)
            for fuzzy_key in fuzzy:
                match = trial_index.get((fuzzy_key, activity_key))
                if match:
                    return match[0]
    return None


def estimate_sampling_rate(seconds: "pd.Series") -> float:
    diffs = seconds.diff().dropna()
    diffs = diffs[(diffs > 0) & (diffs < 60)]
    if diffs.empty:
        return 1.0
    median_step = float(diffs.median())
    if median_step <= 0:
        return 1.0
    return 1.0 / median_step


def sanitize_feature_names(features: Dict[str, float], prefix: str) -> Dict[str, float]:
    sanitized: Dict[str, float] = {}
    for key, value in features.items():
        clean_key = re.sub(r"[^0-9a-zA-Z_]+", "_", str(key)).strip("_")
        sanitized[f"{prefix}{clean_key}"] = value
    return sanitized


def first_valid_value(series: "pd.Series") -> Optional[float]:
    if series.empty:
        return None
    for value in series.tolist():
        if value is not None and not (isinstance(value, float) and math.isnan(value)):
            return float(value)
    return None


def build_physio_relative_time(physio_df: "pd.DataFrame", pd: "module", np: "module") -> Tuple["pd.DataFrame", float]:
    """
    Build robust relative time for physiological data.

    Some files have many duplicated minute-level timestamps even when rows are
    sampled much faster. In those cases we fallback to an index-based 1 Hz
    timeline so windows are not dropped due to artificial timestamp collapse.
    """
    if physio_df.empty:
        out = physio_df.copy()
        out["rel_sec"] = np.nan
        return out, 1.0

    out = physio_df.sort_values("Timestamp_Aligned").reset_index(drop=True).copy()
    unique_ts = int(out["Timestamp_Aligned"].nunique(dropna=True))
    n_rows = int(len(out))
    min_unique_for_time = max(5, int(0.2 * n_rows))

    if unique_ts < min_unique_for_time:
        out["rel_sec"] = np.arange(n_rows, dtype=float)
        return out, 1.0

    start = out["Timestamp_Aligned"].iloc[0]
    out["rel_sec"] = (out["Timestamp_Aligned"] - start).dt.total_seconds()
    fs = estimate_sampling_rate(out["rel_sec"])
    if not math.isfinite(fs) or fs <= 0:
        fs = 1.0
    return out, float(fs)


def resample_physio_window(
    physio_win: "pd.DataFrame",
    pd: "module",
    np: "module",
    target_fs: float,
) -> "pd.DataFrame":
    """
    Resample/interpolate a physiological window to a regular grid.
    """
    if physio_win.empty:
        return physio_win.copy()

    work = physio_win[["rel_sec", "Heart Rate (BPM)", "temp_value"]].copy()
    work["rel_sec"] = pd.to_numeric(work["rel_sec"], errors="coerce")
    work["Heart Rate (BPM)"] = pd.to_numeric(work["Heart Rate (BPM)"], errors="coerce")
    work["temp_value"] = pd.to_numeric(work["temp_value"], errors="coerce")
    work = work.dropna(subset=["rel_sec"]).sort_values("rel_sec")
    if work.empty:
        return work

    grouped = (
        work.groupby("rel_sec", as_index=False)
        .agg({"Heart Rate (BPM)": "mean", "temp_value": "mean"})
        .sort_values("rel_sec")
    )
    if len(grouped) < 2:
        return grouped

    start = float(grouped["rel_sec"].iloc[0])
    end = float(grouped["rel_sec"].iloc[-1])
    step = 1.0 / max(float(target_fs), 1.0)
    if end - start < step:
        return grouped

    grid = np.arange(start, end + 1e-9, step, dtype=float)
    out = pd.DataFrame({"rel_sec": grid})
    for col in ["Heart Rate (BPM)", "temp_value"]:
        src = grouped[["rel_sec", col]].dropna()
        if len(src) >= 2:
            out[col] = np.interp(
                grid,
                src["rel_sec"].to_numpy(dtype=float),
                src[col].to_numpy(dtype=float),
            )
        elif len(src) == 1:
            out[col] = float(src[col].iloc[0])
        else:
            out[col] = np.nan
    return out


def extract_physio_raw_fallback(physio_win: "pd.DataFrame", np: "module", pd: "module") -> Dict[str, float]:
    """
    Fallback summary features when TSFEL cannot extract from short/degenerate windows.
    """
    out: Dict[str, float] = {}
    bpm = pd.to_numeric(physio_win["Heart Rate (BPM)"], errors="coerce").to_numpy(dtype=float)
    temp = pd.to_numeric(physio_win["temp_value"], errors="coerce").to_numpy(dtype=float)
    for name, arr in (("bpm", bpm), ("temp", temp)):
        vals = arr[np.isfinite(arr)]
        if vals.size == 0:
            continue
        out[f"physio_{name}_raw"] = float(vals[0])
        out[f"physio_{name}_mean"] = float(vals.mean())
        out[f"physio_{name}_std"] = float(vals.std())
        out[f"physio_{name}_min"] = float(vals.min())
        out[f"physio_{name}_max"] = float(vals.max())
    return out


def iter_windows(
    start_sec: float,
    end_sec: float,
    window_sec: float,
    step_sec: float,
) -> Iterator[Tuple[float, float]]:
    current = start_sec
    eps = 1e-9
    while current + window_sec <= end_sec + eps:
        yield current, current + window_sec
        current += step_sec


def ensure_columns(df: "pd.DataFrame", required: Sequence[str], file_path: Path) -> None:
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"Missing columns {missing} in {file_path}")


def load_trial_data(trial: TrialInfo, pd: "module", np: "module") -> TrialData:
    imu_df = pd.read_csv(trial.imu_path)
    ensure_columns(imu_df, ["timestamp", "accx", "accy", "accz", "girox", "giroy", "giroz"], trial.imu_path)
    imu_df["timestamp"] = pd.to_datetime(imu_df["timestamp"], errors="coerce")
    imu_df = imu_df.dropna(subset=["timestamp"]).sort_values("timestamp").reset_index(drop=True)

    for col in ["accx", "accy", "accz", "girox", "giroy", "giroz"]:
        imu_df[col] = pd.to_numeric(imu_df[col], errors="coerce")

    imu_df["acc_mag"] = np.sqrt((imu_df["accx"] ** 2) + (imu_df["accy"] ** 2) + (imu_df["accz"] ** 2))
    imu_df["gyro_mag"] = np.sqrt((imu_df["girox"] ** 2) + (imu_df["giroy"] ** 2) + (imu_df["giroz"] ** 2))
    imu_df = imu_df.dropna(subset=["acc_mag", "gyro_mag"]).reset_index(drop=True)
    imu_start = imu_df["timestamp"].iloc[0]
    imu_df["rel_sec"] = (imu_df["timestamp"] - imu_start).dt.total_seconds()

    physio_frames = []
    for physio_path in trial.physio_paths:
        frame = pd.read_csv(physio_path)
        ensure_columns(frame, ["Timestamp_Aligned", "Heart Rate (BPM)"], physio_path)
        frame["Timestamp_Aligned"] = pd.to_datetime(frame["Timestamp_Aligned"], errors="coerce")
        frame["Heart Rate (BPM)"] = pd.to_numeric(frame["Heart Rate (BPM)"], errors="coerce")
        if "temp_objeto" in frame.columns:
            frame["temp_objeto"] = pd.to_numeric(frame["temp_objeto"], errors="coerce")
        if "temp_ambiente" in frame.columns:
            frame["temp_ambiente"] = pd.to_numeric(frame["temp_ambiente"], errors="coerce")
        physio_frames.append(frame)

    physio_df = pd.concat(physio_frames, axis=0, ignore_index=True)
    physio_df = physio_df.dropna(subset=["Timestamp_Aligned"]).sort_values("Timestamp_Aligned")
    physio_df = physio_df.reset_index(drop=True)

    if "temp_objeto" in physio_df.columns and "temp_ambiente" in physio_df.columns:
        physio_df["temp_value"] = physio_df["temp_objeto"].combine_first(physio_df["temp_ambiente"])
    elif "temp_objeto" in physio_df.columns:
        physio_df["temp_value"] = physio_df["temp_objeto"]
    elif "temp_ambiente" in physio_df.columns:
        physio_df["temp_value"] = physio_df["temp_ambiente"]
    else:
        physio_df["temp_value"] = np.nan

    physio_df = physio_df.dropna(subset=["Heart Rate (BPM)", "temp_value"], how="all").reset_index(drop=True)
    physio_df, physio_fs = build_physio_relative_time(physio_df=physio_df, pd=pd, np=np)

    return TrialData(
        imu_df=imu_df,
        physio_df=physio_df,
        imu_fs=estimate_sampling_rate(imu_df["rel_sec"]),
        physio_fs=physio_fs,
    )


def extract_tsfel_features(
    tsfel: "module",
    pd: "module",
    config: "pd.DataFrame",
    data: Dict[str, "pd.Series"],
    fs: float,
    prefix: str,
) -> Dict[str, float]:
    frame = pd.DataFrame(data)
    # TSFEL may fail for very small windows or all-NaN columns.
    frame = frame.dropna(axis=1, how="all")
    if frame.empty:
        return {}
    frame = frame.dropna(axis=0, how="any")
    if frame.shape[0] < 2:
        return {}
    try:
        extracted = tsfel.time_series_features_extractor(config, frame, fs=fs, verbose=0)
    except Exception:
        return {}
    if extracted.empty:
        return {}
    return sanitize_feature_names(extracted.iloc[0].to_dict(), prefix=prefix)


def build_tsfel_stat_temporal_config(tsfel: "module") -> dict:
    cfg = tsfel.get_features_by_domain("statistical")
    cfg.update(tsfel.get_features_by_domain("temporal"))
    return cfg


def make_base_metadata(
    row: "pd.Series",
    trial: TrialInfo,
    window_start: float,
    window_end: float,
) -> Dict[str, object]:
    return {
        "video_id": row["Video_ID"],
        "dog_name_label": row["Dog_Name"],
        "dog_folder": trial.dog,
        "group": trial.group,
        "activity_id": row["Activity_ID"],
        "activity_type": row["Activity_Type"],
        "trial_activity": trial.activity,
        "trial_path": str(trial.trial_path),
        "window_start_sec": window_start,
        "window_end_sec": window_end,
        "window_length_sec": window_end - window_start,
    }


def build_datasets(args: argparse.Namespace) -> None:
    import numpy as np
    import pandas as pd
    import tsfel

    labels_df = pd.read_csv(args.labels_csv)
    required_label_cols = [
        "Video_ID",
        "Dog_Name",
        "Activity_ID",
        "Activity_Type",
        "Start_Sensor_Time",
        "End_Sensor_Time",
        "Duration",
    ]
    ensure_columns(labels_df, required_label_cols, args.labels_csv)

    labels_df["Start_Sensor_Time"] = pd.to_numeric(labels_df["Start_Sensor_Time"], errors="coerce")
    labels_df["End_Sensor_Time"] = pd.to_numeric(labels_df["End_Sensor_Time"], errors="coerce")
    labels_df["Duration"] = pd.to_numeric(labels_df["Duration"], errors="coerce")
    labels_df = labels_df.dropna(subset=["Start_Sensor_Time", "End_Sensor_Time", "Duration"]).reset_index(drop=True)

    trial_index = discover_trials(args.data_root)
    if not trial_index:
        raise RuntimeError(f"No valid trials found under: {args.data_root}")

    tsfel_cfg = build_tsfel_stat_temporal_config(tsfel)
    tsfel_cfg_temporal = tsfel.get_features_by_domain("temporal")
    tsfel_cfg_physio_fallback = {
        "temporal": tsfel_cfg_temporal.get("temporal", {}),
    }

    trial_cache: Dict[Path, TrialData] = {}
    inertial_rows: List[Dict[str, object]] = []
    physiological_rows: List[Dict[str, object]] = []
    fused_rows: List[Dict[str, object]] = []

    unresolved_rows = 0
    skipped_short_rows = 0
    skipped_empty_windows = 0

    is_one_second = abs(args.window_seconds - 1.0) < 1e-9

    for _, label in labels_df.iterrows():
        if label["Duration"] < args.window_seconds:
            skipped_short_rows += 1
            continue

        activity = canonical_activity_from_video(str(label["Video_ID"]))
        if not activity:
            unresolved_rows += 1
            continue

        trial = resolve_trial(
            video_id=str(label["Video_ID"]),
            dog_name=str(label["Dog_Name"]),
            activity=activity,
            trial_index=trial_index,
        )
        if not trial:
            unresolved_rows += 1
            continue

        if trial.trial_path not in trial_cache:
            trial_cache[trial.trial_path] = load_trial_data(trial, pd, np)
        data = trial_cache[trial.trial_path]

        start_sec = float(label["Start_Sensor_Time"])
        end_sec = float(label["End_Sensor_Time"])

        for w_start, w_end in iter_windows(start_sec, end_sec, args.window_seconds, args.step_seconds):
            imu_win = data.imu_df[(data.imu_df["rel_sec"] >= w_start) & (data.imu_df["rel_sec"] < w_end)]
            physio_win = data.physio_df[(data.physio_df["rel_sec"] >= w_start) & (data.physio_df["rel_sec"] < w_end)]

            has_imu = not imu_win.empty
            has_physio = not physio_win.empty
            if not has_imu and not has_physio:
                skipped_empty_windows += 1
                continue

            base = make_base_metadata(label, trial, w_start, w_end)

            imu_features: Dict[str, float] = {}
            if has_imu:
                try:
                    imu_features = extract_tsfel_features(
                        tsfel=tsfel,
                        pd=pd,
                        config=tsfel_cfg,
                        data={
                            "acc_mag": imu_win["acc_mag"],
                            "gyro_mag": imu_win["gyro_mag"],
                        },
                        fs=data.imu_fs,
                        prefix="imu_",
                    )
                except Exception:
                    imu_features = {}

            physio_features: Dict[str, float] = {}
            if has_physio:
                try:
                    if is_one_second:
                        bpm_raw = first_valid_value(physio_win["Heart Rate (BPM)"])
                        temp_raw = first_valid_value(physio_win["temp_value"])
                        if bpm_raw is not None:
                            physio_features["physio_bpm_raw"] = bpm_raw
                        if temp_raw is not None:
                            physio_features["physio_temp_raw"] = temp_raw
                    else:
                        target_physio_fs = max(float(data.physio_fs), 1.0)
                        physio_win_interp = resample_physio_window(
                            physio_win=physio_win,
                            pd=pd,
                            np=np,
                            target_fs=target_physio_fs,
                        )
                        physio_source = physio_win_interp if len(physio_win_interp) >= 2 else physio_win
                        physio_features = extract_tsfel_features(
                            tsfel=tsfel,
                            pd=pd,
                            config=tsfel_cfg,
                            data={
                                "bpm": physio_source["Heart Rate (BPM)"],
                                "temp": physio_source["temp_value"],
                            },
                            fs=target_physio_fs,
                            prefix="physio_",
                        )
                        # Physiological windows at 1 Hz can be very short (e.g. 2 samples),
                        # which makes some TSFEL domains fail. Fall back to safe domains.
                        if not physio_features:
                            physio_features = extract_tsfel_features(
                                tsfel=tsfel,
                                pd=pd,
                                config=tsfel_cfg_physio_fallback,
                                data={
                                    "bpm": physio_source["Heart Rate (BPM)"],
                                    "temp": physio_source["temp_value"],
                                },
                                fs=target_physio_fs,
                                prefix="physio_",
                            )
                        if not physio_features:
                            physio_features = extract_tsfel_features(
                                tsfel=tsfel,
                                pd=pd,
                                config=tsfel_cfg_temporal,
                                data={
                                    "bpm": physio_source["Heart Rate (BPM)"],
                                    "temp": physio_source["temp_value"],
                                },
                                fs=target_physio_fs,
                                prefix="physio_",
                            )
                        if not physio_features:
                            physio_features = extract_physio_raw_fallback(
                                physio_win=physio_source,
                                np=np,
                                pd=pd,
                            )
                except Exception:
                    physio_features = {}

            if imu_features:
                inertial_rows.append({**base, **imu_features})
            if physio_features:
                physiological_rows.append({**base, **physio_features})
            if imu_features and physio_features:
                fused_rows.append({**base, **imu_features, **physio_features})

    args.output_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(inertial_rows).to_csv(args.output_dir / "inertial_features.csv", index=False)
    pd.DataFrame(physiological_rows).to_csv(args.output_dir / "physiological_features.csv", index=False)
    pd.DataFrame(fused_rows).to_csv(args.output_dir / "multimodal_features.csv", index=False)

    print("Done.")
    print(f"Output directory: {args.output_dir}")
    print(f"Inertial rows: {len(inertial_rows)}")
    print(f"Physiological rows: {len(physiological_rows)}")
    print(f"Multimodal rows: {len(fused_rows)}")
    print(f"Skipped short activities: {skipped_short_rows}")
    print(f"Unresolved label rows: {unresolved_rows}")
    print(f"Windows with no IMU and no Physio samples: {skipped_empty_windows}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build labeled feature datasets from Physiological Data + Aligned_Labels_Cleaned.csv"
    )
    parser.add_argument(
        "--labels-csv",
        type=Path,
        default=Path("Aligned_Labels_Cleaned.csv"),
        help="Path to Aligned_Labels_Cleaned.csv",
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        default=Path("Physiological Data"),
        help="Root folder containing Domesticos/Entrenados data",
    )
    parser.add_argument(
        "--window-seconds",
        type=float,
        required=True,
        help="Window length in seconds. Activities shorter than this are discarded.",
    )
    parser.add_argument(
        "--step-seconds",
        type=float,
        default=None,
        help="Window step in seconds (default: same as --window-seconds, no overlap).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("analysis_outputs") / "labeled_feature_datasets",
        help="Directory where output CSV files are saved.",
    )
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    if not args.labels_csv.exists():
        raise FileNotFoundError(f"Labels CSV not found: {args.labels_csv}")
    if not args.data_root.exists():
        raise FileNotFoundError(f"Data root not found: {args.data_root}")
    if args.window_seconds <= 0:
        raise ValueError("--window-seconds must be > 0")

    if args.step_seconds is None:
        args.step_seconds = args.window_seconds
    if args.step_seconds <= 0:
        raise ValueError("--step-seconds must be > 0")

    build_datasets(args)


if __name__ == "__main__":
    main()
