#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from build_v05_visual_features import BODY_PARTS, compute_window_features, infer_video_id_from_keypoint_file, normalize_keys


ROOT = Path(__file__).resolve().parent


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Build geometry/motion visual features after confidence-gated keypoint-envelope normalization."
    )
    p.add_argument(
        "--sensor-windows-csv",
        type=Path,
        required=True,
        help="Sensor/multimodal window table that defines the target windows.",
    )
    p.add_argument(
        "--prepared-frame-csv",
        type=Path,
        default=ROOT / "inference_runtime" / "outputs" / "visual_prepared_30fps" / "visual_frame_features_labeled.csv",
    )
    p.add_argument("--keypoint-csv-dir", type=Path, default=ROOT / "VISUAL DOG CSVs")
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--fps", type=float, default=30.0)
    p.add_argument("--detection-score-threshold", type=float, default=0.45)
    p.add_argument("--round-decimals", type=int, default=6)
    return p.parse_args()


def load_raw_keypoints(paths: list[Path]) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    for path in paths:
        raw = pd.read_csv(path, header=[0, 1, 2], low_memory=False)
        idx_col = raw.columns[0]
        out = pd.DataFrame({"frame_index": pd.to_numeric(raw[idx_col], errors="coerce")})
        for bp in BODY_PARTS:
            for coord in ("x", "y", "likelihood"):
                candidates = [col for col in raw.columns[1:] if col[1] == bp and col[2] == coord]
                out[f"{bp}_{coord}"] = pd.to_numeric(raw[candidates[0]], errors="coerce") if candidates else np.nan
        out = out.dropna(subset=["frame_index"]).copy()
        out["frame_index"] = out["frame_index"].astype(int)
        out["video_id"] = infer_video_id_from_keypoint_file(path)
        frames.append(out)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def confidence_normalize(raw: pd.DataFrame, threshold: float) -> pd.DataFrame:
    out = raw[["video_id", "frame_index"]].copy()
    x = np.stack([pd.to_numeric(raw[f"{bp}_x"], errors="coerce").to_numpy(dtype=float) for bp in BODY_PARTS], axis=1)
    y = np.stack([pd.to_numeric(raw[f"{bp}_y"], errors="coerce").to_numpy(dtype=float) for bp in BODY_PARTS], axis=1)
    score = np.stack(
        [pd.to_numeric(raw[f"{bp}_likelihood"], errors="coerce").to_numpy(dtype=float) for bp in BODY_PARTS],
        axis=1,
    )
    valid = np.isfinite(x) & np.isfinite(y) & np.isfinite(score) & (x >= 0) & (y >= 0) & (score >= float(threshold))
    x_masked = np.where(valid, x, np.nan)
    y_masked = np.where(valid, y, np.nan)
    with np.errstate(all="ignore"):
        bbox_min_x = np.nanmin(x_masked, axis=1)
        bbox_max_x = np.nanmax(x_masked, axis=1)
        bbox_min_y = np.nanmin(y_masked, axis=1)
        bbox_max_y = np.nanmax(y_masked, axis=1)
    bbox_w = bbox_max_x - bbox_min_x
    bbox_h = bbox_max_y - bbox_min_y
    centroid_x = (bbox_min_x + bbox_max_x) / 2.0
    centroid_y = (bbox_min_y + bbox_max_y) / 2.0
    valid_bbox = np.isfinite(bbox_w) & np.isfinite(bbox_h) & (bbox_w > 0) & (bbox_h > 0)
    out["bbox_width"] = np.where(valid_bbox, bbox_w, np.nan)
    out["bbox_height"] = np.where(valid_bbox, bbox_h, np.nan)
    out["confidence_norm_valid_part_fraction"] = valid.mean(axis=1)
    for idx, bp in enumerate(BODY_PARTS):
        x_norm = np.full(len(raw), np.nan, dtype=float)
        y_norm = np.full(len(raw), np.nan, dtype=float)
        ok = valid_bbox & valid[:, idx]
        x_norm[ok] = (x[ok, idx] - centroid_x[ok]) / bbox_w[ok]
        y_norm[ok] = (y[ok, idx] - centroid_y[ok]) / bbox_h[ok]
        out[f"visual_{bp}_x_norm"] = x_norm
        out[f"visual_{bp}_y_norm"] = y_norm
        out[f"{bp}_likelihood"] = score[:, idx]
    return out


def build_features(args: argparse.Namespace) -> dict[str, Any]:
    args.output_dir.mkdir(parents=True, exist_ok=True)
    keys = ["video_id", "window_start_sec", "window_end_sec", "window_length_sec"]
    sensor = normalize_keys(pd.read_csv(args.sensor_windows_csv, low_memory=False), keys, int(args.round_decimals))
    target = sensor[keys + ["dog_name_label", "group", "activity_type", "trial_activity"]].drop_duplicates(keys)
    target_videos = set(target["video_id"].astype(str))
    raw_paths = [
        path
        for path in sorted(args.keypoint_csv_dir.glob("*.csv"))
        if infer_video_id_from_keypoint_file(path) in target_videos
    ]
    raw = load_raw_keypoints(raw_paths)
    normalized = confidence_normalize(raw, threshold=float(args.detection_score_threshold))
    frame_time = pd.read_csv(
        args.prepared_frame_csv,
        usecols=["video_id", "frame_index", "sensor_time_sec"],
        low_memory=False,
    )
    frame_time["video_id"] = frame_time["video_id"].astype(str).str.strip()
    frame = frame_time.merge(normalized, on=["video_id", "frame_index"], how="inner")
    rows: list[dict[str, Any]] = []
    by_video = {str(video): group.sort_values("sensor_time_sec") for video, group in frame.groupby("video_id", sort=False)}
    for target_row in target.itertuples(index=False):
        video_id = str(target_row.video_id)
        group = by_video.get(video_id)
        if group is None:
            continue
        start = float(target_row.window_start_sec)
        end = float(target_row.window_end_sec)
        win = group.loc[(group["sensor_time_sec"] >= start - 1e-7) & (group["sensor_time_sec"] < end - 1e-7)]
        if win.empty:
            continue
        record = {key: getattr(target_row, key) for key in keys}
        record.update(compute_window_features(win, float(args.detection_score_threshold), float(args.fps)))
        record["visual_confidence_norm_valid_part_fraction__mean"] = float(
            pd.to_numeric(win["confidence_norm_valid_part_fraction"], errors="coerce").mean()
        )
        rows.append(record)

    dynamic = pd.DataFrame(rows).drop_duplicates(subset=keys, keep="first")
    geometry_motion_cols = [
        col
        for col in dynamic.columns
        if col.startswith("visual_v05_geometry_") or col.startswith("visual_v05_motion_")
    ]
    quality_cols = [col for col in dynamic.columns if col.startswith("visual_v05_quality_")]
    extra_quality_cols = [col for col in dynamic.columns if col.startswith("visual_confidence_norm_")]
    dynamic[keys + geometry_motion_cols].to_csv(
        args.output_dir / "visual_window_features_v05_geometry_motion_only.csv",
        index=False,
    )
    dynamic[keys + quality_cols + extra_quality_cols].to_csv(
        args.output_dir / "visual_confidence_normalization_quality_by_window.csv",
        index=False,
    )
    metadata = {
        "sensor_windows_csv": str(args.sensor_windows_csv),
        "prepared_frame_csv": str(args.prepared_frame_csv),
        "keypoint_csv_dir": str(args.keypoint_csv_dir),
        "normalization_policy": "bbox/envelope is computed only from keypoints with nonnegative coordinates and score >= detection-score-threshold; below-threshold keypoints are NaN before feature engineering.",
        "detection_score_threshold": float(args.detection_score_threshold),
        "sensor_windows": int(len(sensor)),
        "target_videos": int(len(target_videos)),
        "raw_keypoint_files_used": int(len(raw_paths)),
        "visual_windows": int(len(dynamic)),
        "model_visual_feature_policy": "geometry and motion only",
        "model_visual_feature_count_geometry_motion": int(len(geometry_motion_cols)),
        "outputs": {
            "v05_geometry_motion_only": str(args.output_dir / "visual_window_features_v05_geometry_motion_only.csv"),
            "quality_by_window": str(args.output_dir / "visual_confidence_normalization_quality_by_window.csv"),
        },
    }
    (args.output_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return metadata


def main() -> None:
    metadata = build_features(parse_args())
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
