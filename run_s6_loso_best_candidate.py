#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "inference_runtime"))

from run_intermediate_temporal_chunk_balanced_eval import (  # noqa: E402
    LABELS,
    align_probs,
    apply_thresholds_to_probs,
    decode_by_session,
    estimate_markov,
    map_activity_to_level,
    mark_boundary_windows,
    oversample_train_least_class,
    purge_overlapping_train_windows,
    trim_majority_test_fold,
)
from run_s6_modality_ablation import (  # noqa: E402
    build_model,
    load_best_params,
    preprocess_fit_transform,
    select_top_features,
    valid_train_features,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run LOSO evaluation for the final S6 best candidate.")
    p.add_argument(
        "--input-csv",
        type=Path,
        default=ROOT
        / "analysis_outputs"
        / "keep15_suggested_followup"
        / "temporal_boundary_work"
        / "window_3s_step_1s"
        / "multimodal_features.csv",
    )
    p.add_argument(
        "--selected-dogs-csv",
        type=Path,
        default=ROOT
        / "analysis_outputs"
        / "keep15_suggested_followup"
        / "balanced10_pruning_20260410"
        / "selected_top_balanced_dogs.csv",
    )
    p.add_argument(
        "--selected-features-csv",
        type=Path,
        default=ROOT
        / "analysis_outputs"
        / "keep15_suggested_followup"
        / "balanced10_pruning_20260410"
        / "selected_features_top_20.csv",
    )
    p.add_argument(
        "--best-params-json",
        type=Path,
        default=ROOT
        / "analysis_outputs"
        / "keep15_suggested_followup"
        / "balanced10_top20_optuna_20260410_full150"
        / "best_params.json",
    )
    p.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT
        / "analysis_outputs"
        / "keep15_suggested_followup"
        / "s6_loso_best_candidate_20260522",
    )
    p.add_argument(
        "--feature-modes",
        type=str,
        default="fixed_s6_top20,train_only_top20",
        help="Comma-separated modes: fixed_s6_top20, train_only_top20.",
    )
    p.add_argument("--random-state", type=int, default=77)
    p.add_argument("--boundary-sec", type=float, default=0.5)
    p.add_argument("--window-seconds", type=float, default=3.0)
    p.add_argument("--transition-alpha", type=float, default=1.0)
    p.add_argument("--majority-label", type=str, default="low_activity")
    p.add_argument("--majority-cap", type=int, default=999)
    p.add_argument("--oversample-target-ratio", type=float, default=1.0)
    p.add_argument("--top-k", type=int, default=20)
    p.add_argument("--catboost-thread-count", type=int, default=-1)
    return p.parse_args()


def read_single_column(path: Path, preferred: str) -> list[str]:
    df = pd.read_csv(path)
    col = preferred if preferred in df.columns else df.columns[0]
    return df[col].dropna().astype(str).str.strip().tolist()


def choose_sensor_features(df: pd.DataFrame) -> list[str]:
    cols = [c for c in df.columns if str(c).startswith("imu_") or str(c).startswith("physio_")]
    return [c for c in cols if df[c].notna().any()]


def prepare_df(args: argparse.Namespace) -> tuple[pd.DataFrame, list[str], list[str]]:
    df = pd.read_csv(args.input_csv, low_memory=False)
    df["dog_name_label"] = df["dog_name_label"].astype(str).str.strip()
    df["activity_level_3class"] = df["activity_type"].map(map_activity_to_level)
    df = df[df["activity_level_3class"].notna()].copy()
    df = df[df["window_start_sec"].notna()].copy()

    selected_dogs = read_single_column(args.selected_dogs_csv, "dog")
    selected_set = set(selected_dogs)
    df = df[df["dog_name_label"].isin(selected_set)].copy()
    if df.empty:
        raise RuntimeError("Selected-dog filter produced an empty dataset.")

    if "trial_path" in df.columns and df["trial_path"].notna().any():
        df["session_id"] = df["trial_path"].astype(str).str.strip()
        session_source = "trial_path"
    else:
        df["session_id"] = df["video_id"].astype(str).str.strip()
        session_source = "video_id"
    df["session_key"] = df["dog_name_label"].astype(str) + "::" + df["session_id"].astype(str)
    df = df.sort_values(["dog_name_label", "session_key", "window_start_sec"]).reset_index(drop=True)

    features = choose_sensor_features(df)
    # Match run_optuna_catboost_intermediate._read_optional_list(), which sorted
    # the explicit selected-feature list before the final S6 evaluation.
    fixed_features = sorted(set(f for f in read_single_column(args.selected_features_csv, "feature") if f in features))
    if not features:
        raise RuntimeError("No imu_/physio_ feature columns found.")
    if not fixed_features:
        raise RuntimeError("No selected S6 top-20 features found in the input table.")

    return df, features, fixed_features


def evaluate_mode(
    *,
    df: pd.DataFrame,
    all_features: list[str],
    fixed_features: list[str],
    feature_mode: str,
    mp: dict[str, Any],
    thresholds: np.ndarray,
    best_trial_number: int,
    args: argparse.Namespace,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    fold_rows: list[dict[str, Any]] = []
    class_rows: list[dict[str, Any]] = []
    pred_rows: list[dict[str, Any]] = []
    selected_rows: list[pd.DataFrame] = []

    dogs = sorted(df["dog_name_label"].dropna().astype(str).unique().tolist())
    for fold, dog in enumerate(dogs):
        tr0 = df[df["dog_name_label"].astype(str) != dog].copy()
        te0 = df[df["dog_name_label"].astype(str) == dog].copy()
        tr1 = tr0.loc[~mark_boundary_windows(tr0, float(args.boundary_sec))].copy()
        te1 = te0.loc[~mark_boundary_windows(te0, float(args.boundary_sec))].copy()
        tr2 = purge_overlapping_train_windows(tr1, te1, window_seconds=float(args.window_seconds))
        if tr2.empty or te1.empty:
            continue

        ytr = tr2["activity_level_3class"].astype(str).to_numpy()
        yte_pre = te1["activity_level_3class"].astype(str).to_numpy()
        if len(np.unique(ytr)) < 2 or len(np.unique(yte_pre)) < 2:
            continue

        te2, majority_before, majority_after = trim_majority_test_fold(
            te_df=te1,
            majority_label=str(args.majority_label),
            cap=int(args.majority_cap),
            seed=int(args.random_state + fold),
        )
        if te2.empty:
            continue
        yte = te2["activity_level_3class"].astype(str).to_numpy()

        if feature_mode == "fixed_s6_top20":
            selected = valid_train_features(tr2, fixed_features)
            ranked = pd.DataFrame(
                {
                    "feature": selected,
                    "importance": np.nan,
                    "rank": np.arange(1, len(selected) + 1),
                    "selection_scope": "fixed_s6_top20",
                }
            )
        elif feature_mode == "train_only_top20":
            pool = valid_train_features(tr2, all_features)
            selected, ranked = select_top_features(
                tr2,
                pool,
                ytr,
                mp,
                top_k=int(args.top_k),
                seed=int(args.random_state + best_trial_number + fold),
                thread_count=int(args.catboost_thread_count),
                oversample_target_ratio=float(args.oversample_target_ratio),
            )
            ranked["selection_scope"] = "train_only_top20"
        else:
            raise RuntimeError(f"Unknown feature mode: {feature_mode}")

        if not selected:
            continue

        ranked = ranked.copy()
        ranked["feature_mode"] = feature_mode
        ranked["fold"] = int(fold)
        ranked["heldout_dog"] = str(dog)
        ranked["selected"] = ranked["feature"].isin(set(selected))
        selected_rows.append(ranked)

        xtr, xte = preprocess_fit_transform(tr2, te2, selected)
        xfit, yfit, os_label, os_before, os_after = oversample_train_least_class(
            xtr=xtr,
            ytr=ytr,
            target_ratio=float(args.oversample_target_ratio),
            seed=int(args.random_state + fold),
        )
        model = build_model(
            mp,
            seed=int(args.random_state + best_trial_number),
            thread_count=int(args.catboost_thread_count),
        )
        model.fit(xfit, yfit)
        probs = align_probs(model, model.predict_proba(xte))
        probs = apply_thresholds_to_probs(probs, thresholds)
        init, trans = estimate_markov(tr2, alpha=float(args.transition_alpha))
        pred = decode_by_session(te2, probs, init, trans)

        fold_rows.append(
            {
                "feature_mode": feature_mode,
                "fold": int(fold),
                "heldout_dog": str(dog),
                "selected_feature_count": int(len(selected)),
                "n_train": int(len(tr2)),
                "n_test": int(len(te2)),
                "majority_test_before_cap": int(majority_before),
                "majority_test_after_cap": int(majority_after),
                "oversampled_label": str(os_label),
                "oversampled_before": int(os_before),
                "oversampled_after": int(os_after),
                "accuracy": float(accuracy_score(yte, pred)),
                "macro_f1": float(f1_score(yte, pred, average="macro", zero_division=0)),
                "weighted_f1": float(f1_score(yte, pred, average="weighted", zero_division=0)),
            }
        )

        for lab in LABELS:
            mask = yte == lab
            tp = int(np.sum((pred == lab) & mask))
            fp = int(np.sum((pred == lab) & (~mask)))
            fn = int(np.sum((pred != lab) & mask))
            precision = float(tp / (tp + fp)) if (tp + fp) else 0.0
            recall = float(tp / (tp + fn)) if (tp + fn) else 0.0
            f1 = float((2 * precision * recall) / (precision + recall)) if (precision + recall) else 0.0
            class_rows.append(
                {
                    "feature_mode": feature_mode,
                    "fold": int(fold),
                    "heldout_dog": str(dog),
                    "label": lab,
                    "precision": precision,
                    "recall": recall,
                    "f1": f1,
                    "support": int(mask.sum()),
                }
            )

        te_tmp = te2.reset_index(drop=True)
        for j, row in te_tmp.iterrows():
            pred_rows.append(
                {
                    "feature_mode": feature_mode,
                    "fold": int(fold),
                    "heldout_dog": str(dog),
                    "dog_name_label": str(row["dog_name_label"]),
                    "session_key": str(row["session_key"]),
                    "window_start_sec": float(row["window_start_sec"]),
                    "y_true": str(yte[j]),
                    "y_pred": str(pred[j]),
                }
            )

    selected_df = pd.concat(selected_rows, ignore_index=True) if selected_rows else pd.DataFrame()
    return pd.DataFrame(fold_rows), pd.DataFrame(class_rows), pd.DataFrame(pred_rows), selected_df


def summarize(fold_df: pd.DataFrame) -> pd.DataFrame:
    if fold_df.empty:
        return pd.DataFrame()
    return (
        fold_df.groupby("feature_mode", as_index=False)
        .agg(
            folds=("fold", "nunique"),
            heldout_dogs=("heldout_dog", "nunique"),
            n_test_total=("n_test", "sum"),
            n_train_mean=("n_train", "mean"),
            selected_feature_count_mean=("selected_feature_count", "mean"),
            accuracy_mean=("accuracy", "mean"),
            accuracy_std=("accuracy", "std"),
            macro_f1_mean=("macro_f1", "mean"),
            macro_f1_std=("macro_f1", "std"),
            weighted_f1_mean=("weighted_f1", "mean"),
            weighted_f1_std=("weighted_f1", "std"),
        )
        .sort_values("weighted_f1_mean", ascending=False)
    )


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    modes = [m.strip() for m in str(args.feature_modes).split(",") if m.strip()]

    df, all_features, fixed_features = prepare_df(args)
    mp, thresholds, best_trial_number = load_best_params(args.best_params_json)

    fold_frames: list[pd.DataFrame] = []
    class_frames: list[pd.DataFrame] = []
    pred_frames: list[pd.DataFrame] = []
    selected_frames: list[pd.DataFrame] = []

    for mode in modes:
        fold_df, class_df, pred_df, selected_df = evaluate_mode(
            df=df,
            all_features=all_features,
            fixed_features=fixed_features,
            feature_mode=mode,
            mp=mp,
            thresholds=thresholds,
            best_trial_number=best_trial_number,
            args=args,
        )
        fold_frames.append(fold_df)
        class_frames.append(class_df)
        pred_frames.append(pred_df)
        selected_frames.append(selected_df)
        print(f"{mode}: weighted F1={fold_df['weighted_f1'].mean():.4f} across {len(fold_df)} LOSO folds")

    fold_all = pd.concat(fold_frames, ignore_index=True).sort_values(["feature_mode", "fold"])
    class_all = pd.concat(class_frames, ignore_index=True).sort_values(["feature_mode", "fold", "label"])
    pred_all = pd.concat(pred_frames, ignore_index=True).sort_values(
        ["feature_mode", "fold", "session_key", "window_start_sec"]
    )
    selected_all = pd.concat(selected_frames, ignore_index=True).sort_values(["feature_mode", "fold", "rank"])
    summary = summarize(fold_all)

    fold_all.to_csv(args.output_dir / "s6_loso_fold_metrics.csv", index=False)
    class_all.to_csv(args.output_dir / "s6_loso_per_class_fold_metrics.csv", index=False)
    pred_all.to_csv(args.output_dir / "s6_loso_predictions.csv", index=False)
    selected_all.to_csv(args.output_dir / "s6_loso_selected_features_by_fold.csv", index=False)
    summary.to_csv(args.output_dir / "s6_loso_summary.csv", index=False)

    meta = {
        "input_csv": str(args.input_csv),
        "selected_dogs_csv": str(args.selected_dogs_csv),
        "selected_features_csv": str(args.selected_features_csv),
        "best_params_json": str(args.best_params_json),
        "rows": int(len(df)),
        "dogs": sorted(df["dog_name_label"].dropna().astype(str).unique().tolist()),
        "sessions": int(df["session_key"].nunique()),
        "all_sensor_feature_count": int(len(all_features)),
        "fixed_s6_feature_count": int(len(fixed_features)),
        "feature_modes": modes,
        "best_trial_number": int(best_trial_number),
        "best_trial_params_model": mp,
        "thresholds": {
            "thr_low": float(thresholds[0]),
            "thr_moderate": float(thresholds[1]),
            "thr_high": float(thresholds[2]),
        },
        "protocol": {
            "heldout_unit": "dog_name_label",
            "boundary_sec": float(args.boundary_sec),
            "window_seconds": float(args.window_seconds),
            "transition_alpha": float(args.transition_alpha),
            "majority_label": str(args.majority_label),
            "majority_cap": int(args.majority_cap),
            "oversample_target_ratio": float(args.oversample_target_ratio),
            "top_k": int(args.top_k),
            "random_state": int(args.random_state),
        },
    }
    (args.output_dir / "run_metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    lines = [
        "# S6 Best Candidate LOSO",
        "",
        "Leave-one-subject-out evaluation over the 10 selected S6 dogs using the saved CatBoost hyperparameters and class thresholds.",
        "",
        "## Summary",
        "",
        summary.to_markdown(index=False),
        "",
        "Outputs:",
        "- s6_loso_summary.csv",
        "- s6_loso_fold_metrics.csv",
        "- s6_loso_per_class_fold_metrics.csv",
        "- s6_loso_predictions.csv",
        "- s6_loso_selected_features_by_fold.csv",
        "- run_metadata.json",
    ]
    (args.output_dir / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote LOSO outputs to {args.output_dir}")


if __name__ == "__main__":
    main()
