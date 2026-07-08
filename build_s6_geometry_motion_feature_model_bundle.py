#!/usr/bin/env python3
from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import RobustScaler

from run_s6_modality_ablation import (
    MODALITY_CONFIGS,
    build_model,
    choose_cols,
    estimate_markov,
    load_analysis_df,
    load_best_params,
    oversample_train_least_class,
    select_top_features,
    valid_train_features,
)


ROOT = Path(__file__).resolve().parent
ANALYSIS = ROOT / "analysis_outputs"
VERSION_ROOT = ANALYSIS / "version_0_5_20260525"
EDA_ROOT = VERSION_ROOT / "eda_geometry_motion_multimodal"
REPEAT_ROOT = VERSION_ROOT / "task45_geometry_motion_repeated_5x"
WINDOW_SOURCE = (
    ANALYSIS / "keep15_suggested_followup" / "temporal_boundary_work" / "window_3s_step_1s"
)
SELECTED_DOGS = (
    ANALYSIS / "keep15_suggested_followup" / "balanced10_pruning_20260410" / "selected_top_balanced_dogs.csv"
)
BEST_PARAMS = (
    ANALYSIS / "keep15_suggested_followup" / "balanced10_top20_optuna_20260410_full150" / "best_params.json"
)
VISUAL_SOURCE = VERSION_ROOT / "visual_redesign" / "visual_window_features_v05_geometry_motion_only.csv"
OUT_DIR = VERSION_ROOT / "s6_window_3s_step_1s_feature_model_bundle"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def copy_data_files() -> dict[str, Path]:
    files = {
        "inertial_features_window_3s_step_1s.csv": WINDOW_SOURCE / "inertial_features.csv",
        "physiological_features_window_3s_step_1s.csv": WINDOW_SOURCE / "physiological_features.csv",
        "sensor_multimodal_features_window_3s_step_1s.csv": WINDOW_SOURCE / "multimodal_features.csv",
        "visual_geometry_motion_features_window_3s_step_1s.csv": VISUAL_SOURCE,
        "aligned_multimodal_visual_all_windows_window_3s_step_1s.csv": EDA_ROOT
        / "multimodal_geometry_motion_aligned_all_windows.csv",
        "paired_multimodal_visual_all20_window_3s_step_1s.csv": EDA_ROOT
        / "multimodal_geometry_motion_visual_paired_labeled.csv",
        "s6_multimodal_visual_features_window_3s_step_1s.csv": EDA_ROOT
        / "multimodal_geometry_motion_s6_modeling_input.csv",
        "outside_s6_multimodal_visual_features_window_3s_step_1s.csv": EDA_ROOT
        / "multimodal_geometry_motion_nonselected_input.csv",
        "s6_repeated_modality_evaluation_summary.csv": REPEAT_ROOT / "geometry_motion_repeat_summary_mean_std.csv",
    }
    copied: dict[str, Path] = {}
    for name, source in files.items():
        if not source.exists():
            raise FileNotFoundError(f"Missing bundle input: {source}")
        target = OUT_DIR / name
        shutil.copy2(source, target)
        copied[name] = target
    return copied


def load_winning_evaluation() -> tuple[dict[str, Any], int]:
    repeated = pd.read_csv(REPEAT_ROOT / "geometry_motion_repeat_summary_mean_std.csv")
    best = repeated.loc[repeated["weighted_f1_run_mean"].idxmax()]
    if best["condition"] != "full_multimodal":
        raise RuntimeError(f"Expected Full multimodal winner, found {best['condition_label']}")
    per_seed = []
    for seed in [77, 78, 79, 80, 81]:
        table = pd.read_csv(REPEAT_ROOT / f"seed_{seed}" / "ablation_summary.csv")
        row = table[table["condition"] == "full_multimodal"].iloc[0].to_dict()
        row["random_state"] = seed
        per_seed.append(row)
    best_seed = int(pd.DataFrame(per_seed).sort_values("weighted_f1_mean", ascending=False).iloc[0]["random_state"])
    summary = {
        "winning_condition": str(best["condition_label"]),
        "condition_code": str(best["condition"]),
        "model_family": "CatBoost",
        "repeated_evaluation_random_states": [77, 78, 79, 80, 81],
        "weighted_f1_run_mean": float(best["weighted_f1_run_mean"]),
        "weighted_f1_run_std": float(best["weighted_f1_run_std"]),
        "macro_f1_run_mean": float(best["macro_f1_run_mean"]),
        "macro_f1_run_std": float(best["macro_f1_run_std"]),
        "accuracy_run_mean": float(best["accuracy_run_mean"]),
        "accuracy_run_std": float(best["accuracy_run_std"]),
        "best_individual_repeat_random_state": best_seed,
    }
    return summary, best_seed


def train_fullfit_model(best_seed: int) -> dict[str, Any]:
    args = SimpleNamespace(
        input_csv=WINDOW_SOURCE / "multimodal_features.csv",
        visual_window_csv=VISUAL_SOURCE,
        selected_dogs_csv=SELECTED_DOGS,
        best_params_json=BEST_PARAMS,
        round_decimals=6,
        top_k=20,
        catboost_thread_count=-1,
        oversample_target_ratio=1.0,
        transition_alpha=1.0,
    )
    df, analysis_meta = load_analysis_df(args)
    model_params, thresholds, best_trial_number = load_best_params(BEST_PARAMS)
    condition = next(config for config in MODALITY_CONFIGS if config["condition"] == "full_multimodal")
    feature_pool = valid_train_features(df, choose_cols(df, condition["prefixes"]))
    y = df["activity_level_3class"].astype(str).to_numpy()
    protocol_model_seed = int(best_seed + best_trial_number)
    selected, ranked = select_top_features(
        df,
        feature_pool,
        y,
        model_params,
        top_k=int(args.top_k),
        seed=protocol_model_seed,
        thread_count=int(args.catboost_thread_count),
        oversample_target_ratio=float(args.oversample_target_ratio),
    )
    ranked["selected"] = ranked["feature"].isin(set(selected))
    ranked.to_csv(OUT_DIR / "s6_fullfit_feature_ranking.csv", index=False)
    ranked.loc[ranked["selected"], ["rank", "feature", "importance"]].to_csv(
        OUT_DIR / "s6_fullfit_selected_features_top20.csv", index=False
    )

    x = df[selected].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
    imputer = SimpleImputer(strategy="median")
    scaler = RobustScaler(quantile_range=(10.0, 90.0))
    x_imputed = imputer.fit_transform(x)
    x_scaled = scaler.fit_transform(x_imputed)
    x_fit, y_fit, _, _, _ = oversample_train_least_class(
        xtr=x_scaled,
        ytr=y,
        target_ratio=float(args.oversample_target_ratio),
        seed=int(best_seed),
    )
    model = build_model(model_params, seed=protocol_model_seed, thread_count=int(args.catboost_thread_count))
    model.fit(x_fit, y_fit)
    model_path = OUT_DIR / "s6_best_full_multimodal_catboost_fullfit.cbm"
    model.save_model(str(model_path))

    initial_probabilities, transition_matrix = estimate_markov(df, alpha=float(args.transition_alpha))
    preprocess_path = OUT_DIR / "s6_best_full_multimodal_preprocess_decoder.joblib"
    joblib.dump(
        {
            "imputer": imputer,
            "scaler": scaler,
            "selected_features": selected,
            "labels": list(model.classes_),
            "thresholds": thresholds,
            "initial_probabilities": initial_probabilities,
            "transition_matrix": transition_matrix,
            "window_seconds": 3.0,
            "step_seconds": 1.0,
            "visual_feature_policy": "geometry and motion only",
        },
        preprocess_path,
    )
    model_metadata = {
        "artifact_role": "Final full-fit model for the winning evaluated S6 condition; not an additional validation score.",
        "model_file": model_path.name,
        "preprocess_decoder_file": preprocess_path.name,
        "model_family": "CatBoostClassifier",
        "condition": "full_multimodal",
        "window_seconds": 3.0,
        "step_seconds": 1.0,
        "overlap_seconds": 2.0,
        "s6_training_rows": int(len(df)),
        "s6_training_dogs": int(df["dog_name_label"].nunique()),
        "feature_pool_count": int(len(feature_pool)),
        "selected_feature_count": int(len(selected)),
        "visual_feature_policy": "geometry and motion only",
        "best_individual_repeat_random_state": int(best_seed),
        "protocol_model_seed": int(protocol_model_seed),
        "best_trial_number": int(best_trial_number),
        "model_params": model_params,
        "thresholds": {
            "thr_low": float(thresholds[0]),
            "thr_moderate": float(thresholds[1]),
            "thr_high": float(thresholds[2]),
        },
        "selected_features": selected,
        "analysis_meta": analysis_meta,
    }
    (OUT_DIR / "s6_best_full_multimodal_model_metadata.json").write_text(
        json.dumps(model_metadata, indent=2), encoding="utf-8"
    )
    return model_metadata


def dataset_summary(copied: dict[str, Path]) -> list[dict[str, Any]]:
    summaries = []
    for name, path in copied.items():
        if name.endswith(".csv") and "evaluation_summary" not in name:
            table = pd.read_csv(path, low_memory=False)
            summaries.append(
                {
                    "file": name,
                    "rows": int(len(table)),
                    "columns": int(len(table.columns)),
                    "dogs": int(table["dog_name_label"].nunique()) if "dog_name_label" in table else None,
                }
            )
    return summaries


def write_manifest(copied: dict[str, Path], evaluation: dict[str, Any], model_meta: dict[str, Any]) -> None:
    paths = {path.name: path for path in OUT_DIR.iterdir() if path.is_file()}
    manifest = {
        "bundle": "S6 geometry/motion visual plus multimodal feature and best-model bundle",
        "window_definition": {
            "window_seconds": 3.0,
            "step_seconds": 1.0,
            "overlap_seconds": 2.0,
            "note": "The source pipeline names this window_3s_step_1s; a 1-second step means consecutive 3-second windows overlap for 2 seconds.",
        },
        "visual_feature_policy": "geometry and motion only",
        "winning_evaluation": evaluation,
        "final_model": model_meta,
        "datasets": dataset_summary(copied),
        "files": [
            {
                "file": name,
                "bytes": int(path.stat().st_size),
                "sha256": sha256(path),
            }
            for name, path in sorted(paths.items())
            if name not in {"manifest.json", "README.md"}
        ],
    }
    (OUT_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    readme = [
        "# S6 3 s / 1 s-Step Feature and Model Bundle",
        "",
        "This folder gathers the active feature data and the final full-fit artifact for the best S6 condition.",
        "",
        "## Timing",
        "",
        "The pipeline uses 3-second windows advanced every 1 second (`window_3s_step_1s`). "
        "This corresponds to 2 seconds of overlap between adjacent windows.",
        "",
        "## Winning S6 Condition",
        "",
        f"- Condition: {evaluation['winning_condition']}",
        f"- Model: {evaluation['model_family']}",
        f"- Five-repeat temporal-fold weighted F1: {evaluation['weighted_f1_run_mean']:.3f} +/- {evaluation['weighted_f1_run_std']:.3f}",
        f"- Full-fit model protocol based on the best individual repeat random state: {evaluation['best_individual_repeat_random_state']}",
        "",
        "The `.cbm` file is fitted on all 839 paired S6 windows for use after model selection. "
        "It is not itself a new held-out evaluation.",
        "",
        "## Data Files",
        "",
        "- `inertial_features_window_3s_step_1s.csv`, `physiological_features_window_3s_step_1s.csv`, and `sensor_multimodal_features_window_3s_step_1s.csv`: source sensor feature tables.",
        "- `visual_geometry_motion_features_window_3s_step_1s.csv`: active visual predictor table.",
        "- `aligned_multimodal_visual_all_windows_window_3s_step_1s.csv`: all aligned sensor windows, including windows without usable visual features.",
        "- `paired_multimodal_visual_all20_window_3s_step_1s.csv`: labeled visual-paired data for all 20 dogs.",
        "- `s6_multimodal_visual_features_window_3s_step_1s.csv`: 839-window input for final S6 fitting.",
        "- `outside_s6_multimodal_visual_features_window_3s_step_1s.csv`: the remaining 10 dogs used for transfer diagnostics.",
        "",
        "## Model Files",
        "",
        "- `s6_best_full_multimodal_catboost_fullfit.cbm`: final full-fit CatBoost model.",
        "- `s6_best_full_multimodal_preprocess_decoder.joblib`: imputer, scaler, selected features, thresholds, and temporal decoding parameters.",
        "- `s6_fullfit_selected_features_top20.csv` and `s6_fullfit_feature_ranking.csv`: feature selection record.",
        "- `s6_best_full_multimodal_model_metadata.json`: model configuration and S6 training cohort metadata.",
        "- `s6_repeated_modality_evaluation_summary.csv`: evidence identifying the winning condition.",
        "- `manifest.json`: checksums and file-level inventory.",
    ]
    (OUT_DIR / "README.md").write_text("\n".join(readme) + "\n", encoding="utf-8")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    copied = copy_data_files()
    evaluation, best_seed = load_winning_evaluation()
    model_metadata = train_fullfit_model(best_seed)
    write_manifest(copied, evaluation, model_metadata)
    print(f"Wrote bundle to: {OUT_DIR}")
    print(f"Winning condition: {evaluation['winning_condition']}")
    print(f"Final model rows: {model_metadata['s6_training_rows']}")
    print(f"Selected feature count: {model_metadata['selected_feature_count']}")


if __name__ == "__main__":
    main()
