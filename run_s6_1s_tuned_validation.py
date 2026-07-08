#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import optuna
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "inference_runtime"))

from run_intermediate_temporal_chunk_balanced_eval import (  # noqa: E402
    LABELS,
    align_probs,
    apply_thresholds_to_probs,
    assign_temporal_chunks,
    decode_by_session,
    estimate_markov,
    map_activity_to_level,
    mark_boundary_windows,
    oversample_train_least_class,
    purge_overlapping_train_windows,
    trim_majority_test_fold,
)
from run_s6_modality_ablation import (  # noqa: E402
    build_model as build_baseline_model,
    load_best_params,
    preprocess_fit_transform,
    valid_train_features,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Tune and validate the 1-second corrected S6 multimodal candidate.")
    p.add_argument(
        "--input-csv",
        type=Path,
        default=ROOT
        / "analysis_outputs"
        / "keep15_suggested_followup"
        / "temporal_boundary_work"
        / "window_1s_step_1s"
        / "multimodal_features.csv",
    )
    p.add_argument(
        "--visual-window-csv",
        type=Path,
        default=ROOT
        / "analysis_outputs"
        / "version_0_5_20260525"
        / "s6_high_activity_interventions_20260527"
        / "multiscale_visual_features"
        / "window_1s_step_1s"
        / "visual_window_features_v05_geometry_motion_only.csv",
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
        "--base-best-params-json",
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
        default=ROOT / "analysis_outputs" / "version_0_5_20260525" / "s6_1s_tuned_validation_20260528",
    )
    p.add_argument("--n-trials", type=int, default=35)
    p.add_argument("--timeout-sec", type=int, default=0)
    p.add_argument("--seeds", type=str, default="77,78,79,80,81")
    p.add_argument("--n-folds", type=int, default=5)
    p.add_argument("--random-state", type=int, default=77)
    p.add_argument("--boundary-sec", type=float, default=0.5)
    p.add_argument("--window-seconds", type=float, default=1.0)
    p.add_argument("--transition-alpha", type=float, default=1.0)
    p.add_argument("--majority-label", type=str, default="low_activity")
    p.add_argument("--majority-cap", type=int, default=999)
    p.add_argument("--oversample-target-ratio", type=float, default=1.0)
    p.add_argument("--top-k", type=int, default=20)
    p.add_argument("--catboost-thread-count", type=int, default=-1)
    p.add_argument("--round-decimals", type=int, default=6)
    p.add_argument("--study-name", type=str, default="s6_1s_full_multimodal_catboost")
    p.add_argument("--force-retune", action="store_true")
    return p.parse_args()


def parse_seeds(text: str) -> list[int]:
    return [int(x.strip()) for x in str(text).split(",") if x.strip()]


def read_selected(path: Path) -> list[str]:
    df = pd.read_csv(path)
    col = "dog" if "dog" in df.columns else df.columns[0]
    return df[col].dropna().astype(str).str.strip().tolist()


def normalize_keys(df: pd.DataFrame, keys: list[str], decimals: int) -> pd.DataFrame:
    out = df.copy()
    for key in keys:
        if key == "video_id":
            out[key] = out[key].astype(str).str.strip()
        else:
            out[key] = pd.to_numeric(out[key], errors="coerce").round(decimals)
    return out


def load_paired(args: argparse.Namespace) -> tuple[pd.DataFrame, dict[str, Any]]:
    keys = ["video_id", "window_start_sec", "window_end_sec", "window_length_sec"]
    base = normalize_keys(pd.read_csv(args.input_csv, low_memory=False), keys, int(args.round_decimals))
    visual = normalize_keys(pd.read_csv(args.visual_window_csv, low_memory=False), keys, int(args.round_decimals))
    visual_cols = [c for c in visual.columns if str(c).startswith("visual_")]
    invalid_visual = [
        c
        for c in visual_cols
        if not (str(c).startswith("visual_v05_geometry_") or str(c).startswith("visual_v05_motion_"))
    ]
    if invalid_visual:
        raise RuntimeError(f"Visual model input contains non geometry/motion columns: {invalid_visual[:5]}")
    visual = visual[keys + visual_cols].drop_duplicates(subset=keys, keep="first")
    df = base.merge(visual, on=keys, how="left")
    df["dog_name_label"] = df["dog_name_label"].astype(str).str.strip()
    df["activity_level_3class"] = df["activity_type"].map(map_activity_to_level)
    df = df[df["activity_level_3class"].notna()].copy()
    df = df[df["window_start_sec"].notna()].copy()
    df = df[df[visual_cols].notna().any(axis=1)].copy()
    if "trial_path" in df.columns and df["trial_path"].notna().any():
        session = df["trial_path"].astype(str).str.strip()
        session_source = "trial_path"
    else:
        session = df["video_id"].astype(str).str.strip()
        session_source = "video_id"
    df["session_key"] = df["dog_name_label"].astype(str) + "::" + session
    df = df.sort_values(["dog_name_label", "session_key", "window_start_sec"]).reset_index(drop=True)
    selected = set(read_selected(args.selected_dogs_csv))
    df["s6_selected"] = df["dog_name_label"].isin(selected)
    meta = {
        "input_rows": int(len(base)),
        "visual_rows": int(len(visual)),
        "paired_rows_all_dogs": int(len(df)),
        "paired_dogs_all": int(df["dog_name_label"].nunique()),
        "paired_rows_s6": int(df["s6_selected"].sum()),
        "paired_dogs_s6": int(df.loc[df["s6_selected"], "dog_name_label"].nunique()),
        "visual_feature_count": int(len(visual_cols)),
        "session_source": session_source,
    }
    return df, meta


def feature_cols(df: pd.DataFrame) -> list[str]:
    prefixes = ("imu_", "physio_", "visual_")
    return [c for c in df.columns if any(str(c).startswith(prefix) for prefix in prefixes) and df[c].notna().any()]


def catboost_from_params(params: dict[str, Any], seed: int, threads: int) -> CatBoostClassifier:
    return CatBoostClassifier(
        iterations=int(params["iterations"]),
        learning_rate=float(params["learning_rate"]),
        depth=int(params["depth"]),
        l2_leaf_reg=float(params["l2_leaf_reg"]),
        random_strength=float(params["random_strength"]),
        bagging_temperature=float(params["bagging_temperature"]),
        rsm=float(params["rsm"]),
        min_data_in_leaf=int(params["min_data_in_leaf"]),
        border_count=int(params["border_count"]),
        loss_function="MultiClass",
        auto_class_weights="Balanced",
        bootstrap_type="Bayesian",
        random_seed=int(seed),
        thread_count=int(threads),
        verbose=False,
    )


def suggest_params(trial: optuna.trial.Trial) -> dict[str, Any]:
    return {
        "iterations": trial.suggest_int("iterations", 250, 900, step=50),
        "learning_rate": trial.suggest_float("learning_rate", 0.015, 0.18, log=True),
        "depth": trial.suggest_int("depth", 4, 8),
        "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1.0, 25.0, log=True),
        "random_strength": trial.suggest_float("random_strength", 1e-8, 3.0, log=True),
        "bagging_temperature": trial.suggest_float("bagging_temperature", 0.0, 4.0),
        "rsm": trial.suggest_float("rsm", 0.65, 1.0),
        "min_data_in_leaf": trial.suggest_int("min_data_in_leaf", 1, 25),
        "border_count": trial.suggest_int("border_count", 64, 255),
    }


def metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    precision, recall, f1, support = precision_recall_fscore_support(y_true, y_pred, labels=LABELS, zero_division=0)
    hi = LABELS.index("high_activity")
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=LABELS, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, labels=LABELS, average="weighted", zero_division=0)),
        "high_precision": float(precision[hi]),
        "high_recall": float(recall[hi]),
        "high_f1": float(f1[hi]),
        "high_support": int(support[hi]),
    }


def make_temporal_folds(df: pd.DataFrame, args: argparse.Namespace, seed: int) -> list[tuple[int, pd.DataFrame, pd.DataFrame]]:
    work = assign_temporal_chunks(df, n_folds=int(args.n_folds))
    folds: list[tuple[int, pd.DataFrame, pd.DataFrame]] = []
    for fold in range(int(args.n_folds)):
        tr0 = work[work["chunk_id"] != fold].copy()
        te0 = work[work["chunk_id"] == fold].copy()
        tr1 = tr0.loc[~mark_boundary_windows(tr0, float(args.boundary_sec))].copy()
        te1 = te0.loc[~mark_boundary_windows(te0, float(args.boundary_sec))].copy()
        tr2 = purge_overlapping_train_windows(tr1, te1, window_seconds=float(args.window_seconds))
        if tr2.empty or te1.empty:
            continue
        te2, _, _ = trim_majority_test_fold(
            te1, str(args.majority_label), int(args.majority_cap), int(seed + fold)
        )
        if te2.empty:
            continue
        ytr = tr2["activity_level_3class"].astype(str).to_numpy()
        yte = te2["activity_level_3class"].astype(str).to_numpy()
        if len(np.unique(ytr)) >= 2 and len(np.unique(yte)) >= 2:
            folds.append((fold, tr2, te2))
    return folds


def make_loso_folds(df: pd.DataFrame, args: argparse.Namespace, seed: int) -> list[tuple[int, pd.DataFrame, pd.DataFrame]]:
    folds: list[tuple[int, pd.DataFrame, pd.DataFrame]] = []
    dogs = sorted(df["dog_name_label"].dropna().astype(str).unique().tolist())
    for fold, dog in enumerate(dogs):
        tr0 = df[df["dog_name_label"].astype(str) != dog].copy()
        te0 = df[df["dog_name_label"].astype(str) == dog].copy()
        tr1 = tr0.loc[~mark_boundary_windows(tr0, float(args.boundary_sec))].copy()
        te1 = te0.loc[~mark_boundary_windows(te0, float(args.boundary_sec))].copy()
        te2, _, _ = trim_majority_test_fold(
            te1, str(args.majority_label), int(args.majority_cap), int(seed + fold)
        )
        if tr1.empty or te2.empty:
            continue
        ytr = tr1["activity_level_3class"].astype(str).to_numpy()
        yte = te2["activity_level_3class"].astype(str).to_numpy()
        if len(np.unique(ytr)) >= 2 and len(np.unique(yte)) >= 2:
            folds.append((fold, tr1, te2))
    return folds


def select_top_features(
    tr_df: pd.DataFrame,
    pool: list[str],
    params: dict[str, Any],
    args: argparse.Namespace,
    seed: int,
) -> tuple[list[str], pd.DataFrame]:
    pool = valid_train_features(tr_df, pool)
    if len(pool) <= int(args.top_k):
        return pool, pd.DataFrame({"feature": pool, "importance": np.nan, "rank": range(1, len(pool) + 1)})
    xtr, _ = preprocess_fit_transform(tr_df, tr_df, pool)
    ytr = tr_df["activity_level_3class"].astype(str).to_numpy()
    xfit, yfit, _, _, _ = oversample_train_least_class(
        xtr=xtr, ytr=ytr, target_ratio=float(args.oversample_target_ratio), seed=int(seed)
    )
    selector = catboost_from_params(params, seed=int(seed), threads=int(args.catboost_thread_count))
    selector.fit(xfit, yfit)
    imp = np.asarray(selector.get_feature_importance(), dtype=float)
    order = np.argsort(-imp)
    ranked = pd.DataFrame(
        [
            {"feature": pool[int(idx)], "importance": float(imp[int(idx)]), "rank": int(rank)}
            for rank, idx in enumerate(order, start=1)
        ]
    )
    return ranked.head(int(args.top_k))["feature"].tolist(), ranked


def evaluate_folds(
    folds: list[tuple[int, pd.DataFrame, pd.DataFrame]],
    pool: list[str],
    params: dict[str, Any],
    thresholds: np.ndarray,
    args: argparse.Namespace,
    seed: int,
    protocol: str,
    preselected: dict[int, list[str]] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    fold_rows: list[dict[str, Any]] = []
    pred_rows: list[dict[str, Any]] = []
    selected_rows: list[pd.DataFrame] = []
    for fold, tr_df, te_df in folds:
        if preselected is None:
            selected, ranked = select_top_features(tr_df, pool, params, args, int(seed + fold + 1000))
        else:
            selected = preselected[int(fold)]
            ranked = pd.DataFrame({"feature": selected, "importance": np.nan, "rank": range(1, len(selected) + 1)})
        if not selected:
            continue
        ranked = ranked.copy()
        ranked["protocol"] = protocol
        ranked["seed"] = int(seed)
        ranked["fold"] = int(fold)
        ranked["selected"] = ranked["feature"].isin(set(selected))
        selected_rows.append(ranked)
        xtr, xte = preprocess_fit_transform(tr_df, te_df, selected)
        ytr = tr_df["activity_level_3class"].astype(str).to_numpy()
        yte = te_df["activity_level_3class"].astype(str).to_numpy()
        xfit, yfit, os_label, os_before, os_after = oversample_train_least_class(
            xtr=xtr, ytr=ytr, target_ratio=float(args.oversample_target_ratio), seed=int(seed + fold)
        )
        model = catboost_from_params(params, seed=int(seed + 3000), threads=int(args.catboost_thread_count))
        model.fit(xfit, yfit)
        probs = align_probs(model, model.predict_proba(xte))
        probs = apply_thresholds_to_probs(probs, thresholds)
        init, trans = estimate_markov(tr_df, alpha=float(args.transition_alpha))
        pred = decode_by_session(te_df, probs, init, trans)
        row = {
            "protocol": protocol,
            "seed": int(seed),
            "fold": int(fold),
            "heldout_dog": str(te_df["dog_name_label"].iloc[0])
            if te_df["dog_name_label"].nunique() == 1
            else "",
            "n_train": int(len(tr_df)),
            "n_test": int(len(te_df)),
            "selected_feature_count": int(len(selected)),
            "oversampled_label": str(os_label),
            "oversampled_before": int(os_before),
            "oversampled_after": int(os_after),
        }
        row.update(metrics(yte, pred))
        fold_rows.append(row)
        temp = te_df.reset_index(drop=True)
        for idx, source in temp.iterrows():
            pred_rows.append(
                {
                    "protocol": protocol,
                    "seed": int(seed),
                    "fold": int(fold),
                    "heldout_dog": row["heldout_dog"],
                    "dog_name_label": str(source["dog_name_label"]),
                    "group": str(source.get("group", "")),
                    "activity_type": str(source["activity_type"]),
                    "session_key": str(source["session_key"]),
                    "window_start_sec": float(source["window_start_sec"]),
                    "y_true": str(yte[idx]),
                    "y_pred": str(pred[idx]),
                }
            )
    return (
        pd.DataFrame(fold_rows),
        pd.DataFrame(pred_rows),
        pd.concat(selected_rows, ignore_index=True) if selected_rows else pd.DataFrame(),
    )


def tune_temporal(
    df: pd.DataFrame,
    pool: list[str],
    base_params: dict[str, Any],
    args: argparse.Namespace,
) -> tuple[dict[str, Any], np.ndarray, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    args.output_dir.mkdir(parents=True, exist_ok=True)
    best_path = args.output_dir / "best_params_1s_tuned.json"
    trials_path = args.output_dir / "optuna_trials_1s.csv"
    temporal_seed = int(args.random_state)
    folds = make_temporal_folds(df, args, temporal_seed)
    selection_path = args.output_dir / "tuning_fold_preselected_features.json"
    if selection_path.exists() and not args.force_retune:
        preselected = {int(k): v for k, v in json.loads(selection_path.read_text(encoding="utf-8")).items()}
    else:
        preselected = {}
        for fold, tr_df, _ in folds:
            selected, _ = select_top_features(tr_df, pool, base_params, args, int(temporal_seed + fold + 1700))
            preselected[int(fold)] = selected
        selection_path.write_text(json.dumps(preselected, indent=2), encoding="utf-8")
    if best_path.exists() and trials_path.exists() and not args.force_retune:
        best = json.loads(best_path.read_text(encoding="utf-8"))
        params = dict(best["best_trial_params_model"])
        thresholds = np.array(
            [
                best["best_trial_thresholds"]["thr_low"],
                best["best_trial_thresholds"]["thr_moderate"],
                best["best_trial_thresholds"]["thr_high"],
            ],
            dtype=float,
        )
        trials = pd.read_csv(trials_path)
    else:
        storage = f"sqlite:///{(args.output_dir / 'optuna_1s.db').resolve()}"
        if args.force_retune and (args.output_dir / "optuna_1s.db").exists():
            (args.output_dir / "optuna_1s.db").unlink()
        study = optuna.create_study(
            study_name=str(args.study_name),
            storage=storage,
            direction="maximize",
            load_if_exists=not bool(args.force_retune),
            sampler=optuna.samplers.TPESampler(seed=int(args.random_state), multivariate=True, group=True),
            pruner=optuna.pruners.MedianPruner(n_startup_trials=8, n_warmup_steps=2, n_min_trials=4),
        )

        def objective(trial: optuna.trial.Trial) -> float:
            params_trial = suggest_params(trial)
            thresholds_trial = np.array(
                [
                    trial.suggest_float("thr_low", 0.65, 1.35),
                    trial.suggest_float("thr_moderate", 0.65, 1.35),
                    trial.suggest_float("thr_high", 0.65, 1.35),
                ],
                dtype=float,
            )
            fold_scores: list[float] = []
            macro_scores: list[float] = []
            for i, (fold, tr_df, te_df) in enumerate(folds):
                selected = preselected[int(fold)]
                fold_df, _, _ = evaluate_folds(
                    [(fold, tr_df, te_df)],
                    pool,
                    params_trial,
                    thresholds_trial,
                    args,
                    int(args.random_state + trial.number),
                    "tuning_inner_temporal",
                    preselected={int(fold): selected},
                )
                fold_scores.append(float(fold_df["weighted_f1"].iloc[0]))
                macro_scores.append(float(fold_df["macro_f1"].iloc[0]))
                trial.report(float(np.mean(fold_scores)), step=i)
                if trial.should_prune():
                    raise optuna.TrialPruned()
            trial.set_user_attr("macro_f1_mean", float(np.mean(macro_scores)))
            return float(np.mean(fold_scores))

        timeout = int(args.timeout_sec) if int(args.timeout_sec) > 0 else None
        study.optimize(objective, n_trials=int(args.n_trials), timeout=timeout, gc_after_trial=True)
        trials = study.trials_dataframe()
        trials.to_csv(trials_path, index=False)
        best = study.best_trial
        best_params = dict(best.params)
        thresholds = np.array(
            [
                float(best_params.pop("thr_low")),
                float(best_params.pop("thr_moderate")),
                float(best_params.pop("thr_high")),
            ],
            dtype=float,
        )
        params = best_params
        best_path.write_text(
            json.dumps(
                {
                    "study_best_value": float(study.best_value),
                    "best_trial_number": int(best.number),
                    "best_trial_params_model": params,
                    "best_trial_thresholds": {
                        "thr_low": float(thresholds[0]),
                        "thr_moderate": float(thresholds[1]),
                        "thr_high": float(thresholds[2]),
                    },
                },
                indent=2,
            ),
            encoding="utf-8",
        )
    eval_fold, eval_pred, eval_selected = evaluate_folds(
        folds, pool, params, thresholds, args, temporal_seed, "temporal_tuned_seed77"
    )
    return params, thresholds, trials, eval_fold, eval_pred


def summarize_runs(fold_df: pd.DataFrame) -> pd.DataFrame:
    return (
        fold_df.groupby("protocol", as_index=False)
        .agg(
            runs=("seed", "nunique"),
            folds=("fold", "count"),
            n_test_total=("n_test", "sum"),
            n_train_mean=("n_train", "mean"),
            accuracy_mean=("accuracy", "mean"),
            accuracy_std=("accuracy", "std"),
            macro_f1_mean=("macro_f1", "mean"),
            macro_f1_std=("macro_f1", "std"),
            weighted_f1_mean=("weighted_f1", "mean"),
            weighted_f1_std=("weighted_f1", "std"),
            high_recall_mean=("high_recall", "mean"),
            high_recall_std=("high_recall", "std"),
        )
        .sort_values("weighted_f1_mean", ascending=False)
    )


def summarize_prediction_runs(pred_df: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for (protocol, seed), group in pred_df.groupby(["protocol", "seed"], sort=False):
        row = {"protocol": protocol, "seed": int(seed), "n_predictions": int(len(group))}
        row.update(metrics(group["y_true"].astype(str).to_numpy(), group["y_pred"].astype(str).to_numpy()))
        rows.append(row)
    return pd.DataFrame(rows)


def scenario_folds(df_all: pd.DataFrame, args: argparse.Namespace) -> list[tuple[str, pd.DataFrame, pd.DataFrame]]:
    selected = df_all[df_all["s6_selected"]].copy()
    outside = df_all[~df_all["s6_selected"]].copy()
    scenarios: list[tuple[str, pd.DataFrame, pd.DataFrame]] = []
    if not selected.empty and not outside.empty:
        scenarios.append(("transfer_s6_selected_to_outside_s6", selected, outside))
    for group in sorted(df_all["group"].dropna().astype(str).unique()):
        tr = selected[selected["group"].astype(str).eq(group)].copy()
        te = outside[outside["group"].astype(str).eq(group)].copy()
        if tr["dog_name_label"].nunique() >= 2 and te["dog_name_label"].nunique() >= 1:
            scenarios.append((f"transfer_s6_{group}_to_outside_{group}", tr, te))
    return scenarios


def evaluate_transfer(
    df_all: pd.DataFrame,
    pool: list[str],
    params: dict[str, Any],
    thresholds: np.ndarray,
    args: argparse.Namespace,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    fold_frames: list[pd.DataFrame] = []
    pred_frames: list[pd.DataFrame] = []
    selected_frames: list[pd.DataFrame] = []
    for idx, (name, tr0, te0) in enumerate(scenario_folds(df_all, args)):
        tr = tr0.loc[~mark_boundary_windows(tr0, float(args.boundary_sec))].copy()
        te = te0.loc[~mark_boundary_windows(te0, float(args.boundary_sec))].copy()
        if tr.empty or te.empty:
            continue
        folds = [(idx, tr, te)]
        fold_df, pred_df, selected_df = evaluate_folds(
            folds, pool, params, thresholds, args, int(args.random_state), name
        )
        fold_frames.append(fold_df)
        pred_frames.append(pred_df)
        selected_frames.append(selected_df)
    return (
        pd.concat(fold_frames, ignore_index=True) if fold_frames else pd.DataFrame(),
        pd.concat(pred_frames, ignore_index=True) if pred_frames else pd.DataFrame(),
        pd.concat(selected_frames, ignore_index=True) if selected_frames else pd.DataFrame(),
    )


def write_report(summary: pd.DataFrame, pred_runs: pd.DataFrame, args: argparse.Namespace, meta: dict[str, Any]) -> None:
    lines = [
        "# S6 1-second tuned validation",
        "",
        "CatBoost was tuned on the corrected 1-second full multimodal S6 candidate, using the same temporal-fold family as S6. The tuned settings were then reused for repeated temporal folds, LOSO, tighter LOSO cohorts, and selected-to-outside-S6 transfer.",
        "",
        "## Protocol Summary",
        "",
        summary.to_markdown(index=False),
        "",
        "## Pooled Prediction Metrics",
        "",
        pred_runs.to_markdown(index=False),
        "",
        "## Dataset",
        "",
        pd.DataFrame([meta]).to_markdown(index=False),
    ]
    (args.output_dir / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    df_all, meta = load_paired(args)
    selected = df_all[df_all["s6_selected"]].copy()
    pool = feature_cols(df_all)
    base_params, _, _ = load_best_params(args.base_best_params_json)
    params, thresholds, trials, tuning_fold, tuning_pred = tune_temporal(selected, pool, base_params, args)

    fold_frames = [tuning_fold]
    pred_frames = [tuning_pred]
    selected_frames: list[pd.DataFrame] = []
    for seed in parse_seeds(args.seeds):
        folds = make_temporal_folds(selected, args, seed)
        f, p, s = evaluate_folds(folds, pool, params, thresholds, args, seed, "temporal_tuned_repeated")
        fold_frames.append(f)
        pred_frames.append(p)
        selected_frames.append(s)
        print(f"temporal repeated seed {seed}: weighted F1={f['weighted_f1'].mean():.4f}", flush=True)

    loso_folds = make_loso_folds(selected, args, int(args.random_state))
    f, p, s = evaluate_folds(loso_folds, pool, params, thresholds, args, int(args.random_state), "loso_s6_all10")
    fold_frames.append(f)
    pred_frames.append(p)
    selected_frames.append(s)
    print(f"LOSO all10: weighted F1={f['weighted_f1'].mean():.4f}", flush=True)

    selected_manifest = pd.read_csv(args.selected_dogs_csv)
    selected_manifest["dog"] = selected_manifest["dog"].astype(str).str.strip()
    tighter_specs = {
        "loso_s6_drop_lumiere_saturno": [d for d in selected_manifest["dog"].tolist() if d not in {"Lumiere", "Saturno"}],
        "loso_s6_min10_each_class": selected_manifest[
            selected_manifest[["count_low", "count_moderate", "count_high"]].min(axis=1) >= 10
        ]["dog"].tolist(),
        "loso_s6_min70_total_min10_each": selected_manifest[
            (selected_manifest["count_total"] >= 70)
            & (selected_manifest[["count_low", "count_moderate", "count_high"]].min(axis=1) >= 10)
        ]["dog"].tolist(),
    }
    for name, dogs in tighter_specs.items():
        cdf = selected[selected["dog_name_label"].isin(set(dogs))].copy()
        if cdf["dog_name_label"].nunique() < 2:
            continue
        folds = make_loso_folds(cdf, args, int(args.random_state))
        f, p, s = evaluate_folds(folds, pool, params, thresholds, args, int(args.random_state), name)
        fold_frames.append(f)
        pred_frames.append(p)
        selected_frames.append(s)
        print(f"{name}: weighted F1={f['weighted_f1'].mean():.4f}", flush=True)

    f, p, s = evaluate_transfer(df_all, pool, params, thresholds, args)
    if not f.empty:
        fold_frames.append(f)
        pred_frames.append(p)
        selected_frames.append(s)
        print("transfer scenarios complete", flush=True)

    folds_all = pd.concat(fold_frames, ignore_index=True)
    preds_all = pd.concat(pred_frames, ignore_index=True)
    selected_all = pd.concat(selected_frames, ignore_index=True) if selected_frames else pd.DataFrame()
    summary = summarize_runs(folds_all)
    pred_runs = summarize_prediction_runs(preds_all)
    cm_rows: list[dict[str, Any]] = []
    for protocol, group in preds_all.groupby("protocol", sort=False):
        cm = confusion_matrix(group["y_true"], group["y_pred"], labels=LABELS)
        for i, true_label in enumerate(LABELS):
            total = int(cm[i, :].sum())
            for j, pred_label in enumerate(LABELS):
                cm_rows.append(
                    {
                        "protocol": protocol,
                        "true_label": true_label,
                        "predicted_label": pred_label,
                        "count": int(cm[i, j]),
                        "row_fraction": float(cm[i, j] / total) if total else np.nan,
                    }
                )
    pd.DataFrame(cm_rows).to_csv(args.output_dir / "pooled_confusions.csv", index=False)
    folds_all.to_csv(args.output_dir / "fold_metrics.csv", index=False)
    preds_all.to_csv(args.output_dir / "predictions.csv", index=False)
    selected_all.to_csv(args.output_dir / "selected_features_by_fold.csv", index=False)
    summary.to_csv(args.output_dir / "summary_by_protocol.csv", index=False)
    pred_runs.to_csv(args.output_dir / "pooled_prediction_metrics_by_run.csv", index=False)
    trials.to_csv(args.output_dir / "optuna_trials_1s.csv", index=False)
    config = {
        "args": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
        "dataset_meta": meta,
        "feature_pool_count": int(len(pool)),
        "tuned_params": params,
        "tuned_thresholds": {
            "thr_low": float(thresholds[0]),
            "thr_moderate": float(thresholds[1]),
            "thr_high": float(thresholds[2]),
        },
    }
    (args.output_dir / "run_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    write_report(summary, pred_runs, args, meta)
    print(summary.to_string(index=False), flush=True)
    print(f"Wrote outputs to {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()
