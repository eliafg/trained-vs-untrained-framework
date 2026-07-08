#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import os
import re
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import optuna
import pandas as pd
import torch
from sklearn.base import ClassifierMixin
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

INVALID_LABEL_TOKENS = {"", "nan", "none", "null", "na", "n/a"}


@dataclass
class TrialResult:
    task: str
    run: str
    dataset: str
    baseline_family: str
    baseline_metrics: dict[str, float]
    best_family: str
    best_params: dict[str, Any]
    optimized_metrics: dict[str, float]
    model_file: str
    study_name: str
    best_cv_macro_f1: float
    selected_feature_count: int
    rows_total: int
    rows_train: int
    rows_test: int
    window_seconds: float
    step_seconds: float


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Optuna optimization for activity and intensity models per modality")
    p.add_argument(
        "--prepared-root",
        type=Path,
        default=Path("analysis_outputs") / "prepared_model_inputs" / "stratified_3s" / "window_3s_step_1s",
    )
    p.add_argument(
        "--pt-manifest",
        type=Path,
        default=Path("analysis_outputs") / "best_models_pt_tsne" / "best_models_pt_tsne_manifest.csv",
    )
    p.add_argument(
        "--candidate-registry",
        type=Path,
        default=Path("analysis_outputs") / "candidate_models_activity_intensity" / "candidate_registry.csv",
    )
    p.add_argument("--candidate-top-k", type=int, default=3)
    p.add_argument(
        "--output-root",
        type=Path,
        default=Path("analysis_outputs") / "optuna_router_bundle",
    )
    p.add_argument("--run-name", type=str, default="window_3s_step_1s")
    p.add_argument("--label-col", type=str, default="activity_type")
    p.add_argument("--test-size", type=float, default=0.25)
    p.add_argument("--random-state", type=int, default=42)
    p.add_argument("--cv-folds", type=int, default=3)
    p.add_argument("--n-trials", type=int, default=20)
    p.add_argument("--timeout-seconds", type=int, default=1800)
    p.add_argument("--cpu-count", type=int, default=0, help="0=auto")
    p.add_argument("--skip-other-intensity", action="store_true", default=True)
    p.add_argument("--keep-other-intensity", dest="skip_other_intensity", action="store_false")
    return p.parse_args()


def parse_run_seconds(run_name: str) -> tuple[float, float]:
    m = re.match(r"window_(\d+)s_step_(\d+)s", run_name.strip())
    if not m:
        return (math.nan, math.nan)
    return (float(m.group(1)), float(m.group(2)))


def map_activity_to_intensity(label: str) -> str:
    s = str(label).strip().lower()
    if any(k in s for k in ("lying", "sitting", "standing")):
        return "low_activity"
    if any(k in s for k in ("walking", "exploring")):
        return "moderate_activity"
    if any(k in s for k in ("trot", "whirling")):
        return "high_activity"
    return "other"


def safe_split(x: pd.DataFrame, y: pd.Series, test_size: float, seed: int):
    labels = sorted(y.unique().tolist())
    n_cls = len(labels)
    min_frac = (n_cls / len(y)) + 1e-6
    fracs: list[float] = []
    for f in [test_size, max(test_size, min_frac + 0.01), 0.33, 0.4, 0.5]:
        if 0 < f < 1 and f not in fracs:
            fracs.append(f)
    last = None
    for f in fracs:
        for off in range(7):
            sp = StratifiedShuffleSplit(n_splits=1, test_size=f, random_state=seed + off)
            try:
                tr, te = next(sp.split(x, y))
            except ValueError:
                continue
            xtr, xte = x.iloc[tr], x.iloc[te]
            ytr, yte = y.iloc[tr], y.iloc[te]
            last = (xtr, xte, ytr, yte, f)
            if set(ytr.unique()) == set(labels) and set(yte.unique()) == set(labels):
                return last
    if last is None:
        raise RuntimeError("Unable to create stratified split")
    return last


def load_modality_data(prepared_root: Path, dataset: str, label_col: str) -> tuple[pd.DataFrame, pd.Series, list[str]]:
    matrix_csv = prepared_root / dataset / "model_input_matrix.csv"
    labels_csv = prepared_root / dataset / "model_input_labels.csv"
    if not matrix_csv.exists() or not labels_csv.exists():
        raise FileNotFoundError(f"Missing prepared files: {matrix_csv} / {labels_csv}")
    x = pd.read_csv(matrix_csv, low_memory=False)
    x = x.apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
    y = pd.read_csv(labels_csv, low_memory=False)[label_col].astype(str).str.strip()
    valid = ~y.str.lower().isin(INVALID_LABEL_TOKENS)
    x = x.loc[valid].copy()
    y = y.loc[valid].copy()
    # Drop all-NaN columns for numeric stability.
    x = x.loc[:, x.notna().any(axis=0)]
    return x, y, x.columns.tolist()


def make_pipe(est: ClassifierMixin, scaled: bool) -> Pipeline:
    steps: list[tuple[str, Any]] = [("imp", SimpleImputer(strategy="median"))]
    if scaled:
        steps.append(("sc", StandardScaler()))
    steps.append(("m", est))
    return Pipeline(steps)


def build_default_estimator(family: str, seed: int, n_jobs: int):
    if family == "ExtraTrees":
        return ExtraTreesClassifier(
            n_estimators=450,
            class_weight="balanced",
            random_state=seed,
            n_jobs=n_jobs,
        ), False
    if family == "RandomForest":
        return RandomForestClassifier(
            n_estimators=450,
            class_weight="balanced_subsample",
            random_state=seed,
            n_jobs=n_jobs,
        ), False
    if family == "HistGradientBoosting":
        return HistGradientBoostingClassifier(
            random_state=seed,
            max_iter=320,
            learning_rate=0.05,
        ), False
    if family == "LogisticRegression":
        return LogisticRegression(
            solver="saga",
            class_weight="balanced",
            max_iter=3000,
            n_jobs=n_jobs,
            random_state=seed,
        ), True
    if family == "KNeighbors":
        return KNeighborsClassifier(n_neighbors=11, weights="distance"), True
    if family == "CatBoost":
        from catboost import CatBoostClassifier
        return CatBoostClassifier(
            loss_function="MultiClass",
            auto_class_weights="Balanced",
            iterations=450,
            depth=6,
            learning_rate=0.05,
            random_seed=seed,
            verbose=False,
            allow_writing_files=False,
            thread_count=n_jobs,
        ), False
    raise ValueError(f"Unknown family: {family}")


def estimator_from_trial(
    trial: optuna.Trial,
    family: str,
    seed: int,
    n_jobs: int,
):
    def tn(param: str) -> str:
        return f"{family}__{param}"

    if family == "ExtraTrees":
        max_depth_opt = trial.suggest_categorical(tn("max_depth_opt"), ["none", "int"])
        max_depth = None if max_depth_opt == "none" else trial.suggest_int(tn("max_depth"), 4, 40)
        max_features_opt = trial.suggest_categorical(tn("max_features"), ["sqrt", "log2", "none", "0.3", "0.5", "0.8"])
        max_features = None if max_features_opt == "none" else (float(max_features_opt) if max_features_opt.startswith("0.") else max_features_opt)
        class_weight = trial.suggest_categorical(tn("class_weight"), ["balanced", "none"])
        est = ExtraTreesClassifier(
            n_estimators=trial.suggest_int(tn("n_estimators"), 200, 900),
            max_depth=max_depth,
            min_samples_split=trial.suggest_int(tn("min_samples_split"), 2, 20),
            min_samples_leaf=trial.suggest_int(tn("min_samples_leaf"), 1, 10),
            max_features=max_features,
            class_weight=None if class_weight == "none" else class_weight,
            random_state=seed,
            n_jobs=n_jobs,
        )
        return est, False
    if family == "RandomForest":
        max_depth_opt = trial.suggest_categorical(tn("max_depth_opt"), ["none", "int"])
        max_depth = None if max_depth_opt == "none" else trial.suggest_int(tn("max_depth"), 4, 40)
        max_features_opt = trial.suggest_categorical(tn("max_features"), ["sqrt", "log2", "none", "0.3", "0.5", "0.8"])
        max_features = None if max_features_opt == "none" else (float(max_features_opt) if max_features_opt.startswith("0.") else max_features_opt)
        class_weight = trial.suggest_categorical(tn("class_weight"), ["balanced", "balanced_subsample", "none"])
        est = RandomForestClassifier(
            n_estimators=trial.suggest_int(tn("n_estimators"), 200, 900),
            max_depth=max_depth,
            min_samples_split=trial.suggest_int(tn("min_samples_split"), 2, 20),
            min_samples_leaf=trial.suggest_int(tn("min_samples_leaf"), 1, 10),
            max_features=max_features,
            class_weight=None if class_weight == "none" else class_weight,
            random_state=seed,
            n_jobs=n_jobs,
        )
        return est, False
    if family == "HistGradientBoosting":
        max_depth_opt = trial.suggest_categorical(tn("max_depth_opt"), ["none", "int"])
        max_depth = None if max_depth_opt == "none" else trial.suggest_int(tn("max_depth"), 3, 20)
        est = HistGradientBoostingClassifier(
            random_state=seed,
            learning_rate=trial.suggest_float(tn("learning_rate"), 0.01, 0.25, log=True),
            max_iter=trial.suggest_int(tn("max_iter"), 120, 700),
            max_depth=max_depth,
            min_samples_leaf=trial.suggest_int(tn("min_samples_leaf"), 10, 80),
            l2_regularization=trial.suggest_float(tn("l2_regularization"), 1e-6, 10.0, log=True),
            max_leaf_nodes=trial.suggest_int(tn("max_leaf_nodes"), 15, 255),
        )
        return est, False
    if family == "LogisticRegression":
        class_weight = trial.suggest_categorical(tn("class_weight"), ["balanced", "none"])
        penalty = trial.suggest_categorical(tn("penalty"), ["l1", "l2"])
        est = LogisticRegression(
            solver="saga",
            penalty=penalty,
            C=trial.suggest_float(tn("C"), 1e-3, 50.0, log=True),
            class_weight=None if class_weight == "none" else class_weight,
            max_iter=4000,
            n_jobs=n_jobs,
            random_state=seed,
        )
        return est, True
    if family == "KNeighbors":
        n_neighbors = trial.suggest_int(tn("n_neighbors"), 3, 35, step=2)
        est = KNeighborsClassifier(
            n_neighbors=n_neighbors,
            weights=trial.suggest_categorical(tn("weights"), ["uniform", "distance"]),
            p=trial.suggest_categorical(tn("p"), [1, 2]),
        )
        return est, True
    if family == "CatBoost":
        from catboost import CatBoostClassifier
        cw = trial.suggest_categorical(tn("auto_class_weights"), ["Balanced", "none"])
        est = CatBoostClassifier(
            loss_function="MultiClass",
            auto_class_weights=None if cw == "none" else cw,
            iterations=trial.suggest_int(tn("iterations"), 200, 900),
            depth=trial.suggest_int(tn("depth"), 4, 10),
            learning_rate=trial.suggest_float(tn("learning_rate"), 0.01, 0.3, log=True),
            l2_leaf_reg=trial.suggest_float(tn("l2_leaf_reg"), 1.0, 15.0),
            random_strength=trial.suggest_float(tn("random_strength"), 0.0, 5.0),
            random_seed=seed,
            verbose=False,
            allow_writing_files=False,
            thread_count=n_jobs,
        )
        return est, False
    raise ValueError(f"Unknown family: {family}")


def metric_pack(y_true: pd.Series, y_pred: np.ndarray) -> dict[str, float]:
    acc = float(accuracy_score(y_true, y_pred))
    mp, mr, mf1, _ = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)
    _, _, wf1, _ = precision_recall_fscore_support(y_true, y_pred, average="weighted", zero_division=0)
    return {
        "accuracy": acc,
        "macro_precision": float(mp),
        "macro_recall": float(mr),
        "macro_f1": float(mf1),
        "weighted_f1": float(wf1),
    }


def choose_baseline_family(pt_manifest: pd.DataFrame, dataset: str) -> str:
    f = pt_manifest.loc[
        (pt_manifest["methodology"] == "stratified_3s")
        & (pt_manifest["run"] == "window_3s_step_1s")
        & (pt_manifest["dataset"] == dataset)
    ].copy()
    if f.empty:
        fallback = {
            "inertial_features": "ExtraTrees",
            "multimodal_features": "HistGradientBoosting",
            "physiological_features": "HistGradientBoosting",
        }
        return fallback.get(dataset, "ExtraTrees")
    return str(f.iloc[0]["model"])


def pick_families_and_baseline(
    candidate_registry: pd.DataFrame,
    task: str,
    dataset: str,
    top_k: int,
    fallback_families: list[str],
    fallback_baseline: str,
) -> tuple[list[str], str]:
    if candidate_registry.empty:
        baseline = fallback_baseline if fallback_baseline in fallback_families else fallback_families[0]
        return fallback_families, baseline

    req = {"task", "dataset", "family"}
    if not req.issubset(set(candidate_registry.columns)):
        baseline = fallback_baseline if fallback_baseline in fallback_families else fallback_families[0]
        return fallback_families, baseline

    sub = candidate_registry.loc[
        (candidate_registry["task"] == task) & (candidate_registry["dataset"] == dataset)
    ].copy()
    if sub.empty:
        baseline = fallback_baseline if fallback_baseline in fallback_families else fallback_families[0]
        return fallback_families, baseline

    if "candidate_rank" in sub.columns:
        sub["candidate_rank"] = pd.to_numeric(sub["candidate_rank"], errors="coerce")
        sub = sub.sort_values(["candidate_rank"], ascending=[True])
    elif "macro_f1" in sub.columns:
        sub["macro_f1"] = pd.to_numeric(sub["macro_f1"], errors="coerce")
        sub = sub.sort_values(["macro_f1"], ascending=[False])

    fams: list[str] = []
    for fam in sub["family"].astype(str).tolist():
        if fam in fallback_families and fam not in fams:
            fams.append(fam)
        if len(fams) >= max(1, int(top_k)):
            break
    if not fams:
        baseline = fallback_baseline if fallback_baseline in fallback_families else fallback_families[0]
        return fallback_families, baseline

    baseline = fams[0]
    return fams, baseline


def main() -> None:
    a = parse_args()
    a.output_root.mkdir(parents=True, exist_ok=True)
    studies_dir = a.output_root / "optuna_studies"
    models_dir = a.output_root / "models"
    reports_dir = a.output_root / "reports"
    for d in (studies_dir, models_dir, reports_dir):
        d.mkdir(parents=True, exist_ok=True)

    cpu_count = a.cpu_count if a.cpu_count > 0 else (os.cpu_count() or 8)
    os.environ["LOKY_MAX_CPU_COUNT"] = str(cpu_count)
    window_seconds, step_seconds = parse_run_seconds(a.run_name)

    pt_manifest = pd.read_csv(a.pt_manifest) if a.pt_manifest.exists() else pd.DataFrame()
    candidate_registry = pd.read_csv(a.candidate_registry) if a.candidate_registry.exists() else pd.DataFrame()
    has_catboost = True
    try:
        import catboost  # noqa: F401
    except Exception:
        has_catboost = False

    modality_datasets = ["inertial_features", "multimodal_features", "physiological_features"]
    task_defs = ["activity", "intensity"]
    results: list[TrialResult] = []
    registry_rows: list[dict[str, Any]] = []
    comparison_rows: list[dict[str, Any]] = []

    families_per_modality = {
        "inertial_features": ["ExtraTrees", "RandomForest", "HistGradientBoosting", "CatBoost"],
        "multimodal_features": ["HistGradientBoosting", "ExtraTrees", "RandomForest", "CatBoost"],
        "physiological_features": ["HistGradientBoosting", "ExtraTrees", "RandomForest", "LogisticRegression", "KNeighbors", "CatBoost"],
    }
    if not has_catboost:
        for k in families_per_modality:
            families_per_modality[k] = [f for f in families_per_modality[k] if f != "CatBoost"]

    storage = f"sqlite:///{(studies_dir / 'optuna_studies.sqlite3').as_posix()}"

    for dataset in modality_datasets:
        x, y_activity, selected_features = load_modality_data(
            prepared_root=a.prepared_root,
            dataset=dataset,
            label_col=a.label_col,
        )
        y_intensity = y_activity.map(map_activity_to_intensity)
        if a.skip_other_intensity:
            keep_i = y_intensity != "other"
        else:
            keep_i = pd.Series(True, index=y_intensity.index)

        task_y_map: dict[str, pd.Series] = {
            "activity": y_activity.copy(),
            "intensity": y_intensity.loc[keep_i].copy(),
        }
        task_x_map: dict[str, pd.DataFrame] = {
            "activity": x.copy(),
            "intensity": x.loc[keep_i].copy(),
        }

        for task in task_defs:
            xt = task_x_map[task].copy()
            yt = task_y_map[task].astype(str).copy()
            if len(yt.unique()) < 2:
                continue

            fallback_baseline = (
                choose_baseline_family(pt_manifest=pt_manifest, dataset=dataset)
                if task == "activity"
                else families_per_modality[dataset][0]
            )
            families, baseline_family = pick_families_and_baseline(
                candidate_registry=candidate_registry,
                task=task,
                dataset=dataset,
                top_k=a.candidate_top_k,
                fallback_families=families_per_modality[dataset],
                fallback_baseline=fallback_baseline,
            )

            x_train, x_test, y_train, y_test, used_test = safe_split(
                xt, yt, test_size=a.test_size, seed=a.random_state
            )
            cv = StratifiedKFold(n_splits=a.cv_folds, shuffle=True, random_state=a.random_state)

            # Baseline fit/eval
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                est_base, scaled_base = build_default_estimator(
                    family=baseline_family, seed=a.random_state, n_jobs=cpu_count
                )
                pipe_base = make_pipe(est_base, scaled=scaled_base)
                pipe_base.fit(x_train, y_train)
                pred_base = pipe_base.predict(x_test)
            baseline_metrics = metric_pack(y_test, np.asarray(pred_base))

            study_name = f"{task}__{a.run_name}__{dataset}__candtop{int(a.candidate_top_k)}"

            def objective(trial: optuna.Trial) -> float:
                family = trial.suggest_categorical("family", families)
                scores: list[float] = []
                fold_id = 0
                for tr_idx, va_idx in cv.split(x_train, y_train):
                    xtr = x_train.iloc[tr_idx]
                    xva = x_train.iloc[va_idx]
                    ytr = y_train.iloc[tr_idx]
                    yva = y_train.iloc[va_idx]
                    est, scaled = estimator_from_trial(
                        trial=trial,
                        family=family,
                        seed=a.random_state + trial.number + fold_id,
                        n_jobs=cpu_count,
                    )
                    pipe = make_pipe(est, scaled=scaled)
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        pipe.fit(xtr, ytr)
                        pva = pipe.predict(xva)
                    s = float(f1_score(yva, pva, average="macro", zero_division=0))
                    scores.append(s)
                    trial.report(np.mean(scores), step=fold_id)
                    if trial.should_prune():
                        raise optuna.TrialPruned()
                    fold_id += 1
                return float(np.mean(scores))

            sampler = optuna.samplers.TPESampler(
                seed=a.random_state,
                multivariate=False,
                warn_independent_sampling=False,
            )
            pruner = optuna.pruners.MedianPruner(n_warmup_steps=1)
            study = optuna.create_study(
                direction="maximize",
                study_name=study_name,
                sampler=sampler,
                pruner=pruner,
                storage=storage,
                load_if_exists=True,
            )
            study.optimize(
                objective,
                n_trials=a.n_trials,
                timeout=a.timeout_seconds,
                gc_after_trial=True,
                show_progress_bar=False,
                catch=(Exception,),
            )
            best_trial = study.best_trial
            best_family = str(best_trial.params.get("family", families[0]))

            # Fit optimized best and evaluate.
            opt_fixed = optuna.trial.FixedTrial(best_trial.params)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                est_best, scaled_best = estimator_from_trial(
                    trial=opt_fixed,
                    family=best_family,
                    seed=a.random_state,
                    n_jobs=cpu_count,
                )
                pipe_best = make_pipe(est_best, scaled=scaled_best)
                pipe_best.fit(x_train, y_train)
                pred_best = pipe_best.predict(x_test)
            best_metrics = metric_pack(y_test, np.asarray(pred_best))

            model_file = models_dir / f"{task}__{a.run_name}__{dataset}__{best_family}.pt"
            payload = {
                "pipeline": pipe_best,
                "task": task,
                "run": a.run_name,
                "dataset": dataset,
                "model": best_family,
                "label_col": a.label_col if task == "activity" else "intensity_group",
                "selected_features": selected_features,
                "classes": sorted(yt.unique().tolist()),
                "best_params": best_trial.params,
                "baseline_family": baseline_family,
                "baseline_metrics": baseline_metrics,
                "optimized_metrics": best_metrics,
                "best_cv_macro_f1": float(best_trial.value),
                "test_size_used": float(used_test),
            }
            torch.save(payload, model_file)

            trials_df = study.trials_dataframe(attrs=("number", "value", "state", "params", "user_attrs"))
            trials_df.to_csv(reports_dir / f"study_trials__{study_name}.csv", index=False)

            result = TrialResult(
                task=task,
                run=a.run_name,
                dataset=dataset,
                baseline_family=baseline_family,
                baseline_metrics=baseline_metrics,
                best_family=best_family,
                best_params=best_trial.params,
                optimized_metrics=best_metrics,
                model_file=str(model_file),
                study_name=study_name,
                best_cv_macro_f1=float(best_trial.value),
                selected_feature_count=int(len(selected_features)),
                rows_total=int(len(yt)),
                rows_train=int(len(y_train)),
                rows_test=int(len(y_test)),
                window_seconds=float(window_seconds),
                step_seconds=float(step_seconds),
            )
            results.append(result)

            comparison_rows.append(
                {
                    "task": task,
                    "run": a.run_name,
                    "dataset": dataset,
                    "baseline_family": baseline_family,
                    "optimized_family": best_family,
                    "baseline_macro_f1": baseline_metrics["macro_f1"],
                    "optimized_macro_f1": best_metrics["macro_f1"],
                    "delta_macro_f1": best_metrics["macro_f1"] - baseline_metrics["macro_f1"],
                    "baseline_weighted_f1": baseline_metrics["weighted_f1"],
                    "optimized_weighted_f1": best_metrics["weighted_f1"],
                    "delta_weighted_f1": best_metrics["weighted_f1"] - baseline_metrics["weighted_f1"],
                    "baseline_accuracy": baseline_metrics["accuracy"],
                    "optimized_accuracy": best_metrics["accuracy"],
                    "delta_accuracy": best_metrics["accuracy"] - baseline_metrics["accuracy"],
                    "best_cv_macro_f1": float(best_trial.value),
                    "model_file": str(model_file),
                }
            )

            registry_rows.append(
                {
                    "task": task,
                    "run": a.run_name,
                    "dataset": dataset,
                    "window_seconds": float(window_seconds),
                    "step_seconds": float(step_seconds),
                    "family": best_family,
                    "macro_f1": best_metrics["macro_f1"],
                    "weighted_f1": best_metrics["weighted_f1"],
                    "accuracy": best_metrics["accuracy"],
                    "best_cv_macro_f1": float(best_trial.value),
                    "selected_feature_count": int(len(selected_features)),
                    "pt_file": str(model_file),
                }
            )

    comp_df = pd.DataFrame(comparison_rows).sort_values(["task", "dataset"]).reset_index(drop=True)
    comp_df.to_csv(reports_dir / "before_after_optuna_comparison.csv", index=False)

    reg_df = pd.DataFrame(registry_rows).sort_values(["task", "macro_f1"], ascending=[True, False]).reset_index(drop=True)
    reg_df.to_csv(a.output_root / "model_registry.csv", index=False)

    summary_rows = []
    for r in results:
        summary_rows.append(
            {
                "task": r.task,
                "run": r.run,
                "dataset": r.dataset,
                "baseline_family": r.baseline_family,
                "baseline_macro_f1": r.baseline_metrics["macro_f1"],
                "optimized_family": r.best_family,
                "optimized_macro_f1": r.optimized_metrics["macro_f1"],
                "delta_macro_f1": r.optimized_metrics["macro_f1"] - r.baseline_metrics["macro_f1"],
                "study_name": r.study_name,
                "best_cv_macro_f1": r.best_cv_macro_f1,
                "model_file": r.model_file,
            }
        )
    pd.DataFrame(summary_rows).to_csv(reports_dir / "optuna_optimization_summary.csv", index=False)

    metadata = {
        "prepared_root": str(a.prepared_root),
        "run_name": a.run_name,
        "label_col": a.label_col,
        "test_size": a.test_size,
        "random_state": a.random_state,
        "cv_folds": a.cv_folds,
        "n_trials": a.n_trials,
        "timeout_seconds": a.timeout_seconds,
        "cpu_count": cpu_count,
        "skip_other_intensity": bool(a.skip_other_intensity),
        "models_saved": len(results),
        "registry_rows": len(registry_rows),
    }
    with (a.output_root / "optuna_bundle_metadata.json").open("w", encoding="utf-8") as h:
        json.dump(metadata, h, indent=2)

    print(f"Saved optimized models and reports to: {a.output_root}")


if __name__ == "__main__":
    main()
