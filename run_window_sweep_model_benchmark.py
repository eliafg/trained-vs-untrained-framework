#!/usr/bin/env python3
from __future__ import annotations
import argparse, json, math, time, warnings
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Callable, Optional, Sequence
import numpy as np
import pandas as pd
from sklearn.base import ClassifierMixin
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis, QuadraticDiscriminantAnalysis
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import AdaBoostClassifier, BaggingClassifier, ExtraTreesClassifier, GradientBoostingClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.feature_selection import SelectKBest, VarianceThreshold, f_classif, mutual_info_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, PassiveAggressiveClassifier, Perceptron, RidgeClassifier, SGDClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from sklearn.model_selection import LeaveOneGroupOut, StratifiedGroupKFold, StratifiedShuffleSplit
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier, NearestCentroid
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC, SVC
from sklearn.tree import DecisionTreeClassifier

METRICS = ("accuracy", "precision", "recall", "f1", "support")

@dataclass
class ModelSpec:
    name: str
    build: Callable[[int, int, int], ClassifierMixin]
    scaled: bool
    min_samples: int = 20
    min_class_count: int = 2
    max_samples: Optional[int] = None
    max_features: Optional[int] = None
    available: bool = True
    unavailable_reason: str = ""

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Benchmark sklearn + CatBoost on window-sweep feature sets")
    p.add_argument("--sweep-root", type=Path, default=Path("analysis_outputs") / "window_sweep_runs")
    p.add_argument("--output-root", type=Path, default=Path("analysis_outputs") / "window_sweep_model_benchmarks")
    p.add_argument("--run-glob", type=str, default="window_*_step_*")
    p.add_argument("--label-col", type=str, default="activity_type")
    p.add_argument(
        "--split-strategy",
        type=str,
        default="stratified_holdout",
        choices=["stratified_holdout", "stratified_group_kfold", "leave_one_dog_out"],
    )
    p.add_argument("--group-col", type=str, default="dog_name_label")
    p.add_argument("--group-col-fallback", type=str, default="dog_folder")
    p.add_argument("--dog-col", type=str, default="dog_name_label")
    p.add_argument("--dog-col-fallback", type=str, default="dog_folder")
    p.add_argument("--group-n-splits", type=int, default=5)
    p.add_argument(
        "--logo-require-test-label",
        type=str,
        default="",
        help=(
            "For leave_one_dog_out only: require this label to be present in the held-out fold test set "
            "(comma-separated for multiple labels). Folds missing required labels are skipped."
        ),
    )
    p.add_argument("--test-size", type=float, default=0.25)
    p.add_argument("--min-class-support", type=int, default=2)
    p.add_argument("--max-rows", type=int, default=0)
    p.add_argument("--random-state", type=int, default=42)
    p.add_argument("--catboost-iterations", type=int, default=450)
    p.add_argument("--models", type=str, default="")
    p.add_argument("--feature-selection", type=str, default="none", choices=["none", "f_classif", "mutual_info"])
    p.add_argument("--fs-fraction", type=float, default=0.2)
    p.add_argument("--fs-min-features", type=int, default=40)
    p.add_argument("--fs-max-features", type=int, default=600)
    p.add_argument("--train-augmentation", type=str, default="none", choices=["none", "feature_aug"])
    p.add_argument("--augment-noise-scale", type=float, default=0.01)
    p.add_argument(
        "--per-dog-robust-normalize",
        action="store_true",
        help=(
            "Apply fold-safe per-dog robust normalization (median/IQR) on features, "
            "computed separately within each split partition."
        ),
    )
    p.add_argument("--class-weight-mode", type=str, default="balanced", choices=["balanced", "none"])
    p.add_argument(
        "--ignore-model-min-class-check",
        action="store_true",
        help="If set, do not skip models when any training fold has class count < model min_class_count.",
    )
    p.add_argument("--log-file", type=str, default="execution_log.txt")
    p.add_argument("--include-overall-table", action="store_true")
    p.add_argument("--skip-excel", action="store_true")
    return p.parse_args()

def discover_runs(root: Path, run_glob: str) -> list[Path]:
    if any(root.glob("*_features.csv")):
        return [root]
    return sorted([d for d in root.glob(run_glob) if d.is_dir()])

def map_eda_to_runs(run_dir: Path) -> Path:
    if any(run_dir.glob("*_features.csv")):
        return run_dir
    parts = list(run_dir.parts)
    for i, part in enumerate(parts):
        if part == "window_sweep_eda":
            parts[i] = "window_sweep_runs"
            cand = Path(*parts)
            if cand.exists() and any(cand.glob("*_features.csv")):
                return cand
            break
    return run_dir

def choose_feature_cols(df: pd.DataFrame, dataset: str) -> list[str]:
    pref = {
        "inertial_features": ("imu_",),
        "physiological_features": ("physio_",),
        "visual_features": ("visual_",),
        "inertial_visual_features": ("imu_", "visual_"),
        "physiological_visual_features": ("physio_", "visual_"),
        "sensors_features": ("imu_", "physio_"),
        "multimodal_features": ("imu_", "physio_", "visual_"),
    }.get(dataset, tuple())
    if pref:
        cols = [c for c in df.columns if any(c.startswith(p) for p in pref)]
        if cols:
            return cols
    meta = {
        "video_id",
        "dog_name_label",
        "dog_folder",
        "group",
        "activity_id",
        "activity_type",
        "activity_level",
        "trial_activity",
        "trial_path",
        "window_start_sec",
        "window_end_sec",
        "window_length_sec",
    }
    nums = df.select_dtypes(include=[np.number]).columns.tolist()
    return [c for c in nums if c not in meta]


def drop_global_constant_columns(x: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """
    Drop globally constant (or all-NaN) columns before any split/FS.
    This reduces noise and avoids unstable univariate FS scores.
    """
    if x.empty:
        return x, []
    nunique = x.nunique(dropna=True)
    keep = nunique[nunique > 1].index.tolist()
    dropped = [c for c in x.columns if c not in keep]
    if not keep:
        return x.iloc[:, :0].copy(), dropped
    return x.loc[:, keep].copy(), dropped

def strat_sample(x: pd.DataFrame, y: pd.Series, max_rows: int, seed: int):
    if max_rows <= 0 or len(x) <= max_rows:
        return x, y
    parts = []
    g = pd.DataFrame({"y": y}, index=y.index)
    for _, idx in g.groupby("y").groups.items():
        p = x.loc[list(idx)]
        n = max(1, int(round((len(p) / len(x)) * max_rows)))
        parts.append(p.sample(n=min(n, len(p)), random_state=seed))
    out = pd.concat(parts, axis=0)
    if len(out) > max_rows:
        out = out.sample(n=max_rows, random_state=seed)
    return out, y.loc[out.index]

def safe_split(x: pd.DataFrame, y: pd.Series, test_size: float, seed: int):
    labels = sorted(y.unique().tolist())
    n_cls = len(labels)
    min_frac = (n_cls / len(y)) + 1e-6
    fracs = []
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

def resolve_group_column(df: pd.DataFrame, primary: str, fallback: str) -> Optional[str]:
    if primary in df.columns:
        return primary
    if fallback and fallback in df.columns:
        return fallback
    return None


def robust_normalize_by_group(
    x: pd.DataFrame,
    groups: Optional[pd.Series],
    eps: float = 1e-9,
) -> pd.DataFrame:
    """
    Split-local robust normalization by group:
      x' = (x - median_group) / IQR_group
    IQR values near zero are replaced by 1.0 to avoid blow-ups.
    """
    if x.empty or groups is None:
        return x
    g = groups.reindex(x.index).astype(str)
    out = x.copy()
    for gv, idx in g.groupby(g).groups.items():
        block = x.loc[idx]
        med = block.median(axis=0, numeric_only=True)
        q1 = block.quantile(0.25, axis=0, numeric_only=True)
        q3 = block.quantile(0.75, axis=0, numeric_only=True)
        iqr = (q3 - q1)
        iqr = iqr.where(iqr.abs() > eps, np.nan).fillna(1.0)
        out.loc[idx, :] = (block - med) / iqr
    return out

def prepare_train_test_with_fs(
    xtr: pd.DataFrame,
    xte: pd.DataFrame,
    ytr: pd.Series,
    dog_train: Optional[pd.Series],
    dog_test: Optional[pd.Series],
    per_dog_robust_normalize: bool,
    feature_selection_mode: str,
    fs_fraction: float,
    fs_min_features: int,
    fs_max_features: int,
    seed: int,
):
    keep_train_cols = xtr.notna().any(axis=0)
    xtr = xtr.loc[:, keep_train_cols]
    xte = xte.loc[:, keep_train_cols]

    if per_dog_robust_normalize:
        xtr = robust_normalize_by_group(xtr, dog_train)
        xte = robust_normalize_by_group(xte, dog_test)

    nf_raw = xtr.shape[1]

    xtr_use, xte_use = xtr, xte
    fs_applied = False
    fs_target_k = nf_raw
    fs_selected_k = nf_raw
    fs_reason = "disabled"
    if feature_selection_mode != "none":
        fs_target_k = choose_fs_k(
            n_features=nf_raw,
            fs_fraction=fs_fraction,
            fs_min_features=fs_min_features,
            fs_max_features=fs_max_features,
        )
        if fs_target_k < nf_raw:
            fs_selector = build_selector(feature_selection_mode, fs_target_k, seed)
            fs_imputer = SimpleImputer(strategy="median")
            xtr_imp = pd.DataFrame(
                fs_imputer.fit_transform(xtr),
                index=xtr.index,
                columns=xtr.columns,
            )
            xte_imp = pd.DataFrame(
                fs_imputer.transform(xte),
                index=xte.index,
                columns=xte.columns,
            )
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                fs_selector.fit(xtr_imp, ytr)
            support = fs_selector.get_support()
            cols = xtr_imp.columns[support].tolist()
            if cols:
                xtr_use = xtr_imp[cols]
                xte_use = xte_imp[cols]
                fs_applied = True
                fs_selected_k = len(cols)
                fs_reason = f"selected_top_{len(cols)}"
            else:
                xtr_use = xtr_imp
                xte_use = xte_imp
                fs_reason = "selector_returned_empty_support"
        else:
            fs_reason = "target_k_not_smaller_than_feature_count"
    return {
        "x_train": xtr_use,
        "x_test": xte_use,
        "n_features_raw": int(nf_raw),
        "n_features": int(xtr_use.shape[1]),
        "fs_applied": bool(fs_applied),
        "fs_target_k": int(fs_target_k),
        "fs_selected_k": int(fs_selected_k),
        "fs_reason": fs_reason,
    }

def make_pipe(est: ClassifierMixin, scaled: bool) -> Pipeline:
    steps = [("imp", SimpleImputer(strategy="median")), ("var", VarianceThreshold(0.0))]
    if scaled:
        steps.append(("sc", StandardScaler()))
    steps.append(("m", est))
    return Pipeline(steps)

def choose_fs_k(n_features: int, fs_fraction: float, fs_min_features: int, fs_max_features: int) -> int:
    if n_features <= 1:
        return n_features
    k = int(round(n_features * fs_fraction))
    k = max(fs_min_features, k)
    k = min(fs_max_features, k)
    return max(1, min(n_features, k))

def build_selector(mode: str, k: int, seed: int):
    if mode == "none":
        return None
    if mode == "f_classif":
        return SelectKBest(score_func=f_classif, k=k)
    if mode == "mutual_info":
        def _mi_score(x_arr, y_arr):
            return mutual_info_classif(x_arr, y_arr, random_state=seed)
        return SelectKBest(score_func=_mi_score, k=k)
    raise ValueError(f"Unsupported feature selection mode: {mode}")


def augment_feature_space_train(
    x_train: pd.DataFrame,
    y_train: pd.Series,
    seed: int,
    noise_scale: float,
):
    """
    Simple train-only feature-space augmentation.

    Upsamples minority classes to the max class count with bootstrap + Gaussian noise.
    """
    if x_train.empty or y_train.empty:
        return x_train, y_train
    x = x_train.copy()
    y = y_train.reset_index(drop=True).astype(str)
    x = x.reset_index(drop=True)

    x = x.replace([np.inf, -np.inf], np.nan)
    med = x.median(axis=0, numeric_only=True)
    x = x.fillna(med).fillna(0.0)

    cnt = y.value_counts()
    if cnt.empty or len(cnt) < 2:
        return x, y
    target = int(cnt.max())
    if target <= 1:
        return x, y

    rng = np.random.default_rng(seed)
    std_vec = x.std(axis=0, numeric_only=True).to_numpy(dtype=float)
    std_vec = np.where(np.isfinite(std_vec), std_vec, 0.0)
    std_vec = np.where(std_vec > 0, std_vec, 1e-9)

    x_parts = [x]
    y_parts = [y]
    y_np = y.to_numpy()
    for lbl, n_lbl in cnt.items():
        need = target - int(n_lbl)
        if need <= 0:
            continue
        idx = np.where(y_np == lbl)[0]
        if idx.size == 0:
            continue
        pick = rng.choice(idx, size=need, replace=True)
        arr = x.iloc[pick].to_numpy(dtype=float, copy=True)
        noise = rng.normal(loc=0.0, scale=float(noise_scale), size=arr.shape) * std_vec
        arr = arr + noise
        x_parts.append(pd.DataFrame(arr, columns=x.columns))
        y_parts.append(pd.Series([lbl] * need, dtype=object))

    x_aug = pd.concat(x_parts, axis=0, ignore_index=True)
    y_aug = pd.concat(y_parts, axis=0, ignore_index=True)
    return x_aug, y_aug

def _resolve_class_weight(class_weight_mode: str, subsample: bool = False):
    if class_weight_mode == "balanced":
        return "balanced_subsample" if subsample else "balanced"
    return None


def build_adaboost(seed: int, class_weight_mode: str):
    base = DecisionTreeClassifier(
        max_depth=2,
        class_weight=_resolve_class_weight(class_weight_mode),
        random_state=seed,
    )
    pars = AdaBoostClassifier().get_params(); kw = {"n_estimators": 250, "learning_rate": 0.6, "random_state": seed}
    if "estimator" in pars: kw["estimator"] = base
    else: kw["base_estimator"] = base
    return AdaBoostClassifier(**kw)

def build_bagging(seed: int, class_weight_mode: str):
    base = DecisionTreeClassifier(class_weight=_resolve_class_weight(class_weight_mode), random_state=seed)
    pars = BaggingClassifier().get_params(); kw = {"n_estimators": 250, "random_state": seed, "n_jobs": -1}
    if "estimator" in pars: kw["estimator"] = base
    else: kw["base_estimator"] = base
    return BaggingClassifier(**kw)
def build_specs(seed: int, cat_iter: int, class_weight_mode: str) -> list[ModelSpec]:
    def knn(_s: int, n: int, _c: int):
        k = int(max(3, min(25, round(math.sqrt(max(4, n))))))
        if k % 2 == 0: k += 1
        if k >= n: k = max(1, n - 1)
        return KNeighborsClassifier(n_neighbors=k, weights="distance")
    specs = [
        ModelSpec("DummyMostFrequent", lambda s, n, c: DummyClassifier(strategy="most_frequent"), False, min_samples=2, min_class_count=1),
        ModelSpec("DummyStratified", lambda s, n, c: DummyClassifier(strategy="stratified", random_state=s), False, min_samples=2, min_class_count=1),
        ModelSpec("RidgeClassifier", lambda s, n, c: RidgeClassifier(class_weight=_resolve_class_weight(class_weight_mode)), True),
        ModelSpec("LogisticRegression", lambda s, n, c: LogisticRegression(solver="saga", class_weight=_resolve_class_weight(class_weight_mode), max_iter=2500, n_jobs=-1, random_state=s), True),
        ModelSpec("SGDLogLoss", lambda s, n, c: SGDClassifier(loss="log_loss", class_weight=_resolve_class_weight(class_weight_mode), alpha=1e-4, max_iter=3000, random_state=s), True),
        ModelSpec("PassiveAggressive", lambda s, n, c: PassiveAggressiveClassifier(class_weight=_resolve_class_weight(class_weight_mode), max_iter=3000, random_state=s), True),
        ModelSpec("Perceptron", lambda s, n, c: Perceptron(class_weight=_resolve_class_weight(class_weight_mode), max_iter=3000, random_state=s), True),
        ModelSpec("LinearSVC", lambda s, n, c: LinearSVC(class_weight=_resolve_class_weight(class_weight_mode), dual="auto", max_iter=8000, random_state=s), True),
        ModelSpec("RBFSVC", lambda s, n, c: SVC(kernel="rbf", class_weight=_resolve_class_weight(class_weight_mode), C=3.0, gamma="scale"), True, max_samples=6000, max_features=3500),
        ModelSpec("KNeighbors", knn, True, max_features=5000),
        ModelSpec("NearestCentroid", lambda s, n, c: NearestCentroid(), True),
        ModelSpec("GaussianNB", lambda s, n, c: GaussianNB(), False),
        ModelSpec("LDA", lambda s, n, c: LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto"), True),
        ModelSpec("QDA", lambda s, n, c: QuadraticDiscriminantAnalysis(reg_param=0.15), True, min_class_count=3, max_features=1200),
        ModelSpec("DecisionTree", lambda s, n, c: DecisionTreeClassifier(class_weight=_resolve_class_weight(class_weight_mode), random_state=s), False),
        ModelSpec("RandomForest", lambda s, n, c: RandomForestClassifier(n_estimators=450, class_weight=_resolve_class_weight(class_weight_mode, subsample=True), random_state=s, n_jobs=-1), False),
        ModelSpec("ExtraTrees", lambda s, n, c: ExtraTreesClassifier(n_estimators=450, class_weight=_resolve_class_weight(class_weight_mode), random_state=s, n_jobs=-1), False),
        ModelSpec("AdaBoost", lambda s, n, c: build_adaboost(s, class_weight_mode), False, max_features=5000),
        ModelSpec("GradientBoosting", lambda s, n, c: GradientBoostingClassifier(random_state=s), False, max_features=5000),
        ModelSpec("HistGradientBoosting", lambda s, n, c: HistGradientBoostingClassifier(random_state=s, max_iter=320, learning_rate=0.05), False, min_samples=200, max_features=5000),
        ModelSpec("BaggingTree", lambda s, n, c: build_bagging(s, class_weight_mode), False, max_features=5000),
        ModelSpec("MLP", lambda s, n, c: MLPClassifier(hidden_layer_sizes=(128,64), alpha=1e-4, early_stopping=True, max_iter=450, random_state=s), True, min_class_count=3, max_features=5000, max_samples=20000),
    ]
    try:
        from catboost import CatBoostClassifier
        def _build_catboost(s: int, _n: int, _c: int):
            kw = {
                "loss_function": "MultiClass",
                "iterations": cat_iter,
                "depth": 6,
                "learning_rate": 0.05,
                "random_seed": s,
                "verbose": False,
                "allow_writing_files": False,
            }
            if class_weight_mode == "balanced":
                kw["auto_class_weights"] = "Balanced"
            return CatBoostClassifier(**kw)
        specs.append(ModelSpec("CatBoost", _build_catboost, False, max_samples=120000, max_features=10000))
    except Exception as e:
        specs.append(ModelSpec("CatBoost", lambda s, n, c: DummyClassifier(), False, available=False, unavailable_reason=f"catboost import failed: {type(e).__name__}: {e}"))
    return specs

def per_label_metrics(y_true: pd.Series, y_pred: np.ndarray, labels: Sequence[str]) -> pd.DataFrame:
    p, r, f1, sup = precision_recall_fscore_support(y_true, y_pred, labels=list(labels), average=None, zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=list(labels)); total = cm.sum(); acc = []
    for i in range(len(labels)):
        tp = cm[i, i]; fn = cm[i, :].sum() - tp; fp = cm[:, i].sum() - tp; tn = total - tp - fn - fp
        acc.append((tp + tn) / total if total else np.nan)
    return pd.DataFrame({"accuracy": acc, "precision": p, "recall": r, "f1": f1, "support": sup}, index=list(labels))

def eval_dataset(
    csv_path: Path,
    label_col: str,
    specs: Sequence[ModelSpec],
    seed: int,
    test_size: float,
    min_support: int,
    max_rows: int,
    feature_selection_mode: str,
    fs_fraction: float,
    fs_min_features: int,
    fs_max_features: int,
    split_strategy: str,
    group_col: str,
    group_col_fallback: str,
    dog_col: str,
    dog_col_fallback: str,
    group_n_splits: int,
    class_weight_mode: str,
    train_augmentation: str,
    augment_noise_scale: float,
    per_dog_robust_normalize: bool,
    ignore_model_min_class_check: bool,
    logo_require_test_labels: Optional[set[str]] = None,
):
    name = csv_path.stem
    df = pd.read_csv(csv_path, low_memory=False)
    if label_col not in df.columns: raise ValueError(f"Missing label column {label_col} in {csv_path}")
    normalized_label = df[label_col].astype(str).str.strip()
    invalid_label_tokens = {"", "nan", "none", "null", "na", "n/a"}
    mask = df[label_col].notna() & ~normalized_label.str.lower().isin(invalid_label_tokens)
    df = df.loc[mask].copy()
    y0 = normalized_label.loc[mask].astype(str)
    all_labels = sorted(y0.unique().tolist()); all_counts = y0.value_counts().reindex(all_labels, fill_value=0)
    fcols = choose_feature_cols(df, name)
    if not fcols: raise RuntimeError(f"No feature columns found in {csv_path}")
    x = df[fcols].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
    x = x.loc[:, x.notna().any(axis=0)]
    x, dropped_global_constant_cols = drop_global_constant_columns(x)
    dropped_global_constant_count = int(len(dropped_global_constant_cols))
    if x.shape[1] == 0: raise RuntimeError(f"All feature columns empty in {csv_path}")
    y = y0.loc[x.index]
    group_col_used = ""
    dog_col_used = ""
    groups_total = 0
    rows_dropped_invalid_group = 0
    rows_dropped_invalid_dog = 0
    groups: Optional[pd.Series] = None
    dog_groups: Optional[pd.Series] = None
    logo_folds_skipped_missing_labels = 0

    dog_col_used = resolve_group_column(df, dog_col, dog_col_fallback) or ""
    if per_dog_robust_normalize and not dog_col_used:
        raise RuntimeError(
            f"per-dog normalization requested but no dog column found. Tried: {dog_col}, {dog_col_fallback}"
        )
    if dog_col_used:
        d_raw = df.loc[x.index, dog_col_used].astype(str).str.strip()
        d_mask = df.loc[x.index, dog_col_used].notna() & ~d_raw.str.lower().isin(invalid_label_tokens)
        if per_dog_robust_normalize:
            rows_dropped_invalid_dog = int((~d_mask).sum())
            x = x.loc[d_mask].copy()
            y = y.loc[d_mask].copy()
            dog_groups = d_raw.loc[d_mask].copy()
        else:
            dog_groups = d_raw.where(d_mask, "__unknown_dog__")
    if split_strategy in {"leave_one_dog_out", "stratified_group_kfold"}:
        group_col_used = resolve_group_column(df, group_col, group_col_fallback) or ""
        if not group_col_used:
            raise RuntimeError(
                f"{split_strategy} requested but no group column found. Tried: {group_col}, {group_col_fallback}"
            )
        g_raw = df.loc[x.index, group_col_used].astype(str).str.strip()
        g_mask = df.loc[x.index, group_col_used].notna() & ~g_raw.str.lower().isin(invalid_label_tokens)
        rows_dropped_invalid_group = int((~g_mask).sum())
        x = x.loc[g_mask].copy()
        y = y.loc[g_mask].copy()
        groups = g_raw.loc[g_mask].copy()
        if dog_groups is not None:
            dog_groups = dog_groups.loc[x.index].copy()
        groups_total = int(groups.nunique())
        if groups_total < 2:
            raise RuntimeError(f"Leave-One-Dog-Out requires at least 2 valid groups in {group_col_used}")

    x, y = strat_sample(x, y, max_rows=max_rows, seed=seed)
    if groups is not None:
        groups = groups.loc[x.index]
    if dog_groups is not None:
        dog_groups = dog_groups.loc[x.index]

    cnt = y.value_counts()
    keep = sorted(cnt[cnt >= min_support].index.tolist())
    labels_dropped_single_group: list[str] = []
    if split_strategy in {"leave_one_dog_out", "stratified_group_kfold"}:
        if groups is None:
            raise RuntimeError("internal error: groups should not be None for group-based split")
        label_group_counts = y.groupby(y).apply(lambda s: groups.loc[s.index].nunique())
        keep = sorted([k for k in keep if int(label_group_counts.get(k, 0)) >= 2])
        labels_dropped_single_group = sorted(
            [k for k in all_labels if k not in keep and int(label_group_counts.get(k, 0)) < 2]
        )
    drop = sorted([k for k in all_labels if k not in keep])
    if len(keep) < 2: raise RuntimeError(f"Not enough labels with support >= {min_support}: {keep}")
    use = y.isin(keep)
    x, y = x.loc[use].copy(), y.loc[use].copy()
    if groups is not None:
        groups = groups.loc[use].copy()
    if dog_groups is not None:
        dog_groups = dog_groups.loc[use].copy()

    raw_folds = []
    used_test = float(test_size)
    if split_strategy == "stratified_holdout":
        xtr, xte, ytr, yte, used_test = safe_split(x, y, test_size=test_size, seed=seed)
        raw_folds.append(
            {
                "fold_id": 0,
                "held_out_group": "",
                "x_train_raw": xtr,
                "x_test_raw": xte,
                "y_train": ytr,
                "y_test": yte,
                "dog_train_raw": dog_groups.loc[xtr.index].copy() if dog_groups is not None else None,
                "dog_test_raw": dog_groups.loc[xte.index].copy() if dog_groups is not None else None,
            }
        )
    elif split_strategy == "stratified_group_kfold":
        if groups is None:
            raise RuntimeError("internal error: groups should not be None for stratified_group_kfold")
        label_group_counts = y.groupby(y).apply(lambda s: groups.loc[s.index].nunique())
        max_possible = int(label_group_counts.min()) if not label_group_counts.empty else 0
        n_splits_eff = min(int(group_n_splits), max_possible)
        if n_splits_eff < 2:
            raise RuntimeError(
                f"stratified_group_kfold requires >=2 possible splits; got {n_splits_eff} "
                f"(requested={group_n_splits}, max_possible={max_possible})"
            )
        sgkf = StratifiedGroupKFold(n_splits=n_splits_eff, shuffle=True, random_state=seed)
        split_items = []
        for tr_idx, te_idx in sgkf.split(x, y, groups=groups):
            test_groups = sorted(pd.Series(groups.iloc[te_idx]).astype(str).unique().tolist())
            split_items.append((test_groups, tr_idx, te_idx))
        split_items.sort(key=lambda item: "|".join(item[0]))
        if not split_items:
            raise RuntimeError("stratified_group_kfold produced no folds")
        for fold_id, (test_groups, tr_idx, te_idx) in enumerate(split_items):
            raw_folds.append(
                {
                    "fold_id": fold_id,
                    "held_out_group": "|".join(test_groups),
                    "x_train_raw": x.iloc[tr_idx],
                    "x_test_raw": x.iloc[te_idx],
                    "y_train": y.iloc[tr_idx],
                    "y_test": y.iloc[te_idx],
                    "dog_train_raw": dog_groups.iloc[tr_idx].copy() if dog_groups is not None else None,
                    "dog_test_raw": dog_groups.iloc[te_idx].copy() if dog_groups is not None else None,
                }
            )
        used_test = float(np.mean([len(f["y_test"]) / max(1, len(y)) for f in raw_folds]))
    else:
        if groups is None:
            raise RuntimeError("internal error: groups should not be None for leave_one_dog_out")
        logo = LeaveOneGroupOut()
        split_items = []
        for tr_idx, te_idx in logo.split(x, y, groups=groups):
            test_groups = sorted(pd.Series(groups.iloc[te_idx]).astype(str).unique().tolist())
            if logo_require_test_labels:
                y_test_labels = set(y.iloc[te_idx].astype(str).unique().tolist())
                if not set(logo_require_test_labels).issubset(y_test_labels):
                    logo_folds_skipped_missing_labels += 1
                    continue
            split_items.append((test_groups, tr_idx, te_idx))
        split_items.sort(key=lambda item: "|".join(item[0]))
        if not split_items:
            raise RuntimeError("Leave-One-Dog-Out produced no folds")
        for fold_id, (test_groups, tr_idx, te_idx) in enumerate(split_items):
            raw_folds.append(
                {
                    "fold_id": fold_id,
                    "held_out_group": "|".join(test_groups),
                    "x_train_raw": x.iloc[tr_idx],
                    "x_test_raw": x.iloc[te_idx],
                    "y_train": y.iloc[tr_idx],
                    "y_test": y.iloc[te_idx],
                    "dog_train_raw": dog_groups.iloc[tr_idx].copy() if dog_groups is not None else None,
                    "dog_test_raw": dog_groups.iloc[te_idx].copy() if dog_groups is not None else None,
                }
            )
        used_test = float(np.mean([len(f["y_test"]) / max(1, len(y)) for f in raw_folds]))

    prepared_folds = []
    for fold in raw_folds:
        prep = prepare_train_test_with_fs(
            xtr=fold["x_train_raw"],
            xte=fold["x_test_raw"],
            ytr=fold["y_train"],
            dog_train=fold.get("dog_train_raw"),
            dog_test=fold.get("dog_test_raw"),
            per_dog_robust_normalize=bool(per_dog_robust_normalize),
            feature_selection_mode=feature_selection_mode,
            fs_fraction=fs_fraction,
            fs_min_features=fs_min_features,
            fs_max_features=fs_max_features,
            seed=seed + int(fold["fold_id"]),
        )
        ytr_fold = fold["y_train"]
        prepared_folds.append(
            {
                "fold_id": int(fold["fold_id"]),
                "held_out_group": str(fold["held_out_group"]),
                "x_train": prep["x_train"],
                "x_test": prep["x_test"],
                "y_train": ytr_fold,
                "y_test": fold["y_test"],
                "train_rows": int(len(ytr_fold)),
                "test_rows": int(len(fold["y_test"])),
                "n_classes": int(ytr_fold.nunique()),
                "min_class_count": int(ytr_fold.value_counts().min()),
                "n_features_raw": int(prep["n_features_raw"]),
                "n_features": int(prep["n_features"]),
                "fs_applied": bool(prep["fs_applied"]),
                "fs_target_k": int(prep["fs_target_k"]),
                "fs_selected_k": int(prep["fs_selected_k"]),
                "fs_reason": str(prep["fs_reason"]),
            }
        )

    if not prepared_folds:
        raise RuntimeError("No valid folds were prepared")

    train_rows_min = int(min(f["train_rows"] for f in prepared_folds))
    test_rows_total = int(sum(f["test_rows"] for f in prepared_folds))
    nf_raw = int(max(f["n_features_raw"] for f in prepared_folds))
    nf = int(max(f["n_features"] for f in prepared_folds))
    ncls = int(max(f["n_classes"] for f in prepared_folds))
    minc = int(min(f["min_class_count"] for f in prepared_folds))
    fs_applied = bool(any(f["fs_applied"] for f in prepared_folds))
    fs_target_k = int(max(f["fs_target_k"] for f in prepared_folds))
    fs_selected_k = int(max(f["fs_selected_k"] for f in prepared_folds))
    fs_reason = "|".join(sorted(set(f["fs_reason"] for f in prepared_folds)))

    table = pd.DataFrame(index=all_labels); table.index.name = label_col
    table["label_support_total"] = all_counts.astype(int)
    table["label_used_for_eval"] = table.index.isin(keep).astype(int)
    status, overall = [], []

    for sp in specs:
        for m in METRICS: table[f"{sp.name}__{m}"] = np.nan
        base = {
            "dataset": name,
            "model": sp.name,
            "split_strategy": split_strategy,
            "group_col_used": group_col_used,
            "group_n_splits": int(group_n_splits) if split_strategy == "stratified_group_kfold" else np.nan,
            "logo_required_test_labels": "|".join(sorted(logo_require_test_labels or set())),
            "logo_folds_skipped_missing_labels": int(logo_folds_skipped_missing_labels),
            "dog_col_used": dog_col_used,
            "rows_dropped_invalid_dog": int(rows_dropped_invalid_dog),
            "per_dog_robust_normalize": int(bool(per_dog_robust_normalize)),
            "class_weight_mode": class_weight_mode,
            "train_augmentation_mode": train_augmentation,
            "n_splits": int(len(prepared_folds)),
            "train_rows": train_rows_min,
            "test_rows": test_rows_total,
            "feature_count": nf,
            "feature_count_raw": nf_raw,
            "feature_selection_mode": feature_selection_mode,
            "feature_selection_applied": int(fs_applied),
            "feature_selection_target_k": int(fs_target_k),
            "feature_selection_selected_k": int(fs_selected_k),
            "status": "",
            "reason": "",
            "fit_seconds": np.nan,
            "overall_accuracy": np.nan,
            "macro_precision": np.nan,
            "macro_recall": np.nan,
            "macro_f1": np.nan,
            "weighted_f1": np.nan,
        }
        if not sp.available:
            row = dict(base); row.update({"status": "skipped", "reason": sp.unavailable_reason}); status.append(row); continue
        bad_min_samples = [f for f in prepared_folds if f["train_rows"] < sp.min_samples]
        if bad_min_samples:
            row = dict(base); row.update({"status": "skipped", "reason": f"requires at least {sp.min_samples} train rows in every split"}); status.append(row); continue
        bad_min_class = [f for f in prepared_folds if f["min_class_count"] < sp.min_class_count]
        if bad_min_class and not ignore_model_min_class_check:
            row = dict(base); row.update({"status": "skipped", "reason": f"requires min class count >= {sp.min_class_count} in every split"}); status.append(row); continue
        if sp.max_samples is not None:
            bad_size = [f for f in prepared_folds if f["train_rows"] > sp.max_samples]
            if bad_size:
                row = dict(base); row.update({"status": "skipped", "reason": f"skipped for size: some splits train_rows > {sp.max_samples}"}); status.append(row); continue
        if sp.max_features is not None:
            bad_feat = [f for f in prepared_folds if f["n_features"] > sp.max_features]
            if bad_feat:
                row = dict(base); row.update({"status": "skipped", "reason": f"skipped for dimensionality: some splits features > {sp.max_features}"}); status.append(row); continue

        y_true_all, y_pred_all = [], []
        fit_s_total = 0.0
        failed_reason = ""
        for fold in prepared_folds:
            est = sp.build(seed + int(fold["fold_id"]), fold["train_rows"], fold["n_classes"])
            pipe = make_pipe(est, scaled=sp.scaled)
            x_train_use = fold["x_train"]
            y_train_use = fold["y_train"]
            if train_augmentation == "feature_aug":
                x_train_use, y_train_use = augment_feature_space_train(
                    x_train=fold["x_train"],
                    y_train=fold["y_train"],
                    seed=seed + int(fold["fold_id"]),
                    noise_scale=float(augment_noise_scale),
                )
            t0 = time.perf_counter()
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    pipe.fit(x_train_use, y_train_use)
                    yp = pipe.predict(fold["x_test"])
                fit_s_total += (time.perf_counter() - t0)
                y_true_all.append(fold["y_test"].to_numpy())
                y_pred_all.append(np.asarray(yp))
            except Exception as e:
                failed_reason = f"{type(e).__name__}: {e} (fold={fold['fold_id']}, held_out={fold['held_out_group']})"
                fit_s_total += (time.perf_counter() - t0)
                break

        if failed_reason:
            row = dict(base); row.update({"status": "failed", "reason": failed_reason, "fit_seconds": round(fit_s_total, 4)}); status.append(row); continue

        y_true_concat = np.concatenate(y_true_all, axis=0) if y_true_all else np.array([], dtype=object)
        y_pred_concat = np.concatenate(y_pred_all, axis=0) if y_pred_all else np.array([], dtype=object)
        pl = per_label_metrics(pd.Series(y_true_concat), y_pred_concat, labels=keep).reindex(all_labels)
        for m in METRICS: table[f"{sp.name}__{m}"] = pl[m].values
        acc = float(accuracy_score(y_true_concat, y_pred_concat)); mp, mr, mf1, _ = precision_recall_fscore_support(y_true_concat, y_pred_concat, average="macro", zero_division=0)
        _, _, wf1, _ = precision_recall_fscore_support(y_true_concat, y_pred_concat, average="weighted", zero_division=0)
        row = dict(base); row.update({"status": "ok", "fit_seconds": round(fit_s_total, 4), "overall_accuracy": acc, "macro_precision": float(mp), "macro_recall": float(mr), "macro_f1": float(mf1), "weighted_f1": float(wf1)}); status.append(row)
        overall.append({"dataset": name, "model": sp.name, "accuracy": acc, "macro_precision": float(mp), "macro_recall": float(mr), "macro_f1": float(mf1), "weighted_f1": float(wf1), "fit_seconds": round(fit_s_total, 4)})

    meta = {
        "dataset": name,
        "rows_total_after_label_clean": int(len(df)),
        "rows_dropped_invalid_group": int(rows_dropped_invalid_group),
        "dog_col_used": dog_col_used,
        "rows_dropped_invalid_dog": int(rows_dropped_invalid_dog),
        "features_total_after_clean": int(x.shape[1]),
        "features_dropped_global_constant_count": int(dropped_global_constant_count),
        "features_dropped_global_constant": dropped_global_constant_cols,
        "features_total_train_raw": int(nf_raw),
        "features_total_after_selection": int(nf),
        "split_strategy": split_strategy,
        "group_col_used": group_col_used,
        "n_splits": int(len(prepared_folds)),
        "groups_total": int(groups_total),
        "feature_selection_mode": feature_selection_mode,
        "feature_selection_applied": int(fs_applied),
        "feature_selection_target_k": int(fs_target_k),
        "feature_selection_selected_k": int(fs_selected_k),
        "feature_selection_reason": fs_reason,
        "class_weight_mode": class_weight_mode,
        "ignore_model_min_class_check": bool(ignore_model_min_class_check),
        "train_augmentation_mode": train_augmentation,
        "augment_noise_scale": float(augment_noise_scale),
        "group_n_splits": int(group_n_splits) if split_strategy == "stratified_group_kfold" else None,
        "logo_required_test_labels": sorted(logo_require_test_labels or set()),
        "logo_folds_skipped_missing_labels": int(logo_folds_skipped_missing_labels),
        "per_dog_robust_normalize": bool(per_dog_robust_normalize),
        "labels_all": all_labels,
        "labels_used": keep,
        "labels_dropped_low_support": drop,
        "labels_dropped_single_group_for_logo": labels_dropped_single_group,
        "test_size_requested": float(test_size),
        "test_size_used": float(used_test),
        "min_class_support": int(min_support),
    }
    return table, pd.DataFrame(status), pd.DataFrame(overall), meta

def parse_model_allowlist(text: str) -> Optional[set[str]]:
    t = text.strip()
    if not t:
        return None
    return {p.strip() for p in t.split(",") if p.strip()}


def parse_required_labels(text: str) -> set[str]:
    t = str(text).strip()
    if not t:
        return set()
    return {p.strip() for p in t.split(",") if p.strip()}

def main() -> None:
    a = parse_args()
    if not a.sweep_root.exists(): raise FileNotFoundError(f"sweep root not found: {a.sweep_root}")
    if a.split_strategy == "stratified_holdout" and not (0 < a.test_size < 1):
        raise ValueError("--test-size must be in (0,1) for stratified_holdout")
    if a.split_strategy == "stratified_group_kfold" and int(a.group_n_splits) < 2:
        raise ValueError("--group-n-splits must be >= 2 for stratified_group_kfold")
    if a.min_class_support < 2: raise ValueError("--min-class-support must be >= 2")
    if not (0 < a.fs_fraction <= 1): raise ValueError("--fs-fraction must be in (0,1]")
    if a.fs_min_features < 1: raise ValueError("--fs-min-features must be >= 1")
    if a.fs_max_features < 1: raise ValueError("--fs-max-features must be >= 1")
    if a.fs_min_features > a.fs_max_features: raise ValueError("--fs-min-features must be <= --fs-max-features")
    logo_require_test_labels = parse_required_labels(a.logo_require_test_label)
    if logo_require_test_labels and a.split_strategy != "leave_one_dog_out":
        raise ValueError("--logo-require-test-label is only supported with --split-strategy leave_one_dog_out")

    runs = discover_runs(a.sweep_root, a.run_glob)
    if not runs: raise RuntimeError(f"No run dirs found under {a.sweep_root} matching {a.run_glob}")

    specs = build_specs(
        seed=a.random_state,
        cat_iter=a.catboost_iterations,
        class_weight_mode=a.class_weight_mode,
    )
    allow = parse_model_allowlist(a.models)
    if allow is not None:
        specs = [s for s in specs if s.name in allow]
        if not specs: raise RuntimeError("--models filter removed all models")

    a.output_root.mkdir(parents=True, exist_ok=True)

    log_path = a.output_root / a.log_file
    def log(msg: str) -> None:
        stamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        line = f"[{stamp}] {msg}"
        print(line)
        with log_path.open("a", encoding="utf-8") as h:
            h.write(line + "\n")

    arg_dump = {}
    for key, value in vars(a).items():
        arg_dump[key] = str(value) if isinstance(value, Path) else value
    with log_path.open("a", encoding="utf-8") as h:
        h.write("\n=== SESSION START ===\n")
        h.write(json.dumps(arg_dump, ensure_ascii=False, sort_keys=True) + "\n")
    log(f"Logging to {log_path}")
    g_status, g_overall = [], []

    for run in runs:
        src = map_eda_to_runs(run)
        files = sorted(src.glob("*_features.csv"))
        if not files:
            log(f"[skip] {run}: no *_features.csv files found")
            continue

        out = a.output_root / run.name
        out.mkdir(parents=True, exist_ok=True)
        r_meta = {
            "run_dir": str(run),
            "source_dir": str(src),
            "split_strategy": a.split_strategy,
            "group_col": a.group_col,
            "group_col_fallback": a.group_col_fallback,
            "dog_col": a.dog_col,
            "dog_col_fallback": a.dog_col_fallback,
            "group_n_splits": int(a.group_n_splits),
            "logo_require_test_labels": sorted(logo_require_test_labels),
            "per_dog_robust_normalize": bool(a.per_dog_robust_normalize),
            "class_weight_mode": a.class_weight_mode,
            "feature_selection_mode": a.feature_selection,
            "fs_fraction": float(a.fs_fraction),
            "fs_min_features": int(a.fs_min_features),
            "fs_max_features": int(a.fs_max_features),
            "train_augmentation_mode": a.train_augmentation,
            "augment_noise_scale": float(a.augment_noise_scale),
            "tables": [],
        }
        r_tables, r_stats, r_over = {}, [], []

        log(f"[run] {run.name} -> source={src}")
        for csv_path in files:
            ds = csv_path.stem
            log(f"  [dataset] {ds}")
            try:
                table, stat_df, over_df, meta = eval_dataset(
                    csv_path=csv_path,
                    label_col=a.label_col,
                    specs=specs,
                    seed=a.random_state,
                    test_size=a.test_size,
                    min_support=a.min_class_support,
                    max_rows=a.max_rows,
                    feature_selection_mode=a.feature_selection,
                    fs_fraction=a.fs_fraction,
                    fs_min_features=a.fs_min_features,
                    fs_max_features=a.fs_max_features,
                    split_strategy=a.split_strategy,
                    group_col=a.group_col,
                    group_col_fallback=a.group_col_fallback,
                    dog_col=a.dog_col,
                    dog_col_fallback=a.dog_col_fallback,
                    group_n_splits=int(a.group_n_splits),
                    class_weight_mode=a.class_weight_mode,
                    train_augmentation=a.train_augmentation,
                    augment_noise_scale=float(a.augment_noise_scale),
                    per_dog_robust_normalize=bool(a.per_dog_robust_normalize),
                    ignore_model_min_class_check=bool(a.ignore_model_min_class_check),
                    logo_require_test_labels=logo_require_test_labels,
                )
            except Exception as e:
                g_status.append({"run": run.name, "dataset": ds, "model": "__dataset__", "status": "failed", "reason": f"{type(e).__name__}: {e}"})
                log(f"    [failed] {type(e).__name__}: {e}")
                continue

            tpath = out / f"{ds}_metrics_by_activity.csv"
            table.to_csv(tpath, index=True)
            r_tables[ds] = table
            r_meta["tables"].append({"dataset": ds, "table_path": str(tpath), **meta})

            stat_df = stat_df.copy(); stat_df.insert(0, "run", run.name); r_stats.append(stat_df)
            if not over_df.empty:
                over_df = over_df.copy(); over_df.insert(0, "run", run.name); r_over.append(over_df)

        if not r_tables:
            continue

        run_status = pd.concat(r_stats, axis=0, ignore_index=True) if r_stats else pd.DataFrame()
        run_over = pd.concat(r_over, axis=0, ignore_index=True) if r_over else pd.DataFrame()

        if not run_status.empty:
            sp = out / "model_status.csv"
            run_status.to_csv(sp, index=False)
            g_status.extend(run_status.to_dict(orient="records"))
            log(f"  [saved] {sp}")

        if a.include_overall_table and not run_over.empty:
            op = out / "overall_model_summary.csv"
            run_over.sort_values(["dataset", "macro_f1", "accuracy"], ascending=[True, False, False]).to_csv(op, index=False)
            g_overall.extend(run_over.to_dict(orient="records"))
            log(f"  [saved] {op}")

        mp = out / "run_metadata.json"
        with mp.open("w", encoding="utf-8") as h:
            json.dump(r_meta, h, indent=2)
        log(f"  [saved] {mp}")

        if r_meta["tables"]:
            label_rows = []
            for t in r_meta["tables"]:
                all_labels = t.get("labels_all", [])
                used_labels = t.get("labels_used", [])
                dropped_labels = t.get("labels_dropped_low_support", [])
                label_rows.append(
                    {
                        "dataset": t.get("dataset"),
                        "n_labels_total": len(all_labels),
                        "n_labels_used": len(used_labels),
                        "n_labels_dropped_low_support": len(dropped_labels),
                        "labels_total": "|".join(all_labels),
                        "labels_used": "|".join(used_labels),
                        "labels_dropped_low_support": "|".join(dropped_labels),
                    }
                )
            lp = out / "label_coverage.csv"
            pd.DataFrame(label_rows).to_csv(lp, index=False)
            log(f"  [saved] {lp}")

        if not a.skip_excel:
            xp = out / "model_tables.xlsx"
            try:
                with pd.ExcelWriter(xp) as w:
                    for ds, tbl in r_tables.items():
                        tbl.to_excel(w, sheet_name=ds[:31], index=True)
                    if a.include_overall_table and not run_over.empty:
                        run_over.to_excel(w, sheet_name="overall_models", index=False)
                log(f"  [saved] {xp}")
            except Exception as e:
                log(f"  [warn] Excel export skipped: {type(e).__name__}: {e}")

    if g_status:
        gsp = a.output_root / "global_model_status.csv"
        pd.DataFrame(g_status).to_csv(gsp, index=False)
        log(f"[saved] {gsp}")

    if a.include_overall_table and g_overall:
        gop = a.output_root / "global_overall_model_summary.csv"
        pd.DataFrame(g_overall).sort_values(["run", "dataset", "macro_f1"], ascending=[True, True, False]).to_csv(gop, index=False)
        log(f"[saved] {gop}")
    log("Done.")

if __name__ == "__main__":
    main()
