#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from scipy import stats
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, f1_score
from sklearn.preprocessing import RobustScaler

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


MODALITY_CONFIGS: list[dict[str, Any]] = [
    {"condition": "inertial", "label": "Inertial", "prefixes": ("imu_",), "family": "Single modality"},
    {"condition": "physiological", "label": "Physiological", "prefixes": ("physio_",), "family": "Single modality"},
    {"condition": "visual", "label": "Visual", "prefixes": ("visual_",), "family": "Single modality"},
    {
        "condition": "inertial_physiological",
        "label": "Inertial + physiological",
        "prefixes": ("imu_", "physio_"),
        "family": "Two modalities",
    },
    {
        "condition": "inertial_visual",
        "label": "Inertial + visual",
        "prefixes": ("imu_", "visual_"),
        "family": "Two modalities",
    },
    {
        "condition": "physiological_visual",
        "label": "Physiological + visual",
        "prefixes": ("physio_", "visual_"),
        "family": "Two modalities",
    },
    {
        "condition": "full_multimodal",
        "label": "Full multimodal",
        "prefixes": ("imu_", "physio_", "visual_"),
        "family": "Three modalities",
    },
]

FAMILY_COLORS = {
    "Single modality": "#7AA6C2",
    "Two modalities": "#E3B75E",
    "Three modalities": "#6FAF8B",
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run the post-S6 modality ablation study.")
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
        "--visual-window-csv",
        type=Path,
        default=ROOT / "inference_runtime" / "outputs" / "visual_prepared" / "visual_window_features_labeled.csv",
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
        default=ROOT / "analysis_outputs" / "keep15_suggested_followup" / "s6_modality_ablation_20260520",
    )
    p.add_argument(
        "--manuscript-figures-dir",
        type=Path,
        default=Path(r"C:\Users\CICESE 307\Downloads\TVD\Copy of Trained vs Domestic v2\figures"),
    )
    p.add_argument("--n-folds", type=int, default=5)
    p.add_argument("--random-state", type=int, default=77)
    p.add_argument("--boundary-sec", type=float, default=0.5)
    p.add_argument("--window-seconds", type=float, default=3.0)
    p.add_argument("--transition-alpha", type=float, default=1.0)
    p.add_argument("--majority-label", type=str, default="low_activity")
    p.add_argument("--majority-cap", type=int, default=999)
    p.add_argument("--oversample-target-ratio", type=float, default=1.0)
    p.add_argument("--top-k", type=int, default=20)
    p.add_argument("--catboost-thread-count", type=int, default=-1)
    p.add_argument("--round-decimals", type=int, default=6)
    return p.parse_args()


def normalize_merge_keys(df: pd.DataFrame, keys: list[str], decimals: int) -> pd.DataFrame:
    out = df.copy()
    for key in keys:
        if key == "video_id":
            out[key] = out[key].astype(str).str.strip()
        else:
            out[key] = pd.to_numeric(out[key], errors="coerce").round(decimals)
    return out


def read_selected_dogs(path: Path) -> list[str]:
    df = pd.read_csv(path)
    col = "dog" if "dog" in df.columns else df.columns[0]
    return df[col].dropna().astype(str).str.strip().tolist()


def load_best_params(path: Path) -> tuple[dict[str, Any], np.ndarray, int]:
    best = json.loads(path.read_text(encoding="utf-8"))
    mp = dict(best["best_trial_params_model"])
    th = best["best_trial_thresholds"]
    thresholds = np.array([th["thr_low"], th["thr_moderate"], th["thr_high"]], dtype=float)
    return mp, thresholds, int(best["best_trial_number"])


def build_model(mp: dict[str, Any], seed: int, thread_count: int) -> CatBoostClassifier:
    return CatBoostClassifier(
        iterations=int(mp["iterations"]),
        learning_rate=float(mp["learning_rate"]),
        depth=int(mp["depth"]),
        l2_leaf_reg=float(mp["l2_leaf_reg"]),
        random_strength=float(mp["random_strength"]),
        bagging_temperature=float(mp["bagging_temperature"]),
        rsm=float(mp["rsm"]),
        min_data_in_leaf=int(mp["min_data_in_leaf"]),
        border_count=int(mp["border_count"]),
        loss_function="MultiClass",
        auto_class_weights="Balanced",
        bootstrap_type="Bayesian",
        random_seed=int(seed),
        thread_count=int(thread_count),
        verbose=False,
    )


def choose_cols(df: pd.DataFrame, prefixes: tuple[str, ...]) -> list[str]:
    cols = [c for c in df.columns if any(str(c).startswith(prefix) for prefix in prefixes)]
    return [c for c in cols if df[c].notna().any()]


def valid_train_features(df: pd.DataFrame, features: list[str]) -> list[str]:
    valid = []
    for feature in features:
        s = pd.to_numeric(df[feature], errors="coerce").replace([np.inf, -np.inf], np.nan)
        if s.notna().any():
            valid.append(feature)
    return valid


def preprocess_fit_transform(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    features: list[str],
) -> tuple[np.ndarray, np.ndarray]:
    xtr = train_df[features].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
    xte = test_df[features].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
    imp = SimpleImputer(strategy="median")
    xtr_i = imp.fit_transform(xtr)
    xte_i = imp.transform(xte)
    sc = RobustScaler(quantile_range=(10.0, 90.0))
    xtr_s = sc.fit_transform(xtr_i)
    xte_s = sc.transform(xte_i)
    return xtr_s, xte_s


def select_top_features(
    tr_df: pd.DataFrame,
    features: list[str],
    ytr: np.ndarray,
    mp: dict[str, Any],
    *,
    top_k: int,
    seed: int,
    thread_count: int,
    oversample_target_ratio: float,
) -> tuple[list[str], pd.DataFrame]:
    if len(features) <= top_k:
        selected = list(features)
        return selected, pd.DataFrame({"feature": selected, "importance": np.nan, "rank": range(1, len(selected) + 1)})

    xtr, _ = preprocess_fit_transform(tr_df, tr_df, features)
    xfit, yfit, _, _, _ = oversample_train_least_class(
        xtr=xtr,
        ytr=ytr,
        target_ratio=float(oversample_target_ratio),
        seed=int(seed),
    )
    selector = build_model(mp, seed=seed, thread_count=thread_count)
    selector.fit(xfit, yfit)
    imp = np.asarray(selector.get_feature_importance(), dtype=float)
    order = np.argsort(-imp)
    rows = []
    for rank, idx in enumerate(order, start=1):
        rows.append({"feature": features[int(idx)], "importance": float(imp[int(idx)]), "rank": int(rank)})
    ranked = pd.DataFrame(rows)
    selected = ranked.head(int(top_k))["feature"].tolist()
    return selected, ranked


def load_analysis_df(args: argparse.Namespace) -> tuple[pd.DataFrame, dict[str, Any]]:
    base = pd.read_csv(args.input_csv, low_memory=False)
    visual = pd.read_csv(args.visual_window_csv, low_memory=False)
    keys = ["video_id", "window_start_sec", "window_end_sec", "window_length_sec"]
    missing_base = [k for k in keys if k not in base.columns]
    missing_visual = [k for k in keys if k not in visual.columns]
    if missing_base or missing_visual:
        raise RuntimeError(f"Missing merge keys. base={missing_base}, visual={missing_visual}")

    visual_cols = [c for c in visual.columns if str(c).startswith("visual_")]
    if not visual_cols:
        raise RuntimeError(f"No visual_ columns found in {args.visual_window_csv}")

    base = normalize_merge_keys(base, keys, int(args.round_decimals))
    visual = normalize_merge_keys(visual, keys, int(args.round_decimals))
    visual = visual[keys + visual_cols].drop_duplicates(subset=keys, keep="first")

    merged = base.merge(visual, on=keys, how="left")
    merged["activity_level_3class"] = merged["activity_type"].map(map_activity_to_level)
    merged = merged[merged["activity_level_3class"].notna()].copy()
    merged = merged[merged["window_start_sec"].notna()].copy()

    selected_dogs = read_selected_dogs(args.selected_dogs_csv)
    selected_set = set(selected_dogs)
    before_selected = merged[merged["dog_name_label"].astype(str).isin(selected_set)].copy()
    has_visual = before_selected[visual_cols].notna().any(axis=1)
    df = before_selected.loc[has_visual].copy()
    if df.empty:
        raise RuntimeError("No selected-dog rows have paired visual features.")

    if "trial_path" in df.columns and df["trial_path"].notna().any():
        df["session_id"] = df["trial_path"].astype(str).str.strip()
        session_source = "trial_path"
    else:
        df["session_id"] = df["video_id"].astype(str).str.strip()
        session_source = "video_id"
    df["session_key"] = df["dog_name_label"].astype(str) + "::" + df["session_id"].astype(str)
    df = df.sort_values(["dog_name_label", "session_key", "window_start_sec"]).reset_index(drop=True)

    included = sorted(df["dog_name_label"].dropna().astype(str).unique().tolist())
    excluded_visual = sorted(selected_set.difference(included))
    meta = {
        "base_rows": int(len(base)),
        "base_columns": int(len(base.columns)),
        "visual_rows": int(len(visual)),
        "visual_feature_count": int(len(visual_cols)),
        "selected_rows_before_visual_pairing": int(len(before_selected)),
        "analysis_rows": int(len(df)),
        "analysis_dogs": int(df["dog_name_label"].nunique()),
        "analysis_sessions": int(df["session_key"].nunique()),
        "session_source": session_source,
        "selected_s6_dogs": selected_dogs,
        "included_visual_paired_s6_dogs": included,
        "excluded_s6_dogs_without_visual_pairing": excluded_visual,
    }
    return df, meta


def evaluate_condition(
    df: pd.DataFrame,
    condition: dict[str, Any],
    mp: dict[str, Any],
    thresholds: np.ndarray,
    best_trial_number: int,
    args: argparse.Namespace,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    features = choose_cols(df, condition["prefixes"])
    if not features:
        raise RuntimeError(f"No features found for condition {condition['condition']}")

    eval_df = assign_temporal_chunks(df, n_folds=int(args.n_folds))
    fold_rows: list[dict[str, Any]] = []
    class_rows: list[dict[str, Any]] = []
    pred_rows: list[dict[str, Any]] = []
    selected_rows: list[pd.DataFrame] = []

    for fold in range(int(args.n_folds)):
        tr0 = eval_df[eval_df["chunk_id"] != fold].copy()
        te0 = eval_df[eval_df["chunk_id"] == fold].copy()
        tr1 = tr0.loc[~mark_boundary_windows(tr0, float(args.boundary_sec))].copy()
        te1 = te0.loc[~mark_boundary_windows(te0, float(args.boundary_sec))].copy()
        tr2 = purge_overlapping_train_windows(tr1, te1, window_seconds=float(args.window_seconds))
        if tr2.empty or te1.empty:
            continue

        ytr = tr2["activity_level_3class"].astype(str).to_numpy()
        yte_pre = te1["activity_level_3class"].astype(str).to_numpy()
        if len(np.unique(ytr)) < 2 or len(np.unique(yte_pre)) < 2:
            continue

        te2, _, _ = trim_majority_test_fold(
            te_df=te1,
            majority_label=str(args.majority_label),
            cap=int(args.majority_cap),
            seed=int(args.random_state + fold),
        )
        if te2.empty:
            continue

        yte = te2["activity_level_3class"].astype(str).to_numpy()
        if len(np.unique(yte)) < 2:
            continue

        fold_features = valid_train_features(tr2, features)
        if not fold_features:
            continue

        selected, ranked = select_top_features(
            tr2,
            fold_features,
            ytr,
            mp,
            top_k=int(args.top_k),
            seed=int(args.random_state + best_trial_number + fold),
            thread_count=int(args.catboost_thread_count),
            oversample_target_ratio=float(args.oversample_target_ratio),
        )
        ranked = ranked.copy()
        ranked["condition"] = condition["condition"]
        ranked["condition_label"] = condition["label"]
        ranked["fold"] = int(fold)
        ranked["selected"] = ranked["feature"].isin(set(selected))
        selected_rows.append(ranked)

        xtr, xte = preprocess_fit_transform(tr2, te2, selected)
        xfit, yfit, _, _, _ = oversample_train_least_class(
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
                "condition": condition["condition"],
                "condition_label": condition["label"],
                "family": condition["family"],
                "fold": int(fold),
                "feature_pool_count": int(len(fold_features)),
                "selected_feature_count": int(len(selected)),
                "n_train": int(len(tr2)),
                "n_test": int(len(te2)),
                "accuracy": float(accuracy_score(yte, pred)),
                "macro_f1": float(f1_score(yte, pred, average="macro", labels=LABELS, zero_division=0)),
                "weighted_f1": float(f1_score(yte, pred, average="weighted", labels=LABELS, zero_division=0)),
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
                    "condition": condition["condition"],
                    "condition_label": condition["label"],
                    "fold": int(fold),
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
                    "condition": condition["condition"],
                    "condition_label": condition["label"],
                    "fold": int(fold),
                    "dog_name_label": str(row["dog_name_label"]),
                    "session_key": str(row["session_key"]),
                    "window_start_sec": float(row["window_start_sec"]),
                    "y_true": str(yte[j]),
                    "y_pred": str(pred[j]),
                }
            )

    if not fold_rows:
        raise RuntimeError(f"No valid folds evaluated for condition {condition['condition']}")
    selected_df = pd.concat(selected_rows, ignore_index=True) if selected_rows else pd.DataFrame()
    return pd.DataFrame(fold_rows), pd.DataFrame(class_rows), pd.DataFrame(pred_rows), selected_df


def paired_p(reference: pd.DataFrame, other: pd.DataFrame) -> float:
    ref = reference.set_index("fold")["weighted_f1"]
    oth = other.set_index("fold")["weighted_f1"]
    both = pd.concat([ref.rename("reference"), oth.rename("other")], axis=1).dropna()
    if len(both) < 2:
        return np.nan
    diff = both["reference"] - both["other"]
    if np.allclose(diff.to_numpy(dtype=float), 0.0):
        return 1.0
    try:
        return float(stats.wilcoxon(both["reference"], both["other"]).pvalue)
    except ValueError:
        return np.nan


def summarize(fold_df: pd.DataFrame) -> pd.DataFrame:
    summary = (
        fold_df.groupby(["condition", "condition_label", "family"], as_index=False)
        .agg(
            n_folds=("fold", "nunique"),
            feature_pool_count=("feature_pool_count", "first"),
            selected_feature_count=("selected_feature_count", "mean"),
            n_train_mean=("n_train", "mean"),
            n_test_sum=("n_test", "sum"),
            accuracy_mean=("accuracy", "mean"),
            accuracy_std=("accuracy", "std"),
            macro_f1_mean=("macro_f1", "mean"),
            macro_f1_std=("macro_f1", "std"),
            weighted_f1_mean=("weighted_f1", "mean"),
            weighted_f1_std=("weighted_f1", "std"),
        )
        .reset_index(drop=True)
    )
    order = {cfg["condition"]: i for i, cfg in enumerate(MODALITY_CONFIGS)}
    summary["condition_order"] = summary["condition"].map(order)
    ref_val = float(summary.loc[summary["condition"].eq("full_multimodal"), "weighted_f1_mean"].iloc[0])
    ref_fold = fold_df[fold_df["condition"].eq("full_multimodal")]
    summary["delta_vs_full_weighted_f1"] = summary["weighted_f1_mean"] - ref_val
    pvals = []
    for condition in summary["condition"]:
        if condition == "full_multimodal":
            pvals.append(np.nan)
        else:
            pvals.append(paired_p(ref_fold, fold_df[fold_df["condition"].eq(condition)]))
    summary["paired_wilcoxon_vs_full_p"] = pvals
    return summary.sort_values("condition_order").drop(columns=["condition_order"])


def plot_summary(summary: pd.DataFrame, out_dir: Path, manuscript_figures_dir: Path) -> None:
    plot_df = summary.copy()
    x = np.arange(len(plot_df))
    colors = [FAMILY_COLORS.get(f, "#AAAAAA") for f in plot_df["family"]]

    fig, ax = plt.subplots(figsize=(9.4, 4.6))
    ax.bar(
        x,
        plot_df["weighted_f1_mean"],
        yerr=plot_df["weighted_f1_std"].fillna(0.0),
        color=colors,
        edgecolor="#4A4A4A",
        linewidth=0.8,
        capsize=3,
        alpha=0.88,
    )
    ax.set_xticks(x)
    ax.set_xticklabels(plot_df["condition_label"], rotation=28, ha="right")
    ax.set_ylabel("Weighted F1")
    ax.set_ylim(0, min(1.0, max(0.72, float(plot_df["weighted_f1_mean"].max() + plot_df["weighted_f1_std"].fillna(0).max() + 0.08))))
    ax.grid(axis="y", alpha=0.25)
    handles = [
        plt.Rectangle((0, 0), 1, 1, facecolor=color, edgecolor="#4A4A4A", label=family)
        for family, color in FAMILY_COLORS.items()
    ]
    ax.legend(handles=handles, frameon=False, loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=8)
    fig.subplots_adjust(bottom=0.28, right=0.80, top=0.98)

    out_dir.mkdir(parents=True, exist_ok=True)
    manuscript_figures_dir.mkdir(parents=True, exist_ok=True)
    for target_dir in [out_dir, manuscript_figures_dir]:
        fig.savefig(target_dir / "s6_modality_ablation_weighted_f1.png", dpi=300, bbox_inches="tight")
        fig.savefig(target_dir / "s6_modality_ablation_weighted_f1.svg", bbox_inches="tight")
    plt.close(fig)


def write_report(output_dir: Path, summary: pd.DataFrame, meta: dict[str, Any]) -> None:
    lines = [
        "# S6 Modality Ablation",
        "",
        "This ablation reuses the S6 temporal-chunk protocol, saved CatBoost hyperparameters, saved class thresholds, train-only preprocessing, train-only top-20 feature selection, least-class oversampling, and Viterbi decoding.",
        "",
        "Because visual windows were not paired for every S6 selected dog, every condition was evaluated on the same visual-paired S6 subset.",
        "",
        f"- Analysis rows: {meta['analysis_rows']}",
        f"- Analysis dogs: {meta['analysis_dogs']}",
        f"- Included S6 dogs: {', '.join(meta['included_visual_paired_s6_dogs'])}",
        f"- Excluded S6 dogs without paired visual windows: {', '.join(meta['excluded_s6_dogs_without_visual_pairing'])}",
        "",
        "## Summary",
        "",
        "| Condition | Weighted F1 mean | Macro F1 mean | Accuracy mean | Delta vs full |",
        "|---|---:|---:|---:|---:|",
    ]
    for row in summary.itertuples(index=False):
        lines.append(
            f"| {row.condition_label} | {row.weighted_f1_mean:.3f} | {row.macro_f1_mean:.3f} | "
            f"{row.accuracy_mean:.3f} | {row.delta_vs_full_weighted_f1:+.3f} |"
        )
    lines.extend(
        [
            "",
            "Outputs:",
            "- ablation_summary.csv",
            "- ablation_fold_metrics.csv",
            "- ablation_per_class_metrics.csv",
            "- ablation_predictions.csv",
            "- ablation_selected_features_by_fold.csv",
            "- s6_modality_ablation_weighted_f1.png/svg",
        ]
    )
    (output_dir / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    df, meta = load_analysis_df(args)
    mp, thresholds, best_trial_number = load_best_params(args.best_params_json)

    fold_frames = []
    class_frames = []
    pred_frames = []
    selected_frames = []
    for cfg in MODALITY_CONFIGS:
        fold_df, class_df, pred_df, selected_df = evaluate_condition(
            df=df,
            condition=cfg,
            mp=mp,
            thresholds=thresholds,
            best_trial_number=best_trial_number,
            args=args,
        )
        fold_frames.append(fold_df)
        class_frames.append(class_df)
        pred_frames.append(pred_df)
        selected_frames.append(selected_df)
        print(f"{cfg['label']}: weighted F1={fold_df['weighted_f1'].mean():.4f}")

    fold_all = pd.concat(fold_frames, ignore_index=True).sort_values(["condition", "fold"])
    class_all = pd.concat(class_frames, ignore_index=True).sort_values(["condition", "fold", "label"])
    pred_all = pd.concat(pred_frames, ignore_index=True).sort_values(["condition", "fold", "session_key", "window_start_sec"])
    selected_all = pd.concat(selected_frames, ignore_index=True).sort_values(["condition", "fold", "rank"])
    summary = summarize(fold_all)

    fold_all.to_csv(args.output_dir / "ablation_fold_metrics.csv", index=False)
    class_all.to_csv(args.output_dir / "ablation_per_class_metrics.csv", index=False)
    pred_all.to_csv(args.output_dir / "ablation_predictions.csv", index=False)
    selected_all.to_csv(args.output_dir / "ablation_selected_features_by_fold.csv", index=False)
    summary.to_csv(args.output_dir / "ablation_summary.csv", index=False)
    args.manuscript_figures_dir.mkdir(parents=True, exist_ok=True)
    summary.to_csv(args.manuscript_figures_dir / "s6_modality_ablation_summary.csv", index=False)
    fold_all.to_csv(args.manuscript_figures_dir / "s6_modality_ablation_fold_metrics.csv", index=False)

    run_config = {
        "args": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
        "best_trial_number": int(best_trial_number),
        "best_trial_params_model": mp,
        "thresholds": {
            "thr_low": float(thresholds[0]),
            "thr_moderate": float(thresholds[1]),
            "thr_high": float(thresholds[2]),
        },
        "analysis_meta": meta,
    }
    (args.output_dir / "run_config.json").write_text(json.dumps(run_config, indent=2), encoding="utf-8")
    plot_summary(summary, args.output_dir, args.manuscript_figures_dir)
    write_report(args.output_dir, summary, meta)
    print(f"Wrote S6 modality ablation outputs to {args.output_dir}")


if __name__ == "__main__":
    main()
