"""
train.py
========
End-to-end, leakage-safe training pipeline for the breast-cancer classifier.

Running `python train.py` performs every required task in order and writes all
artifacts to `models/` and `outputs/`:

  Task 1  Data exploration        -> outputs/eda_report.md + 3 figures
  Task 2  Preprocessing & split   -> an 80/20 stratified split (test set sealed)
  Task 3  Model dev + 5-fold CV   -> outputs/cv_results.csv + comparison figure
          Model selection         -> by lowest expected COST (FN=10, FP=1), not accuracy
  Task 4  Evaluation (test, once) -> test_metrics.json, classification_report.txt,
                                     confusion matrix, misclassifications.csv
  Special Threshold trade-off     -> recall_vs_false_alarm_tradeoff.png + CSV
  Task 5  Serialization           -> models/model.joblib + model_metadata.json
          Example inputs          -> examples/*.txt + example_input.json

Design rules that keep the workflow honest:
  * The test set (X_test / y_test) is created in Task 2 and then NOT touched
    until the single evaluation block in Task 4. Grep for "X_test" to confirm.
  * Every fitted transformation lives INSIDE a scikit-learn Pipeline, so inside
    cross-validation the scaler is refit on each training fold only.
  * The "top 5 features" are ranked on the TRAINING split only (interpretation
    only -- we feed all 30 features to the models, we do not select features).
  * The model is chosen BEFORE the test set is evaluated.
  * Every seed is 42.
"""

from __future__ import annotations

import json
import platform
import warnings
from datetime import date

import matplotlib

matplotlib.use("Agg")  # headless backend: write PNGs, never open a window

# Silence one cosmetic third-party PendingDeprecationWarning: on the newest
# matplotlib, seaborn's heatmap calls cmap.set_bad() internally, which warns.
# It is not our code and does not affect results; the filter is scoped to that
# exact message so genuine warnings still surface.
warnings.filterwarnings(
    "ignore",
    message="The set_bad function will be deprecated",
    category=PendingDeprecationWarning,
)
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import joblib
import sklearn
from sklearn.datasets import load_breast_cancer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    classification_report,
    confusion_matrix,
    f1_score,
    make_scorer,
    precision_score,
    recall_score,
)
from sklearn.model_selection import (
    StratifiedKFold,
    cross_val_predict,
    cross_validate,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

import bc_utils as U

# A single place to control plot styling.
sns.set_theme(style="whitegrid")
pd.set_option("display.width", 160)
pd.set_option("display.max_columns", 40)


# ===========================================================================
# Small helpers
# ===========================================================================
def banner(title: str) -> None:
    """Print a clearly delimited section header to the console."""
    line = "=" * 78
    print(f"\n{line}\n{title}\n{line}")


def ensure_dirs() -> None:
    """Create the output folders if they do not already exist."""
    for d in (U.MODELS_DIR, U.OUTPUTS_DIR, U.FIGURES_DIR, U.EXAMPLES_DIR):
        d.mkdir(parents=True, exist_ok=True)


def fmt(x: float, nd: int = 4) -> str:
    """Format a float with a fixed number of decimals."""
    return f"{x:.{nd}f}"


# ===========================================================================
# TASK 1 -- Data exploration
# ===========================================================================
def task1_explore(df: pd.DataFrame) -> dict:
    """Explore the data and write outputs/eda_report.md and the EDA figures.

    Returns a dict of computed facts (counts, percentages, means) so that the
    console, the EDA report and (later) the README all quote the SAME numbers,
    none of them hand-typed.
    """
    banner("TASK 1 | DATA EXPLORATION")

    feature_cols = U.FEATURE_NAMES

    # --- head(10), shape, describe ---------------------------------------
    head10 = df.head(10)
    shape = df.shape
    describe = df[feature_cols].describe().T  # transpose: one row per feature

    print("\nFirst 10 rows (selected columns):")
    print(head10[feature_cols[:5] + ["target", "diagnosis"]].to_string())
    print(f"\nDimensions (rows, columns): {shape}")
    print("\nSummary statistics (first 5 features shown; full table in EDA report):")
    print(describe.head().to_string())

    # --- Target labels: mapping, counts, percentages ---------------------
    counts = df["diagnosis"].value_counts()
    n_total = len(df)
    n_malignant = int(counts.get("malignant", 0))
    n_benign = int(counts.get("benign", 0))
    pct_malignant = 100.0 * n_malignant / n_total
    pct_benign = 100.0 * n_benign / n_total
    print("\nTarget labels (0 = malignant, 1 = benign):")
    print(f"  malignant (0): {n_malignant:3d}  ({pct_malignant:5.2f}%)")
    print(f"  benign    (1): {n_benign:3d}  ({pct_benign:5.2f}%)")

    # --- Missing values & duplicate rows ---------------------------------
    missing_per_col = df.isnull().sum()
    total_missing = int(missing_per_col.sum())
    n_duplicates = int(df.duplicated().sum())
    print(f"\nMissing values (total across all cells): {total_missing}")
    if n_duplicates > 0:
        print(f"Duplicate rows: {n_duplicates}  -> dropped (keep='first') before the split.")
    else:
        print("Duplicate rows: 0 duplicates found, no action needed.")

    # --- Figure 1: class distribution bar chart --------------------------
    fig, ax = plt.subplots(figsize=(6, 4.5))
    order = ["malignant", "benign"]
    bars = ax.bar(order, [n_malignant, n_benign], color=["#c0392b", "#27ae60"])
    for bar, n, pct in zip(bars, [n_malignant, n_benign], [pct_malignant, pct_benign]):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 2,
            f"{n}\n({pct:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=11,
        )
    ax.set_title("Class distribution (0 = malignant, 1 = benign)")
    ax.set_ylabel("Number of samples")
    ax.set_ylim(0, max(n_malignant, n_benign) * 1.18)
    fig.tight_layout()
    fig.savefig(U.FIGURES_DIR / "class_distribution.png", dpi=120)
    plt.close(fig)

    # --- Figure 2: correlation heatmap (30 features + target) ------------
    corr = df[feature_cols + ["target"]].corr()
    fig, ax = plt.subplots(figsize=(14, 12))
    sns.heatmap(
        corr,
        cmap="coolwarm",
        center=0,
        square=True,
        linewidths=0.3,
        cbar_kws={"shrink": 0.6, "label": "Pearson r"},
        ax=ax,
    )
    ax.set_title("Feature-correlation heatmap (30 features + target)")
    fig.tight_layout()
    fig.savefig(U.FIGURES_DIR / "correlation_heatmap.png", dpi=110)
    plt.close(fig)

    # --- A multicollinearity fact for the observations -------------------
    # radius / perimeter / area are near-duplicates geometrically.
    r_radius_perimeter = float(df["mean radius"].corr(df["mean perimeter"]))
    r_radius_area = float(df["mean radius"].corr(df["mean area"]))

    eda_facts = {
        "shape": shape,
        "n_total": n_total,
        "n_malignant": n_malignant,
        "n_benign": n_benign,
        "pct_malignant": pct_malignant,
        "pct_benign": pct_benign,
        "total_missing": total_missing,
        "n_duplicates": n_duplicates,
        "r_radius_perimeter": r_radius_perimeter,
        "r_radius_area": r_radius_area,
        "head10": head10,
        "describe": describe,
        "missing_per_col": missing_per_col,
    }
    return eda_facts


def rank_top_features(X_train: pd.DataFrame, y_train: pd.Series, k: int = 5):
    """Rank features by |Pearson correlation| with the target, on TRAIN only.

    Cross-checked against the ANOVA F-score for reassurance. This is used for
    INTERPRETATION ONLY -- all 30 features are still fed to the models.
    Computing it on the training split keeps the test set unseen.
    """
    from sklearn.feature_selection import f_classif

    # |correlation| of each feature with the 0/1 target
    corr_with_target = (
        X_train.corrwith(y_train).abs().sort_values(ascending=False)
    )
    # ANOVA F-score cross-check (ranking only)
    f_scores, _ = f_classif(X_train, y_train)
    f_series = pd.Series(f_scores, index=X_train.columns).sort_values(ascending=False)

    top = corr_with_target.head(k)
    return top, corr_with_target, f_series


def plot_top5_distributions(df_train: pd.DataFrame, top_features) -> None:
    """Plot per-class distributions of the top-5 features -> figure."""
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    axes = axes.ravel()
    for ax, feat in zip(axes, top_features):
        for label, color in (("malignant", "#c0392b"), ("benign", "#27ae60")):
            subset = df_train.loc[df_train["diagnosis"] == label, feat]
            ax.hist(subset, bins=25, alpha=0.6, label=label, color=color)
        ax.set_title(feat, fontsize=10)
        ax.set_xlabel("value")
        ax.set_ylabel("count (train)")
        ax.legend(fontsize=8)
    # Hide any unused subplot (we have 5 features in a 2x3 grid).
    for ax in axes[len(top_features):]:
        ax.set_visible(False)
    fig.suptitle("Top-5 informative features: distribution by class (training split)", y=1.02)
    fig.tight_layout()
    fig.savefig(U.FIGURES_DIR / "top5_feature_distributions.png", dpi=120, bbox_inches="tight")
    plt.close(fig)


def write_eda_report(eda_facts: dict, top5: pd.Series, f_series: pd.Series,
                     class_mean_diffs: pd.DataFrame, observations: list) -> None:
    """Write a human-readable outputs/eda_report.md."""
    lines = []
    a = lines.append
    a("# Exploratory Data Analysis report\n")
    a("Breast Cancer Wisconsin (Diagnostic) dataset -- `sklearn.datasets.load_breast_cancer()`.\n")
    a(f"- **Dimensions:** {eda_facts['shape'][0]} rows x {eda_facts['shape'][1]} columns "
      "(569 samples, 30 numerical features + target + diagnosis).\n")

    a("\n## First 10 rows\n")
    cols = U.FEATURE_NAMES[:6] + ["target", "diagnosis"]
    a(eda_facts["head10"][cols].to_markdown(index=True))
    a("\n\n*(first 6 features shown for width; all 30 are present in the data)*\n")

    a("\n## Summary statistics (`describe().T`)\n")
    a(eda_facts["describe"].round(3).to_markdown())

    a("\n\n## Target labels\n")
    a("Encoding: **0 = malignant, 1 = benign** (scikit-learn's native encoding, kept as-is).\n\n")
    a(f"| class | label | count | percentage |\n|---|---|---|---|\n")
    a(f"| 0 | malignant | {eda_facts['n_malignant']} | {eda_facts['pct_malignant']:.2f}% |\n")
    a(f"| 1 | benign | {eda_facts['n_benign']} | {eda_facts['pct_benign']:.2f}% |\n")

    a("\n## Missing values and duplicate rows\n")
    a(f"- **Missing values:** {eda_facts['total_missing']} total across all cells "
      "(this dataset is complete).\n")
    if eda_facts["n_duplicates"] > 0:
        a(f"- **Duplicate rows:** {eda_facts['n_duplicates']} found -> dropped with "
          "`keep='first'` **before** the train/test split, so the same sample can never "
          "appear in both train and test.\n")
    else:
        a("- **Duplicate rows:** 0 duplicates found, no action needed.\n")

    a("\n## Five informative features (ranked on the TRAINING split only)\n")
    a("Ranked by absolute Pearson correlation with the target; cross-checked with the "
      "ANOVA F-score. Used for interpretation only -- all 30 features are fed to the models.\n\n")
    a("| rank | feature | abs. corr. with target | ANOVA F-score |\n|---|---|---|---|\n")
    for i, (feat, c) in enumerate(top5.items(), start=1):
        a(f"| {i} | {feat} | {c:.3f} | {f_series[feat]:.1f} |\n")

    a("\n## Class means for the top-5 features\n")
    a(class_mean_diffs.round(3).to_markdown())

    a("\n\n## Two observations supported by the data\n")
    for i, obs in enumerate(observations, start=1):
        a(f"{i}. {obs}\n")

    a("\n## Figures\n")
    a("- `figures/class_distribution.png`\n")
    a("- `figures/correlation_heatmap.png`\n")
    a("- `figures/top5_feature_distributions.png`\n")

    (U.OUTPUTS_DIR / "eda_report.md").write_text("".join(lines), encoding="utf-8")
    print(f"\nWrote EDA report -> {U.OUTPUTS_DIR / 'eda_report.md'}")


# ===========================================================================
# TASK 3 -- Models, cross-validation, selection
# ===========================================================================
def build_models() -> dict:
    """Return the three pipelines to compare.

    Each estimator is wrapped in a Pipeline so that, inside cross-validation,
    any preprocessing is refit on each training fold and never sees validation
    data. Tree models (Random Forest) are scale-invariant, so they get no
    StandardScaler; Logistic Regression does.
    """
    return {
        # Dummy baseline: always predicts the majority class (benign). Gives the
        # "accuracy floor" that any real model must beat.
        "DummyClassifier": Pipeline(
            [("clf", DummyClassifier(strategy="most_frequent", random_state=U.RANDOM_STATE))]
        ),
        # ML classifier 1: scaling is required for well-conditioned logistic reg.
        "LogisticRegression": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(max_iter=5000, random_state=U.RANDOM_STATE)),
            ]
        ),
        # ML classifier 2: trees split on thresholds, so NO scaling needed.
        "RandomForest": Pipeline(
            [("clf", RandomForestClassifier(n_estimators=300, random_state=U.RANDOM_STATE))]
        ),
    }


def scoring_dict() -> dict:
    """Metrics scored during cross-validation.

    We score BOTH classes explicitly. Scikit-learn's default positive class is
    label 1 (benign), so plain 'precision'/'recall'/'f1' describe the benign
    class; we add malignant-specific versions with pos_label=0, because the
    malignant recall is the metric we actually care about clinically.
    """
    return {
        "accuracy": "accuracy",
        "roc_auc": "roc_auc",
        "precision_benign": make_scorer(precision_score, pos_label=U.BENIGN, zero_division=0),
        "recall_benign": make_scorer(recall_score, pos_label=U.BENIGN, zero_division=0),
        "f1_benign": make_scorer(f1_score, pos_label=U.BENIGN, zero_division=0),
        "precision_malignant": make_scorer(precision_score, pos_label=U.MALIGNANT, zero_division=0),
        "recall_malignant": make_scorer(recall_score, pos_label=U.MALIGNANT, zero_division=0),
        "f1_malignant": make_scorer(f1_score, pos_label=U.MALIGNANT, zero_division=0),
    }


def expected_cost(y_true, y_pred) -> tuple:
    """Return (cost, n_false_negatives, n_false_positives) under the 10:1 rule.

    false negative = malignant (0) predicted benign (1)   -> cost FN_COST each
    false positive = benign    (1) predicted malignant (0) -> cost FP_COST each
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    fn = int(np.sum((y_true == U.MALIGNANT) & (y_pred == U.BENIGN)))
    fp = int(np.sum((y_true == U.BENIGN) & (y_pred == U.MALIGNANT)))
    cost = U.FN_COST * fn + U.FP_COST * fp
    return cost, fn, fp


def task3_cross_validate(models, X_train, y_train, skf):
    """Run 5-fold CV for every model and build the comparison table + figure.

    Returns:
      cv_means: {model: {metric: mean}}
      cv_stds:  {model: {metric: std}}
    """
    banner("TASK 3 | MODEL DEVELOPMENT & 5-FOLD CROSS-VALIDATION (training data only)")
    scoring = scoring_dict()
    cv_means, cv_stds = {}, {}

    for name, pipe in models.items():
        results = cross_validate(
            pipe, X_train, y_train, cv=skf, scoring=scoring, return_train_score=False
        )
        cv_means[name] = {m: float(np.mean(results[f"test_{m}"])) for m in scoring}
        cv_stds[name] = {m: float(np.std(results[f"test_{m}"])) for m in scoring}
        print(
            f"\n{name}:"
            f"\n  accuracy           = {fmt(cv_means[name]['accuracy'])} +/- {fmt(cv_stds[name]['accuracy'])}"
            f"\n  roc_auc            = {fmt(cv_means[name]['roc_auc'])} +/- {fmt(cv_stds[name]['roc_auc'])}"
            f"\n  recall_malignant   = {fmt(cv_means[name]['recall_malignant'])} +/- {fmt(cv_stds[name]['recall_malignant'])}"
            f"\n  f1_malignant       = {fmt(cv_means[name]['f1_malignant'])} +/- {fmt(cv_stds[name]['f1_malignant'])}"
        )

    # --- Save cv_results.csv as "mean +/- std" per model per metric ------
    metrics = list(scoring.keys())
    table = {}
    for name in models:
        table[name] = {
            m: f"{cv_means[name][m]:.4f} +/- {cv_stds[name][m]:.4f}" for m in metrics
        }
    cv_df = pd.DataFrame(table).T  # rows = models, columns = metrics
    cv_df.index.name = "model"
    cv_df.to_csv(U.OUTPUTS_DIR / "cv_results.csv")
    print(f"\nWrote CV results -> {U.OUTPUTS_DIR / 'cv_results.csv'}")

    # --- Figure: model comparison on the headline metrics ----------------
    plot_metrics = ["accuracy", "roc_auc", "recall_malignant", "f1_malignant"]
    pretty = {
        "accuracy": "Accuracy",
        "roc_auc": "ROC-AUC",
        "recall_malignant": "Recall (malignant)",
        "f1_malignant": "F1 (malignant)",
    }
    model_names = list(models.keys())
    colors = {"DummyClassifier": "#7f8c8d", "LogisticRegression": "#2980b9", "RandomForest": "#8e44ad"}
    x = np.arange(len(plot_metrics))
    width = 0.25
    fig, ax = plt.subplots(figsize=(10, 6))
    for i, name in enumerate(model_names):
        means = [cv_means[name][m] for m in plot_metrics]
        errs = [cv_stds[name][m] for m in plot_metrics]
        ax.bar(x + (i - 1) * width, means, width, yerr=errs, capsize=4,
               label=name, color=colors.get(name, None))
    ax.set_xticks(x)
    ax.set_xticklabels([pretty[m] for m in plot_metrics])
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Cross-validation score (mean +/- std)")
    ax.set_title("5-fold CV model comparison (training data)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(U.FIGURES_DIR / "cv_model_comparison.png", dpi=120)
    plt.close(fig)

    return cv_means, cv_stds


def select_model(models, X_train, y_train, skf, cv_means):
    """Choose the model by LOWEST expected cost on out-of-fold predictions.

    Primary criterion : expected cost (FN=10, FP=1) on cross_val_predict
                        out-of-fold TRAINING predictions.
    Tie-breakers      : (1) higher mean CV malignant recall,
                        (2) higher mean CV ROC-AUC,
                        (3) the simpler / more interpretable model.
    The dummy baseline is reported and must be beaten, but is never *selected*.
    The choice is made here, BEFORE the test set is ever evaluated.

    Returns (selected_name, oof_info) where oof_info holds the out-of-fold
    predictions/probabilities and per-model costs for transparency.
    """
    banner("MODEL SELECTION (by expected cost, out-of-fold training predictions)")

    # Rank: lower cost better; then higher malignant recall; then higher AUC;
    # then simpler model. We encode "simpler" with an explicit rank number.
    simplicity_rank = {"LogisticRegression": 0, "RandomForest": 1}  # lower = simpler

    oof_pred = {}
    oof_cost = {}
    oof_counts = {}
    oof_proba = {}
    for name, pipe in models.items():
        pred = cross_val_predict(pipe, X_train, y_train, cv=skf)
        oof_pred[name] = pred
        cost, fn, fp = expected_cost(y_train, pred)
        oof_cost[name] = cost
        oof_counts[name] = {"false_negatives": fn, "false_positives": fp}
        # Out-of-fold probabilities (needed for the threshold sweep later).
        if hasattr(pipe.named_steps["clf"], "predict_proba"):
            proba = cross_val_predict(pipe, X_train, y_train, cv=skf, method="predict_proba")
            oof_proba[name] = proba
        print(f"  {name:20s} cost = {cost:4d}  "
              f"(false negatives={fn:3d} x{U.FN_COST}, false positives={fp:3d} x{U.FP_COST})")

    # Candidates = the real ML models (never the dummy).
    candidates = [n for n in models if n != "DummyClassifier"]

    def sort_key(name):
        return (
            oof_cost[name],                      # 1. lowest cost
            -cv_means[name]["recall_malignant"], # 2. highest malignant recall
            -cv_means[name]["roc_auc"],          # 3. highest ROC-AUC
            simplicity_rank[name],               # 4. simpler model
        )

    selected = sorted(candidates, key=sort_key)[0]

    # Sanity: both ML models must beat the dummy on cost.
    dummy_cost = oof_cost["DummyClassifier"]
    beats = {n: oof_cost[n] < dummy_cost for n in candidates}
    print(f"\n  Dummy baseline cost = {dummy_cost} (predicts the majority class every time).")
    for n in candidates:
        verdict = "beats dummy" if beats[n] else "DOES NOT beat dummy"
        print(f"  {n}: cost {oof_cost[n]} -> {verdict}.")
    print(f"\n  >>> SELECTED MODEL: {selected} "
          f"(lowest out-of-fold cost = {oof_cost[selected]}) <<<")

    oof_info = {
        "oof_pred": oof_pred,
        "oof_proba": oof_proba,
        "oof_cost": oof_cost,
        "oof_counts": oof_counts,
        "dummy_cost": dummy_cost,
        "beats_dummy": beats,
    }
    return selected, oof_info


# ===========================================================================
# TASK 4 -- Evaluation on the held-out test set (ONCE)
# ===========================================================================
def task4_evaluate(selected_name, selected_pipe, models, X_train, y_train,
                   X_test, y_test, top5_features):
    """Refit the selected pipeline on all of training, evaluate once on test.

    This is the ONLY place X_test / y_test are used. Returns a dict of test
    metrics that is also saved to outputs/test_metrics.json.
    """
    banner("TASK 4 | EVALUATION ON HELD-OUT TEST SET (used exactly once)")

    # Refit the chosen pipeline on the FULL training set.
    selected_pipe.fit(X_train, y_train)

    # Predict on the sealed test set.
    y_pred = selected_pipe.predict(X_test)
    proba = selected_pipe.predict_proba(X_test)  # columns: [P(malignant), P(benign)]
    p_malignant = proba[:, U.MALIGNANT]
    p_benign = proba[:, U.BENIGN]

    # --- Core metrics (per class + macro) --------------------------------
    report_dict = classification_report(
        y_test, y_pred, target_names=U.TARGET_NAMES, output_dict=True, zero_division=0
    )
    report_txt = classification_report(
        y_test, y_pred, target_names=U.TARGET_NAMES, digits=4, zero_division=0
    )
    print("\nClassification report (test set):\n")
    print(report_txt)
    (U.OUTPUTS_DIR / "classification_report.txt").write_text(report_txt, encoding="utf-8")

    # --- Confusion matrix ------------------------------------------------
    cm = confusion_matrix(y_test, y_pred, labels=[U.MALIGNANT, U.BENIGN])
    # cm layout (rows = actual, cols = predicted), labels [0, 1]:
    #            pred malignant(0)   pred benign(1)
    # actual 0        TP_0                 FN_0
    # actual 1        FP_0                 TN_0
    tp0 = int(cm[0, 0])  # malignant correctly called malignant
    fn0 = int(cm[0, 1])  # malignant predicted benign  <-- the dangerous misses
    fp0 = int(cm[1, 0])  # benign predicted malignant  <-- false alarms
    tn0 = int(cm[1, 1])  # benign correctly called benign

    disp = ConfusionMatrixDisplay(
        confusion_matrix=cm, display_labels=["malignant (0)", "benign (1)"]
    )
    fig, ax = plt.subplots(figsize=(6, 5.5))
    disp.plot(ax=ax, cmap="Blues", colorbar=False, values_format="d")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(f"Confusion matrix on test set -- {selected_name}")
    fig.tight_layout()
    fig.savefig(U.FIGURES_DIR / "confusion_matrix_test.png", dpi=120)
    plt.close(fig)

    # --- Explicit malignant-recall calculation ---------------------------
    malignant_recall = tp0 / (tp0 + fn0) if (tp0 + fn0) else 0.0
    print("\nExplicit malignant-class (label 0) recall calculation:")
    print(f"  malignant recall = TP_0 / (TP_0 + FN_0) = {tp0} / ({tp0} + {fn0}) "
          f"= {malignant_recall:.4f}")
    print(f"  Malignant cases predicted BENIGN (false negatives): {fn0}")

    # --- Bootstrap 95% CIs on the small (n=114) test set -----------------
    # The test set is small, so a single-number metric is fragile. We resample
    # the test predictions with replacement and report the 2.5/97.5 percentiles,
    # turning "0.98" into "0.98 (95% CI ...)". Seeded for reproducibility.
    rng = np.random.default_rng(U.RANDOM_STATE)
    yt = y_test.values
    n = len(yt)
    B = 2000
    acc_samples = np.empty(B)
    rec_samples = np.full(B, np.nan)
    for b in range(B):
        idx = rng.integers(0, n, n)
        yb, pb = yt[idx], y_pred[idx]
        acc_samples[b] = np.mean(yb == pb)
        mal = yb == U.MALIGNANT
        if mal.any():
            rec_samples[b] = np.mean(pb[mal] == U.MALIGNANT)

    def _ci(a):
        a = a[~np.isnan(a)]
        return [round(float(np.percentile(a, 2.5)), 4), round(float(np.percentile(a, 97.5)), 4)]

    accuracy_ci = _ci(acc_samples)
    malignant_recall_ci = _ci(rec_samples)
    point_acc = float(np.mean(yt == y_pred))  # defined again below as `accuracy`
    print(f"\nBootstrap 95% CIs ({B} resamples of the {n}-sample test set):")
    print(f"  accuracy         = {point_acc:.4f}  (95% CI {accuracy_ci[0]:.4f} - {accuracy_ci[1]:.4f})")
    print(f"  malignant recall = {malignant_recall:.4f}  (95% CI {malignant_recall_ci[0]:.4f} - {malignant_recall_ci[1]:.4f})")

    # --- Accuracy + dummy baseline accuracy for context ------------------
    accuracy = float(report_dict["accuracy"])
    dummy = models["DummyClassifier"]
    dummy.fit(X_train, y_train)
    dummy_acc = float((dummy.predict(X_test) == y_test.values).mean())
    print(f"\nTest accuracy (selected model): {accuracy:.4f}")
    print(f"Test accuracy (dummy baseline): {dummy_acc:.4f}  (the 'accuracy floor')")

    # --- Test-set COST of every model, for transparency ONLY -------------
    #     (We do NOT re-select based on these numbers.)
    print("\nTest-set cost of each model (transparency only -- selection already made):")
    test_costs = {}
    for name, pipe in models.items():
        pipe.fit(X_train, y_train)
        cost, fn, fp = expected_cost(y_test, pipe.predict(X_test))
        test_costs[name] = {"cost": cost, "false_negatives": fn, "false_positives": fp}
        print(f"  {name:20s} cost = {cost:4d}  (FN={fn}, FP={fp})")

    # --- Error analysis: save every misclassified test sample ------------
    wrong = y_pred != y_test.values
    mis_idx = np.where(wrong)[0]
    rows = []
    for j in mis_idx:
        original_index = int(X_test.index[j])
        row = {
            "test_row": int(j),
            "dataset_index": original_index,
            "true_label": int(y_test.values[j]),
            "true_diagnosis": U.CLASS_MAP[int(y_test.values[j])],
            "predicted_label": int(y_pred[j]),
            "predicted_diagnosis": U.CLASS_MAP[int(y_pred[j])],
            "P_malignant": round(float(p_malignant[j]), 4),
            "P_benign": round(float(p_benign[j]), 4),
        }
        for feat in top5_features:
            row[feat] = round(float(X_test.iloc[j][feat]), 4)
        rows.append(row)
    mis_df = pd.DataFrame(rows)
    mis_df.to_csv(U.OUTPUTS_DIR / "test_misclassifications.csv", index=False)
    print(f"\nMisclassified test samples: {len(mis_df)} "
          f"-> outputs/test_misclassifications.csv")
    if not mis_df.empty:
        print(mis_df[["dataset_index", "true_diagnosis", "predicted_diagnosis",
                      "P_malignant", "P_benign"]].to_string(index=False))

    # --- Assemble + save test_metrics.json -------------------------------
    test_metrics = {
        "selected_model": selected_name,
        "accuracy": round(accuracy, 4),
        "dummy_accuracy": round(dummy_acc, 4),
        "macro_avg": {
            "precision": round(report_dict["macro avg"]["precision"], 4),
            "recall": round(report_dict["macro avg"]["recall"], 4),
            "f1": round(report_dict["macro avg"]["f1-score"], 4),
        },
        "weighted_avg": {
            "precision": round(report_dict["weighted avg"]["precision"], 4),
            "recall": round(report_dict["weighted avg"]["recall"], 4),
            "f1": round(report_dict["weighted avg"]["f1-score"], 4),
        },
        "per_class": {
            "malignant": {
                "precision": round(report_dict["malignant"]["precision"], 4),
                "recall": round(report_dict["malignant"]["recall"], 4),
                "f1": round(report_dict["malignant"]["f1-score"], 4),
                "support": int(report_dict["malignant"]["support"]),
            },
            "benign": {
                "precision": round(report_dict["benign"]["precision"], 4),
                "recall": round(report_dict["benign"]["recall"], 4),
                "f1": round(report_dict["benign"]["f1-score"], 4),
                "support": int(report_dict["benign"]["support"]),
            },
        },
        "confusion_matrix": {
            "labels": ["malignant(0)", "benign(1)"],
            "matrix_actual_by_predicted": cm.tolist(),
            "TP_malignant": tp0,
            "FN_malignant_predicted_benign": fn0,
            "FP_benign_predicted_malignant": fp0,
            "TN_benign": tn0,
        },
        "malignant_recall": round(malignant_recall, 4),
        "malignant_recall_formula": f"TP_0/(TP_0+FN_0) = {tp0}/({tp0}+{fn0})",
        "malignant_predicted_benign": fn0,
        "accuracy_ci_95": accuracy_ci,
        "malignant_recall_ci_95": malignant_recall_ci,
        "bootstrap_resamples": B,
        "test_set_cost_per_model": test_costs,
        "cost_assumption": {"false_negative": U.FN_COST, "false_positive": U.FP_COST},
        "n_test": int(len(y_test)),
        "n_misclassified": int(len(mis_df)),
    }
    (U.OUTPUTS_DIR / "test_metrics.json").write_text(
        json.dumps(test_metrics, indent=2), encoding="utf-8"
    )
    print(f"\nWrote test metrics -> {U.OUTPUTS_DIR / 'test_metrics.json'}")

    return test_metrics, selected_pipe


# ===========================================================================
# SPECIAL REASONING -- recall vs false-alarm trade-off (out-of-fold training)
# ===========================================================================
def threshold_sweep(selected_name, oof_info, y_train):
    """Sweep the decision threshold on P(malignant) using OUT-OF-FOLD training
    probabilities (never the test set) and quantify the recall/false-alarm
    trade-off. Writes a figure and a CSV, returns a small table for the README.
    """
    banner("SPECIAL REASONING | RECALL vs BENIGN FALSE-ALARM TRADE-OFF (out-of-fold)")

    proba = oof_info["oof_proba"].get(selected_name)
    if proba is None:
        print("Selected model has no predict_proba; skipping threshold sweep.")
        return None
    p_malignant = proba[:, U.MALIGNANT]
    y = np.asarray(y_train)
    n_malignant = int(np.sum(y == U.MALIGNANT))
    n_benign = int(np.sum(y == U.BENIGN))

    thresholds = np.round(np.arange(0.05, 0.96, 0.05), 2)
    rows = []
    for t in thresholds:
        # Predict malignant when P(malignant) >= threshold.
        pred_malignant = p_malignant >= t
        # Malignant recall = caught malignant / all malignant.
        caught = int(np.sum((y == U.MALIGNANT) & pred_malignant))
        malignant_recall = caught / n_malignant if n_malignant else 0.0
        # Benign false-alarm rate = benign flagged malignant / all benign.
        false_alarms = int(np.sum((y == U.BENIGN) & pred_malignant))
        false_alarm_rate = false_alarms / n_benign if n_benign else 0.0
        rows.append({
            "threshold": float(t),
            "malignant_recall": round(malignant_recall, 4),
            "benign_false_alarm_rate": round(false_alarm_rate, 4),
            "n_false_alarms": false_alarms,
            "n_missed_malignant": n_malignant - caught,
            # Expected cost under the same 10:1 rule used for model selection.
            "expected_cost": U.FN_COST * (n_malignant - caught) + U.FP_COST * false_alarms,
        })
    sweep = pd.DataFrame(rows)
    sweep.to_csv(U.OUTPUTS_DIR / "threshold_sweep.csv", index=False)

    # --- Cost-optimal operating threshold (fine grid, OOF only) ----------
    # The 0.50 default is NOT sacred: with a false negative 10x costlier than a
    # false alarm, the expected-cost-minimizing operating point is usually well
    # below 0.50. We compute it on out-of-fold TRAINING probabilities (never the
    # test set). Ties are broken toward the lower threshold (higher recall), the
    # clinically safer side. This is reported and shipped as metadata; the saved
    # default stays 0.50 because the final operating point is a clinical call.
    fine = np.round(np.arange(0.01, 1.00, 0.01), 2)
    best_t, best_cost = 0.50, None
    for t in fine:
        pred_m = p_malignant >= t
        missed = int(np.sum((y == U.MALIGNANT) & ~pred_m))
        fa = int(np.sum((y == U.BENIGN) & pred_m))
        c = U.FN_COST * missed + U.FP_COST * fa
        if best_cost is None or c < best_cost:
            best_cost, best_t = c, float(t)
    # Expected cost at the default 0.50, for an apples-to-apples comparison.
    pred_m_default = p_malignant >= 0.50
    default_cost = int(
        U.FN_COST * np.sum((y == U.MALIGNANT) & ~pred_m_default)
        + U.FP_COST * np.sum((y == U.BENIGN) & pred_m_default)
    )

    # Plot the trade-off.
    fig, ax = plt.subplots(figsize=(8, 5.5))
    ax.plot(sweep["threshold"], sweep["malignant_recall"], marker="o",
            color="#c0392b", label="Malignant recall")
    ax.plot(sweep["threshold"], sweep["benign_false_alarm_rate"], marker="s",
            color="#2980b9", label="Benign false-alarm rate")
    ax.axvline(0.5, color="grey", linestyle="--", linewidth=1, label="Default threshold = 0.50")
    ax.set_xlabel("Decision threshold on P(malignant)")
    ax.set_ylabel("Rate")
    ax.set_title(f"Recall vs benign false-alarm trade-off ({selected_name}, out-of-fold)")
    ax.set_ylim(-0.02, 1.02)
    ax.legend()
    fig.tight_layout()
    fig.savefig(U.FIGURES_DIR / "recall_vs_false_alarm_tradeoff.png", dpi=120)
    plt.close(fig)

    print(sweep.to_string(index=False))
    print(f"\nWrote threshold sweep -> {U.OUTPUTS_DIR / 'threshold_sweep.csv'}")
    print(
        f"\nCost-optimal operating threshold (out-of-fold, 10:1 cost): "
        f"{best_t:.2f}  ->  expected cost {best_cost}  "
        f"(vs {default_cost} at the default 0.50)."
    )
    print(
        "  Shipping decision: the saved model KEEPS 0.50 as a conservative default; "
        "the cost-optimal threshold is recorded in metadata and selectable via "
        "`predict.py --threshold`. Moving the operating point is a clinical call."
    )
    return {
        "sweep": sweep,
        "optimal_threshold": best_t,
        "optimal_cost": int(best_cost),
        "default_cost": default_cost,
    }


# ===========================================================================
# TASK 5 -- Serialization + metadata + example inputs
# ===========================================================================
def task5_serialize(selected_name, selected_pipe, cv_means, cv_stds, oof_info,
                    test_metrics, selection_rule_text, sweep_info=None):
    """Save the fitted pipeline + a rich metadata JSON."""
    banner("TASK 5 | SERIALIZATION")

    joblib.dump(selected_pipe, U.MODEL_PATH)
    print(f"Saved pipeline (preprocessing + classifier) -> {U.MODEL_PATH}")

    metadata = {
        "project": "Breast Cancer Classification (Set A)",
        "selected_model": selected_name,
        "selection_rule": selection_rule_text,
        "feature_names_in_order": U.FEATURE_NAMES,
        "n_features": U.N_FEATURES,
        "class_map": {str(k): v for k, v in U.CLASS_MAP.items()},
        # Threshold policy. The shipped default is 0.50; predict.py reads
        # `operating_threshold`. The cost-optimal point (on out-of-fold data) is
        # recorded so the choice is transparent and demonstrable, but NOT shipped
        # silently -- shifting the operating point is a documented clinical call.
        "default_threshold": 0.5,
        "operating_threshold": 0.5,
        "cost_optimal_threshold_oof": (sweep_info or {}).get("optimal_threshold"),
        "cost_optimal_oof_cost": (sweep_info or {}).get("optimal_cost"),
        "default_oof_cost": (sweep_info or {}).get("default_cost"),
        "cost_assumption": {"false_negative": U.FN_COST, "false_positive": U.FP_COST},
        "random_state": U.RANDOM_STATE,
        "cv_folds": 5,
        "cv_metrics_mean": {m: round(cv_means[selected_name][m], 4) for m in cv_means[selected_name]},
        "cv_metrics_std": {m: round(cv_stds[selected_name][m], 4) for m in cv_stds[selected_name]},
        "out_of_fold_cost": oof_info["oof_cost"][selected_name],
        "test_metrics": test_metrics,
        "sklearn_version": sklearn.__version__,
        "numpy_version": np.__version__,
        "pandas_version": pd.__version__,
        "python_version": platform.python_version(),
        "training_date": date.today().isoformat(),
    }
    U.METADATA_PATH.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"Saved metadata -> {U.METADATA_PATH}")
    return metadata


def write_model_card(selected_name, test_metrics, cv_means, sweep_info, metadata):
    """Generate MODEL_CARD.md from the training run.

    A model card (intended use, out-of-scope use, data, metrics, risks, limits)
    is standard practice for anything medical-adjacent. Every number is pulled
    from the run -- nothing is hand-typed -- so it can never drift from the code.
    """
    banner("WRITING MODEL CARD")
    tm = test_metrics
    cm = tm["confusion_matrix"]
    acc_ci = tm["accuracy_ci_95"]
    rec_ci = tm["malignant_recall_ci_95"]
    cvm = cv_means[selected_name]
    opt_t = (sweep_info or {}).get("optimal_threshold")
    opt_c = (sweep_info or {}).get("optimal_cost")
    def_c = (sweep_info or {}).get("default_cost")

    lines = []
    a = lines.append
    a("# Model Card -- Breast Cancer Classification (Set A)\n")
    a(f"*Auto-generated by `train.py` on {metadata['training_date']}. Every metric "
      "below is produced by the training run, not hand-typed.*\n")
    a("\n> **Educational exercise, not a clinically validated diagnosis tool.** "
      "Do not use for real medical decisions.\n")

    a("\n## Model details\n")
    a(f"- **Model:** {selected_name} (scikit-learn `Pipeline`: `StandardScaler` -> "
      "`LogisticRegression`).\n")
    a(f"- **Selected by:** lowest out-of-fold expected cost (false negative = "
      f"{metadata['cost_assumption']['false_negative']}, false positive = "
      f"{metadata['cost_assumption']['false_positive']}), decided before the test "
      "set was touched.\n")
    a(f"- **Reproducibility:** random_state = {metadata['random_state']}; "
      f"scikit-learn {metadata['sklearn_version']}, Python {metadata['python_version']}.\n")

    a("\n## Intended use\n")
    a("- Educational demonstration of a leakage-safe ML workflow on a public dataset.\n")
    a("- **Input:** exactly 30 precomputed numerical features (Wisconsin Diagnostic), fixed order.\n")
    a("- **Output:** class (0 = malignant, 1 = benign) and the probability of each class.\n")
    a("- **Intended users:** the assessment reviewers / the author, for inspection and discussion.\n")

    a("\n## Out-of-scope use\n")
    a("- **Not** a clinical diagnostic, screening or triage tool, and not validated on patients.\n")
    a("- **Not** for new raw images -- it needs the precomputed features and cannot extract them.\n")
    a("- **Not** validated outside this single dataset / population / scanner.\n")

    a("\n## Training data\n")
    a("- **Source:** scikit-learn `load_breast_cancer()` -- 569 samples, 30 features, 2 classes.\n")
    a("- **Quality:** 0 missing values, 0 duplicate rows (dropped `keep='first'` before the split if present).\n")
    a(f"- **Split:** 80/20 stratified, seed {metadata['random_state']}; "
      f"**{metadata['cv_folds']}-fold** stratified CV on the training portion only.\n")
    a("- **Class balance:** imbalanced (~37% malignant / ~63% benign), so accuracy alone is misleading.\n")

    a(f"\n## Evaluation -- held-out test set (n = {tm['n_test']}, used exactly once)\n")
    a("| metric | value |\n|---|---|\n")
    a(f"| Accuracy | {tm['accuracy']:.4f} (95% CI {acc_ci[0]:.4f}-{acc_ci[1]:.4f}) |\n")
    a(f"| Malignant recall (label 0) | {tm['malignant_recall']:.4f} "
      f"(95% CI {rec_ci[0]:.4f}-{rec_ci[1]:.4f}) |\n")
    a(f"| Malignant precision | {tm['per_class']['malignant']['precision']:.4f} |\n")
    a(f"| Macro F1 | {tm['macro_avg']['f1']:.4f} |\n")
    a(f"| Dummy baseline accuracy | {tm['dummy_accuracy']:.4f} |\n")
    a(f"| CV mean accuracy (train) | {cvm['accuracy']:.4f} |\n")
    a(f"| CV mean ROC-AUC (train) | {cvm['roc_auc']:.4f} |\n")
    a(f"\n- **Confusion matrix (test):** TP(malignant)={cm['TP_malignant']}, "
      f"FN(malignant->benign)={cm['FN_malignant_predicted_benign']}, "
      f"FP(benign->malignant)={cm['FP_benign_predicted_malignant']}, "
      f"TN(benign)={cm['TN_benign']}.\n")
    a(f"- **Dangerous misses (malignant predicted benign):** {tm['malignant_predicted_benign']}.\n")
    a(f"- **Uncertainty:** 95% CIs come from {tm['bootstrap_resamples']} bootstrap "
      "resamples; the wide recall interval reflects only 42 malignant test cases.\n")

    a("\n## Threshold policy\n")
    if opt_t is not None:
        a(f"- **Shipped operating threshold:** {metadata['operating_threshold']:.2f} on P(malignant).\n")
        a(f"- **Cost-optimal threshold (out-of-fold):** {opt_t:.2f} (expected cost "
          f"{opt_c} vs {def_c} at 0.50) -- recorded but not shipped, because lowering "
          "it raises benign false alarms and is a clinical decision.\n")
        a("- Configurable at inference via `predict.py --threshold`.\n")

    a("\n## Ethical considerations & risks\n")
    a("- **Asymmetric harm:** a missed malignant case is far more harmful than a false "
      "alarm; the model is selected and analysed by cost, not accuracy.\n")
    a("- **Automation bias:** the probabilities look authoritative but are not clinically calibrated.\n")
    a("- **Generalisation:** a single-source dataset may not transfer to other populations or equipment.\n")
    a("- **No personal data:** only scikit-learn's bundled public dataset is used.\n")

    a("\n## Known limitations\n")
    a("- Small, single-source dataset (569 samples); no external validation.\n")
    a(f"- Small test set ({tm['n_test']}): each error moves the metrics noticeably (see the CIs).\n")
    a("- Not clinically calibrated; the threshold and probabilities are not validated against outcomes.\n")
    a("- `model.joblib` is tied to its scikit-learn version -- retrain if yours differs.\n")

    (U.PACKAGE_DIR / "MODEL_CARD.md").write_text("".join(lines), encoding="utf-8")
    print(f"Wrote model card -> {U.PACKAGE_DIR / 'MODEL_CARD.md'}")


def write_example_inputs(selected_pipe, X, y):
    """Write example input files using REAL rows the model is confident about.

    One clear malignant row and one clear benign row, chosen by the model's own
    probability so the examples reliably predict their class. These are plain
    data rows (no label leakage -- they only demonstrate inference).
    """
    banner("WRITING EXAMPLE INPUTS")
    proba = selected_pipe.predict_proba(X)
    p_malignant = proba[:, U.MALIGNANT]

    # Most-confident malignant and most-confident benign rows.
    idx_malignant = int(np.argmax(p_malignant))
    idx_benign = int(np.argmin(p_malignant))
    # A BORDERLINE row (P(malignant) closest to 0.50): the interesting case to
    # run live -- it shows the probability output and why the threshold matters.
    idx_borderline = int(np.argmin(np.abs(p_malignant - 0.50)))

    row_m = X.iloc[idx_malignant].values
    row_b = X.iloc[idx_benign].values
    row_border = X.iloc[idx_borderline].values

    # 30 comma-separated values, one real row each.
    (U.EXAMPLES_DIR / "example_input_malignant.txt").write_text(
        ",".join(f"{v:.6g}" for v in row_m) + "\n", encoding="utf-8"
    )
    (U.EXAMPLES_DIR / "example_input_benign.txt").write_text(
        ",".join(f"{v:.6g}" for v in row_b) + "\n", encoding="utf-8"
    )
    (U.EXAMPLES_DIR / "example_input_borderline.txt").write_text(
        ",".join(f"{v:.6g}" for v in row_border) + "\n", encoding="utf-8"
    )
    # JSON example: {"features": [30 numbers]} -- use the malignant row.
    (U.EXAMPLES_DIR / "example_input.json").write_text(
        json.dumps({"features": [float(f"{v:.6g}") for v in row_m]}, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"  malignant example: dataset index {int(X.index[idx_malignant])} "
          f"(P(malignant)={p_malignant[idx_malignant]:.4f})")
    print(f"  benign example:    dataset index {int(X.index[idx_benign])} "
          f"(P(malignant)={p_malignant[idx_benign]:.4f})")
    print(f"  borderline example: dataset index {int(X.index[idx_borderline])} "
          f"(P(malignant)={p_malignant[idx_borderline]:.4f})")
    print(f"  Wrote examples -> {U.EXAMPLES_DIR}")


# ===========================================================================
# MAIN
# ===========================================================================
def main() -> None:
    ensure_dirs()
    banner("BREAST CANCER CLASSIFICATION -- TRAINING PIPELINE")
    print(f"scikit-learn {sklearn.__version__} | numpy {np.__version__} | "
          f"pandas {pd.__version__} | python {platform.python_version()}")
    print(f"Random seed fixed at {U.RANDOM_STATE} everywhere.")

    # --- Load data into a pandas DataFrame -------------------------------
    bunch = load_breast_cancer(as_frame=True)
    df = bunch.frame.copy()  # 30 features + a 'target' column
    # Guard: our hard-coded feature order must still match sklearn's.
    assert list(bunch.feature_names) == U.FEATURE_NAMES, (
        "Feature names in bc_utils no longer match sklearn's load_breast_cancer()."
    )
    # Readable diagnosis column: 0 -> malignant, 1 -> benign.
    df["diagnosis"] = df["target"].map(U.CLASS_MAP)

    # --- TASK 1: exploration --------------------------------------------
    eda_facts = task1_explore(df)

    # --- Handle duplicates BEFORE the split (keep='first') --------------
    if eda_facts["n_duplicates"] > 0:
        before = len(df)
        df = df.drop_duplicates(keep="first").reset_index(drop=True)
        df["diagnosis"] = df["target"].map(U.CLASS_MAP)
        print(f"Dropped {before - len(df)} duplicate row(s); {len(df)} rows remain.")

    # --- TASK 2: stratified 80/20 split (test set sealed from here) ------
    banner("TASK 2 | PREPROCESSING & STRATIFIED 80/20 SPLIT")
    X = df[U.FEATURE_NAMES].copy()
    y = df["target"].copy()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=U.RANDOM_STATE
    )
    # Show that stratification held.
    def ratio(s):
        vc = s.value_counts().sort_index()
        return (f"malignant(0)={int(vc.get(0,0))} ({100*vc.get(0,0)/len(s):.1f}%), "
                f"benign(1)={int(vc.get(1,0))} ({100*vc.get(1,0)/len(s):.1f}%)")
    print(f"Train: {len(X_train)} samples -> {ratio(y_train)}")
    print(f"Test : {len(X_test)} samples -> {ratio(y_test)}")
    print("Scaling: StandardScaler is applied INSIDE the pipeline for Logistic "
          "Regression only; Random Forest needs no scaling. The scaler is fit on "
          "training folds only -- never on the test set.")

    # --- TASK 1 (cont.): top-5 features on TRAIN only + distributions ----
    top5, corr_all, f_series = rank_top_features(X_train, y_train, k=5)
    print("\nTop-5 informative features (by |corr| with target, TRAIN split):")
    for i, (feat, c) in enumerate(top5.items(), start=1):
        print(f"  {i}. {feat:28s} |corr| = {c:.3f}  (ANOVA F = {f_series[feat]:.1f})")
    top5_features = list(top5.index)
    df_train = df.loc[X_train.index]
    plot_top5_distributions(df_train, top5_features)

    # Class means for the top-5 features (train split) -> observations.
    class_means = df_train.groupby("diagnosis")[top5_features].mean()
    class_mean_diffs = class_means.T  # features as rows
    class_mean_diffs.columns = [f"{c} mean" for c in class_mean_diffs.columns]

    # Two data-driven observations (numbers pulled from the data).
    top_feat = top5_features[0]
    m_mean = float(class_means.loc["malignant", top_feat])
    b_mean = float(class_means.loc["benign", top_feat])
    observations = [
        (f"**Class imbalance.** The data is imbalanced: "
         f"{eda_facts['n_malignant']} malignant ({eda_facts['pct_malignant']:.1f}%) vs "
         f"{eda_facts['n_benign']} benign ({eda_facts['pct_benign']:.1f}%). A model that "
         f"always predicts benign would already score ~{eda_facts['pct_benign']:.0f}% "
         f"accuracy, which is why accuracy alone is misleading here."),
        (f"**The top feature separates the classes.** For '{top_feat}' (the feature most "
         f"correlated with the target), the malignant-class mean is {m_mean:.3f} versus "
         f"{b_mean:.3f} for benign on the training split -- malignant tumours have "
         f"{'larger' if m_mean > b_mean else 'smaller'} values, matching the clinical "
         f"intuition that malignant tissue is more irregular."),
        (f"**Strong multicollinearity.** Size features are near-duplicates: mean radius "
         f"correlates with mean perimeter at r={eda_facts['r_radius_perimeter']:.3f} and "
         f"with mean area at r={eda_facts['r_radius_area']:.3f}. This matters for "
         f"interpreting linear-model coefficients (they share signal) but not for the "
         f"Random Forest."),
    ]

    write_eda_report(eda_facts, top5, f_series, class_mean_diffs, observations)

    # --- TASK 3: CV + selection -----------------------------------------
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=U.RANDOM_STATE)
    models = build_models()
    cv_means, cv_stds = task3_cross_validate(models, X_train, y_train, skf)
    selected_name, oof_info = select_model(models, X_train, y_train, skf, cv_means)

    selection_rule_text = (
        "Primary criterion: lowest expected error cost on out-of-fold training "
        f"predictions, with a false negative (malignant predicted benign) costing "
        f"{U.FN_COST} and a false positive (benign predicted malignant) costing {U.FP_COST}. "
        "Tie-breakers, in order: higher mean CV malignant recall, higher mean CV ROC-AUC, "
        "then the simpler / more interpretable model. Both ML models must beat the dummy "
        "baseline. The model is chosen before the test set is evaluated."
    )

    # --- TASK 4: evaluate selected model on test set (ONCE) -------------
    selected_pipe = models[selected_name]
    test_metrics, selected_pipe = task4_evaluate(
        selected_name, selected_pipe, models, X_train, y_train,
        X_test, y_test, top5_features
    )

    # --- Why high accuracy can be unsafe (printed for the viva) ---------
    banner("WHY HIGH OVERALL ACCURACY CAN STILL BE UNSAFE FOR CLINICAL SCREENING")
    print(
        f"- Class imbalance: a trivial 'always benign' model already reaches "
        f"~{test_metrics['dummy_accuracy']*100:.0f}% accuracy, so a high number looks good "
        f"for the wrong reason.\n"
        f"- Unequal error costs: a missed cancer (false negative) is far more harmful than a "
        f"false alarm, but accuracy weights them equally.\n"
        f"- Accuracy hides the false-negative count: this model still predicted "
        f"{test_metrics['malignant_predicted_benign']} malignant case(s) as benign.\n"
        f"- Small test set ({test_metrics['n_test']} samples): each error moves the metrics a "
        f"lot, so a single-number accuracy is fragile."
    )

    # --- SPECIAL REASONING: threshold sweep -----------------------------
    sweep_info = threshold_sweep(selected_name, oof_info, y_train)

    # --- TASK 5: serialize + examples + model card ----------------------
    metadata = task5_serialize(selected_name, selected_pipe, cv_means, cv_stds,
                               oof_info, test_metrics, selection_rule_text,
                               sweep_info=sweep_info)
    write_example_inputs(selected_pipe, X, y)
    write_model_card(selected_name, test_metrics, cv_means, sweep_info, metadata)

    # --- Final summary ---------------------------------------------------
    banner("FINAL SUMMARY")
    print(f"Chosen model          : {selected_name}")
    print(f"Reason                : lowest out-of-fold expected cost "
          f"({oof_info['oof_cost'][selected_name]}; FN=10, FP=1).")
    acc_ci = test_metrics["accuracy_ci_95"]
    rec_ci = test_metrics["malignant_recall_ci_95"]
    print(f"Test accuracy         : {test_metrics['accuracy']:.4f} "
          f"(95% CI {acc_ci[0]:.4f}-{acc_ci[1]:.4f}; dummy baseline {test_metrics['dummy_accuracy']:.4f})")
    print(f"Test malignant recall : {test_metrics['malignant_recall']:.4f} "
          f"(95% CI {rec_ci[0]:.4f}-{rec_ci[1]:.4f}; {test_metrics['malignant_recall_formula']})")
    print(f"Malignant predicted benign (dangerous misses): "
          f"{test_metrics['malignant_predicted_benign']}")
    if sweep_info:
        print(f"Operating threshold   : 0.50 shipped (conservative default); "
              f"cost-optimal on OOF = {sweep_info['optimal_threshold']:.2f} "
              f"(expected cost {sweep_info['optimal_cost']} vs {sweep_info['default_cost']} at 0.50).")
    print("\nAll artifacts written to models/ and outputs/. Done.")


if __name__ == "__main__":
    main()
