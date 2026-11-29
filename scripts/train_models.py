"""
Phase 4: Leakage-Free Model Training, Grouped Validation, Probability Calibration & Validation Report

Workflow:
1. Validate dataset schema, missing values, exact duplicates, and class balance.
2. Group-aware outer train/test split using StratifiedGroupKFold (grouped by `template_group` = candidate profile family)
   so zero candidate profile families or near-duplicate resumes cross train/test.
3. Verify near-duplicate separation (TF-IDF cosine similarity check between train and test resumes).
4. Compare 5 algorithms using 5-fold StratifiedGroupKFold CV inside the training split ONLY:
   - Majority Baseline (DummyClassifier)
   - Logistic Regression
   - Random Forest
   - Gradient Boosting
   - HistGradientBoosting
5. Select the best model STRICTLY by 5-fold grouped CV Macro F1 (never by test-set score).
6. Evaluate probability calibration (uncalibrated vs. sigmoid vs. isotonic via training-fold CV only),
   reporting Log Loss, Multiclass Brier Score, and generating calibration_curve.png.
7. Evaluate final model once on the untouched grouped test set AND run an Unseen-Role 4-fold CV check.
8. Save best_model.joblib, rich model_metadata.json, figures, and reports/model_validation.md.
"""

from datetime import datetime, timezone
import json
from pathlib import Path
import sys

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import (
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    balanced_accuracy_score,
    brier_score_loss,
    classification_report,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
)
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from src.config import SUITABILITY_LABELS
from src.feature_engineering import FEATURE_COLUMNS, FEATURE_DEFINITIONS


def validate_dataset(df: pd.DataFrame) -> dict:
    required_cols = {"sample_id", "template_group", "target_role", "resume_text", "jd_text", "suitability"} | set(FEATURE_COLUMNS)
    missing_cols = sorted(required_cols - set(df.columns))
    if missing_cols:
        raise ValueError(f"Dataset missing required columns: {missing_cols}")

    null_counts = df[FEATURE_COLUMNS + ["suitability"]].isnull().sum()
    if null_counts.any():
        raise ValueError(f"Dataset contains unexpected null values:\n{null_counts[null_counts > 0]}")

    dup_count = int(df.duplicated(subset=["resume_text", "jd_text"]).sum())
    class_dist = {str(k): int(v) for k, v in df["suitability"].value_counts().items()}
    return {
        "total_samples": int(len(df)),
        "unique_groups": int(df["template_group"].nunique()),
        "unique_roles": int(df["target_role"].nunique()),
        "unique_resumes": int(df["resume_text"].nunique()),
        "duplicate_pairs": dup_count,
        "class_distribution": class_dist,
    }


def compute_multiclass_brier(y_true: pd.Series, probs: np.ndarray, classes: list[str]) -> tuple[float, dict]:
    per_cls = {}
    for idx, cls in enumerate(classes):
        per_cls[cls] = round(float(brier_score_loss((y_true == cls).astype(int), probs[:, idx])), 4)
    return round(float(np.mean(list(per_cls.values()))), 4), per_cls


def check_near_duplicate_leakage(train_resumes: pd.Series, test_resumes: pd.Series, threshold: float = 0.92) -> dict:
    vec = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
    tr_mat = vec.fit_transform(train_resumes.tolist())
    te_mat = vec.transform(test_resumes.tolist())
    sims = cosine_similarity(te_mat, tr_mat)
    max_per_test = sims.max(axis=1)
    return {
        "exact_shared_resumes": int(len(set(train_resumes) & set(test_resumes))),
        "near_duplicate_count_ge_0_92": int((max_per_test >= threshold).sum()),
        "max_train_test_resume_similarity": round(float(max_per_test.max()), 4),
        "mean_max_train_test_resume_similarity": round(float(max_per_test.mean()), 4),
    }


def main() -> None:
    data_path = ROOT_DIR / "data" / "dataset.csv"
    model_dir = ROOT_DIR / "models"
    fig_dir = ROOT_DIR / "reports" / "figures"
    reports_dir = ROOT_DIR / "reports"
    model_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(data_path)
    validation_summary = validate_dataset(df)
    print("=== Dataset Validation ===")
    print(json.dumps(validation_summary, indent=2))

    X = df[FEATURE_COLUMNS]
    y = df["suitability"]
    groups = df["template_group"]

    # Outer group-aware split: 4 folds -> ~75% train, ~25% untouched test, 0 shared profile families
    outer_splitter = StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=42)
    train_idx, test_idx = next(outer_splitter.split(X, y, groups))

    X_train, y_train, groups_train = X.iloc[train_idx], y.iloc[train_idx], groups.iloc[train_idx]
    X_test, y_test = X.iloc[test_idx], y.iloc[test_idx]

    assert set(groups.iloc[train_idx]).isdisjoint(set(groups.iloc[test_idx])), "Group leakage detected!"
    near_dup_report = check_near_duplicate_leakage(df.iloc[train_idx]["resume_text"], df.iloc[test_idx]["resume_text"])
    print("\n=== Near-Duplicate Leakage Check (Train vs Test Resumes) ===")
    print(json.dumps(near_dup_report, indent=2))

    models = {
        "Majority Baseline": DummyClassifier(strategy="most_frequent"),
        "Logistic Regression": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=2000, C=1.0, random_state=42)),
        ]),
        "Random Forest": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("clf", RandomForestClassifier(
                n_estimators=250, max_depth=8, min_samples_leaf=2, random_state=42
            )),
        ]),
        "Gradient Boosting": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("clf", GradientBoostingClassifier(
                n_estimators=150, learning_rate=0.05, max_depth=3, random_state=42
            )),
        ]),
        "HistGradientBoosting": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("clf", HistGradientBoostingClassifier(
                max_iter=180, learning_rate=0.05, max_depth=5, min_samples_leaf=5,
                l2_regularization=1.0, random_state=42
            )),
        ]),
    }

    n_inner_splits = min(5, int(groups_train.nunique()))
    inner_cv = StratifiedGroupKFold(n_splits=n_inner_splits, shuffle=True, random_state=42)

    results = []
    fitted_models = {}

    for name, model in models.items():
        cv_scores = cross_val_score(
            model, X_train, y_train, groups=groups_train, cv=inner_cv, scoring="f1_macro"
        )
        model.fit(X_train, y_train)
        fitted_models[name] = model

        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)
        classes_list = [str(c) for c in model.classes_]
        mean_brier, _ = compute_multiclass_brier(y_test, y_prob, classes_list)
        ll = round(float(log_loss(y_test, y_prob, labels=classes_list)), 4)

        results.append({
            "model": name,
            "cv_macro_f1_mean": round(float(cv_scores.mean()), 4),
            "cv_macro_f1_std": round(float(cv_scores.std()), 4),
            "test_macro_f1": round(float(f1_score(y_test, y_pred, average="macro", zero_division=0)), 4),
            "test_balanced_accuracy": round(float(balanced_accuracy_score(y_test, y_pred)), 4),
            "test_precision_macro": round(float(precision_score(y_test, y_pred, average="macro", zero_division=0)), 4),
            "test_recall_macro": round(float(recall_score(y_test, y_pred, average="macro", zero_division=0)), 4),
            "test_accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
            "test_log_loss": ll,
            "test_brier_score": mean_brier,
        })

    results_df = pd.DataFrame(results)
    print("\n=== Model Comparison (Selection Strictly by Grouped CV Macro F1) ===")
    print(results_df.to_string(index=False))

    # Select best trainable model strictly by CV Macro F1 (tie-break: lower CV std)
    trainable = results_df[results_df["model"] != "Majority Baseline"].copy()
    best_row = trainable.sort_values(
        by=["cv_macro_f1_mean", "cv_macro_f1_std"], ascending=[False, True]
    ).iloc[0]
    best_name = str(best_row["model"])
    base_winner = models[best_name]

    # --- Probability Calibration Evaluation (strictly using training folds ONLY) ---
    # Measure out-of-fold CV calibration on X_train for: uncalibrated, sigmoid, isotonic
    cal_cv = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=42)
    cal_candidates = {
        "Uncalibrated": clone(base_winner),
        "Sigmoid Calibration": CalibratedClassifierCV(
            estimator=clone(base_winner), method="sigmoid", cv=3
        ),
        "Isotonic Calibration": CalibratedClassifierCV(
            estimator=clone(base_winner), method="isotonic", cv=3
        ),
    }

    cal_summary = []
    for cal_name, cal_est in cal_candidates.items():
        oof_probs = cross_val_predict(
            cal_est, X_train, y_train, groups=groups_train, cv=inner_cv, method="predict_proba"
        )
        # cross_val_predict aligns probabilities with sorted unique labels
        sorted_classes = sorted(y_train.unique().tolist())
        oof_preds = [sorted_classes[i] for i in np.argmax(oof_probs, axis=1)]
        brier_oof, _ = compute_multiclass_brier(y_train, oof_probs, sorted_classes)
        ll_oof = round(float(log_loss(y_train, oof_probs, labels=sorted_classes)), 4)
        f1_oof = round(float(f1_score(y_train, oof_preds, average="macro", zero_division=0)), 4)
        cal_summary.append({
            "variant": cal_name,
            "cv_oof_macro_f1": f1_oof,
            "cv_oof_log_loss": ll_oof,
            "cv_oof_brier_score": brier_oof,
        })

    cal_df = pd.DataFrame(cal_summary)
    print("\n=== Probability Calibration Check (Training Folds Only) ===")
    print(cal_df.to_string(index=False))

    # Choose calibrated variant if it substantially improves CV Log Loss / Brier Score
    # without severe Macro F1 degradation (trade-off documented in validation report).
    uncal_row = cal_df[cal_df["variant"] == "Uncalibrated"].iloc[0]
    best_cal_row = cal_df.sort_values(by=["cv_oof_log_loss", "cv_oof_brier_score"]).iloc[0]
    calibration_applied = False
    calibration_method = "none"

    if (
        best_cal_row["variant"] != "Uncalibrated"
        and best_cal_row["cv_oof_log_loss"] < uncal_row["cv_oof_log_loss"] * 0.80
        and best_cal_row["cv_oof_macro_f1"] >= uncal_row["cv_oof_macro_f1"] - 0.05
    ):
        calibration_applied = True
        calibration_method = "sigmoid" if "Sigmoid" in best_cal_row["variant"] else "isotonic"
        final_model = CalibratedClassifierCV(
            estimator=clone(base_winner), method=calibration_method, cv=3
        )
        final_model.fit(X_train, y_train)
    else:
        final_model = fitted_models[best_name]

    # Final untouched test evaluation of the selected final_model
    y_best_pred = final_model.predict(X_test)
    y_best_prob = final_model.predict_proba(X_test)
    final_classes = [str(c) for c in final_model.classes_]
    test_macro_f1 = round(float(f1_score(y_test, y_best_pred, average="macro", zero_division=0)), 4)
    test_bal_acc = round(float(balanced_accuracy_score(y_test, y_best_pred)), 4)
    test_acc = round(float(accuracy_score(y_test, y_best_pred)), 4)
    test_ll = round(float(log_loss(y_test, y_best_prob, labels=final_classes)), 4)
    test_brier, test_brier_per_cls = compute_multiclass_brier(y_test, y_best_prob, final_classes)

    report_dict = classification_report(
        y_test, y_best_pred, labels=SUITABILITY_LABELS, output_dict=True, zero_division=0
    )
    print(f"\nSelected Model: {best_name} (Calibration applied: {calibration_applied}, method: {calibration_method})")
    print("\nUntouched Grouped Test Set Classification Report:")
    print(classification_report(y_test, y_best_pred, labels=SUITABILITY_LABELS, zero_division=0))

    # --- Unseen-Role 4-fold CV Check (generalization across job roles) ---
    role_cv = StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=42)
    role_scores = cross_val_score(
        clone(base_winner), X, y, groups=df["target_role"], cv=role_cv, scoring="f1_macro"
    )

    joblib.dump(final_model, model_dir / "best_model.joblib")
    test_eval_df = df.iloc[test_idx].copy()
    test_eval_df["predicted_suitability"] = y_best_pred
    test_eval_df.to_csv(reports_dir / "test_predictions.csv", index=False)

    per_class_metrics = {
        lbl: {
            "precision": round(float(report_dict[lbl]["precision"]), 4),
            "recall": round(float(report_dict[lbl]["recall"]), 4),
            "f1_score": round(float(report_dict[lbl]["f1-score"]), 4),
            "support": int(report_dict[lbl]["support"]),
        }
        for lbl in SUITABILITY_LABELS
    }

    trained_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    metadata = {
        "best_model_name": best_name,
        "training_date": trained_at,
        "calibration_applied": calibration_applied,
        "calibration_method": calibration_method,
        "probability_label": (
            f"Model-predicted class probability ({calibration_method}-calibrated)"
            if calibration_applied
            else "Model-predicted class probability (uncalibrated)"
        ),
        "selection_criterion": (
            "Highest 5-fold StratifiedGroupKFold CV Macro F1 on the training split "
            "(tie-breaker: lower CV fold std). Final test set remained untouched during selection."
        ),
        "validation_strategy": "StratifiedGroupKFold (grouped by candidate profile family `template_group`)",
        "num_features": len(FEATURE_COLUMNS),
        "feature_columns": FEATURE_COLUMNS,
        "feature_definitions": FEATURE_DEFINITIONS,
        "train_size": int(len(X_train)),
        "test_size": int(len(X_test)),
        "train_class_distribution": {str(k): int(v) for k, v in y_train.value_counts().items()},
        "test_class_distribution": {str(k): int(v) for k, v in y_test.value_counts().items()},
        "dataset_validation": validation_summary,
        "near_duplicate_check": near_dup_report,
        "calibration_comparison_cv": cal_summary,
        "unseen_role_4fold_cv_macro_f1": {
            "mean": round(float(role_scores.mean()), 4),
            "std": round(float(role_scores.std()), 4),
        },
        "selected_model_test_metrics": {
            "cv_macro_f1_mean": float(best_row["cv_macro_f1_mean"]),
            "cv_macro_f1_std": float(best_row["cv_macro_f1_std"]),
            "test_macro_f1": test_macro_f1,
            "test_balanced_accuracy": test_bal_acc,
            "test_accuracy": test_acc,
            "test_log_loss": test_ll,
            "test_brier_score": test_brier,
            "test_brier_per_class": test_brier_per_cls,
            "per_class": per_class_metrics,
        },
        "all_model_metrics": results,
        "dataset_limitations": [
            "Training labels are constructed from a documented human-aligned suitability rubric across synthetic/structured candidate profiles, not real employer hiring decisions.",
            "Even calibrated probabilities reflect likelihood under the training rubric distribution, NOT real-world probability of getting hired.",
            "With 19 candidate profile families, cross-validation variance reflects sensitivity when entire unseen profile styles are held out.",
        ],
    }
    (model_dir / "model_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    # --- Charts ---
    plt.style.use("seaborn-v0_8-whitegrid")

    # 1. Model Comparison
    fig, ax = plt.subplots(figsize=(8.8, 4.6))
    x = np.arange(len(results_df))
    w = 0.25
    ax.bar(x - w, results_df["cv_macro_f1_mean"], w, label="5-Fold Grouped CV Macro F1", color="#1e3a8a")
    ax.bar(x, results_df["test_macro_f1"], w, label="Untouched Test Macro F1", color="#047857")
    ax.bar(x + w, results_df["test_balanced_accuracy"], w, label="Untouched Balanced Acc", color="#64748b")
    ax.set_xticks(x)
    ax.set_xticklabels(results_df["model"], rotation=14)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Score")
    ax.set_title("Model Comparison (Profile-Grouped CV & Untouched Test Set)")
    ax.legend()
    plt.tight_layout()
    plt.savefig(fig_dir / "model_comparison.png", dpi=150)
    plt.close()

    # 2. Confusion Matrix
    cm = confusion_matrix(y_test, y_best_pred, labels=SUITABILITY_LABELS)
    fig, ax = plt.subplots(figsize=(6, 5))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=SUITABILITY_LABELS)
    disp.plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title(f"Confusion Matrix — {best_name} (Test Set, n={len(y_test)})")
    plt.tight_layout()
    plt.savefig(fig_dir / "confusion_matrix.png", dpi=150)
    plt.close()

    # 3. Feature Importance (extracted from base estimator if calibrated wrapper is used)
    fig, ax = plt.subplots(figsize=(8.4, 5.6))
    if calibration_applied:
        # Fit uncalibrated base_winner on X_train purely for inspecting coefficients/importances
        base_for_imp = clone(base_winner).fit(X_train, y_train)
    else:
        base_for_imp = final_model
    clf = base_for_imp.named_steps["clf"] if hasattr(base_for_imp, "named_steps") else base_for_imp
    if hasattr(clf, "coef_"):
        coefs = np.mean(np.abs(clf.coef_), axis=0)
        imp_series = pd.Series(coefs, index=FEATURE_COLUMNS).sort_values()
        xlabel = "Mean Absolute Standardized Coefficient (Not Causal Proof)"
    elif hasattr(clf, "feature_importances_"):
        imp_series = pd.Series(clf.feature_importances_, index=FEATURE_COLUMNS).sort_values()
        xlabel = "Tree-Based Feature Importance (Not Causal Proof)"
    else:
        from sklearn.inspection import permutation_importance
        perm = permutation_importance(base_for_imp, X_test, y_test, n_repeats=10, random_state=42, scoring="f1_macro")
        imp_series = pd.Series(perm.importances_mean, index=FEATURE_COLUMNS).sort_values()
        xlabel = "Permutation Importance on Macro F1 (Not Causal Proof)"

    imp_series.plot(kind="barh", ax=ax, color="#1e3a8a", edgecolor="#0f172a")
    ax.set_xlabel(xlabel)
    ax.set_title(f"Feature Importance — {best_name}")
    plt.tight_layout()
    plt.savefig(fig_dir / "feature_importance.png", dpi=150)
    plt.close()

    # 4. Calibration Curve / Reliability Diagram (One-vs-Rest across 3 classes)
    fig, ax = plt.subplots(figsize=(6.8, 5.0))
    ax.plot([0, 1], [0, 1], "k--", label="Perfectly calibrated")
    cal_colors = {"Unsuitable": "#dc2626", "Partially Suitable": "#d97706", "Suitable": "#16a34a"}
    for idx, cls in enumerate(final_classes):
        y_bin = (y_test == cls).astype(int)
        prob_pos = y_best_prob[:, idx]
        frac_pos, mean_pred = calibration_curve(y_bin, prob_pos, n_bins=5, strategy="quantile")
        ax.plot(mean_pred, frac_pos, "s-", color=cal_colors.get(cls, "#1e3a8a"), label=f"{cls} (Brier={test_brier_per_cls[cls]:.3f})")
    ax.set_xlabel("Mean Predicted Probability")
    ax.set_ylabel("Observed Fraction of Positives")
    ax.set_title(f"Reliability Diagram — {best_name} ({'Calibrated: ' + calibration_method if calibration_applied else 'Uncalibrated'})")
    ax.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(fig_dir / "calibration_curve.png", dpi=150)
    plt.close()

    # --- Write reports/model_validation.md ---
    val_lines = [
        "# SkillLens ML Model Validation & Calibration Report",
        "",
        f"**Training Timestamp:** {trained_at}",
        f"**Selected Model:** {best_name} ({'Calibrated: ' + calibration_method if calibration_applied else 'Uncalibrated'})",
        f"**Dataset:** {validation_summary['total_samples']} samples, {validation_summary['unique_groups']} candidate profile families (`template_group`), {validation_summary['unique_roles']} job roles, {validation_summary['duplicate_pairs']} duplicate pairs.",
        "",
        "## 1. Leakage & Near-Duplicate Checks",
        f"- Shared `template_group`s across Train/Test: **0**",
        f"- Exact shared `resume_text` across Train/Test: **{near_dup_report['exact_shared_resumes']}**",
        f"- Near-duplicate test resumes (`cosine >= 0.92` vs train): **{near_dup_report['near_duplicate_count_ge_0_92']}** (max similarity = `{near_dup_report['max_train_test_resume_similarity']}`)",
        "- Preprocessing (`SimpleImputer`, `StandardScaler`) fit strictly inside each training fold via `Pipeline`.",
        "",
        "## 2. Model Comparison (Selected Strictly by 5-Fold Profile-Grouped CV Macro F1)",
        "",
        "| Model | 5-Fold CV Macro F1 | Test Macro F1 | Balanced Acc | Test Acc | Log Loss | Mean Brier |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in results:
        val_lines.append(
            f"| {r['model']} | {r['cv_macro_f1_mean']:.4f} ± {r['cv_macro_f1_std']:.4f} | "
            f"{r['test_macro_f1']:.4f} | {r['test_balanced_accuracy']:.4f} | {r['test_accuracy']:.4f} | "
            f"{r['test_log_loss']:.4f} | {r['test_brier_score']:.4f} |"
        )

    val_lines.extend([
        "",
        "## 3. Probability Calibration Evaluation (Training Folds Only)",
        "",
        "| Variant | CV OOF Macro F1 | CV OOF Log Loss | CV OOF Brier Score |",
        "|---|---:|---:|---:|",
    ])
    for c_row in cal_summary:
        val_lines.append(
            f"| {c_row['variant']} | {c_row['cv_oof_macro_f1']:.4f} | {c_row['cv_oof_log_loss']:.4f} | {c_row['cv_oof_brier_score']:.4f} |"
        )

    val_lines.extend([
        "",
        f"**Final Untouched Test Set Calibration:** Log Loss = `{test_ll:.4f}`, Mean Brier = `{test_brier:.4f}` ({test_brier_per_cls}).",
        f"**Unseen-Role 4-Fold CV Macro F1 ({best_name}):** `{role_scores.mean():.4f} ± {role_scores.std():.4f}`.",
        "",
        "## 4. Untouched Test Set Per-Class Performance",
        "",
        "| Class | Precision | Recall | F1-Score | Support |",
        "|---|---:|---:|---:|---:|",
    ])
    for lbl in SUITABILITY_LABELS:
        m = per_class_metrics[lbl]
        val_lines.append(f"| {lbl} | {m['precision']:.4f} | {m['recall']:.4f} | {m['f1_score']:.4f} | {m['support']} |")

    val_lines.extend([
        "",
        "## 5. Known Limitations",
        *[f"- {lim}" for lim in metadata["dataset_limitations"]],
    ])

    (reports_dir / "model_validation.md").write_text("\n".join(val_lines), encoding="utf-8")
    print(f"Saved model, metadata, calibration curve, and {reports_dir / 'model_validation.md'}")


if __name__ == "__main__":
    main()
