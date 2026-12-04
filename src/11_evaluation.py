"""Task T15: cross-validated model performance, calibration, and failures.

Run from the project root:
    python src/11_evaluation.py
"""
from pathlib import Path
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold

SEED = 501
N_SPLITS = 5
N_BOOTSTRAP = 1000
TARGET_SENSITIVITY = 0.70

ROOT = Path(__file__).resolve().parents[1]
MODEL_DATA = ROOT / "outputs" / "model" / "model_data.csv"
FINAL_FORMULA_FILE = ROOT / "outputs" / "model" / "final_model_formula.txt"
TABLES = ROOT / "outputs" / "tables"
FIGURES = ROOT / "outputs" / "figures"
REPORT = ROOT / "report" / "sections" / "T15.md"

M2_FORMULA = (
    "MULTI_FATAL ~ RURAL + C(VEH_GRP, Treatment('1')) + "
    "C(LIGHT, Treatment('Daylight')) + WEEKEND * NIGHT + "
    "C(COLL, Treatment('No MV collision'))"
)
SUBGROUP_COLUMNS = ["AREA", "LIGHT", "OCC_GRP", "COLL", "NONOCC_INV"]
PROFILE_COLUMNS = ["AREA", "LIGHT", "OCC_GRP", "COLL", "NONOCC_INV"]
EXPECTED_COLUMNS = {
    "STATE",
    "MULTI_FATAL",
    "RURAL",
    "AREA",
    "LIGHT",
    "NIGHT",
    "WEEKEND",
    "VEH_GRP",
    "OCC_GRP",
    "NONOCC_INV",
    "COLL",
}


def fail(message):
    raise RuntimeError(message)


def metric_values(y_true, probability, majority_prediction):
    return {
        "majority_class_accuracy": accuracy_score(y_true, majority_prediction),
        "roc_auc": roc_auc_score(y_true, probability),
        "pr_auc": average_precision_score(y_true, probability),
        "prevalence_baseline": float(np.mean(y_true)),
        "brier_score": brier_score_loss(y_true, probability),
        "log_loss": log_loss(y_true, probability, labels=[0, 1]),
    }


def bootstrap_metric_intervals(y_true, probability, rng):
    y_true = np.asarray(y_true, dtype=int)
    probability = np.asarray(probability, dtype=float)
    negative = np.flatnonzero(y_true == 0)
    positive = np.flatnonzero(y_true == 1)
    if not len(negative) or not len(positive):
        fail("OOF predictions must contain both outcome classes for bootstrap CIs.")

    auc_values = np.empty(N_BOOTSTRAP, dtype=float)
    ap_values = np.empty(N_BOOTSTRAP, dtype=float)
    for i in range(N_BOOTSTRAP):
        sample = np.concatenate(
            [
                rng.choice(negative, size=len(negative), replace=True),
                rng.choice(positive, size=len(positive), replace=True),
            ]
        )
        sampled_y = y_true[sample]
        sampled_p = probability[sample]
        auc_values[i] = roc_auc_score(sampled_y, sampled_p)
        ap_values[i] = average_precision_score(sampled_y, sampled_p)
    return {
        "roc_auc": np.percentile(auc_values, [2.5, 97.5]),
        "pr_auc": np.percentile(ap_values, [2.5, 97.5]),
    }


def cross_validate(data, formulas):
    splitter = StratifiedKFold(
        n_splits=N_SPLITS,
        shuffle=True,
        random_state=SEED,
    )
    y = data["MULTI_FATAL"].astype(int).to_numpy()
    oof = {name: np.full(len(data), np.nan, dtype=float) for name in formulas}
    fold_metric_rows = []
    fold_id = np.full(len(data), -1, dtype=int)

    for fold_number, (train_idx, test_idx) in enumerate(splitter.split(data, y), start=1):
        train = data.iloc[train_idx]
        test = data.iloc[test_idx]
        train_y = y[train_idx]
        majority_class = int(np.bincount(train_y).argmax())
        majority_prediction = np.full(len(test_idx), majority_class, dtype=int)
        fold_id[test_idx] = fold_number

        for model_name, formula in formulas.items():
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                result = smf.logit(formula, data=train).fit(
                    disp=False,
                    maxiter=300,
                )
            if not bool(result.mle_retvals.get("converged", False)):
                fail(f"{model_name} did not converge in fold {fold_number}.")
            probability = np.asarray(result.predict(test), dtype=float)
            if not np.isfinite(probability).all() or ((probability < 0) | (probability > 1)).any():
                fail(f"{model_name} produced invalid probabilities in fold {fold_number}.")
            oof[model_name][test_idx] = probability
            metrics = metric_values(y[test_idx], probability, majority_prediction)
            fold_metric_rows.append(
                {
                    "model": model_name,
                    "fold": fold_number,
                    "n": len(test_idx),
                    **metrics,
                    "converged": bool(result.mle_retvals.get("converged", False)),
                    "warning_count": len(caught),
                }
            )

    if (fold_id < 1).any() or any(not np.isfinite(p).all() for p in oof.values()):
        fail("Some observations did not receive exactly one OOF prediction.")
    return oof, fold_id, pd.DataFrame(fold_metric_rows)


def performance_table(y, oof, fold_metrics, rng):
    metric_names = [
        "majority_class_accuracy",
        "roc_auc",
        "pr_auc",
        "prevalence_baseline",
        "brier_score",
        "log_loss",
    ]
    rows = []
    for model_name, probability in oof.items():
        intervals = bootstrap_metric_intervals(y, probability, rng)
        for metric in metric_names:
            values = fold_metrics.loc[
                fold_metrics["model"] == model_name, metric
            ].to_numpy(dtype=float)
            ci = intervals.get(metric)
            rows.append(
                {
                    "model": model_name,
                    "metric": metric,
                    "mean": float(values.mean()),
                    "sd": float(values.std(ddof=1)),
                    "oof_value": (
                        float(roc_auc_score(y, probability))
                        if metric == "roc_auc"
                        else float(average_precision_score(y, probability))
                        if metric == "pr_auc"
                        else float(np.mean(y))
                        if metric == "prevalence_baseline"
                        else np.nan
                    ),
                    "oof_ci_low": float(ci[0]) if ci is not None else np.nan,
                    "oof_ci_high": float(ci[1]) if ci is not None else np.nan,
                    "bootstrap_resamples": N_BOOTSTRAP if ci is not None else 0,
                    "ci_method": (
                        "stratified percentile bootstrap of OOF predictions"
                        if ci is not None
                        else ""
                    ),
                }
            )
    return pd.DataFrame(rows)


def sensitivity_threshold(y_true, probability, target):
    false_positive, true_positive, thresholds = roc_curve(
        y_true,
        probability,
        drop_intermediate=False,
    )
    finite = np.isfinite(thresholds)
    false_positive = false_positive[finite]
    true_positive = true_positive[finite]
    thresholds = thresholds[finite]
    distances = np.abs(true_positive - target)
    best_distance = distances.min()
    candidates = np.flatnonzero(np.isclose(distances, best_distance, rtol=0, atol=1e-12))
    best = candidates[np.argmax(thresholds[candidates])]
    return float(thresholds[best]), float(true_positive[best]), float(false_positive[best])


def confusion_summary(y_true, probability, threshold, threshold_label):
    prediction = (probability >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, prediction, labels=[0, 1]).ravel()
    specificity = tn / (tn + fp) if tn + fp else np.nan
    sensitivity = tp / (tp + fn) if tp + fn else np.nan
    return {
        "model": "Final",
        "threshold_label": threshold_label,
        "threshold": threshold,
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "n": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, prediction)),
        "sensitivity": float(sensitivity),
        "specificity": float(specificity),
        "precision": float(precision_score(y_true, prediction, zero_division=0)),
        "f1": float(f1_score(y_true, prediction, zero_division=0)),
        "npv": float(tn / (tn + fn)) if tn + fn else np.nan,
    }


def calibration_summary(y_true, probability):
    clipped = np.clip(probability, 1e-6, 1 - 1e-6)
    probability_logit = np.log(clipped / (1 - clipped))
    calibration_data = pd.DataFrame(
        {"outcome": y_true.astype(int), "logit_probability": probability_logit}
    )
    calibration_model = sm.GLM(
        calibration_data["outcome"],
        sm.add_constant(calibration_data["logit_probability"]),
        family=sm.families.Binomial(),
    ).fit()

    decile = pd.qcut(
        pd.Series(probability).rank(method="first"),
        q=10,
        labels=False,
    )
    calibration_deciles = (
        pd.DataFrame(
            {
                "decile": decile.to_numpy() + 1,
                "observed": y_true,
                "predicted": probability,
            }
        )
        .groupby("decile", as_index=False)
        .agg(n=("observed", "size"), observed_rate=("observed", "mean"),
             mean_predicted=("predicted", "mean"))
    )
    return (
        float(calibration_model.params["const"]),
        float(calibration_model.params["logit_probability"]),
        calibration_deciles,
    )


def failure_table(data, outcome, prediction):
    evaluation = data[SUBGROUP_COLUMNS].copy()
    evaluation["outcome"] = outcome
    evaluation["prediction"] = prediction
    rows = []
    for variable in SUBGROUP_COLUMNS:
        for level, group in evaluation.groupby(variable, dropna=False, sort=True):
            tn, fp, fn, tp = confusion_matrix(
                group["outcome"], group["prediction"], labels=[0, 1]
            ).ravel()
            positives = int(tp + fn)
            negatives = int(tn + fp)
            rows.append(
                {
                    "threshold": "closest to 70% sensitivity",
                    "variable": variable,
                    "level": level,
                    "n": len(group),
                    "actual_positive_n": positives,
                    "actual_negative_n": negatives,
                    "false_negative_n": int(fn),
                    "false_positive_n": int(fp),
                    "false_negative_rate": fn / positives if positives else np.nan,
                    "false_positive_rate": fp / negatives if negatives else np.nan,
                }
            )
    return pd.DataFrame(rows)


def plot_roc_pr(y_true, oof):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    palette = {"M2": "0.55", "Final": "black"}
    for name, probability in oof.items():
        fpr, tpr, _ = roc_curve(y_true, probability)
        auc = roc_auc_score(y_true, probability)
        axes[0].plot(
            fpr,
            tpr,
            color=palette[name],
            linewidth=2,
            label=f"{name} (AUC = {auc:.3f})",
        )
        precision, recall, _ = precision_recall_curve(y_true, probability)
        ap = average_precision_score(y_true, probability)
        axes[1].plot(
            recall,
            precision,
            color=palette[name],
            linewidth=2,
            label=f"{name} (AP = {ap:.3f})",
        )
    prevalence = float(np.mean(y_true))
    axes[0].plot([0, 1], [0, 1], color="0.7", linestyle=":", label="Chance")
    axes[0].set(
        xlabel="False-positive rate",
        ylabel="True-positive rate",
        title="Out-of-fold ROC curves",
        xlim=(0, 1),
        ylim=(0, 1.02),
    )
    axes[0].legend(frameon=False, loc="lower right")
    axes[1].axhline(
        prevalence,
        color="0.7",
        linestyle=":",
        label=f"Prevalence baseline = {prevalence:.3f}",
    )
    axes[1].set(
        xlabel="Recall",
        ylabel="Precision",
        title="Out-of-fold precision-recall curves",
        xlim=(0, 1),
        ylim=(0, 1.02),
    )
    axes[1].legend(frameon=False, loc="upper right")
    fig.suptitle("Five-fold stratified cross-validation (seed 501)")
    fig.tight_layout()
    fig.savefig(FIGURES / "eval_roc_pr.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_calibration(deciles, intercept, slope):
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.plot([0, 1], [0, 1], color="0.6", linestyle=":", label="Ideal calibration")
    ax.plot(
        deciles["mean_predicted"],
        deciles["observed_rate"],
        marker="o",
        color="black",
        linewidth=1.5,
        label="Final model, OOF deciles",
    )
    ax.set(
        xlabel="Mean predicted probability",
        ylabel="Observed fraction with 2+ deaths",
        title="Final-model calibration by prediction decile",
        xlim=(0, max(0.1, deciles["mean_predicted"].max() * 1.08)),
        ylim=(0, max(0.1, deciles["observed_rate"].max() * 1.15)),
    )
    ax.text(
        0.98,
        0.04,
        f"Calibration intercept = {intercept:.3f}\nCalibration slope = {slope:.3f}",
        ha="right",
        va="bottom",
        transform=ax.transAxes,
    )
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(FIGURES / "eval_calibration.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_confusion_matrices(summaries):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.7))
    for ax, summary in zip(axes, summaries):
        matrix = np.array(
            [
                [summary["tn"], summary["fp"]],
                [summary["fn"], summary["tp"]],
            ]
        )
        ax.imshow(matrix, cmap="Greys", vmin=0)
        for (row, column), value in np.ndenumerate(matrix):
            text_color = "white" if value >= matrix.max() * 0.5 else "black"
            ax.text(
                column,
                row,
                f"{value:,}",
                ha="center",
                va="center",
                fontsize=12,
                color=text_color,
            )
        ax.set_xticks([0, 1], ["Predicted 0", "Predicted 1"])
        ax.set_yticks([0, 1], ["Actual 0", "Actual 1"])
        ax.set_title(
            f"{summary['threshold_label']}\n"
            f"threshold={summary['threshold']:.3f}, "
            f"sensitivity={summary['sensitivity']:.3f}"
        )
    fig.suptitle("Final-model confusion matrices from out-of-fold predictions")
    fig.tight_layout()
    fig.savefig(FIGURES / "eval_confusion.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_report(performance, confusion, calibration_intercept, calibration_slope,
                failure_profiles, threshold_sensitivity_value, prevalence, n):
    def metric(model, name, column="oof_value"):
        row = performance.loc[
            (performance["model"] == model) & (performance["metric"] == name)
        ].iloc[0]
        return float(row[column])

    final_row = confusion.loc[
        confusion["threshold_label"] == "closest to 70% sensitivity"
    ].iloc[0]
    baseline_accuracy = metric("Final", "majority_class_accuracy", "mean")
    final_auc = metric("Final", "roc_auc")
    final_auc_low = metric("Final", "roc_auc", "oof_ci_low")
    final_auc_high = metric("Final", "roc_auc", "oof_ci_high")
    final_ap = metric("Final", "pr_auc")
    final_ap_low = metric("Final", "pr_auc", "oof_ci_low")
    final_ap_high = metric("Final", "pr_auc", "oof_ci_high")
    final_brier = metric("Final", "brier_score", "mean")
    final_log_loss = metric("Final", "log_loss", "mean")
    m2_auc = metric("M2", "roc_auc")
    m2_ap = metric("M2", "pr_auc")
    top_profiles_text = "; ".join(
        f"{row['AREA']}, {row['LIGHT']}, {row['OCC_GRP']} occupants, "
        f"{row['COLL']}, nonmotorist={row['NONOCC_INV']} (n={int(row['n'])})"
        for _, row in failure_profiles.head(3).iterrows()
    )
    report = (
        f"We evaluated M2 and the T11 final model using five-fold stratified cross-validation "
        f"(seed {SEED}) on the same {n:,} fatal-crash records. Because only {100 * prevalence:.2f}% "
        f"of records had 2+ deaths, predicting the majority class for every crash achieves "
        f"{100 * baseline_accuracy:.2f}% accuracy while missing all multi-fatal crashes: the "
        f"accuracy trap. The final model's out-of-fold ROC-AUC was {final_auc:.3f} "
        f"(bootstrap 95% CI {final_auc_low:.3f}-{final_auc_high:.3f}); PR-AUC was {final_ap:.3f} "
        f"(95% CI {final_ap_low:.3f}-{final_ap_high:.3f}), compared with the {prevalence:.3f} "
        f"prevalence baseline. Its mean fold Brier score was {final_brier:.4f} and log loss "
        f"{final_log_loss:.4f}; M2 ROC-AUC and PR-AUC were {m2_auc:.3f} and {m2_ap:.3f}. "
        f"At threshold 0.5 the final model detects {int(confusion.iloc[0]['tp'])} of "
        f"{int(confusion.iloc[0]['tp'] + confusion.iloc[0]['fn'])} multi-fatal crashes. The "
        f"threshold closest to {TARGET_SENSITIVITY:.0%} sensitivity was "
        f"{threshold_sensitivity_value:.4f}; there sensitivity was {final_row['sensitivity']:.3f}, "
        f"specificity {final_row['specificity']:.3f}, precision {final_row['precision']:.3f}, "
        f"F1 {final_row['f1']:.3f}, and NPV {final_row['npv']:.3f}. Calibration intercept and "
        f"slope were {calibration_intercept:.3f} and {calibration_slope:.3f}; the decile plot "
        f"compares predicted with observed frequencies. At the sensitivity-oriented threshold, "
        f"false-negative and false-positive rates are tabulated by area, lighting, occupants, "
        f"collision type, and nonmotorist involvement. The three most common missed-crash profiles "
        f"were {top_profiles_text}. These are descriptive patterns, not causal explanations. "
        f"FARS omits factors such as speed, belt use, and vehicle size, so some missed severity "
        f"signals are unavailable to the model. Results apply only to fatal crashes; they do not "
        f"estimate risk per mile or performance on nonfatal crashes. The outputs retain the "
        f"fold-level metrics, OOF predictions, confusion counts, subgroup denominators, and "
        f"calibration deciles so results can be checked and reproduced."
    )
    word_count = len(report.split())
    if not 240 <= word_count <= 260:
        fail(f"T15 report must be about 250 words (240-260); generated {word_count}.")
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(report + "\n", encoding="utf-8")
    return word_count


def main():
    if not MODEL_DATA.exists():
        raise FileNotFoundError(f"Model data not found: {MODEL_DATA}")
    if not FINAL_FORMULA_FILE.exists():
        raise FileNotFoundError(f"Final model formula not found: {FINAL_FORMULA_FILE}")

    data = pd.read_csv(
        MODEL_DATA,
        dtype={
            "AREA": "string",
            "LIGHT": "string",
            "VEH_GRP": "string",
            "OCC_GRP": "string",
            "COLL": "string",
        },
        low_memory=False,
    )
    missing_columns = sorted(EXPECTED_COLUMNS - set(data.columns))
    if missing_columns:
        fail(f"Required model-data columns are missing: {missing_columns}")
    if data["MULTI_FATAL"].isna().any() or not set(data["MULTI_FATAL"].unique()) <= {0, 1}:
        fail("MULTI_FATAL must contain only 0 and 1.")
    if data["STATE"].isna().any():
        fail("STATE is required for the model dataset and cannot be missing.")
    for column in SUBGROUP_COLUMNS:
        if data[column].isna().any():
            fail(f"{column} is missing in model_data; failure rates require complete groups.")
    if len(data) != 35057:
        fail(f"Expected T11's fixed complete-case n=35057; found {len(data)}.")

    final_formula = FINAL_FORMULA_FILE.read_text(encoding="utf-8").strip()
    if not final_formula.startswith("MULTI_FATAL ~"):
        fail(f"Unexpected final model formula: {final_formula}")
    formulas = {"M2": M2_FORMULA, "Final": final_formula}

    TABLES.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    y = data["MULTI_FATAL"].astype(int).to_numpy()
    prevalence = float(y.mean())
    if prevalence <= 0 or prevalence >= 1:
        fail("Model dataset must contain both outcome classes.")

    oof, fold_id, fold_metrics = cross_validate(data, formulas)
    rng = np.random.default_rng(SEED)
    performance = performance_table(y, oof, fold_metrics, rng)
    performance.to_csv(TABLES / "performance.csv", index=False)
    fold_metrics.to_csv(TABLES / "performance_by_fold.csv", index=False)
    pd.DataFrame(
        {
            "ST_CASE": data["ST_CASE"],
            "fold": fold_id,
            "MULTI_FATAL": y,
            "p_m2": oof["M2"],
            "p_final": oof["Final"],
        }
    ).to_csv(TABLES / "oof_predictions.csv", index=False)

    selected_threshold, achieved_sensitivity, _ = sensitivity_threshold(
        y, oof["Final"], TARGET_SENSITIVITY
    )
    confusion_rows = [
        confusion_summary(y, oof["Final"], 0.5, "0.5"),
        confusion_summary(
            y,
            oof["Final"],
            selected_threshold,
            "closest to 70% sensitivity",
        ),
    ]
    confusion_table = pd.DataFrame(confusion_rows)
    confusion_table.to_csv(TABLES / "confusion_matrices.csv", index=False)

    intercept, slope, calibration_deciles = calibration_summary(y, oof["Final"])
    calibration_deciles.to_csv(TABLES / "calibration_deciles.csv", index=False)
    pd.DataFrame(
        [
            {
                "model": "Final",
                "method": "logistic recalibration of OOF logit probabilities",
                "intercept": intercept,
                "slope": slope,
                "n": len(data),
                "folds": N_SPLITS,
                "seed": SEED,
            }
        ]
    ).to_csv(TABLES / "calibration_summary.csv", index=False)

    final_prediction = (oof["Final"] >= selected_threshold).astype(int)
    failure_results = failure_table(data, y, final_prediction)
    failure_results.to_csv(TABLES / "failure_analysis.csv", index=False)
    false_negative_data = data.loc[(y == 1) & (final_prediction == 0), PROFILE_COLUMNS]
    if false_negative_data.empty:
        fail("No false negatives at the selected threshold; cannot list missed-crash profiles.")
    failure_profiles = (
        false_negative_data.groupby(PROFILE_COLUMNS, dropna=False)
        .size()
        .rename("n")
        .reset_index()
        .sort_values(["n"] + PROFILE_COLUMNS, ascending=[False, True, True, True, True, True])
        .reset_index(drop=True)
    )
    failure_profiles["share_of_false_negatives_pct"] = (
        100 * failure_profiles["n"] / len(false_negative_data)
    )
    failure_profiles.to_csv(TABLES / "false_negative_profiles.csv", index=False)

    plot_roc_pr(y, oof)
    plot_calibration(calibration_deciles, intercept, slope)
    plot_confusion_matrices(confusion_rows)
    word_count = make_report(
        performance,
        confusion_table,
        intercept,
        slope,
        failure_profiles,
        selected_threshold,
        prevalence,
        len(data),
    )

    print(f"Input n={len(data):,}; prevalence={prevalence:.5f}; folds={N_SPLITS}; seed={SEED}")
    print("Fold metrics (mean +/- SD):")
    print(
        performance[performance["metric"].isin(
            ["majority_class_accuracy", "roc_auc", "pr_auc", "brier_score", "log_loss"]
        )][["model", "metric", "mean", "sd", "oof_ci_low", "oof_ci_high"]]
        .to_string(index=False)
    )
    print(
        f"Final-model threshold={selected_threshold:.6f}; "
        f"sensitivity={achieved_sensitivity:.4f} (target {TARGET_SENSITIVITY:.2f})"
    )
    print("Most common false-negative profiles:")
    print(failure_profiles.head(3).to_string(index=False))
    print(
        f"Calibration intercept={intercept:.4f}; slope={slope:.4f}; "
        f"report words={word_count}"
    )
    print(
        "Saved performance.csv, confusion_matrices.csv, failure_analysis.csv, "
        "three evaluation figures, OOF predictions, calibration deciles, "
        "and false-negative profiles."
    )


if __name__ == "__main__":
    main()
