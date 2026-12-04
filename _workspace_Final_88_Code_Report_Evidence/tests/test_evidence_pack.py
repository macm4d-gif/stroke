"""Validation tests for the exported evidence pack.

Run from the project root:

    python3 tests/test_evidence_pack.py

Every assertion below checks a claim that is made in the dissertation, so a
passing run is direct evidence that the report and the notebook agree.
"""
import csv
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EVIDENCE = os.path.join(ROOT, "evidence")
FIGURES = os.path.join(EVIDENCE, "figures")

CHECKS = []


def check(name):
    def wrapper(fn):
        CHECKS.append((name, fn))
        return fn
    return wrapper


def load_csv(name):
    with open(os.path.join(EVIDENCE, name), newline="") as fh:
        return list(csv.DictReader(fh))


def manifest():
    with open(os.path.join(EVIDENCE, "run_manifest.json")) as fh:
        return json.load(fh)


# ---------------------------------------------------------------- structure
@check("all seventeen tables are present")
def _():
    expected = [
        "01_dataset_summary.csv", "02_test_set_metrics.csv", "03_cross_validation.csv",
        "04_confusion_matrices.csv", "05_subgroup_performance.csv", "06_threshold_oof.csv",
        "07_threshold_test_comparison.csv", "08_shap_importance.csv", "09_shap_lr_vs_rf.csv",
        "10_calibration.csv", "10b_calibration_summary.csv",
        "11_permutation_importance.csv", "12_shap_fold_stability.csv",
        "13_shap_top5_by_fold.csv", "14_bootstrap_ci.csv", "15_mcnemar.csv",
        "16_worked_cases.csv",
    ]
    missing = [f for f in expected if not os.path.exists(os.path.join(EVIDENCE, f))]
    assert not missing, f"missing tables: {missing}"
    for f in expected:
        assert len(load_csv(f)) > 0, f"{f} is empty"


@check("all eight figures are present and non-trivial")
def _():
    expected = [
        "fig01_class_distribution.png", "fig02_false_negative_rate.png", "fig03_cv_recall.png",
        "fig04_calibration.png", "fig05_permutation_importance.png", "fig06_shap_stability.png",
        "fig07_threshold_curve.png", "fig08_individual_waterfall.png",
    ]
    for f in expected:
        path = os.path.join(FIGURES, f)
        assert os.path.exists(path), f"missing figure: {f}"
        assert os.path.getsize(path) > 10_000, f"{f} is suspiciously small"


# ---------------------------------------------------------------- dataset
@check("dataset dimensions match the report")
def _():
    m = manifest()
    assert m["dataset_rows"] == 22420
    assert m["dataset_columns"] == 13
    assert m["n_predictors"] == 10
    assert len(m["predictors"]) == 10


@check("train and test sizes sum to the dataset")
def _():
    m = manifest()
    assert m["train_rows"] + m["test_rows"] == m["dataset_rows"]
    assert m["train_rows"] == 17936
    assert m["test_rows"] == 4484


@check("test set contains 199 stroke cases")
def _():
    assert manifest()["test_positives"] == 199


@check("dataset summary reports 859 missing BMI values and no duplicates")
def _():
    row = load_csv("01_dataset_summary.csv")[0]
    assert int(row["Missing BMI"]) == 859
    assert int(row["Duplicates"]) == 0
    assert int(row["Stroke cases"]) == 996
    assert int(row["Non-stroke cases"]) == 21424


# ---------------------------------------------------------------- metrics
@check("confusion matrices sum to the test set size")
def _():
    for row in load_csv("04_confusion_matrices.csv"):
        total = sum(int(row[k]) for k in ("TN", "FP", "FN", "TP"))
        assert total == 4484, f"{row['Model']} sums to {total}"


@check("recall recomputed from the confusion matrix matches the reported recall")
def _():
    metrics = {r["Model"]: r for r in load_csv("02_test_set_metrics.csv")}
    for row in load_csv("04_confusion_matrices.csv"):
        tp, fn = int(row["TP"]), int(row["FN"])
        recomputed = tp / (tp + fn)
        reported = float(metrics[row["Model"]]["Recall"])
        assert abs(recomputed - reported) < 1e-6, f"{row['Model']}: {recomputed} vs {reported}"


@check("Random Forest recall is 96.98% and precision is 98.47%")
def _():
    metrics = {r["Model"]: r for r in load_csv("02_test_set_metrics.csv")}
    rf = metrics["Random Forest"]
    assert round(float(rf["Recall"]), 4) == 0.9698
    assert round(float(rf["Precision"]), 4) == 0.9847


@check("Logistic Regression makes 41 false negatives and Random Forest 6")
def _():
    rows = {r["Model"]: r for r in load_csv("04_confusion_matrices.csv")}
    assert int(rows["Logistic Regression"]["FN"]) == 41
    assert int(rows["Random Forest"]["FN"]) == 6


@check("stratified baseline collapses to near-chance recall")
def _():
    metrics = {r["Model"]: r for r in load_csv("02_test_set_metrics.csv")}
    assert float(metrics["Stratified Baseline"]["Recall"]) < 0.05


# ---------------------------------------------------------------- threshold
@check("selected threshold is 0.69 and reduces false positives to zero")
def _():
    assert abs(manifest()["selected_threshold"] - 0.69) < 1e-9
    rows = {r["Decision Rule"]: r for r in load_csv("07_threshold_test_comparison.csv")}
    assert int(rows["Selected 0.69"]["False Positives"]) == 0
    assert int(rows["Selected 0.69"]["False Negatives"]) == 9
    assert int(rows["Default 0.50"]["False Positives"]) == 3
    assert int(rows["Default 0.50"]["False Negatives"]) == 6


@check("out-of-fold threshold table spans 0.10 to 0.90")
def _():
    rows = load_csv("06_threshold_oof.csv")
    thresholds = [float(r["Threshold"]) for r in rows]
    assert round(min(thresholds), 2) == 0.10
    assert round(max(thresholds), 2) == 0.90
    assert len(thresholds) == 81
    assert all(0.0 <= float(r["Recall"]) <= 1.0 for r in rows)


# ---------------------------------------------------------------- SHAP
@check("age is the most important feature by mean absolute SHAP")
def _():
    rows = load_csv("08_shap_importance.csv")
    assert rows[0]["Feature"] == "num__age"
    values = [float(r["Mean_Absolute_SHAP"]) for r in rows]
    assert values == sorted(values, reverse=True)


@check("SHAP stability correlation is between 0.70 and 1.00")
def _():
    rows = load_csv("12_shap_fold_stability.csv")
    rhos = [float(r["Spearman rho"]) for r in rows]
    assert len(rhos) == 10  # ten pairs from five folds
    assert min(rhos) > 0.70
    assert max(rhos) <= 1.0


@check("four features appear in the top five in all five folds")
def _():
    rows = load_csv("13_shap_top5_by_fold.csv")
    stable = [r["Feature"] for r in rows if int(r["Folds in Top 5"]) == 5]
    assert len(stable) == 4, stable


# ---------------------------------------------------------------- statistics
@check("bootstrap intervals bracket their point estimates")
def _():
    for row in load_csv("14_bootstrap_ci.csv"):
        lo, point, hi = float(row["Lower 95%"]), float(row["Point Estimate"]), float(row["Upper 95%"])
        assert lo <= point <= hi, row


@check("bootstrap intervals for the two models do not overlap on recall")
def _():
    rows = {r["Model"]: r for r in load_csv("14_bootstrap_ci.csv") if r["Metric"] == "Recall"}
    assert float(rows["Logistic Regression"]["Upper 95%"]) < float(rows["Random Forest"]["Lower 95%"])


@check("McNemar discordant pairs reconcile")
def _():
    row = load_csv("15_mcnemar.csv")[0]
    assert int(row["Discordant pairs"]) == (
        int(row["Only Logistic Regression correct"]) + int(row["Only Random Forest correct"])
    )
    assert int(row["Only Random Forest correct"]) == 1079
    assert int(row["Only Logistic Regression correct"]) == 6
    assert float(row["McNemar exact p-value"]) < 0.001


@check("all four confusion-matrix cells reconcile with the test size")
def _():
    row = load_csv("15_mcnemar.csv")[0]
    total = sum(int(row[k]) for k in ("Both correct", "Only Logistic Regression correct",
                                      "Only Random Forest correct", "Both wrong"))
    assert total == 4484, total


# ---------------------------------------------------------------- worked cases
@check("worked cases contain one true positive, one false negative and one true negative")
def _():
    rows = load_csv("16_worked_cases.csv")
    cases = {r["Case"]: r for r in rows}
    assert set(cases) == {"True Positive", "False Negative", "True Negative"}
    assert int(cases["True Positive"]["Actual"]) == 1
    assert int(cases["False Negative"]["Actual"]) == 1
    assert int(cases["True Negative"]["Actual"]) == 0
    assert float(cases["False Negative"]["Probability"]) < 0.50
    assert float(cases["True Positive"]["Probability"]) > 0.50


@check("subgroup table marks small samples and covers seven variables")
def _():
    rows = load_csv("05_subgroup_performance.csv")
    assert len({r["Feature"] for r in rows}) == 7
    assert any(r["Interpretable"] == "Small sample" for r in rows)


@check("calibration summary reports Brier 0.0031 and skill 0.927")
def _():
    row = load_csv("10b_calibration_summary.csv")[0]
    brier = float(row["Brier score"])
    skill = float(row["Brier skill score"])
    assert abs(brier - 0.003088) < 1e-5, brier
    assert abs(skill - 0.927199) < 1e-5, skill
    assert skill == 1 - (brier / float(row["Reference (prevalence)"]))


@check("manifest carries the calibration block quoted in the report")
def _():
    cal = manifest()["calibration"]
    assert abs(cal["brier_score"] - 0.003088) < 1e-5
    assert abs(cal["observed_prevalence"] - 0.04438) < 1e-5
    assert abs(cal["mean_predicted_risk"] - 0.064325) < 1e-5


@check("cross-validation table carries all six metrics for both models")
def _():
    rows = {r["Model"]: r for r in load_csv("03_cross_validation.csv")}
    need = ["Recall", "Precision", "F1", "ROC-AUC", "PR-AUC", "Accuracy"]
    for model in ("Logistic Regression", "Random Forest"):
        for m in need:
            assert f"Mean {m}" in rows[model], f"{model} missing Mean {m}"
            assert f"Std {m}" in rows[model], f"{model} missing Std {m}"


@check("cross-validation means match the values quoted in Chapter 4")
def _():
    rows = {r["Model"]: r for r in load_csv("03_cross_validation.csv")}
    lr, rf = rows["Logistic Regression"], rows["Random Forest"]
    assert abs(float(lr["Mean Accuracy"]) - 0.7466) < 5e-4
    assert abs(float(lr["Mean Precision"]) - 0.1266) < 5e-4
    assert abs(float(lr["Mean Recall"]) - 0.7967) < 5e-4
    assert abs(float(lr["Mean F1"]) - 0.2185) < 5e-4
    assert abs(float(lr["Mean ROC-AUC"]) - 0.8432) < 5e-4
    assert abs(float(rf["Mean Accuracy"]) - 0.9931) < 5e-4
    assert abs(float(rf["Mean Precision"]) - 0.9518) < 5e-4
    assert abs(float(rf["Mean Recall"]) - 0.8917) < 5e-4
    assert abs(float(rf["Mean F1"]) - 0.9199) < 5e-4
    assert abs(float(rf["Mean ROC-AUC"]) - 0.9966) < 5e-4


# ---------------------------------------------------------------- runner
def main():
    failures = 0
    for name, fn in CHECKS:
        try:
            fn()
            print(f"PASS  {name}")
        except AssertionError as exc:
            failures += 1
            print(f"FAIL  {name}\n      {exc}")
        except Exception as exc:  # noqa: BLE001
            failures += 1
            print(f"ERROR {name}\n      {type(exc).__name__}: {exc}")
    print(f"\n{len(CHECKS) - failures}/{len(CHECKS)} checks passed")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
