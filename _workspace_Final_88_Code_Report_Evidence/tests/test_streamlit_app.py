"""Automated checks for the Streamlit artefact.

Verifies that the shipped model, configuration and app agree with the values
reported in the dissertation, and that the app renders and classifies without
raising an exception.
"""

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
APP_DIR = ROOT / "Stroke_History_Streamlit_App"

CHECKS = []


def check(name):
    def wrapper(fn):
        CHECKS.append((name, fn))
        return fn

    return wrapper


def config():
    with open(APP_DIR / "app_config.json") as handle:
        return json.load(handle)


def model():
    return joblib.load(APP_DIR / "best_stroke_model.pkl")


def patient(**overrides):
    row = {
        "age": 70.0,
        "hypertension": 1,
        "heart_disease": 0,
        "avg_glucose_level": 242.52,
        "bmi": 45.5,
        "gender": "Male",
        "ever_married": "Yes",
        "work_type": "Private",
        "Residence_type": "Rural",
        "smoking_status": "formerly smoked",
    }
    row.update(overrides)
    cfg = config()
    cols = cfg["numerical_features"] + cfg["categorical_features"]
    return pd.DataFrame([row])[cols]


@check("app files are present")
def _():
    for name in ("app.py", "app_config.json", "best_stroke_model.pkl", "requirements.txt"):
        assert (APP_DIR / name).exists(), f"missing {name}"


@check("app.py parses as valid Python")
def _():
    import ast

    ast.parse((APP_DIR / "app.py").read_text())


@check("config selects the Random Forest at threshold 0.69")
def _():
    cfg = config()
    assert cfg["model_name"] == "Random Forest", cfg["model_name"]
    assert abs(cfg["selected_threshold"] - 0.69) < 1e-6, cfg["selected_threshold"]


@check("config declares ten predictors and no identifier columns")
def _():
    cfg = config()
    assert len(cfg["numerical_features"]) == 5
    assert len(cfg["categorical_features"]) == 5
    assert "Unnamed: 0" not in cfg["feature_columns"]
    assert "id" not in cfg["feature_columns"]


@check("shipped model is a fitted pipeline accepting ten features")
def _():
    m = model()
    assert hasattr(m, "named_steps"), type(m)
    assert m.n_features_in_ == 10, m.n_features_in_
    assert list(m.classes_) == [0, 1]


@check("model reproduces the worked true-positive case (P = 0.992)")
def _():
    p = float(model().predict_proba(patient())[0][1])
    assert abs(p - 0.992) < 0.001, p


@check("model reproduces the worked false-negative case (P = 0.319)")
def _():
    p = float(
        model()
        .predict_proba(
            patient(
                age=71.0,
                hypertension=0,
                avg_glucose_level=195.71,
                bmi=34.1,
                gender="Female",
                ever_married="Yes",
                work_type="Self-employed",
                Residence_type="Urban",
                smoking_status="formerly smoked",
            )
        )[0][1]
    )
    assert abs(p - 0.319) < 0.005, p


@check("model reproduces the worked true-negative case (P = 0.174)")
def _():
    p = float(
        model()
        .predict_proba(
            patient(
                age=53.0,
                hypertension=1,
                avg_glucose_level=151.56,
                bmi=28.5,
                gender="Female",
                ever_married="Yes",
                work_type="Private",
                Residence_type="Urban",
                smoking_status="Unknown",
            )
        )[0][1]
    )
    assert abs(p - 0.174) < 0.01, p


@check("SHAP contributions reconstruct the predicted probability")
def _():
    import shap

    m = model()
    frame = patient()
    pre = m.named_steps["preprocessor"]
    clf = m.named_steps["classifier"]
    transformed = pre.transform(frame)
    explainer = shap.TreeExplainer(clf)
    raw = np.asarray(explainer.shap_values(transformed))
    idx = list(m.classes_).index(1)
    values = raw[0, :, idx] if raw.ndim == 3 else raw[0]
    base = float(np.asarray(explainer.expected_value).reshape(-1)[idx])
    p = float(m.predict_proba(frame)[0][1])
    assert abs(base + values.sum() - p) < 1e-6, abs(base + values.sum() - p)


@check("app renders without exception and shows the 0.69 threshold")
def _():
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(APP_DIR / "app.py"), default_timeout=300)
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    assert not at.error, [e.value for e in at.error]
    labels = {m.label: m.value for m in at.metric}
    assert labels.get("Classification threshold") == "0.69", labels


@check("app classifies the worked case as Class 1 at threshold 0.69")
def _():
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(APP_DIR / "app.py"), default_timeout=300)
    at.run()
    at.number_input[0].set_value(70.0)
    at.number_input[1].set_value(242.52)
    at.number_input[2].set_value(45.5)
    for index, value in enumerate(
        ["Male", "Yes", "Private", "Rural", "Yes", "No", "formerly smoked"]
    ):
        at.selectbox[index].set_value(value)
    at.button[0].click()
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    assert not at.error, [e.value for e in at.error]
    blob = "\n".join(m.value for m in at.markdown)
    assert "0.991953" in blob, "probability not rendered"
    assert "Class 1" in blob, "class label not rendered"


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
