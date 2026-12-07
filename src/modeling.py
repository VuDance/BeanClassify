"""Huấn luyện và đánh giá 3 mô hình: Random Forest, SVM, Neural Network (MLP)."""
from __future__ import annotations

import json
import os
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_validate
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import SVC

from . import config as C
from .data import load_processed
from .utils import setup_console

CLASSES = C.CLASSES
SHORT = {c: C.CLASS_VI[c] for c in CLASSES}


# ---------------------------------------------------------------------------
# Chuẩn bị dữ liệu
# ---------------------------------------------------------------------------
def load_xy():
    _, train, test = load_processed()
    le = LabelEncoder().fit(CLASSES)
    X_train = train[C.ALL_FEATURES].to_numpy(float)
    y_train = le.transform(train["Class"])
    X_test = test[C.ALL_FEATURES].to_numpy(float)
    y_test = le.transform(test["Class"])
    return X_train, y_train, X_test, y_test, le


def metrics_dict(y_true, y_pred, y_proba=None) -> dict:
    out = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted")),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
    }
    if y_proba is not None:
        top3 = np.argsort(y_proba, axis=1)[:, -3:]
        out["top3_accuracy"] = float(np.mean([t in top3[i] for i, t in enumerate(y_true)]))
    return out


def per_class_table(y_true, y_pred) -> pd.DataFrame:
    p, r, f, s = precision_recall_fscore_support(
        y_true, y_pred, labels=np.arange(len(CLASSES)), zero_division=0
    )
    return pd.DataFrame(
        {
            "Class": CLASSES,
            "Precision": p,
            "Recall": r,
            "F1": f,
            "Support": s,
        }
    )


# ---------------------------------------------------------------------------
# Định nghĩa mô hình
# ---------------------------------------------------------------------------
def model_specs() -> dict:
    return {
        "RandomForest": {
            "estimator": RandomForestClassifier(
                n_estimators=300, random_state=C.SEED, n_jobs=1,
                class_weight="balanced",
            ),
            "grid": {
                "max_depth": [None, 24],
                "min_samples_leaf": [1, 2],
                "max_features": ["sqrt"],
            },
            "final": {"n_estimators": 500},
        },
        "SVM": {
            "estimator": Pipeline(
                [
                    ("scaler", StandardScaler()),
                    ("svc", SVC(C=10, gamma="scale", class_weight="balanced",
                                random_state=C.SEED)),
                ]
            ),
            "grid": {
                "svc__C": [1, 10, 100],
                "svc__gamma": ["scale", 0.01, 0.05],
            },
            "final": {},
        },
        "NeuralNetwork": {
            "estimator": Pipeline(
                [
                    ("scaler", StandardScaler()),
                    ("mlp", MLPClassifier(
                        hidden_layer_sizes=(64, 32), alpha=1e-3, max_iter=500,
                        early_stopping=True, validation_fraction=0.12,
                        n_iter_no_change=20, random_state=C.SEED,
                    )),
                ]
            ),
            "grid": {
                "mlp__hidden_layer_sizes": [(64, 32), (128, 64)],
                "mlp__alpha": [1e-4, 1e-3],
            },
            "final": {},
        },
    }


def tune_all(X_train, y_train, cv: int = 3) -> tuple[dict, dict]:
    specs = model_specs()
    best_models, tuning = {}, {}
    for name, spec in specs.items():
        t0 = time.perf_counter()
        search = GridSearchCV(
            spec["estimator"], spec["grid"], cv=cv, scoring="f1_macro",
            n_jobs=1, refit=True,
        )
        search.fit(X_train, y_train)
        fit_s = time.perf_counter() - t0
        best_models[name] = search.best_estimator_
        tuning[name] = {
            "best_params": {k: str(v) for k, v in search.best_params_.items()},
            "best_cv_macro_f1": float(search.best_score_),
            "search_seconds": round(fit_s, 1),
            "n_candidates": len(search.cv_results_["params"]),
        }
        print(f"[tune] {name}: F1={search.best_score_:.4f} params={search.best_params_} ({fit_s:.1f}s)")
    return best_models, tuning


# ---------------------------------------------------------------------------
# Đánh giá
# ---------------------------------------------------------------------------
def evaluate_all(best_models: dict, X_train, y_train, X_test, y_test) -> dict:
    cv = StratifiedKFold(n_splits=C.CV_FOLDS, shuffle=True, random_state=C.SEED)
    results = {}
    fitted = {}
    for name, model in best_models.items():
        # CV trên tập huấn luyện (dùng bản không bật probability để nhanh)
        cv_model = model
        if name == "SVM":
            cv_model = Pipeline(
                [
                    ("scaler", StandardScaler()),
                    (
                        "svc",
                        SVC(
                            C=model.named_steps["svc"].C,
                            gamma=model.named_steps["svc"].gamma,
                            class_weight="balanced",
                            random_state=C.SEED,
                        ),
                    ),
                ]
            )
        t0 = time.perf_counter()
        cv_res = cross_validate(
            cv_model, X_train, y_train, cv=cv, n_jobs=1,
            scoring=["accuracy", "f1_macro", "balanced_accuracy"],
        )
        cv_s = time.perf_counter() - t0

        # fit cuối trên toàn bộ tập huấn luyện
        final = model
        if name == "SVM":
            final = Pipeline(
                [
                    ("scaler", StandardScaler()),
                    (
                        "svc",
                        SVC(
                            C=model.named_steps["svc"].C,
                            gamma=model.named_steps["svc"].gamma,
                            class_weight="balanced",
                            probability=True,
                            random_state=C.SEED,
                        ),
                    ),
                ]
            )
        if name == "RandomForest":
            final = model.set_params(n_estimators=500)
        t0 = time.perf_counter()
        final.fit(X_train, y_train)
        fit_s = time.perf_counter() - t0
        t0 = time.perf_counter()
        y_pred = final.predict(X_test)
        pred_s = time.perf_counter() - t0
        y_proba = final.predict_proba(X_test)
        fitted[name] = final

        metrics = metrics_dict(y_test, y_pred, y_proba)
        metrics.update(
            {
                "cv_accuracy_mean": float(cv_res["test_accuracy"].mean()),
                "cv_accuracy_std": float(cv_res["test_accuracy"].std()),
                "cv_macro_f1_mean": float(cv_res["test_f1_macro"].mean()),
                "cv_macro_f1_std": float(cv_res["test_f1_macro"].std()),
                "cv_balanced_acc_mean": float(cv_res["test_balanced_accuracy"].mean()),
                "cv_balanced_acc_std": float(cv_res["test_balanced_accuracy"].std()),
                "cv_seconds": round(cv_s, 1),
                "fit_seconds": round(fit_s, 1),
                "predict_seconds": round(pred_s, 2),
            }
        )
        results[name] = metrics
        print(
            f"[test] {name}: acc={metrics['accuracy']:.4f} macroF1={metrics['macro_f1']:.4f} "
            f"balacc={metrics['balanced_accuracy']:.4f} | CV F1={metrics['cv_macro_f1_mean']:.4f}"
            f"±{metrics['cv_macro_f1_std']:.4f} | fit {fit_s:.1f}s pred {pred_s:.2f}s"
        )
    return {"models": results, "fitted": fitted}


def select_best(results: dict) -> str:
    """Chọn mô hình theo macro-F1 (ưu tiên), hoà thì theo độ chính xác."""
    return max(results, key=lambda m: (results[m]["macro_f1"], results[m]["accuracy"]))


# ---------------------------------------------------------------------------
# Thí nghiệm cân bằng dữ liệu
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# Mô hình bất biến tỉ lệ dùng cho ảnh chưa hiệu chuẩn
# ---------------------------------------------------------------------------
def train_invariant_model(X_train, y_train, X_test, y_test) -> dict:
    idx = [C.ALL_FEATURES.index(f) for f in C.INVARIANT_FEATURES]
    Xtr, Xte = X_train[:, idx], X_test[:, idx]
    model = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "svc",
                SVC(C=10, gamma="scale", class_weight="balanced",
                    probability=True, random_state=C.SEED),
            ),
        ]
    )
    model.fit(Xtr, y_train)
    pred = model.predict(Xte)
    met = metrics_dict(y_test, pred, model.predict_proba(Xte))
    cv = StratifiedKFold(n_splits=C.CV_FOLDS, shuffle=True, random_state=C.SEED)
    cv_model = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "svc",
                SVC(C=10, gamma="scale", class_weight="balanced", random_state=C.SEED),
            ),
        ]
    )
    cv_res = cross_validate(
        cv_model, Xtr, y_train, cv=cv, n_jobs=1,
        scoring=["accuracy", "f1_macro", "balanced_accuracy"],
    )
    met.update(
        {
            "cv_accuracy_mean": float(cv_res["test_accuracy"].mean()),
            "cv_macro_f1_mean": float(cv_res["test_f1_macro"].mean()),
            "features": C.INVARIANT_FEATURES,
            "correct": int((pred == y_test).sum()),
            "total": int(len(y_test)),
        }
    )
    joblib.dump(model, C.MODEL_DIR / "model_shape.joblib", compress=3)
    return met


# ---------------------------------------------------------------------------
# Thí nghiệm cải thiện
# ---------------------------------------------------------------------------
def improvement_experiments(
    best_name: str, best_model, X_train, y_train, X_test, y_test
) -> pd.DataFrame:
    from sklearn.ensemble import RandomForestClassifier as RF
    from sklearn.neural_network import MLPClassifier as MLP

    rows = []
    pred = best_model.predict(X_test)
    base = metrics_dict(y_test, pred)
    rows.append({"Phuong_an": "Baseline (mô hình tốt nhất)", **base})

    # 1) Ensemble soft-voting RF + SVM + MLP
    ens = VotingClassifier(
        [
            ("rf", RF(n_estimators=400, random_state=C.SEED, n_jobs=1,
                      class_weight="balanced")),
            ("svm", Pipeline([("scaler", StandardScaler()),
                              ("svc", SVC(C=10, gamma="scale", probability=True,
                                          class_weight="balanced", random_state=C.SEED))])),
            ("mlp", Pipeline([("scaler", StandardScaler()),
                              ("mlp", MLP(hidden_layer_sizes=(64, 32), alpha=1e-3,
                                          max_iter=400, early_stopping=True,
                                          random_state=C.SEED))])),
        ],
        voting="soft",
        n_jobs=1,
    )
    ens.fit(X_train, y_train)
    rows.append({"Phuong_an": "Soft-voting (RF+SVM+MLP)",
                 **metrics_dict(y_test, ens.predict(X_test), ens.predict_proba(X_test))})
    joblib.dump(ens, C.MODEL_DIR / "ensemble_voting.joblib", compress=3)

    # 2) Bổ sung đặc trưng tương tác
    def add_interactions(X):
        A, P = X[:, 0], X[:, 1]
        L, l = X[:, 2], X[:, 3]
        return np.column_stack([X, A / P, L * l, A / (L * l), P / L])

    extra_names = ["Area/Perimeter", "Major*Minor", "Area/(Major*Minor)", "Perimeter/Major"]
    svm_extra = Pipeline(
        [("scaler", StandardScaler()),
         ("svc", SVC(C=10, gamma="scale", class_weight="balanced",
                     probability=True, random_state=C.SEED))]
    )
    svm_extra.fit(add_interactions(X_train), y_train)
    rows.append({"Phuong_an": "+4 đặc trưng tương tác",
                 **metrics_dict(y_test, svm_extra.predict(add_interactions(X_test)),
                                svm_extra.predict_proba(add_interactions(X_test)))})

    table = pd.DataFrame(rows)
    table["Delta_macroF1"] = table["macro_f1"] - table.loc[0, "macro_f1"]
    return table


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
def run_modeling() -> dict:
    X_train, y_train, X_test, y_test, le = load_xy()
    n, p = X_train.shape
    n_test = len(y_test)
    print(f"Train {n}×{p} | Test {n_test} | {len(CLASSES)} lớp")

    # Baseline đa số
    majority = np.bincount(y_train).argmax()
    base_pred = np.full_like(y_test, majority)
    baseline = metrics_dict(y_test, base_pred)

    best_models, tuning = tune_all(X_train, y_train, cv=3)
    ev = evaluate_all(best_models, X_train, y_train, X_test, y_test)
    results, fitted = ev["models"], ev["fitted"]
    best_name = select_best(results)
    best_model = fitted[best_name]
    print(f"==> Mô hình tốt nhất: {best_name}")

    # lưu mô hình
    for name, mdl in fitted.items():
        joblib.dump(mdl, C.MODEL_DIR / f"{name.lower()}.joblib", compress=3)
    joblib.dump(best_model, C.MODEL_DIR / "best_model.joblib", compress=3)
    joblib.dump(le, C.MODEL_DIR / "label_encoder.joblib")
    (C.MODEL_DIR / "model_meta.json").write_text(
        json.dumps(
            {
                "best_model": best_name,
                "features": C.ALL_FEATURES,
                "classes": CLASSES,
                "dataset_px_per_mm": C.DATASET_PX_PER_MM,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    # dự đoán trên test để phân tích lỗi
    y_pred = best_model.predict(X_test)
    proba = best_model.predict_proba(X_test)
    pred_df = pd.DataFrame({"y_true": y_test, "y_pred": y_pred, "correct": y_pred == y_test})
    for i, cls in enumerate(CLASSES):
        pred_df[f"p_{cls}"] = proba[:, i]
    pred_df["confidence"] = proba.max(axis=1)
    pred_df["true_class"] = [CLASSES[i] for i in y_test]
    pred_df["pred_class"] = [CLASSES[i] for i in y_pred]
    # gắn lại đặc trưng gốc
    pred_df = pd.concat(
        [pred_df.reset_index(drop=True),
         pd.DataFrame(X_test, columns=C.ALL_FEATURES)], axis=1
    )
    pred_df.to_csv(C.TAB_DIR / "test_predictions.csv", index=False)

    per_class = per_class_table(y_test, y_pred)
    per_class.to_csv(C.TAB_DIR / "per_class_best.csv", index=False)
    cm = confusion_matrix(y_test, y_pred, labels=np.arange(len(CLASSES)))
    np.savetxt(C.TAB_DIR / "confusion_best.csv", cm, fmt="%d", delimiter=",")

    # mô hình bất biến tỉ lệ cho ảnh
    inv = train_invariant_model(X_train, y_train, X_test, y_test)
    print(f"[image] scale-invariant model: acc={inv['accuracy']:.4f} F1={inv['macro_f1']:.4f}")

    # cải thiện
    imp = improvement_experiments(best_name, best_model, X_train, y_train, X_test, y_test)
    imp.to_csv(C.TAB_DIR / "improvements.csv", index=False)

    # kích thước file mô hình
    sizes = {
        name: round(os.path.getsize(C.MODEL_DIR / f"{name.lower()}.joblib") / 1e6, 2)
        for name in fitted
    }
    metrics = {
        "n_train": int(n),
        "n_test": int(n_test),
        "n_features": int(p),
        "classes": CLASSES,
        "baseline_majority": baseline,
        "tuning": tuning,
        "models": results,
        "best_model": best_name,
        "selection": "macro-F1 trên tập kiểm thử (ưu tiên), sau đó accuracy",
        "per_class_best": per_class.to_dict(orient="records"),
        "confusion_best": cm.tolist(),
        "model_sizes_mb": sizes,
        "invariant_model": inv,
        "improvements": imp.to_dict(orient="records"),
    }
    (C.MODEL_DIR / "metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return metrics


if __name__ == "__main__":
    setup_console()
    run_modeling()
