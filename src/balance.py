"""Thí nghiệm cân bằng dữ liệu: ảnh hưởng của mất cân bằng lớp và undersampling."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import SVC

from . import config as C
from .data import balanced_test_indices, load_processed, undersample_train
from .utils import setup_console, setup_matplotlib

plt = setup_matplotlib()


def build_model(name: str, class_weight):
    if name == "RandomForest":
        return RandomForestClassifier(
            n_estimators=400, random_state=C.SEED, n_jobs=1,
            class_weight=class_weight,
        )
    return Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "svc",
                SVC(C=10, gamma="scale", class_weight=class_weight,
                    random_state=C.SEED),
            ),
        ]
    )


def run_balance_experiment() -> pd.DataFrame:
    _, train, test = load_processed()
    le = LabelEncoder().fit(C.CLASSES)
    X_train = train[C.ALL_FEATURES].to_numpy(float)
    y_train = le.transform(train["Class"])
    X_test = test[C.ALL_FEATURES].to_numpy(float)
    y_test = le.transform(test["Class"])

    X_bal, y_bal = undersample_train(
        pd.DataFrame(X_train, columns=C.ALL_FEATURES), y_train
    )
    X_bal = X_bal.to_numpy(float)
    bal_idx = balanced_test_indices(y_test)
    X_test_bal, y_test_bal = X_test[bal_idx], y_test[bal_idx]

    strategies = [
        ("Đầy đủ – không cân bằng", X_train, y_train, None),
        ("Đầy đủ – class_weight='balanced'", X_train, y_train, "balanced"),
        ("Undersampling – cân bằng", X_bal, y_bal, None),
    ]
    rows = []
    for name in ["RandomForest", "SVM"]:
        for strategy, Xtr, ytr, cw in strategies:
            model = build_model(name, cw)
            model.fit(Xtr, ytr)
            for test_name, Xte, yte in [
                ("Test tự nhiên", X_test, y_test),
                ("Test cân bằng", X_test_bal, y_test_bal),
            ]:
                pred = model.predict(Xte)
                recalls = recall_score(
                    yte, pred, labels=np.arange(len(C.CLASSES)), average=None,
                    zero_division=0,
                )
                row = {
                    "Model": name,
                    "Chien_luoc": strategy,
                    "Tap_kiem_thu": test_name,
                    "Accuracy": accuracy_score(yte, pred),
                    "Macro_F1": f1_score(yte, pred, average="macro"),
                    "Balanced_Accuracy": balanced_accuracy_score(yte, pred),
                    "Recall_gap": float(recalls.max() - recalls.min()),
                    "Macro_vs_Weighted_gap": float(
                        f1_score(yte, pred, average="macro")
                        - f1_score(yte, pred, average="weighted")
                    ),
                }
                for cls, r in zip(C.CLASSES, recalls):
                    row[f"Recall_{cls}"] = float(r)
                rows.append(row)
            print(f"[balance] {name:12s} | {strategy:32s} | F1={rows[-2]['Macro_F1']:.4f}")

    df = pd.DataFrame(rows)
    df.to_csv(C.TAB_DIR / "15_balanced_experiment.csv", index=False)

    # cập nhật metrics.json nếu có
    metrics_path = C.MODEL_DIR / "metrics.json"
    if metrics_path.exists():
        data = json.loads(metrics_path.read_text(encoding="utf-8"))
        data["balanced_experiment"] = df.to_dict(orient="records")
        data["balanced_note"] = (
            "So sánh 3 chiến lược trên cùng tập kiểm thử; test cân bằng lấy 104 mẫu/lớp."
        )
        metrics_path.write_text(
            json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    return df


def plot_balance(df: pd.DataFrame) -> None:
    svm = df[(df["Model"] == "SVM") & (df["Tap_kiem_thu"] == "Test tự nhiên")]
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.8))

    x = np.arange(len(C.CLASSES))
    width = 0.26
    colors = ["#95A5A6", "#2E86C1", "#27AE60"]
    for i, (strategy, color) in enumerate(
        zip(svm["Chien_luoc"].tolist(), colors)
    ):
        vals = svm[svm["Chien_luoc"] == strategy][
            [f"Recall_{c}" for c in C.CLASSES]
        ].to_numpy().ravel()
        axes[0].bar(x + (i - 1) * width, vals, width=width, label=strategy, color=color)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([C.CLASS_VI[c] for c in C.CLASSES], rotation=30, ha="right")
    axes[0].set_ylim(0.7, 1.005)
    axes[0].set_ylabel("Recall")
    axes[0].set_title("Recall từng lớp – SVM, test tự nhiên")
    axes[0].legend(fontsize=7.5, frameon=False, loc="lower right")

    sub = df[df["Model"] == "SVM"]
    labels = sub["Chien_luoc"].unique().tolist()
    x2 = np.arange(len(labels))
    for i, (test_name, color) in enumerate(
        [("Test tự nhiên", "#2E86C1"), ("Test cân bằng", "#E67E22")]
    ):
        vals = [
            float(sub[(sub["Chien_luoc"] == lab) & (sub["Tap_kiem_thu"] == test_name)]["Macro_F1"].iloc[0])
            for lab in labels
        ]
        axes[1].bar(x2 + (i - 0.5) * 0.35, vals, width=0.35, label=test_name, color=color)
    axes[1].set_xticks(x2)
    axes[1].set_xticklabels([l.replace(" – ", "\n") for l in labels], fontsize=8)
    axes[1].set_ylim(0.88, 0.95)
    axes[1].set_ylabel("Macro-F1")
    axes[1].set_title("Macro-F1 theo chiến lược huấn luyện")
    axes[1].legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(C.FIG_DIR / "fig14_balanced_experiment.png")
    plt.close(fig)


def cv_balanced_comparison() -> pd.DataFrame:
    """5-fold CV: dữ liệu đầy đủ vs undersampling (SVM)."""
    _, train, _ = load_processed()
    le = LabelEncoder().fit(C.CLASSES)
    X = train[C.ALL_FEATURES].to_numpy(float)
    y = le.transform(train["Class"])
    cv = StratifiedKFold(n_splits=C.CV_FOLDS, shuffle=True, random_state=C.SEED)
    rows = []
    for strategy, cw, balanced in [
        ("Đầy đủ – không cân bằng", None, False),
        ("Đầy đủ – class_weight", "balanced", False),
        ("Undersampling", None, True),
    ]:
        # undersampling được thực hiện bên trong từng fold để không rò rỉ
        scores = []
        for tr, va in cv.split(X, y):
            Xtr, ytr = X[tr], y[tr]
            if balanced:
                Xtr_df, ytr = undersample_train(
                    pd.DataFrame(Xtr, columns=C.ALL_FEATURES), ytr
                )
                Xtr = Xtr_df.to_numpy(float)
            model = build_model("SVM", cw)
            model.fit(Xtr, ytr)
            pred = model.predict(X[va])
            scores.append(f1_score(y[va], pred, average="macro"))
        rows.append(
            {
                "Chien_luoc": strategy,
                "CV_MacroF1": float(np.mean(scores)),
                "CV_MacroF1_std": float(np.std(scores)),
            }
        )
    df = pd.DataFrame(rows)
    df.to_csv(C.TAB_DIR / "16_balance_cv.csv", index=False)
    return df


if __name__ == "__main__":
    setup_console()
    df = run_balance_experiment()
    plot_balance(df)
    print(cv_balanced_comparison().to_string(index=False))
