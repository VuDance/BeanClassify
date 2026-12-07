"""So sánh mô hình, phân tích sai số và cây quyết định diễn giải được."""
from __future__ import annotations

import json

import joblib
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import confusion_matrix
from sklearn.tree import DecisionTreeClassifier, export_text, plot_tree

from . import config as C
from .data import load_processed
from .utils import setup_console, setup_matplotlib

plt = setup_matplotlib()

SHAPE_ALL = C.SHAPE_FEATURES + C.SHAPE_FACTORS


def load_models_and_data():
    _, train, test = load_processed()
    le = joblib.load(C.MODEL_DIR / "label_encoder.joblib")
    models = {
        "RandomForest": joblib.load(C.MODEL_DIR / "randomforest.joblib"),
        "SVM": joblib.load(C.MODEL_DIR / "svm.joblib"),
        "NeuralNetwork": joblib.load(C.MODEL_DIR / "neuralnetwork.joblib"),
    }
    X_test = test[C.ALL_FEATURES].to_numpy(float)
    y_test = le.transform(test["Class"])
    metrics = json.loads((C.MODEL_DIR / "metrics.json").read_text(encoding="utf-8"))
    return test, X_test, y_test, le, models, metrics


def plot_model_comparison(metrics: dict) -> None:
    names = ["RandomForest", "SVM", "NeuralNetwork"]
    labels = ["Random Forest", "SVM (RBF)", "Neural Network (MLP)"]
    met = metrics["models"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
    x = np.arange(len(names))
    width = 0.26
    for i, (key, label, color) in enumerate(
        [("accuracy", "Accuracy", "#2E86C1"),
         ("macro_f1", "Macro-F1", "#E67E22"),
         ("balanced_accuracy", "Balanced accuracy", "#27AE60")]
    ):
        vals = [met[n][key] for n in names]
        axes[0].bar(x + (i - 1) * width, vals, width=width, label=label, color=color)
        for xi, v in zip(x + (i - 1) * width, vals):
            axes[0].text(xi, v + 0.003, f"{v:.4f}", ha="center", fontsize=7.5, rotation=90)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, fontsize=8.5)
    axes[0].set_ylim(0.88, 0.96)
    axes[0].set_ylabel("Giá trị")
    axes[0].set_title("Kết quả trên tập kiểm thử")
    axes[0].legend(fontsize=7.5, frameon=False, ncol=3, loc="lower left")

    cv = [met[n]["cv_macro_f1_mean"] for n in names]
    err = [met[n]["cv_macro_f1_std"] for n in names]
    axes[1].bar(x, cv, yerr=err, capsize=4, color=["#2E86C1", "#C0392B", "#27AE60"])
    for xi, v in zip(x, cv):
        axes[1].text(xi, v + 0.004, f"{v:.4f}", ha="center", fontsize=8.5)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels, fontsize=8.5)
    axes[1].set_ylim(0.92, 0.955)
    axes[1].set_ylabel("Macro-F1")
    axes[1].set_title(f"Kiểm định chéo {C.CV_FOLDS}-fold trên tập huấn luyện")
    fig.tight_layout()
    fig.savefig(C.FIG_DIR / "fig16_model_comparison.png")
    plt.close(fig)


def plot_confusion_svm(models: dict, X_test, y_test) -> None:
    model = models["SVM"]
    pred = model.predict(X_test)
    cm = confusion_matrix(y_test, pred, labels=np.arange(len(C.CLASSES)))
    cm_norm = cm / cm.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(8.2, 6.6))
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1)
    for i in range(len(C.CLASSES)):
        for j in range(len(C.CLASSES)):
            if cm[i, j]:
                ax.text(j, i, f"{cm[i, j]}\n{cm_norm[i, j] * 100:.0f}%",
                        ha="center", va="center", fontsize=8,
                        color="white" if cm_norm[i, j] > 0.55 else "#222222")
    ax.set_xticks(range(len(C.CLASSES)))
    ax.set_xticklabels([C.CLASS_VI[c] for c in C.CLASSES], rotation=35, ha="right")
    ax.set_yticks(range(len(C.CLASSES)))
    ax.set_yticklabels([C.CLASS_VI[c] for c in C.CLASSES])
    ax.set_xlabel("Dự đoán")
    ax.set_ylabel("Thực tế")
    ax.set_title("Ma trận nhầm lẫn của SVM (số mẫu và % theo hàng)")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03, label="Tỉ lệ theo hàng")
    fig.tight_layout()
    fig.savefig(C.FIG_DIR / "fig17_confusion_svm.png")
    plt.close(fig)


def plot_confusion_matrices(models: dict, X_test, y_test) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.7))
    titles = ["Random Forest", "SVM (RBF)", "Neural Network (MLP)"]
    for ax, (name, model), title in zip(axes, models.items(), titles):
        pred = model.predict(X_test)
        cm = confusion_matrix(y_test, pred, labels=np.arange(len(C.CLASSES)))
        cm_norm = cm / cm.sum(axis=1, keepdims=True)
        im = ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1)
        for i in range(len(C.CLASSES)):
            for j in range(len(C.CLASSES)):
                if cm[i, j]:
                    ax.text(j, i, f"{cm[i, j]}", ha="center", va="center",
                            fontsize=7, color="white" if cm_norm[i, j] > 0.5 else "#222222")
        ax.set_xticks(range(len(C.CLASSES)))
        ax.set_xticklabels([C.CLASS_VI[c] for c in C.CLASSES], rotation=45, ha="right", fontsize=7.5)
        ax.set_yticks(range(len(C.CLASSES)))
        ax.set_yticklabels([C.CLASS_VI[c] for c in C.CLASSES], fontsize=7.5)
        ax.set_title(title)
        ax.set_xlabel("Dự đoán")
        ax.set_ylabel("Thực tế")
    fig.colorbar(im, ax=axes, fraction=0.02, pad=0.02, label="Tỉ lệ theo hàng")
    fig.savefig(C.FIG_DIR / "fig17_confusion_matrices.png", bbox_inches="tight")
    plt.close(fig)


def plot_per_class(per_class: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(10, 4.5))
    x = np.arange(len(per_class))
    width = 0.26
    for i, (col, color) in enumerate(
        [("Precision", "#2E86C1"), ("Recall", "#E67E22"), ("F1", "#27AE60")]
    ):
        ax.bar(x + (i - 1) * width, per_class[col], width=width, label=col, color=color)
        for xi, v in zip(x + (i - 1) * width, per_class[col]):
            ax.text(xi, v + 0.004, f"{v:.3f}", ha="center", fontsize=7, rotation=90)
    ax.set_xticks(x)
    ax.set_xticklabels([C.CLASS_VI[c] for c in per_class["Class"]], rotation=20)
    ax.set_ylim(0.75, 1.02)
    ax.set_ylabel("Giá trị")
    ax.set_title("Precision / Recall / F1 của SVM theo từng lớp")
    ax.legend(ncol=3, fontsize=8, frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(C.FIG_DIR / "fig18_per_class.png")
    plt.close(fig)


def error_analysis(metrics: dict, test: pd.DataFrame) -> dict:
    pred = pd.read_csv(C.TAB_DIR / "test_predictions.csv")
    y_true = pred["y_true"].to_numpy()
    y_pred = pred["y_pred"].to_numpy()
    n = len(pred)
    err = pred["correct"] == False  # noqa: E712
    cm = confusion_matrix(y_true, y_pred, labels=np.arange(len(C.CLASSES)))

    # cặp nhầm lẫn
    pairs = []
    for i in range(len(C.CLASSES)):
        for j in range(len(C.CLASSES)):
            if i != j and cm[i, j] > 0:
                pairs.append(
                    {"true": C.CLASSES[i], "pred": C.CLASSES[j], "count": int(cm[i, j]),
                     "share_of_class": cm[i, j] / cm[i].sum()}
                )
    pairs = pd.DataFrame(pairs).sort_values("count", ascending=False)
    pairs.to_csv(C.TAB_DIR / "20_error_pairs.csv", index=False)

    # sai số theo lớp
    err_cls = pd.DataFrame(
        {
            "Class": C.CLASSES,
            "Support": cm.sum(axis=1),
            "Errors": [int(cm[i].sum() - cm[i, i]) for i in range(len(C.CLASSES))],
            "Error_rate": [1 - cm[i, i] / cm[i].sum() for i in range(len(C.CLASSES))],
        }
    )
    err_cls.to_csv(C.TAB_DIR / "21_error_by_class.csv", index=False)

    # độ tin cậy
    conf = pred["confidence"].to_numpy()
    bins = [0, 0.4, 0.6, 0.8, 0.9, 1.0001]
    labels = ["<0,4", "0,4–0,6", "0,6–0,8", "0,8–0,9", "0,9–1,0"]
    bucket = pd.cut(conf, bins=bins, labels=labels, right=False, include_lowest=True)
    rows = []
    ece = 0.0
    for lab in labels:
        m = bucket == lab
        if m.sum() == 0:
            continue
        acc = float((y_true[m] == y_pred[m]).mean())
        mc = float(conf[m].mean())
        ece += (m.sum() / n) * abs(acc - mc)
        rows.append({"Bin": lab, "Count": int(m.sum()), "Accuracy": acc,
                     "Mean_confidence": mc})
    conf_table = pd.DataFrame(rows)
    conf_table.to_csv(C.TAB_DIR / "22_confidence_bins.csv", index=False)

    # ngoại lệ vs lỗi
    clean, _, _ = load_processed()
    merged = pred.merge(
        clean[C.ALL_FEATURES + ["outlier_any", "outlier_iforest"]],
        on=C.ALL_FEATURES, how="left",
    )
    out_stats = {}
    for flag in ["outlier_any", "outlier_iforest"]:
        a = merged[merged[flag] == False]["correct"]  # noqa: E712
        b = merged[merged[flag] == True]["correct"]  # noqa: E712
        table = np.array([[a.sum(), (~a).sum()], [b.sum(), (~b).sum()]])
        chi2, p, _, _ = stats.chi2_contingency(table)
        out_stats[flag] = {
            "n_normal": int(len(a)),
            "err_normal": float(1 - a.mean()),
            "n_outlier": int(len(b)),
            "err_outlier": float(1 - b.mean()),
            "chi2": float(chi2),
            "p_value": float(p),
        }
    pd.DataFrame(out_stats).T.to_csv(C.TAB_DIR / "23_error_outliers.csv")

    # đặc trưng của mẫu sai
    feat_err = pred.groupby("true_class")[["Area", "AspectRatio", "Roundness", "confidence"]].mean()
    feat_err.to_csv(C.TAB_DIR / "24_error_feature_means.csv", index=True)

    return {
        "pairs": pairs,
        "err_cls": err_cls,
        "conf": conf_table,
        "ece": float(ece),
        "outliers": out_stats,
        "accuracy": float((y_true == y_pred).mean()),
    }


def plot_errors(res: dict, pred: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8))
    pairs = res["pairs"].head(8).iloc[::-1]
    labels = [f"{C.CLASS_VI[t]} → {C.CLASS_VI[p]}" for t, p in zip(pairs["true"], pairs["pred"])]
    axes[0].barh(labels, pairs["count"], color="#C0392B")
    for i, (v, s) in enumerate(zip(pairs["count"], pairs["share_of_class"])):
        axes[0].text(v + 0.6, i, f"{v} ({s * 100:.1f}%)", va="center", fontsize=8)
    axes[0].set_xlabel("Số mẫu bị phân loại nhầm")
    axes[0].set_title("Các cặp nhầm lẫn phổ biến nhất")
    axes[0].set_xlim(0, pairs["count"].max() * 1.25)

    # sai số theo lớp
    ec = res["err_cls"]
    axes[1].bar([C.CLASS_VI[c] for c in ec["Class"]], ec["Error_rate"] * 100, color="#E67E22")
    for i, v in enumerate(ec["Error_rate"] * 100):
        axes[1].text(i, v + 0.1, f"{v:.1f}%", ha="center", fontsize=8)
    axes[1].set_ylabel("Tỉ lệ lỗi (%)")
    axes[1].set_title("Tỉ lệ phân loại sai theo từng lớp")
    axes[1].tick_params(axis="x", rotation=20)
    fig.tight_layout()
    fig.savefig(C.FIG_DIR / "fig19_error_analysis.png")
    plt.close(fig)


def plot_confidence(res: dict, pred: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.5))
    conf = res["conf"]
    axes[0].plot([0, 1], [0, 1], "--", color="#95A5A6", lw=1, label="Hoàn hảo")
    axes[0].plot(conf["Mean_confidence"], conf["Accuracy"], "o-", color="#2E86C1",
                 label="SVM")
    for _, r in conf.iterrows():
        axes[0].annotate(f"n={r['Count']}", (r["Mean_confidence"], r["Accuracy"]),
                         textcoords="offset points", xytext=(4, -12), fontsize=7)
    axes[0].set_xlabel("Độ tin cậy trung bình của dự đoán")
    axes[0].set_ylabel("Độ chính xác thực tế")
    axes[0].set_title(f"Đường cong hiệu chuẩn (ECE = {res['ece']:.3f})")
    axes[0].legend(fontsize=8, frameon=False)

    bins = np.linspace(0, 1, 21)
    axes[1].hist(pred.loc[pred["correct"], "confidence"], bins=bins, alpha=0.65,
                 color="#27AE60", label="Đúng")
    axes[1].hist(pred.loc[~pred["correct"], "confidence"], bins=bins, alpha=0.7,
                 color="#C0392B", label="Sai")
    axes[1].set_xlabel("Độ tin cậy")
    axes[1].set_ylabel("Số mẫu")
    axes[1].set_title("Phân bố độ tin cậy của mẫu đúng / sai")
    axes[1].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(C.FIG_DIR / "fig20_confidence.png")
    plt.close(fig)


def decision_tree_rules() -> dict:
    _, train, test = load_processed()
    le = joblib.load(C.MODEL_DIR / "label_encoder.joblib")
    X = train[SHAPE_ALL].to_numpy(float)
    y = le.transform(train["Class"])
    tree = DecisionTreeClassifier(max_depth=4, min_samples_leaf=30,
                                  random_state=C.SEED)
    tree.fit(X, y)
    X_test = test[SHAPE_ALL].to_numpy(float)
    y_test = le.transform(test["Class"])
    acc = float(tree.score(X_test, y_test))

    feature_names = [C.FEATURE_LABELS_VI[f] for f in SHAPE_ALL]
    rules = export_text(tree, feature_names=feature_names)
    (C.TAB_DIR / "25_decision_tree_rules.txt").write_text(rules, encoding="utf-8")

    fig, ax = plt.subplots(figsize=(19, 8.5))
    plot_tree(tree, feature_names=feature_names,
              class_names=[C.CLASS_VI[c] for c in C.CLASSES],
              filled=True, rounded=True, fontsize=6, ax=ax, impurity=False,
              proportion=False)
    ax.set_title(f"Cây quyết định trên 10 đặc trưng hình dạng (depth=4, test acc={acc:.3f})",
                 fontsize=11)
    fig.savefig(C.FIG_DIR / "fig21_decision_tree.png", bbox_inches="tight")
    plt.close(fig)
    return {"test_accuracy": acc, "rules": rules}


def run_model_analysis() -> dict:
    test, X_test, y_test, le, models, metrics = load_models_and_data()
    plot_model_comparison(metrics)
    plot_confusion_svm(models, X_test, y_test)
    per_class = pd.read_csv(C.TAB_DIR / "per_class_best.csv")
    plot_per_class(per_class)
    pred = pd.read_csv(C.TAB_DIR / "test_predictions.csv")
    err = error_analysis(metrics, test)
    plot_errors(err, pred)
    plot_confidence(err, pred)
    tree = decision_tree_rules()
    summary = {
        "ece": err["ece"],
        "top_pairs": err["pairs"].head(5).to_dict(orient="records"),
        "error_by_class": err["err_cls"].to_dict(orient="records"),
        "outliers": err["outliers"],
        "confidence_bins": err["conf"].to_dict(orient="records"),
        "tree_accuracy": tree["test_accuracy"],
    }
    (C.TAB_DIR / "model_analysis_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return summary


if __name__ == "__main__":
    setup_console()
    run_model_analysis()
