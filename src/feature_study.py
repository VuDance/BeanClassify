"""Phân tích đặc trưng: độ quan trọng, ablation nhóm, chọn lọc đặc trưng."""
from __future__ import annotations

import json
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.feature_selection import SelectKBest, f_classif, mutual_info_classif
from sklearn.inspection import permutation_importance
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import SVC

from . import config as C
from .data import load_processed
from .utils import setup_console, setup_matplotlib

plt = setup_matplotlib()

GROUP_COLORS = {
    "Kích thước": "#2E86C1",
    "Hình dạng": "#E67E22",
    "Hệ số hình dạng": "#27AE60",
}


def load_data():
    _, train, test = load_processed()
    le = LabelEncoder().fit(C.CLASSES)
    X_train = train[C.ALL_FEATURES].to_numpy(float)
    y_train = le.transform(train["Class"])
    X_test = test[C.ALL_FEATURES].to_numpy(float)
    y_test = le.transform(test["Class"])
    return X_train, y_train, X_test, y_test


def svm_pipeline(features: list[str] | None = None) -> Pipeline:
    return Pipeline(
        [
            ("scaler", StandardScaler()),
            ("svc", SVC(C=10, gamma="scale", class_weight="balanced",
                        random_state=C.SEED)),
        ]
    )


def feature_importance(X_train, y_train, X_test, y_test) -> pd.DataFrame:
    svm = joblib.load(C.MODEL_DIR / "best_model.joblib")
    rf = joblib.load(C.MODEL_DIR / "randomforest.joblib")

    t0 = time.perf_counter()
    perm = permutation_importance(
        svm, X_test, y_test, scoring="f1_macro", n_repeats=10,
        random_state=C.SEED, n_jobs=1,
    )
    print(f"[importance] permutation xong ({time.perf_counter()-t0:.1f}s)")

    mi = mutual_info_classif(X_train, y_train, random_state=C.SEED, n_neighbors=5)
    anova = pd.read_csv(C.TAB_DIR / "05_anova_eta2.csv").set_index("Feature")["eta2"]

    df = pd.DataFrame(
        {
            "Feature": C.ALL_FEATURES,
            "Ten_VI": [C.FEATURE_LABELS_VI[f] for f in C.ALL_FEATURES],
            "Nhom": [
                "Kích thước" if f in C.SIZE_FEATURES else
                "Hình dạng" if f in C.SHAPE_FEATURES else "Hệ số hình dạng"
                for f in C.ALL_FEATURES
            ],
            "Permutation_mean": perm.importances_mean,
            "Permutation_std": perm.importances_std,
            "RF_impurity": rf.feature_importances_,
            "MutualInfo": mi,
            "ANOVA_eta2": [float(anova[f]) for f in C.ALL_FEATURES],
        }
    )
    rank_cols = ["Permutation_mean", "RF_impurity", "MutualInfo", "ANOVA_eta2"]
    for col in rank_cols:
        df[f"rank_{col}"] = df[col].rank(ascending=False, method="min").astype(int)
    df["Rank_TB"] = df[[f"rank_{c}" for c in rank_cols]].mean(axis=1)
    df = df.sort_values("Rank_TB").reset_index(drop=True)
    df.to_csv(C.TAB_DIR / "11_feature_importance.csv", index=False)
    return df


def plot_importance(df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(14, 9.5))
    panels = [
        ("Permutation_mean", "Permutation importance (giảm F1 khi xáo trộn)", "Δ macro-F1"),
        ("RF_impurity", "Random Forest – giảm độ vẩn đục", "Mức quan trọng"),
        ("MutualInfo", "Mutual Information", "MI (nats)"),
        ("ANOVA_eta2", "ANOVA – eta bình phương", "η²"),
    ]
    for ax, (col, title, xlabel) in zip(axes.ravel(), panels):
        sub = df.sort_values(col, ascending=True)
        colors = [GROUP_COLORS[g] for g in sub["Nhom"]]
        if col == "Permutation_mean":
            ax.barh([C.FEATURE_LABELS_VI[f] for f in sub["Feature"]], sub[col],
                    xerr=sub["Permutation_std"], color=colors, alpha=0.9,
                    error_kw={"lw": 0.9, "ecolor": "#555555"})
        else:
            ax.barh([C.FEATURE_LABELS_VI[f] for f in sub["Feature"]], sub[col],
                    color=colors, alpha=0.9)
        ax.set_title(title, fontsize=10.5)
        ax.set_xlabel(xlabel)
        ax.tick_params(axis="y", labelsize=8)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in GROUP_COLORS.values()]
    fig.legend(handles, list(GROUP_COLORS), loc="upper center", ncol=3,
               frameon=False, fontsize=9, bbox_to_anchor=(0.5, 1.015))
    fig.tight_layout()
    fig.savefig(C.FIG_DIR / "fig11_feature_importance.png")
    plt.close(fig)


def group_ablation(X_train, y_train) -> pd.DataFrame:
    groups = {
        "Kích thước (6)": C.SIZE_FEATURES,
        "Hình dạng cơ bản (6)": C.SHAPE_FEATURES,
        "Hệ số hình dạng (4)": C.SHAPE_FACTORS,
        "Hình dạng + hệ số (10)": C.SHAPE_FEATURES + C.SHAPE_FACTORS,
        "Bất biến tỉ lệ (8)": C.INVARIANT_FEATURES,
        "Đo độc lập (6)": C.CORE_FEATURES,
        "Tất cả (16)": C.ALL_FEATURES,
    }
    cv = StratifiedKFold(n_splits=C.CV_FOLDS, shuffle=True, random_state=C.SEED)
    rows = []
    for name, feats in groups.items():
        idx = [C.ALL_FEATURES.index(f) for f in feats]
        res = cross_validate(
            svm_pipeline(), X_train[:, idx], y_train, cv=cv, n_jobs=1,
            scoring=["accuracy", "f1_macro", "balanced_accuracy"],
        )
        rows.append(
            {
                "Nhom_dac_trung": name,
                "So_dac_trung": len(feats),
                "CV_Accuracy": res["test_accuracy"].mean(),
                "CV_Accuracy_std": res["test_accuracy"].std(),
                "CV_MacroF1": res["test_f1_macro"].mean(),
                "CV_MacroF1_std": res["test_f1_macro"].std(),
                "CV_BalancedAcc": res["test_balanced_accuracy"].mean(),
            }
        )
        print(f"[ablation] {name:24s} F1={rows[-1]['CV_MacroF1']:.4f}")
    df = pd.DataFrame(rows)
    df["Delta_vs_all"] = df["CV_MacroF1"] - df.loc[df["Nhom_dac_trung"] == "Tất cả (16)", "CV_MacroF1"].iloc[0]
    df.to_csv(C.TAB_DIR / "12_group_ablation.csv", index=False)
    return df


def plot_ablation(df: pd.DataFrame) -> None:
    sub = df.sort_values("CV_MacroF1")
    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    colors = ["#95A5A6" if n.startswith("Tất cả") else "#2E86C1" for n in sub["Nhom_dac_trung"]]
    ax.barh(sub["Nhom_dac_trung"], sub["CV_MacroF1"], xerr=sub["CV_MacroF1_std"],
            color=colors, error_kw={"lw": 0.9, "ecolor": "#555555"})
    for i, (v, n) in enumerate(zip(sub["CV_MacroF1"], sub["So_dac_trung"])):
        ax.text(v - 0.004, i, f"{v:.4f}  ({n} ĐT)", va="center", ha="right",
                color="white", fontsize=8.5, fontweight="bold")
    ax.set_xlim(sub["CV_MacroF1"].min() - 0.06, sub["CV_MacroF1"].max() + 0.01)
    ax.set_xlabel("Macro-F1 (5-fold CV)")
    ax.set_title("Ảnh hưởng của từng nhóm đặc trưng đến độ chính xác")
    fig.tight_layout()
    fig.savefig(C.FIG_DIR / "fig12_group_ablation.png")
    plt.close(fig)


def feature_selection(X_train, y_train, X_test, y_test) -> pd.DataFrame:
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=C.SEED)
    rows = []
    for k in range(1, len(C.ALL_FEATURES) + 1):
        pipe = Pipeline(
            [
                ("select", SelectKBest(f_classif, k=k)),
                ("scaler", StandardScaler()),
                ("svc", SVC(C=10, gamma="scale", class_weight="balanced",
                            random_state=C.SEED)),
            ]
        )
        res = cross_validate(pipe, X_train, y_train, cv=cv, n_jobs=1,
                             scoring=["accuracy", "f1_macro"])
        pipe.fit(X_train, y_train)
        selected = list(np.array(C.ALL_FEATURES)[pipe.named_steps["select"].get_support()])
        pred = pipe.predict(X_test)

        rows.append(
            {
                "k": k,
                "CV_Accuracy": res["test_accuracy"].mean(),
                "CV_Accuracy_std": res["test_accuracy"].std(),
                "CV_MacroF1": res["test_f1_macro"].mean(),
                "CV_MacroF1_std": res["test_f1_macro"].std(),
                "Test_Accuracy": accuracy_score(y_test, pred),
                "Test_MacroF1": f1_score(y_test, pred, average="macro"),
                "Selected": ", ".join(selected),
            }
        )
        print(f"[select] k={k:2d} CV F1={rows[-1]['CV_MacroF1']:.4f} test acc={rows[-1]['Test_Accuracy']:.4f}")
    df = pd.DataFrame(rows)
    best_k = int(df.loc[df["CV_MacroF1"].idxmax(), "k"])
    all_f1 = float(df.loc[df["k"] == len(C.ALL_FEATURES), "CV_MacroF1"].iloc[0])
    parsimonious = int(
        df.loc[(df["CV_MacroF1"] >= all_f1 - 0.002) & (df["k"] <= best_k), "k"].min()
    )
    df.attrs["best_k"] = best_k
    df.attrs["parsimonious_k"] = parsimonious
    df.to_csv(C.TAB_DIR / "13_feature_selection.csv", index=False)

    # lưu mô hình với bộ đặc trưng tối giản
    selected = list(np.array(C.ALL_FEATURES)[
        SelectKBest(f_classif, k=parsimonious).fit(X_train, y_train).get_support()
    ])
    idx = [C.ALL_FEATURES.index(f) for f in selected]
    model = svm_pipeline()
    model.fit(X_train[:, idx], y_train)
    joblib.dump({"model": model, "features": selected},
                C.MODEL_DIR / "model_topk.joblib", compress=3)
    (C.MODEL_DIR / "topk_features.json").write_text(
        json.dumps({"k": parsimonious, "features": selected,
                    "cv_macro_f1": float(df.loc[df.k == parsimonious, "CV_MacroF1"].iloc[0]),
                    "test_accuracy": float(df.loc[df.k == parsimonious, "Test_Accuracy"].iloc[0])},
                   ensure_ascii=False, indent=2), encoding="utf-8")
    return df


def plot_selection(df: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    ax.errorbar(df["k"], df["CV_MacroF1"], yerr=df["CV_MacroF1_std"],
                marker="o", ms=4, lw=1.6, capsize=3, color="#2E86C1",
                label="Macro-F1 (CV 3-fold)")
    ax.plot(df["k"], df["Test_MacroF1"], marker="s", ms=4, lw=1.2, ls="--",
            color="#C0392B", label="Macro-F1 (tập kiểm thử)")
    best_k = df.attrs["best_k"]
    ax.axvline(best_k, color="#27AE60", ls=":", lw=1.5)
    ax.annotate(f"k tốt nhất = {best_k}", xy=(best_k, df["CV_MacroF1"].max()),
                xytext=(best_k + 1.2, df["CV_MacroF1"].max() - 0.02),
                fontsize=8.5, color="#27AE60",
                arrowprops=dict(arrowstyle="->", color="#27AE60", lw=1))
    ax.set_xlabel("Số đặc trưng được giữ lại (SelectKBest – f_classif)")
    ax.set_ylabel("Macro-F1")
    ax.set_title("Đường cong chọn lọc đặc trưng: độ chính xác theo số đặc trưng")
    ax.legend(frameon=False, fontsize=8.5)
    ax.set_xticks(range(1, 17))
    fig.tight_layout()
    fig.savefig(C.FIG_DIR / "fig13_feature_selection.png")
    plt.close(fig)


def pca_redundancy(X_train) -> dict:
    pca = PCA().fit(StandardScaler().fit_transform(X_train))
    ev = pca.explained_variance_ratio_
    cum = np.cumsum(ev)
    n95 = int(np.searchsorted(cum, 0.95) + 1)
    n99 = int(np.searchsorted(cum, 0.99) + 1)
    pd.DataFrame({"PC": np.arange(1, len(ev) + 1), "Explained": ev,
                  "Cumulative": cum}).to_csv(C.TAB_DIR / "14_pca_variance.csv", index=False)
    return {"n_components_95": n95, "n_components_99": n99,
            "pc1_pct": float(ev[0] * 100), "pc2_pct": float(ev[1] * 100),
            "pc1_2_pct": float(cum[1] * 100)}


def run_feature_study() -> dict:
    X_train, y_train, X_test, y_test = load_data()
    imp = feature_importance(X_train, y_train, X_test, y_test)
    plot_importance(imp)
    abl = group_ablation(X_train, y_train)
    plot_ablation(abl)
    sel = feature_selection(X_train, y_train, X_test, y_test)
    plot_selection(sel)
    pca = pca_redundancy(X_train)
    result = {
        "top_features": imp.head(8)[["Feature", "Rank_TB"]].to_dict(orient="records"),
        "ablation": abl.to_dict(orient="records"),
        "best_k": sel.attrs["best_k"],
        "parsimonious_k": sel.attrs["parsimonious_k"],
        "pca": pca,
    }
    (C.TAB_DIR / "feature_study_summary.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Feature study xong. PCA:", pca)
    return result


if __name__ == "__main__":
    setup_console()
    run_feature_study()

