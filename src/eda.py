"""Phân tích khám phá dữ liệu (EDA): thống kê, phân bố, tương quan, ngoại lệ."""
from __future__ import annotations

import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler

from . import config as C
from .data import load_processed
from .utils import setup_console, setup_matplotlib

plt = setup_matplotlib()


def save_table(df: pd.DataFrame, name: str, index: bool = False) -> None:
    df.to_csv(C.TAB_DIR / name, index=index, encoding="utf-8-sig")


def _save(fig, name: str) -> None:
    fig.savefig(C.FIG_DIR / name)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Thống kê mô tả
# ---------------------------------------------------------------------------
def descriptive_stats(clean: pd.DataFrame) -> dict[str, pd.DataFrame]:
    counts = clean["Class"].value_counts().reindex(C.CLASSES)
    class_counts = pd.DataFrame(
        {
            "Class": counts.index,
            "So_mau": counts.values,
            "Ti_le_pct": np.round(100 * counts.values / counts.sum(), 2),
        }
    )
    save_table(class_counts, "01_class_counts.csv")

    desc = clean[C.ALL_FEATURES].describe().T
    desc.index.name = "Feature"
    save_table(desc, "02_describe_all.csv", index=True)

    by_class = (
        clean.groupby("Class")[C.ALL_FEATURES]
        .agg(["mean", "std", "median"])
        .round(4)
    )
    by_class.columns = ["_".join(c) for c in by_class.columns]
    by_class = by_class.reindex(C.CLASSES)
    save_table(by_class, "03_describe_by_class.csv", index=True)

    # hệ số biến thiên trong từng lớp (độ đa dạng nội tại)
    cv = (
        clean.groupby("Class")[C.ALL_FEATURES].std()
        / clean.groupby("Class")[C.ALL_FEATURES].mean()
        * 100
    ).reindex(C.CLASSES)
    save_table(cv.round(2), "04_within_class_cv.csv", index=True)

    # ANOVA một chiều + eta bình phương (mức ảnh hưởng)
    rows = []
    for feat in C.ALL_FEATURES:
        groups = [clean.loc[clean["Class"] == cls, feat].to_numpy() for cls in C.CLASSES]
        f, p = stats.f_oneway(*groups)
        k = len(C.CLASSES)
        n = len(clean)
        eta2 = f * (k - 1) / (f * (k - 1) + (n - k))
        group = (
            "Kích thước" if feat in C.SIZE_FEATURES else
            "Hình dạng" if feat in C.SHAPE_FEATURES else
            "Hệ số hình dạng"
        )
        rows.append(
            {"Feature": feat, "Ten_VI": C.FEATURE_LABELS_VI[feat], "Nhom": group,
             "F": f, "p_value": p, "eta2": eta2}
        )
    anova = pd.DataFrame(rows).sort_values("eta2", ascending=False).reset_index(drop=True)
    anova["rank"] = np.arange(1, len(anova) + 1)
    save_table(anova.round(6), "05_anova_eta2.csv")

    group_eta = (
        anova.groupby("Nhom")["eta2"].agg(["mean", "max", "count"]).round(4)
    )
    save_table(group_eta, "06_group_effect.csv", index=True)

    # phân loại hình dạng theo tỉ lệ trục
    def shape_cat(k):
        if k < 1.35:
            return "Tròn"
        if k <= 1.65:
            return "Oval"
        return "Dài"

    clean = clean.copy()
    clean["ShapeCategory"] = clean["AspectRatio"].map(shape_cat)
    taxo = pd.crosstab(clean["Class"], clean["ShapeCategory"]).reindex(C.CLASSES)
    taxo = taxo.reindex(columns=["Tròn", "Oval", "Dài"], fill_value=0)
    taxo_pct = (100 * taxo.div(taxo.sum(axis=1), axis=0)).round(1)
    save_table(taxo, "07_shape_taxonomy.csv", index=True)
    save_table(taxo_pct, "08_shape_taxonomy_pct.csv", index=True)

    outlier_summary = pd.DataFrame(
        {
            "Class": C.CLASSES,
            "IQR": [int(clean.loc[clean.Class == c, "outlier_iqr"].sum()) for c in C.CLASSES],
            "IsolationForest": [
                int(clean.loc[clean.Class == c, "outlier_iforest"].sum()) for c in C.CLASSES
            ],
            "Bat_ky": [int(clean.loc[clean.Class == c, "outlier_any"].sum()) for c in C.CLASSES],
            "Ti_le_pct": [
                round(100 * clean.loc[clean.Class == c, "outlier_any"].mean(), 2)
                for c in C.CLASSES
            ],
        }
    )
    save_table(outlier_summary, "09_outliers_by_class.csv")

    # tương quan
    corr = clean[C.ALL_FEATURES].corr()
    save_table(corr.round(4), "10_correlation.csv", index=True)

    return {
        "class_counts": class_counts,
        "desc": desc,
        "by_class": by_class,
        "cv": cv,
        "anova": anova,
        "group_eta": group_eta,
        "taxo": taxo,
        "taxo_pct": taxo_pct,
        "outliers": outlier_summary,
        "corr": corr,
        "clean_with_shape": clean,
    }


# ---------------------------------------------------------------------------
# Biểu đồ
# ---------------------------------------------------------------------------
def plot_class_distribution(clean: pd.DataFrame) -> None:
    counts = clean["Class"].value_counts().reindex(C.CLASSES)
    fig, ax = plt.subplots(figsize=(8.6, 4.4))
    bars = ax.bar(
        [C.CLASS_VI[c] for c in C.CLASSES],
        counts.values,
        color=[C.COLORS[c] for c in C.CLASSES],
    )
    for b, v in zip(bars, counts.values):
        ax.text(b.get_x() + b.get_width() / 2, v + 40,
                f"{v:,}\n({100 * v / counts.sum():.1f}%)",
                ha="center", va="bottom", fontsize=8.5)
    ax.set_ylabel("Số mẫu")
    ax.set_title("Phân bố 7 lớp đậu trong bộ dữ liệu (sau khi loại trùng)")
    ax.set_ylim(0, counts.max() * 1.18)
    ax.text(0.99, 0.95, f"Tổng: {counts.sum():,} mẫu\nTỉ lệ mất cân bằng: {counts.max()/counts.min():.2f}×",
            transform=ax.transAxes, ha="right", va="top", fontsize=8.5,
            bbox=dict(boxstyle="round,pad=0.35", fc="#F4F6F7", ec="#BDC3C7"))
    _save(fig, "fig01_class_distribution.png")


def plot_boxplots(clean: pd.DataFrame, features: list[str], name: str, ncols: int = 3) -> None:
    nrows = int(np.ceil(len(features) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.6 * ncols, 3.4 * nrows))
    axes = np.atleast_1d(axes).ravel()
    for ax, feat in zip(axes, features):
        sns.boxplot(
            data=clean, x="Class", y=feat, order=C.CLASSES, hue="Class",
            palette=C.COLORS, legend=False, ax=ax, width=0.65, linewidth=0.8,
            fliersize=1.5, flierprops=dict(alpha=0.35, markeredgecolor="none"),
        )
        ax.set_title(f"{C.FEATURE_LABELS_VI[feat]} ({feat})", fontsize=9.5)
        ax.set_xlabel("")
        ax.set_ylabel("")
        ax.set_xticks(range(len(C.CLASSES)))
        ax.set_xticklabels([C.CLASS_VI[c] for c in C.CLASSES], rotation=35, ha="right", fontsize=8)
    for ax in axes[len(features):]:
        ax.set_visible(False)
    fig.suptitle("Phân bố đặc trưng theo từng lớp đậu", fontsize=12, fontweight="bold", y=1.01)
    fig.tight_layout()
    _save(fig, name)


def plot_size_scatter(clean: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    for cls in C.CLASSES:
        g = clean[clean.Class == cls]
        axes[0].scatter(g["Area"], g["Perimeter"], s=6, alpha=0.35,
                        color=C.COLORS[cls], label=C.CLASS_VI[cls], rasterized=True)
        axes[1].scatter(g["MajorAxisLength"], g["MinorAxisLength"], s=6, alpha=0.35,
                        color=C.COLORS[cls], rasterized=True)
    axes[0].set_xlabel("Diện tích (pixel)")
    axes[0].set_ylabel("Chu vi (pixel)")
    axes[0].set_title("Không gian kích thước: Diện tích – Chu vi")
    axes[1].set_xlabel("Trục dài (pixel)")
    axes[1].set_ylabel("Trục ngắn (pixel)")
    axes[1].set_title("Không gian kích thước: Trục dài – Trục ngắn")
    axes[0].legend(markerscale=2.5, fontsize=7.5, loc="upper left", framealpha=0.9)
    _save(fig, "fig04_size_space.png")


def plot_shape_space(clean: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    for cls in C.CLASSES:
        g = clean[clean.Class == cls]
        axes[0].scatter(g["AspectRatio"], g["Roundness"], s=6, alpha=0.35,
                        color=C.COLORS[cls], label=C.CLASS_VI[cls], rasterized=True)
        axes[1].scatter(g["Extent"], g["Solidity"], s=6, alpha=0.35,
                        color=C.COLORS[cls], rasterized=True)
    axes[0].set_xlabel("Tỉ lệ trục (Major/Minor)")
    axes[0].set_ylabel("Độ tròn (Roundness)")
    axes[0].set_title("Không gian hình dạng: Tỉ lệ trục – Độ tròn")
    axes[1].set_xlabel("Extent")
    axes[1].set_ylabel("Solidity")
    axes[1].set_title("Không gian hình dạng: Extent – Solidity")
    axes[0].legend(markerscale=2.5, fontsize=7.5, loc="upper right", framealpha=0.9)
    _save(fig, "fig05_shape_space.png")


def plot_correlation(clean: pd.DataFrame) -> None:
    corr = clean[C.ALL_FEATURES].corr()
    fig, ax = plt.subplots(figsize=(11, 9))
    mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
    sns.heatmap(
        corr, mask=mask, cmap="RdBu_r", vmin=-1, vmax=1, center=0,
        annot=True, fmt=".2f", annot_kws={"fontsize": 6.2},
        square=True, linewidths=0.4, linecolor="white",
        cbar_kws={"shrink": 0.72, "label": "Hệ số tương quan Pearson"}, ax=ax,
    )
    labels = [C.FEATURE_LABELS_VI[f] for f in C.ALL_FEATURES]
    ax.set_xticklabels(labels, rotation=55, ha="right", fontsize=8)
    ax.set_yticklabels(labels, rotation=0, fontsize=8)
    ax.set_title("Ma trận tương quan giữa 16 đặc trưng", fontsize=12, fontweight="bold", pad=12)
    _save(fig, "fig06_correlation_heatmap.png")


def plot_pca_tsne(clean: pd.DataFrame) -> None:
    X = StandardScaler().fit_transform(clean[C.ALL_FEATURES])
    pca = PCA(n_components=2, random_state=C.SEED).fit_transform(X)
    ev = PCA(n_components=10, random_state=C.SEED).fit(X).explained_variance_ratio_
    idx = np.random.default_rng(C.SEED).choice(len(clean), size=min(3500, len(clean)), replace=False)
    sample = clean.iloc[idx]
    tsne = TSNE(
        n_components=2, perplexity=35, random_state=C.SEED, init="pca",
        learning_rate="auto", max_iter=800,
    ).fit_transform(X[idx])

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.7))
    axes[0].bar(np.arange(1, 11), ev * 100, color="#5D6D7E")
    axes[0].plot(np.arange(1, 11), np.cumsum(ev) * 100, "o-", color="#C0392B", ms=3)
    axes[0].set_xlabel("Thành phần chính")
    axes[0].set_ylabel("Phương sai giải thích (%)")
    axes[0].set_title(f"PCA: 2 thành phần đầu giữ {100*ev[:2].sum():.1f}% phương sai")
    for ax, data2d, title in [
        (axes[1], pca[idx], "PCA (16D → 2D)"),
        (axes[2], tsne, "t-SNE (mẫu 3.500 điểm)"),
    ]:
        for cls in C.CLASSES:
            m = sample["Class"].to_numpy() == cls
            ax.scatter(data2d[m, 0], data2d[m, 1], s=7, alpha=0.55,
                       color=C.COLORS[cls], label=C.CLASS_VI[cls], rasterized=True)
        ax.set_title(title)
        ax.set_xlabel("Thành phần 1")
        ax.set_ylabel("Thành phần 2")
    axes[2].legend(markerscale=2, fontsize=7, loc="best", framealpha=0.9)
    fig.tight_layout()
    _save(fig, "fig07_pca_tsne.png")


def plot_outliers(clean: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))
    sns.boxplot(
        data=clean, x="Class", y="Area", order=C.CLASSES, hue="Class",
        palette=C.COLORS, legend=False, ax=axes[0], width=0.6,
        flierprops=dict(marker="o", markersize=2.5, alpha=0.5, markerfacecolor="#E74C3C",
                        markeredgecolor="none"),
    )
    axes[0].set_xticks(range(len(C.CLASSES)))
    axes[0].set_xticklabels([C.CLASS_VI[c] for c in C.CLASSES], rotation=35, ha="right", fontsize=8)
    axes[0].set_xlabel("")
    axes[0].set_ylabel("Diện tích (pixel)")
    axes[0].set_title("Ngoại lệ kích thước theo lớp (quy tắc 1,5×IQR)")

    counts = pd.DataFrame(
        {
            "IQR": [int(clean.loc[clean.Class == c, "outlier_iqr"].sum()) for c in C.CLASSES],
            "IsolationForest": [int(clean.loc[clean.Class == c, "outlier_iforest"].sum()) for c in C.CLASSES],
        },
        index=[C.CLASS_VI[c] for c in C.CLASSES],
    )
    counts.plot(kind="barh", ax=axes[1], color=["#E67E22", "#8E44AD"], width=0.72)
    axes[1].set_xlabel("Số mẫu bị gắn cờ")
    axes[1].set_title("Số ngoại lệ phát hiện theo từng lớp")
    axes[1].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    _save(fig, "fig08_outliers.png")


def plot_shape_taxonomy(clean: pd.DataFrame, taxo: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))
    axes[0].hist(clean["AspectRatio"], bins=60, color="#5D6D7E", alpha=0.85)
    for th in (1.35, 1.65):
        axes[0].axvline(th, color="#C0392B", ls="--", lw=1.4)
    axes[0].text(1.12, axes[0].get_ylim()[1] * 0.9, "Tròn\n< 1,35", fontsize=8, ha="center", color="#C0392B")
    axes[0].text(1.50, axes[0].get_ylim()[1] * 0.9, "Oval\n1,35–1,65", fontsize=8, ha="center", color="#C0392B")
    axes[0].text(2.05, axes[0].get_ylim()[1] * 0.9, "Dài\n> 1,65", fontsize=8, ha="center", color="#C0392B")
    axes[0].set_xlabel("Tỉ lệ trục (Major/Minor)")
    axes[0].set_ylabel("Số mẫu")
    axes[0].set_title("Ngưỡng phân loại hình dạng")

    pct = 100 * taxo.div(taxo.sum(axis=1), axis=0)
    left = np.zeros(len(pct))
    for cat, color in zip(["Tròn", "Oval", "Dài"], ["#27AE60", "#F1C40F", "#C0392B"]):
        axes[1].barh([C.CLASS_VI[c] for c in pct.index], pct[cat], left=left,
                     color=color, label=cat, height=0.65)
        left += pct[cat].to_numpy()
    axes[1].set_xlabel("Tỉ lệ trong lớp (%)")
    axes[1].set_title("Cơ cấu hình dạng của từng loại đậu")
    axes[1].legend(ncol=3, fontsize=8, loc="upper center",
                   bbox_to_anchor=(0.5, -0.14), frameon=False)
    axes[1].set_xlim(0, 100)
    fig.tight_layout()
    _save(fig, "fig09_shape_taxonomy.png")


def plot_within_class_cv(clean: pd.DataFrame, cv: pd.DataFrame) -> None:
    feats = [
        "Area", "Perimeter", "MajorAxisLength", "MinorAxisLength",
        "AspectRatio", "Roundness", "Compactness", "ShapeFactor3",
    ]
    data = cv[feats]
    fig, ax = plt.subplots(figsize=(10, 4.8))
    sns.heatmap(
        data, annot=True, fmt=".1f", cmap="YlGnBu", ax=ax,
        linewidths=0.5, linecolor="white",
        cbar_kws={"label": "Hệ số biến thiên CV (%)"},
    )
    ax.set_xticklabels([C.FEATURE_LABELS_VI[f] for f in feats], rotation=35, ha="right", fontsize=8)
    ax.set_yticklabels([C.CLASS_VI[c] for c in data.index], rotation=0, fontsize=8)
    ax.set_title("Mức độ đa dạng trong nội bộ mỗi lớp (CV %)", fontsize=11.5, fontweight="bold")
    _save(fig, "fig10_within_class_cv.png")


def run_eda() -> dict:
    clean, _, _ = load_processed()
    clean = clean.copy()
    stats_ = descriptive_stats(clean)
    plot_class_distribution(clean)
    plot_boxplots(clean, C.SIZE_FEATURES, "fig02_size_boxplots.png", ncols=3)
    plot_boxplots(
        clean,
        ["AspectRatio", "Eccentricity", "Extent", "Roundness", "Compactness", "ShapeFactor3"],
        "fig03_shape_boxplots.png",
        ncols=3,
    )
    plot_size_scatter(clean)
    plot_shape_space(clean)
    plot_correlation(clean)
    plot_pca_tsne(clean)
    plot_outliers(clean)
    plot_shape_taxonomy(clean, stats_["taxo"])
    plot_within_class_cv(clean, stats_["cv"])
    print("EDA xong. Bảng:", len(list(C.TAB_DIR.glob('*.csv'))), "| Hình:", len(list(C.FIG_DIR.glob('*.png'))))
    return stats_


if __name__ == "__main__":
    setup_console()
    run_eda()
