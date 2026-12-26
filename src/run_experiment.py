"""Run AdaBoost experiments on two independent UCI binary classification datasets.

Datasets:
1. Breast Cancer Wisconsin (Diagnostic) — UCI ID 17 (569 samples, 30 features)
2. Spambase — UCI ID 94 (4,601 samples, 57 features)

Compares:
- Full AdaBoost (Freund & Schapire 1997, verbatim patrickloeber/MLfromscratch)
- Simplified AdaBoost (Princeton COS 226 Spring 2026, Slide 24)

Usage:
    python -m src.run_experiment

Outputs:
- results/metrics.csv
- results/accuracy_vs_T.png
- results/metrics_comparison.png
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.adaboost import Adaboost, SimplifiedAdaBoost
from src.metrics import classification_metrics, stratified_train_test_split

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
RANDOM_STATE = 42
TEST_SIZE = 0.2


@dataclass(frozen=True)
class DatasetSpec:
    key: str
    title: str
    path: Path
    target_col: str
    positive_value: object
    t_values: tuple[int, ...]
    ylim: tuple[float, float] # If y run from 0-100 -> lines at the top (80-90%) will be hard to read due to clumping
    drop_cols: tuple[str, ...] = ()


@dataclass(frozen=True)
class ModelSpec:
    name: str
    short_label: str
    cls: type[Adaboost] | type[SimplifiedAdaBoost]
    color: str # Color to gen the graph lines


# --- config ---
# add another DatasetSpec here if want to test a new csv
DATASET_SPECS: tuple[DatasetSpec, ...] = (
    DatasetSpec(
        key="breast_cancer",
        title="Breast Cancer (569 mẫu, 30 đặc trưng)",
        path=DATA_DIR / "breast_cancer.csv",
        target_col="diagnosis",
        positive_value="M",
        drop_cols=("id",),
        t_values=(1, 3, 5, 10, 20, 50),
        ylim=(84.0, 101.5),
    ),
    DatasetSpec(
        key="spambase",
        title="Spambase (4.601 mẫu, 57 đặc trưng)",
        path=DATA_DIR / "spambase.csv",
        target_col="is_spam",
        positive_value=1,
        t_values=(1, 3, 5, 10, 20, 50, 100),
        ylim=(76.0, 98.0),
    ),
)

MODEL_SPECS: tuple[ModelSpec, ...] = (
    ModelSpec(
        name="Full AdaBoost",
        short_label="Full AdaBoost",
        cls=Adaboost,
        color="#1d4ed8",
    ),
    ModelSpec(
        name="Simplified AdaBoost",
        short_label="Simplified",
        cls=SimplifiedAdaBoost,
        color="#dc2626",
    ),
)


# reads csv and maps target to {-1, +1}
def load_dataset(spec: DatasetSpec) -> tuple[np.ndarray, np.ndarray, list[str]]:
    df = pd.read_csv(spec.path)
    excluded = {spec.target_col, *spec.drop_cols}
    feature_cols = [c for c in df.columns if c not in excluded]
    X = df[feature_cols].to_numpy(dtype=np.float64)
    y = np.where(df[spec.target_col].to_numpy() == spec.positive_value, 1.0, -1.0)
    return X, y, feature_cols


def run_experiments() -> pd.DataFrame:
    rows: list[dict[str, object]] = []

    for ds in DATASET_SPECS:
        X, y, _ = load_dataset(ds)
        X_train, X_test, y_train, y_test = stratified_train_test_split(
            X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE
        )
        max_t = max(ds.t_values)
        print(
            f"\n=== {ds.title} ===\n"
            f"Train: {len(y_train)} (+1={int((y_train == 1).sum())}, -1={int((y_train == -1).sum())}) | "
            f"Test: {len(y_test)} (+1={int((y_test == 1).sum())}, -1={int((y_test == -1).sum())})"
        )

        for ms in MODEL_SPECS:
            # only fit once up to max_t, later rounds don't affect earlier ones
            model = ms.cls(n_clf=max_t)
            start = time.perf_counter()
            model.fit(X_train, y_train)
            fit_elapsed = time.perf_counter() - start
            all_clfs = model.clfs

            for t in ds.t_values:
                # scrape the first t stumps for eval at t_values=t
                model.clfs = all_clfs[:t]
                train_m = classification_metrics(
                    y_train, model.predict(X_train), positive_label=1
                )
                test_m = classification_metrics(
                    y_test, model.predict(X_test), positive_label=1
                )
                est_time = fit_elapsed * (t / max_t)  # rough linear estimate
                round_errs = model.round_errors_[:t]

                row = {
                    "dataset": ds.key,
                    "model": ms.name,
                    "T": t,
                    "train_accuracy": round(train_m["accuracy"], 4),
                    "test_accuracy": round(test_m["accuracy"], 4),
                    "precision": round(test_m["precision"], 4),
                    "recall": round(test_m["recall"], 4),
                    "f1": round(test_m["f1"], 4),
                    "tp": test_m["tp"],
                    "tn": test_m["tn"],
                    "fp": test_m["fp"],
                    "fn": test_m["fn"],
                    "mean_round_error": round(float(np.mean(round_errs)), 4),
                    "last_round_error": round(float(round_errs[-1]), 4),
                    "train_time_sec": round(est_time, 3),
                }
                rows.append(row)
                print(
                    f"{ms.name:20s} | T={t:3d} | "
                    f"Train={row['train_accuracy']:.4f} | Test={row['test_accuracy']:.4f} | "
                    f"P={row['precision']:.4f} R={row['recall']:.4f} F1={row['f1']:.4f} | "
                    f"err_T={row['last_round_error']:.3f} | Time~{row['train_time_sec']:.2f}s"
                )

    # dump everything to csv
    df_res = pd.DataFrame(rows)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = RESULTS_DIR / "metrics.csv"
    df_res.to_csv(csv_path, index=False)
    print(f"\nSaved metrics to {csv_path}")
    return df_res


def _make_dataset_axes(suptitle: str, height: float = 4.8):
    # 1 row of subplots, one per dataset
    plt.rcParams.update({"font.size": 9.5})
    n_ds = len(DATASET_SPECS)
    fig, axes = plt.subplots(
        1, n_ds, figsize=(5.8 * n_ds, height), dpi=200, squeeze=False
    )
    fig.suptitle(suptitle, fontsize=12.5, fontweight="bold", y=0.99)
    return fig, axes.flat


def _save_figure(fig: plt.Figure, filename: str) -> Path:
    fig.tight_layout(rect=[0, 0, 1, 0.94], w_pad=2.1)
    out_path = RESULTS_DIR / filename
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    print(f"Saved chart to {out_path}")
    return out_path


# train/test acc curves across T
def plot_accuracy_vs_t(df_res: pd.DataFrame) -> Path:
    fig, axes = _make_dataset_axes(
        "Độ chính xác Train/Test theo số vòng Boosting (T): Full vs Simplified AdaBoost",
        height=4.9,
    )

    for ax, ds in zip(axes, DATASET_SPECS, strict=True):
        sub_ds = df_res[df_res["dataset"] == ds.key]
        for ms in MODEL_SPECS:
            sub = sub_ds[sub_ds["model"] == ms.name].sort_values("T")
            ax.plot(
                sub["T"],
                sub["train_accuracy"] * 100,
                marker="s",
                linestyle="--",
                color=ms.color,
                alpha=0.72,
                linewidth=1.6,
                label=f"{ms.name} (Train)",
            )
            ax.plot(
                sub["T"],
                sub["test_accuracy"] * 100,
                marker="o",
                linestyle="-",
                color=ms.color,
                linewidth=2.2,
                label=f"{ms.name} (Test)",
            )

        # single stump baseline
        ax.axvline(x=1, color="#6b7280", linestyle=":", linewidth=1.1)
        ax.set_title(ds.title, fontsize=11, fontweight="bold", pad=10)
        ax.set_xlabel("Số vòng Boosting (T — số Decision Stumps)", fontsize=9.8)
        ax.set_ylabel("Accuracy (%)", fontsize=9.8)
        ax.set_xticks(ds.t_values)
        ax.set_ylim(*ds.ylim)
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.legend(loc="lower right", frameon=True, fontsize=8.3)

    return _save_figure(fig, "accuracy_vs_T.png")


# bar chart comparing each model's best T
def plot_metrics_comparison(df_res: pd.DataFrame) -> Path:
    fig, axes = _make_dataset_axes(
        "So sánh chỉ số tốt nhất trên tập Test giữa hai bộ dữ liệu",
        height=4.7,
    )

    metric_keys = ("test_accuracy", "precision", "recall", "f1")
    metric_labels = ("Accuracy", "Precision", "Recall", "F1-score")
    x = np.arange(len(metric_keys))
    n_models = len(MODEL_SPECS)
    total_width = 0.78
    bar_width = total_width / n_models

    for ax, ds in zip(axes, DATASET_SPECS, strict=True):
        sub_ds = df_res[df_res["dataset"] == ds.key]
        min_val = 100.0

        for idx, ms in enumerate(MODEL_SPECS):
            # pick highest test acc (tie-break by f1, then smaller T)
            best = (
                sub_ds[sub_ds["model"] == ms.name]
                .sort_values(
                    by=["test_accuracy", "f1", "T"], ascending=[False, False, True]
                )
                .iloc[0]
            )
            vals = [float(best[k]) * 100 for k in metric_keys]
            min_val = min(min_val, min(vals))
            offset = (idx - (n_models - 1) / 2) * (bar_width + 0.03)
            bars = ax.bar(
                x + offset,
                vals,
                bar_width,
                color=ms.color,
                label=f"{ms.short_label} (T={int(best['T'])})",
            )
            # put % label on top of each bar
            for bar in bars:
                h = bar.get_height()
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    h + 0.45,
                    f"{h:.1f}%",
                    ha="center",
                    va="bottom",
                    fontsize=7.3,
                )

        ax.set_title(ds.title, fontsize=11, fontweight="bold", pad=10)
        ax.set_xticks(x)
        ax.set_xticklabels(metric_labels)
        ax.set_ylabel("Điểm (%)")
        ax.set_ylim(max(0.0, np.floor((min_val - 6.0) / 5.0) * 5.0), 105.0)
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        ax.legend(loc="lower right", frameon=True, fontsize=8.3)

    return _save_figure(fig, "metrics_comparison.png")


def main() -> None:
    df_res = run_experiments()
    plot_accuracy_vs_t(df_res)
    plot_metrics_comparison(df_res)


if __name__ == "__main__":
    main()
