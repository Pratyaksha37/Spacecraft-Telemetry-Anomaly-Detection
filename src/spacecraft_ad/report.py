"""Write results/RESULTS.md and figures from the metrics produced by experiment.py."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from .data import WINDOW, load_all  # noqa: E402

RESULTS = Path(__file__).resolve().parents[2] / "results"
BLUE, ORANGE, GRAY, TEXT, MUTED = "#257de0", "#f47230", "#b8b8b8", "#191919", "#666666"
NOTEBOOK_REPORTED = {"accuracy": 0.9354, "precision": 0.9003, "recall": 0.5933, "f1": 0.7152, "roc_auc": 0.8891}


def _style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.spines["left"].set_color(GRAY)
    ax.spines["bottom"].set_color(GRAY)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.grid(axis="x", color="#ececec", linewidth=0.8)
    ax.set_axisbelow(True)


def _row(name, m, events=True):
    cells = [name] + [f"{m[k]:.3f}" for k in ("accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc")]
    if events:
        cells += [f"{m['events_detected']}/{m['events_total']}", f"{m['false_alarms']}", f"{m['event_f1']:.3f}"]
    return "| " + " | ".join(cells) + " |"


def fig_protocols(report):
    labels = ["Notebook RF\n9 features", "This project\nHistGB, 39 features"]
    rand = [report["replica"]["notebook_protocol"]["random_forest"]["f1"],
            report["engineered"]["notebook_protocol"]["all_features"]["hist_gb"]["f1"]]
    grp = [report["grouped_cv"]["notebook RF, 9 features, thr 0.5"]["f1"],
           report["grouped_cv"]["hist_gb, all features, tuned thr"]["f1"]]
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    y = np.arange(2)
    h = 0.34
    for off, vals, color, name in ((-h / 2 - 0.01, rand, GRAY, "Random window split (leaky)"),
                                   (h / 2 + 0.01, grp, BLUE, "Unseen channels (leakage-free)")):
        bars = ax.barh(y + off, vals, height=h, color=color, label=name)
        for b, v in zip(bars, vals):
            ax.text(v + 0.01, b.get_y() + b.get_height() / 2, f"{v:.3f}", va="center", fontsize=9, color=TEXT)
    ax.set_yticks(y, labels, color=TEXT)
    ax.invert_yaxis()
    ax.set_xlim(0, 1.05)
    ax.set_xlabel("Window F1 (anomaly class)", color=MUTED)
    ax.set_title("Same data, two evaluation protocols", loc="left", color=TEXT, fontsize=11, pad=24)
    ax.legend(frameon=False, fontsize=9, ncol=2, loc="lower left", bbox_to_anchor=(0, 1.0))
    _style(ax)
    fig.tight_layout()
    fig.savefig(RESULTS / "protocol_comparison.png", dpi=160)
    plt.close(fig)


def fig_models(report):
    items = sorted(report["grouped_cv"].items(), key=lambda kv: kv[1]["f1"])
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    names = [k for k, _ in items]
    vals = [v["f1"] for _, v in items]
    colors = [BLUE if v == max(vals) else GRAY for v in vals]
    bars = ax.barh(names, vals, color=colors, height=0.6)
    for b, v in zip(bars, vals):
        ax.text(v + 0.008, b.get_y() + b.get_height() / 2, f"{v:.3f}", va="center", fontsize=9, color=TEXT)
    ax.set_xlim(0, max(vals) * 1.18)
    ax.set_xlabel("Window F1 on unseen channels (5-fold GroupKFold)", color=MUTED)
    ax.set_title("Leave-channels-out comparison", loc="left", color=TEXT, fontsize=11)
    ax.tick_params(axis="y", colors=TEXT)
    _style(ax)
    fig.tight_layout()
    fig.savefig(RESULTS / "model_comparison.png", dpi=160)
    plt.close(fig)


def fig_importance(report, top=15):
    imp = list(report["importance"].items())[:top][::-1]
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    bars = ax.barh([k for k, _ in imp], [v for _, v in imp], color=BLUE, height=0.6)
    for b, (_, v) in zip(bars, imp):
        ax.text(v + 0.001, b.get_y() + b.get_height() / 2, f"{v:.3f}", va="center", fontsize=8, color=TEXT)
    ax.set_xlabel("Drop in PR-AUC when shuffled (held-out channels)", color=MUTED)
    ax.set_title(f"Top {top} features by permutation importance", loc="left", color=TEXT, fontsize=11)
    ax.tick_params(axis="y", colors=TEXT)
    _style(ax)
    fig.tight_layout()
    fig.savefig(RESULTS / "feature_importance.png", dpi=160)
    plt.close(fig)


def fig_examples(df, pred, chans=("P-1", "E-13", "T-1")):
    channels = {c.chan_id: c for c in load_all() if c.chan_id in chans}
    fig, axes = plt.subplots(len(chans), 1, figsize=(10, 2.3 * len(chans)))
    for ax, cid in zip(axes, chans):
        ch = channels[cid]
        idx = np.flatnonzero(df["chan_id"].to_numpy() == cid)
        ax.plot(ch.test[:, 0], color=MUTED, linewidth=0.7, label="Telemetry (channel 0)")
        for k, (a, b) in enumerate(ch.intervals):
            ax.axvspan(a, b, color=ORANGE, alpha=0.25, linewidth=0, label="Expert-labeled anomaly" if k == 0 else None)
        ymin = ch.test[:, 0].min()
        first = True
        for s in df["window_start"].to_numpy()[idx][pred[idx] == 1]:
            ax.plot([s, s + WINDOW], [ymin - 0.15] * 2, color=BLUE, linewidth=4, solid_capstyle="butt",
                    label="Model alarm (window)" if first else None)
            first = False
        ax.set_title(f"{cid} ({ch.spacecraft}) - predicted by a model that never saw this channel",
                     loc="left", fontsize=10, color=TEXT)
        ax.tick_params(colors=MUTED, labelsize=8)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    handles, names = axes[0].get_legend_handles_labels()
    fig.legend(handles, names, frameon=False, fontsize=9, ncol=3, loc="upper center")
    axes[-1].set_xlabel("Test time step", color=MUTED)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(RESULTS / "example_channels.png", dpi=150)
    plt.close(fig)


def write_report(report: dict, df: pd.DataFrame, prob: np.ndarray, pred: np.ndarray) -> None:
    RESULTS.mkdir(exist_ok=True)
    fig_protocols(report)
    fig_models(report)
    fig_importance(report)
    fig_examples(df, pred)

    rep, eng, grp = report["replica"], report["engineered"], report["grouped_cv"]
    head = "| Method | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC |"
    sep = "|---|---:|---:|---:|---:|---:|---:|"
    lines = ["# Results", "",
             f"Dataset: {report['data']['unique_channels']} channels "
             f"({report['data']['smap_channels']} SMAP + {report['data']['msl_channels']} MSL), "
             f"{report['data']['labeled_intervals']} labeled anomaly intervals, "
             f"{eng['samples']:,} windows of {WINDOW} steps (stride 25), {eng['anomaly_ratio']:.2%} anomalous.", "",
             "## 1. Notebook protocol (random 80/20 split of windows)", "",
             f"Reproduction of the reference notebook: {rep['samples']:,} windows, "
             f"{rep['anomaly_ratio']:.2%} anomalous (identical to the notebook). "
             f"**{rep['leak_rate']:.1%} of its test windows overlap a training window** of the same channel, "
             "so these scores measure memorisation of neighbouring samples, not detection.", "",
             head, sep,
             "| Notebook as published: Random Forest | " + " | ".join(
                 f"{NOTEBOOK_REPORTED[k]:.3f}" for k in ("accuracy", "precision", "recall", "f1", "roc_auc")) + " | - |"]
    for name, m in rep["notebook_protocol"].items():
        lines.append(_row(f"Notebook replica: {name}", m, events=False))
    lines.append(_row("Cleaned data, notebook features: random_forest",
                      eng["notebook_protocol"]["notebook_features"]["random_forest"], events=False))
    for name, m in eng["notebook_protocol"]["all_features"].items():
        lines.append(_row(f"Cleaned data, {eng['n_features']} features: {name}", m, events=False))
    lines += ["", "## 2. Leakage-free protocol (leave channels out, 5-fold GroupKFold)", "",
              "Every window is scored by a model trained on *other* channels; thresholds are tuned on inner "
              "folds of the training channels only. Event columns: expert anomalies hit by at least one alarm, "
              "alarms (runs of flagged windows) that touch no anomaly, and event-level F1.", "",
              head + " Events found | False alarms | Event F1 |", sep + "---:|---:|---:|"]
    for name, m in grp.items():
        lines.append(_row(name, m))
    lines += ["", "### Best model by spacecraft", "", head + " Events found | False alarms | Event F1 |",
              sep + "---:|---:|---:|"]
    for sc, m in report["best_by_spacecraft"].items():
        lines.append(_row(sc, m))
    lines += ["", "## Figures", "", "![protocols](protocol_comparison.png)", "",
              "![models](model_comparison.png)", "", "![importance](feature_importance.png)", "",
              "![examples](example_channels.png)", "",
              f"Runtime: {report['runtime_seconds']} s on CPU."]
    (RESULTS / "RESULTS.md").write_text("\n".join(lines) + "\n")
