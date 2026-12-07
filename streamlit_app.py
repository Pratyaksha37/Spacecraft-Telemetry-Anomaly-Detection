"""Streamlit dashboard for the SMAP/MSL anomaly detector.

Reads only results/ (metrics + the exported app bundle), so it runs without the
raw dataset, e.g. on Streamlit Community Cloud.   Run:  streamlit run streamlit_app.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
APP = RESULTS / "app"
WINDOW = 50
BLUE, ORANGE, GRAY = "#257de0", "#f47230", "#8c8c8c"
NOTEBOOK = {"accuracy": 0.9354, "precision": 0.9003, "recall": 0.5933, "f1": 0.7152, "roc_auc": 0.8891,
            "pr_auc": float("nan")}  # the notebook did not report PR-AUC
NOTEBOOK_URL = "https://www.kaggle.com/code/chatrapal/stratohack-tcoc-spacecraft-sys-anomaly-detection"
DATASET_URL = "https://www.kaggle.com/datasets/patrickfleith/nasa-anomaly-detection-dataset-smap-msl"

st.set_page_config(page_title="Spacecraft Telemetry Anomaly Detection", page_icon="🛰️", layout="wide")


# ---------------------------------------------------------------- data
@st.cache_data
def load():
    metrics = json.loads((RESULTS / "metrics.json").read_text())
    channels = {c["chan_id"]: c for c in json.loads((APP / "channels.json").read_text())}
    series = dict(np.load(APP / "series.npz"))
    windows = pd.read_csv(APP / "windows.csv.gz")
    return metrics, channels, series, windows


def scores(windows: pd.DataFrame, flags: np.ndarray, channels: dict) -> dict:
    """Window precision/recall/F1/accuracy plus event recall and false-alarm runs."""
    y = windows["label"].to_numpy().astype(bool)
    tp, fp, fn = int((flags & y).sum()), int((flags & ~y).sum()), int((~flags & y).sum())
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    found = total = alarms = false_alarms = 0
    for cid, idx in windows.groupby("chan_id", sort=False).indices.items():
        starts, f, lab = windows["window_start"].to_numpy()[idx], flags[idx], y[idx]
        for a, b in channels[cid]["intervals"]:
            total += 1
            found += bool((f & ~((starts + WINDOW < a) | (starts > b))).any())
        run_start = None
        for i, v in enumerate(np.r_[f, False]):
            if v and run_start is None:
                run_start = i
            elif not v and run_start is not None:
                alarms += 1
                false_alarms += not lab[run_start:i].any()
                run_start = None
    return {"accuracy": float((flags == y).mean()), "precision": prec, "recall": rec,
            "f1": 2 * prec * rec / (prec + rec) if prec + rec else 0.0,
            "found": found, "total": total, "alarms": alarms, "false_alarms": false_alarms}


def pts(diff: float, ref: str) -> str:
    return f"{diff * 100:+.1f} pts vs {ref}"


def bar(names, values, colors, title, xmax=None):
    fig = go.Figure(go.Bar(x=values, y=names, orientation="h", marker_color=colors,
                           text=[f"{v:.3f}" for v in values], textposition="outside",
                           hovertemplate="%{y}: %{x:.3f}<extra></extra>"))
    fig.update_layout(title=title, height=60 + 42 * len(names), margin=dict(l=10, r=30, t=50, b=30),
                      xaxis=dict(range=[0, xmax or max(values) * 1.2], gridcolor="rgba(128,128,128,0.15)"),
                      yaxis=dict(autorange="reversed"), showlegend=False)
    return fig


metrics, channels, series, windows = load()
grouped = metrics["grouped_cv"]
best = grouped["hist_gb, all features, tuned thr"]
nb_grouped = grouped["notebook RF, 9 features, thr 0.5"]
random_split = metrics["engineered"]["notebook_protocol"]["all_features"]

# ---------------------------------------------------------------- header
st.title("🛰️ Spacecraft Telemetry Anomaly Detection")
st.caption(f"NASA SMAP & MSL telemetry · {metrics['data']['unique_channels']} channels · "
           f"{metrics['data']['labeled_intervals']} expert-labeled anomalies · "
           f"[dataset]({DATASET_URL}) · compared with [this reference notebook]({NOTEBOOK_URL})")

overview, explorer, models_tab, features_tab = st.tabs(
    ["Overview", "Channel explorer", "Model comparison", "Features & data"])

# ---------------------------------------------------------------- overview
with overview:
    st.subheader("Reference notebook protocol (random window split)")
    st.caption("Random Forest with 39 features vs. the notebook's published Random Forest (9 features).")
    c = st.columns(4)
    rf = random_split["random_forest"]
    c[0].metric("Accuracy", f"{rf['accuracy']:.1%}", pts(rf['accuracy'] - NOTEBOOK['accuracy'], "notebook"))
    c[1].metric("Precision", f"{rf['precision']:.1%}", pts(rf['precision'] - NOTEBOOK['precision'], "notebook"))
    c[2].metric("Recall", f"{rf['recall']:.1%}", pts(rf['recall'] - NOTEBOOK['recall'], "notebook"))
    c[3].metric("F1", f"{rf['f1']:.3f}", f"{rf['f1'] - NOTEBOOK['f1']:+.3f} vs notebook")

    st.subheader("Leakage-free protocol (channels never seen in training)")
    st.caption("Gradient boosting with 39 features vs. the notebook's method, both scored on unseen channels.")
    c = st.columns(4)
    c[0].metric("Accuracy", f"{best['accuracy']:.1%}", pts(best['accuracy'] - nb_grouped['accuracy'], "notebook method"))
    c[1].metric("F1", f"{best['f1']:.3f}", f"{best['f1'] - nb_grouped['f1']:+.3f} vs notebook method")
    c[2].metric("Anomalies caught", f"{best['events_detected']}/{best['events_total']}",
                f"{best['events_detected'] - nb_grouped['events_detected']:+d} vs notebook method")
    c[3].metric("False alarms", f"{best['false_alarms']:,}",
                f"{best['false_alarms'] - nb_grouped['false_alarms']:+,} vs notebook method", delta_color="inverse")

    fig = go.Figure()
    labels = ["Notebook RF, 9 features", "This project, 39 features"]
    for name, vals, color in (
        ("Random window split (leaky)", [metrics["replica"]["notebook_protocol"]["random_forest"]["f1"],
                                         random_split["hist_gb"]["f1"]], GRAY),
        ("Unseen channels (leakage-free)", [nb_grouped["f1"], best["f1"]], BLUE),
    ):
        fig.add_bar(y=labels, x=vals, name=name, orientation="h", marker_color=color,
                    text=[f"{v:.3f}" for v in vals], textposition="outside",
                    hovertemplate="%{y}<br>" + name + ": %{x:.3f}<extra></extra>")
    fig.update_layout(barmode="group", height=320, title="F1 under both protocols",
                      xaxis=dict(range=[0, 1.05], title="Window F1"), yaxis=dict(autorange="reversed"),
                      legend=dict(orientation="h", y=1.12, x=0), margin=dict(l=10, r=30, t=80, b=40))
    st.plotly_chart(fig, width="stretch")
    st.info(f"**Why two protocols?** The notebook splits overlapping 50-step windows at random, so "
            f"**{metrics['replica']['leak_rate']:.0%}** of its test windows share samples with a training window. "
            "That inflates scores. Scoring channels the model has never seen is the realistic test, "
            "and it's the one shown in the explorer.")

# ---------------------------------------------------------------- explorer
with explorer:
    left, right = st.columns([1, 3])
    with left:
        craft = st.radio("Spacecraft", ["All", "SMAP", "MSL"], horizontal=True)
        ids = [c for c in channels if craft == "All" or channels[c]["spacecraft"] == craft]
        cid = st.selectbox("Channel", ids, index=ids.index("T-1") if "T-1" in ids else 0)
        mode = st.radio("Alarm threshold", ["Model's tuned threshold", "Custom"], horizontal=False)
        thr = st.slider("Probability threshold", 0.0, 1.0, 0.5, 0.01, disabled=mode != "Custom")
    flags_all = windows["alarm"].to_numpy().astype(bool) if mode != "Custom" else windows["prob"].to_numpy() >= thr

    w = windows[windows.chan_id == cid]
    f = flags_all[w.index]
    ch = channels[cid]
    s = scores(w.reset_index(drop=True), f, channels)
    with left:
        st.markdown(f"**{cid}** · {ch['spacecraft']} · {ch['n_test']:,} test steps · {ch['n_commands']} command inputs")
        st.metric("Anomalies caught", f"{s['found']}/{s['total']}")
        st.metric("False alarms", s["false_alarms"])
        st.metric("Window F1", f"{s['f1']:.3f}")
        for note in ch["notes"]:
            st.caption(f"⚠️ {note}")

    with right:
        x = series[cid].astype(float)
        fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.7, 0.3], vertical_spacing=0.06)
        fig.add_trace(go.Scattergl(y=x, mode="lines", line=dict(color=GRAY, width=1), name="Telemetry",
                                   hovertemplate="t=%{x}<br>value=%{y:.3f}<extra></extra>"), 1, 1)
        for k, (a, b) in enumerate(ch["intervals"]):
            fig.add_vrect(x0=a, x1=b, fillcolor=ORANGE, opacity=0.22, line_width=0, row="all", col=1)
        fig.add_trace(go.Scatter(x=[None], y=[None], mode="markers", marker=dict(color=ORANGE, size=10, symbol="square"),
                                 name="Expert-labeled anomaly"), 1, 1)
        y_alarm = float(np.nanmin(x)) - 0.12 * (float(np.nanmax(x) - np.nanmin(x)) or 1)
        xs, ys = [], []
        for st_ in w["window_start"].to_numpy()[f]:
            xs += [st_, st_ + WINDOW, None]
            ys += [y_alarm, y_alarm, None]
        fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", line=dict(color=BLUE, width=6), name="Model alarm",
                                 hoverinfo="skip"), 1, 1)
        centers = w["window_start"].to_numpy() + WINDOW / 2
        fig.add_trace(go.Scatter(x=centers, y=w["prob"], mode="lines", line=dict(color=BLUE, width=2),
                                 name="Anomaly probability", showlegend=False,
                                 hovertemplate="window @ %{x:.0f}<br>p=%{y:.2f}<extra></extra>"), 2, 1)
        if mode == "Custom":
            fig.add_hline(y=thr, line=dict(color=GRAY, dash="dash", width=1), row=2, col=1)
        fig.update_yaxes(title_text="Telemetry", row=1, col=1)
        fig.update_yaxes(title_text="P(anomaly)", range=[0, 1.02], row=2, col=1)
        fig.update_xaxes(title_text="Test time step", row=2, col=1)
        fig.update_layout(height=560, hovermode="x unified", margin=dict(l=10, r=10, t=40, b=40),
                          legend=dict(orientation="h", y=1.08, x=0))
        st.plotly_chart(fig, width="stretch")
        st.caption("Predictions are out-of-fold: this channel was scored by a model trained only on other channels.")

    st.subheader("All channels at this threshold")
    tot = scores(windows, flags_all, channels)
    c = st.columns(5)
    c[0].metric("Accuracy", f"{tot['accuracy']:.1%}")
    c[1].metric("Precision", f"{tot['precision']:.1%}")
    c[2].metric("Recall", f"{tot['recall']:.1%}")
    c[3].metric("Anomalies caught", f"{tot['found']}/{tot['total']}")
    c[4].metric("False alarms", f"{tot['false_alarms']:,}")
    rows = []
    for cid_, idx in windows.groupby("chan_id", sort=False).indices.items():
        sc = scores(windows.iloc[idx].reset_index(drop=True), flags_all[idx], channels)
        rows.append({"Channel": cid_, "Spacecraft": channels[cid_]["spacecraft"],
                     "Anomalies": sc["total"], "Caught": sc["found"], "False alarms": sc["false_alarms"],
                     "Window F1": round(sc["f1"], 3)})
    table = pd.DataFrame(rows)
    if craft != "All":
        table = table[table.Spacecraft == craft]
    st.dataframe(table, width="stretch", hide_index=True, height=320)

# ---------------------------------------------------------------- models
with models_tab:
    names = sorted(grouped, key=lambda k: grouped[k]["f1"])[::-1]
    vals = [grouped[k]["f1"] for k in names]
    st.plotly_chart(bar(names, vals, [BLUE if v == max(vals) else GRAY for v in vals],
                        "F1 on unseen channels (5-fold leave-channels-out)"), width="stretch")
    cols = ["accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc", "events_detected", "false_alarms", "event_f1"]
    tbl = pd.DataFrame(grouped).T[cols]
    tbl.columns = ["Accuracy", "Precision", "Recall", "F1", "ROC-AUC", "PR-AUC", "Anomalies caught", "False alarms", "Event F1"]
    st.subheader("Leakage-free protocol")
    st.dataframe(tbl.style.format("{:.3f}", subset=tbl.columns[:6]).format("{:.0f}", subset=tbl.columns[6:8])
                 .format("{:.3f}", subset=["Event F1"]), width="stretch")

    st.subheader("Reference notebook protocol (random window split)")
    rows = [{"Method": "Notebook as published: Random Forest", **NOTEBOOK}]
    for k, v in metrics["replica"]["notebook_protocol"].items():
        rows.append({"Method": f"Notebook replica: {k}", **v})
    for k, v in random_split.items():
        rows.append({"Method": f"This project (39 features): {k}", **v})
    nb = pd.DataFrame(rows).set_index("Method")[["accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc"]]
    nb.columns = ["Accuracy", "Precision", "Recall", "F1", "ROC-AUC", "PR-AUC"]
    st.dataframe(nb.map(lambda v: "–" if pd.isna(v) else f"{v:.3f}"), width="stretch")

    st.subheader("Best model by spacecraft")
    sc = pd.DataFrame(metrics["best_by_spacecraft"]).T[cols]
    sc.columns = tbl.columns
    st.dataframe(sc.style.format("{:.3f}", subset=sc.columns[:6]).format("{:.0f}", subset=sc.columns[6:8])
                 .format("{:.3f}", subset=["Event F1"]), width="stretch")

# ---------------------------------------------------------------- features & data
with features_tab:
    imp = list(metrics["importance"].items())[:15]
    st.plotly_chart(bar([k for k, _ in imp], [v for _, v in imp], [BLUE] * len(imp),
                        "Top 15 features: drop in PR-AUC when shuffled (held-out channels)"),
                    width="stretch")
    left, right = st.columns(2)
    with left:
        st.subheader("Feature groups")
        st.markdown("""
- **Notebook statistics (9)**: mean, std, min, max, range, skew, kurtosis, energy, zero crossings
- **Level vs. normal**: z-scores of window mean/min/max against the channel's training data
- **Envelope & novelty**: share of values outside the training range; unseen discrete states
- **Forecast residuals**: errors of a per-channel ridge AR(10) model fitted on training data
- **Shape novelty**: distance to the closest normal training window
- **Dynamics & commands**: jumps, change rate, slope, command activity vs. normal
- **Causal context**: lags, running max, and stream-relative z-scores (past windows only)
""")
    with right:
        d = metrics["data"]
        st.subheader("Data cleaning")
        st.markdown(f"""
- Label file has **{d['csv_rows']} rows** but **{d['unique_channels']} unique channels**: P-2 appears twice with
  conflicting intervals → merged into one (union).
- Intervals parsed, clipped to series length and merged; lengths and finiteness validated.
- **{sum('flat' in ' '.join(n) for n in d['notes'].values())} channels** have flat training telemetry → statistics
  use a small floor so ratios stay finite.
- Windows: 50 steps, stride 25, same overlap rule as the reference notebook.
""")
    st.caption(f"Full pipeline runtime: {metrics['runtime_seconds']} s on a laptop CPU.")
