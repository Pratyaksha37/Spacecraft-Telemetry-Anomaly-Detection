"""Stable axes, quiet grids and explicit event lanes."""
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

COLORS = {"actual": "#83939c", "lstm": "#087f70", "baseline": "#507cba", "truth": "#c68b27", "predicted": "#cc6d52"}


def style_chart(fig, height=340, revision=None):
    fig.update_layout(template="plotly_white", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="#fff", height=height,
                      margin=dict(l=12, r=15, t=32, b=15), font=dict(family="Arial", color="#697a81", size=11),
                      legend=dict(orientation="h", y=1.12, x=0, font=dict(size=11)), hovermode="x unified",
                      hoverlabel=dict(bgcolor="white", bordercolor="#e2e8e7", font=dict(color="#19252c")),
                      transition=dict(duration=0), uirevision=revision)
    fig.update_xaxes(title_text="Observation index", gridcolor="#edf1f0", zeroline=False, showline=False)
    fig.update_yaxes(gridcolor="#edf1f0", zeroline=False, showline=False)
    return fig


def shade(fig, intervals, color=COLORS["truth"], row=None):
    for a, b in intervals:
        kwargs = {"row": row, "col": 1} if row else {}
        fig.add_vrect(x0=a - .5, x1=b + .5, fillcolor=color, opacity=.11, line_width=0, **kwargs)


def lane(intervals, label, color):
    xs, ys, text = [], [], []
    for a, b in intervals:
        xs.extend([a - .5, b + .5, None])
        ys.extend([0, 0, None])
        text.extend([f"{label}: {a}–{b}"] * 3)
    return go.Scatter(x=xs, y=ys, mode="lines", line=dict(color=color, width=8), name=label,
                      text=text, hovertemplate="%{text}<extra></extra>", showlegend=False)


def telemetry_chart(arrays, kind, intervals, predicted_intervals, bounds, show_labels=True, show_forecast=True, revision=None):
    x = arrays["index"]
    visible = (x >= bounds[0]) & (x <= bounds[1])
    fig = make_subplots(rows=3, cols=1, shared_xaxes=True, row_heights=[.82, .09, .09], vertical_spacing=.045)
    fig.add_trace(go.Scatter(x=x[visible], y=arrays["actual"][visible], name="Observed", line=dict(color=COLORS["actual"], width=1.2)), row=1, col=1)
    if show_forecast and f"{kind}_forecast" in arrays:
        fig.add_trace(go.Scatter(x=x[visible], y=arrays[f"{kind}_forecast"][visible], name="Forecast", line=dict(color=COLORS[kind], width=1.6)), row=1, col=1)
    if show_labels:
        shade(fig, intervals, row=1)
        fig.add_trace(lane(intervals, "Expert", COLORS["truth"]), row=2, col=1)
    fig.add_trace(lane(predicted_intervals, "Detected", COLORS["predicted"]), row=3, col=1)
    warmup = int(np.flatnonzero(arrays["scored"])[0])
    fig.add_vrect(x0=-.5, x1=warmup - .5, fillcolor="#9faeb3", opacity=.10, line_width=0, row=1, col=1)
    style_chart(fig, 390, revision)
    fig.update_xaxes(range=list(bounds), title_text=None, row=1, col=1)
    fig.update_xaxes(range=list(bounds), title_text=None, row=2, col=1)
    fig.update_xaxes(range=list(bounds), row=3, col=1)
    fig.update_yaxes(title_text="Telemetry", row=1, col=1)
    for row, label in [(2, "Expert"), (3, "Detected")]:
        fig.update_yaxes(tickvals=[0], ticktext=[label], range=[-.5, .5], showgrid=False, fixedrange=True, row=row, col=1)
    return fig


PLOT_CONFIG = {"displaylogo": False, "scrollZoom": False, "modeBarButtonsToRemove": ["lasso2d", "select2d"]}
