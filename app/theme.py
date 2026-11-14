"""Quiet workspace styling without remote fonts or decorative animation."""
CSS = """
<style>
:root {--ink:#19252c;--muted:#63727a;--line:#e2e8e7;--accent:#087f70;--ease-out:cubic-bezier(.23,1,.32,1);}
.stApp {background:#f5f7f6;color:var(--ink);}
html,body,button,input {font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif;}
.block-container {max-width:1460px;padding:2.7rem 2.2rem 3rem;}
[data-testid="stHeader"] {background:rgba(245,247,246,.94);}
[data-testid="stAppDeployButton"] {display:none;}
[data-testid="stSidebar"] {background:#fff;border-right:1px solid var(--line);}
[data-testid="stSidebarUserContent"] {padding-top:2rem;}
h1 {font-size:2.7rem!important;font-weight:650!important;letter-spacing:-.055em;line-height:1.05!important;padding:.15rem 0 .4rem!important;}
h2,h3 {font-weight:600!important;letter-spacing:-.025em;}
h3 {font-size:1.05rem!important;}
p,li {line-height:1.55;}
.brand {display:flex;gap:10px;align-items:center;margin-bottom:3px;color:var(--ink);font-size:24px;font-weight:650;letter-spacing:-.05em;}
.brand-orbit {height:23px;width:23px;border:1.7px solid var(--ink);border-radius:50%;position:relative;display:inline-block;}
.brand-orbit:after {content:"";position:absolute;width:7px;height:7px;background:var(--accent);border:2px solid white;border-radius:50%;right:-3px;top:1px;}
.eyebrow {font-size:10px;letter-spacing:.14em;font-weight:650;color:var(--muted);text-transform:uppercase;}
.sidebar-note {font-size:12px;color:var(--muted);line-height:1.6;margin-top:8px;}
.channel-subtitle {font-size:14px;color:var(--muted);margin-bottom:6px;}
.metadata {display:flex;gap:6px;flex-wrap:wrap;margin:4px 0 7px;}
.pill {border:1px solid var(--line);border-radius:5px;padding:3px 7px;background:#fff;font-size:11px;color:#596a70;font-variant-numeric:tabular-nums;}
.pill-accent {background:#e8f4ee;border-color:#cde7db;color:#116a51;}
.context-note {font-size:12px;line-height:1.6;color:var(--muted);padding:3px 0 9px;}
[data-testid="stMetric"] {background:#fff;border:1px solid var(--line);border-radius:8px;padding:14px 15px;min-height:113px;box-shadow:0 1px 1px rgba(23,41,34,.02);}
[data-testid="stMetricLabel"] p {font-size:11px!important;font-weight:500;white-space:normal;color:var(--muted);}
[data-testid="stMetricValue"] {font-size:clamp(23px,2.5vw,34px)!important;font-weight:600;letter-spacing:-.035em;font-variant-numeric:tabular-nums;color:var(--ink);}
[data-testid="stMetricDelta"] {font-size:11px;}
[data-testid="stTabs"] [role="tablist"] {gap:24px;border-bottom:1px solid var(--line);padding-top:5px;}
[data-testid="stTabs"] [role="tab"] {font-size:12px;padding:10px 0 13px;background:transparent;border-radius:0;}
[data-testid="stTabs"] [aria-selected="true"] {color:var(--accent);font-weight:600;}
[data-testid="stVerticalBlockBorderWrapper"] {border-radius:9px!important;}
.st-key-signal-panel,.st-key-score-panel,.st-key-error-panel,.st-key-compare-panel,.st-key-training-panel {background:#fff;}
[data-testid="stDataFrame"] {border-radius:6px;}
[data-testid="stCaptionContainer"] {color:var(--muted);font-size:12px;}
button:focus-visible {outline:2px solid var(--accent)!important;outline-offset:3px!important;}
@media (hover:hover) and (pointer:fine) {
 [data-testid="stDownloadButton"] button:not(:focus-visible),[data-testid="stButton"] button:not(:focus-visible) {transition:transform 140ms var(--ease-out);}
 [data-testid="stDownloadButton"] button:active:not(:focus-visible),[data-testid="stButton"] button:active:not(:focus-visible) {transform:scale(.97);}
}
@media (prefers-reduced-motion:reduce) {*,*:before,*:after {animation:none!important;transition:none!important;scroll-behavior:auto!important;}button {transform:none!important;}}
@media (max-width:900px) {.block-container {padding-left:1.1rem;padding-right:1.1rem;}[data-testid="stMetric"] {padding:10px 9px;min-height:104px;}h1 {font-size:2.2rem!important;}}
</style>
"""
