"""Render a CompareResult as one self-contained HTML file (inline SVG, no dependencies)."""

from __future__ import annotations

import html
import json
import math
from datetime import datetime

import pandas as pd

from driftdiff import __version__

# ---- small helpers ---------------------------------------------------------


def _e(value) -> str:
    return html.escape(str(value), quote=True)


def _pct(x: float | None, digits: int = 1) -> str:
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "–"
    return f"{x * 100:.{digits}f}%"


def _num(x) -> str:
    if x is None:
        return "–"
    if isinstance(x, str):
        return x
    if isinstance(x, float) and math.isnan(x):
        return "–"
    ax = abs(x)
    if ax >= 1e9:
        return f"{x / 1e9:.3g}B"
    if ax >= 1e6:
        return f"{x / 1e6:.3g}M"
    if ax >= 1e4:
        return f"{x / 1e3:.3g}k"
    if float(x).is_integer():
        return f"{int(x):,}"
    return f"{x:.4g}"


def _pvalue(p: float | None) -> str:
    if p is None or math.isnan(p):
        return "–"
    return "< 0.001" if p < 0.001 else f"{p:.3f}"


def _date(seconds: float) -> str:
    return pd.Timestamp(seconds, unit="s").strftime("%Y-%m-%d")


SEVERITY = {
    "major": ("▲", "Major drift"),
    "moderate": ("◆", "Moderate drift"),
    "stable": ("✓", "Stable"),
    "n/a": ("–", "Not tested"),
}

# ---- charts ----------------------------------------------------------------

W = 640  # viewBox width
GAP = 2  # surface gap between adjacent bars
RADIUS = 4


def _bar_path(x: float, y: float, w: float, h: float, horizontal: bool = False) -> str:
    """A bar with its data end rounded and its baseline end square."""
    if w <= 0 or h <= 0:
        return ""
    if horizontal:
        r = min(RADIUS, h / 2, w)
        return (
            f"M{x:.1f},{y:.1f}h{w - r:.1f}a{r},{r} 0 0 1 {r},{r}v{h - 2 * r:.1f}"
            f"a{r},{r} 0 0 1 -{r},{r}h-{w - r:.1f}z"
        )
    r = min(RADIUS, w / 2, h)
    return (
        f"M{x:.1f},{y + h:.1f}v-{h - r:.1f}a{r},{r} 0 0 1 {r},-{r}h{w - 2 * r:.1f}"
        f"a{r},{r} 0 0 1 {r},{r}v{h - r:.1f}z"
    )


def _tip(title: str, old: float, new: float) -> str:
    return _e(json.dumps({"t": title, "o": _pct(old), "n": _pct(new)}))


def _hist_svg(dist: dict, label: str) -> str:
    edges, old, new = dist["edges"], dist["old"], dist["new"]
    n = len(old)
    ml, mr, mt, mb = 48, 8, 10, 26
    h = 200
    pw, ph = W - ml - mr, h - mt - mb
    top = max(max(old), max(new)) or 1.0
    step = pw / n
    bw = max(1.0, (step - 3 * GAP) / 2)
    fmt = _date if dist.get("datetime") else _num

    parts = [f'<svg class="chart" viewBox="0 0 {W} {h}" role="img" aria-label="{_e(label)}">']
    for frac in (0.0, 0.5, 1.0):
        y = mt + ph - frac * ph
        cls = "axis" if frac == 0 else "grid"
        parts.append(f'<line class="{cls}" x1="{ml}" x2="{W - mr}" y1="{y:.1f}" y2="{y:.1f}"/>')
        parts.append(f'<text class="tick" x="{ml - 6}" y="{y + 4:.1f}" text-anchor="end">{_pct(top * frac, 0)}</text>')
    for i in range(0, n + 1, max(1, n // 4)):
        x = ml + i * step
        anchor = "start" if i == 0 else ("end" if i == n else "middle")
        parts.append(f'<text class="tick" x="{x:.1f}" y="{h - 8}" text-anchor="{anchor}">{_e(fmt(edges[i]))}</text>')

    for i in range(n):
        x0 = ml + i * step + GAP
        title = f"{fmt(edges[i])} – {fmt(edges[i + 1])}"
        parts.append('<g class="mark">')
        for j, (vals, cls) in enumerate(((old, "s-old"), (new, "s-new"))):
            bh = vals[i] / top * ph
            parts.append(f'<path class="{cls}" d="{_bar_path(x0 + j * (bw + GAP), mt + ph - bh, bw, bh)}"/>')
        parts.append(
            f'<rect class="hit" x="{ml + i * step:.1f}" y="{mt}" width="{step:.1f}" height="{ph}" '
            f'tabindex="0" data-tip="{_tip(title, old[i], new[i])}"/></g>'
        )
    parts.append("</svg>")
    return "".join(parts)


def _bars_svg(dist: dict, label: str) -> str:
    labels, old, new = dist["labels"], dist["old"], dist["new"]
    ml, mr, mt = 132, 112, 4
    row, bh = 28, 10
    h = mt + row * len(labels) + 4
    pw = W - ml - mr
    top = max(max(old), max(new)) or 1.0

    parts = [f'<svg class="chart" viewBox="0 0 {W} {h}" role="img" aria-label="{_e(label)}">']
    parts.append(f'<line class="axis" x1="{ml}" x2="{ml}" y1="{mt}" y2="{h - 4}"/>')
    for i, name in enumerate(labels):
        y = mt + i * row + 3
        short = name if len(name) <= 18 else name[:17] + "…"
        parts.append('<g class="mark">')
        parts.append(f'<text class="cat" x="{ml - 8}" y="{y + bh + 2}" text-anchor="end">{_e(short)}</text>')
        for j, (vals, cls) in enumerate(((old, "s-old"), (new, "s-new"))):
            w = vals[i] / top * pw
            parts.append(f'<path class="{cls}" d="{_bar_path(ml, y + j * (bh + GAP), w, bh, horizontal=True)}"/>')
        parts.append(
            f'<text class="val" x="{W - mr + 8}" y="{y + bh + 2}">{_pct(old[i])} → {_pct(new[i])}</text>'
        )
        parts.append(
            f'<rect class="hit" x="0" y="{y - 3}" width="{W}" height="{row}" tabindex="0" '
            f'data-tip="{_tip(name, old[i], new[i])}"/></g>'
        )
    parts.append("</svg>")
    return "".join(parts)


def _legend(old_label: str, new_label: str) -> str:
    return (
        '<div class="legend">'
        f'<span><i class="sw s-old"></i>Old <span class="muted">{_e(old_label)}</span></span>'
        f'<span><i class="sw s-new"></i>New <span class="muted">{_e(new_label)}</span></span>'
        "</div>"
    )


def _values_table(dist: dict) -> str:
    if dist["type"] == "hist":
        fmt = _date if dist.get("datetime") else _num
        e = dist["edges"]
        names = [f"{fmt(e[i])} – {fmt(e[i + 1])}" for i in range(len(dist["old"]))]
        head = "Bin"
    else:
        names, head = dist["labels"], "Value"
    rows = "".join(
        f"<tr><td>{_e(nm)}</td><td>{_pct(o)}</td><td>{_pct(n)}</td><td>{_signed_pp(n - o)}</td></tr>"
        for nm, o, n in zip(names, dist["old"], dist["new"])
    )
    return (
        '<details class="values"><summary>Show values as a table</summary>'
        f'<table><thead><tr><th>{head}</th><th>Old</th><th>New</th><th>Change</th></tr></thead>'
        f"<tbody>{rows}</tbody></table></details>"
    )


def _signed_pp(d: float) -> str:
    return f"{d * 100:+.1f} pp"


# ---- sections --------------------------------------------------------------


def _stats_table(c) -> str:
    if not c.stats_old:
        return ""
    keys = [k for k in c.stats_old if k in c.stats_new]
    numeric = c.kind == "numeric"
    rows = []
    for k in keys:
        o, n = c.stats_old[k], c.stats_new[k]
        change = ""
        if numeric and k != "count" and isinstance(o, (int, float)) and isinstance(n, (int, float)):
            diff = n - o
            change = _num(diff) if diff <= 0 else "+" + _num(diff)
            if o and not math.isnan(o) and abs(o) > 1e-12:
                change += f" ({diff / abs(o):+.0%})"
        rows.append(f"<tr><td>{_e(k)}</td><td>{_e(_num(o))}</td><td>{_e(_num(n))}</td><td>{_e(change)}</td></tr>")
    tests = []
    if c.ks_pvalue is not None:
        tests.append(f"KS statistic {c.ks_stat:.3f}, p {_pvalue(c.ks_pvalue)}")
    if c.chi2_pvalue is not None:
        tests.append(f"chi-square p {_pvalue(c.chi2_pvalue)}")
    foot = f'<p class="muted small">{_e(" · ".join(tests))}</p>' if tests else ""
    return (
        '<table class="stats"><thead><tr><th></th><th>Old</th><th>New</th><th>Change</th></tr></thead>'
        f"<tbody>{''.join(rows)}</tbody></table>{foot}"
    )


def _slug(name) -> str:
    return "".join(ch if ch.isalnum() else "-" for ch in str(name)).strip("-").lower() or "column"


def _badge(sev: str) -> str:
    icon, text = SEVERITY.get(sev, SEVERITY["n/a"])
    return f'<span class="badge sev-{_e(sev.replace("/", ""))}"><b>{icon}</b>{text}</span>'


def _column_card(c, nulls, result) -> str:
    m = nulls.get(c.column)
    null_text = f"nulls {_pct(m.old_pct)} → {_pct(m.new_pct)}" if m else ""
    null_cls = " flag" if m and abs(m.delta) >= 0.02 else ""
    psi = "" if math.isnan(c.psi) else f"PSI {c.psi:.3f}"
    open_attr = " open" if c.severity in ("major", "moderate") else ""

    body = []
    chips = []
    if c.new_categories:
        chips.append(
            f'<p><span class="muted">New categories ({c.n_new_categories}):</span> '
            + ", ".join(f"<code>{_e(x)}</code>" for x in c.new_categories) + "</p>"
        )
    if c.missing_categories:
        chips.append(
            f'<p><span class="muted">Disappeared ({c.n_missing_categories}):</span> '
            + ", ".join(f"<code>{_e(x)}</code>" for x in c.missing_categories) + "</p>"
        )
    body.extend(chips)
    if c.dist:
        label = f"Distribution of {c.column}, old vs new"
        chart = _hist_svg(c.dist, label) if c.dist["type"] == "hist" else _bars_svg(c.dist, label)
        body.append(_legend(result.old_label, result.new_label) + chart)
        if c.dist.get("clipped"):
            body.append('<p class="muted small">Outliers beyond the 0.5–99.5th percentiles are counted in the end bins.</p>')
        body.append(_values_table(c.dist))
    body.append(_stats_table(c))
    if c.note:
        body.append(f'<p class="muted small">{_e(c.note)}</p>')

    return (
        f'<details class="col" id="col-{_e(_slug(c.column))}"{open_attr}><summary>'
        f'{_badge(c.severity)}<span class="name">{_e(c.column)}</span>'
        f'<span class="kind">{_e(c.kind)}</span>'
        f'<span class="psi">{psi}</span><span class="nulls{null_cls}">{null_text}</span>'
        f'</summary><div class="body">{"".join(body)}</div></details>'
    )


def _schema_section(s) -> str:
    rows = []
    for c in s.added:
        rows.append(("Added", c, ""))
    for c in s.removed:
        rows.append(("Removed", c, ""))
    for r in s.renamed:
        rows.append(("Renamed", f"{r.old} → {r.new}", f"name similarity {r.similarity:.0%}"))
    for d in s.dtype_changes:
        rows.append(("Type changed", d.column, f"{d.old} → {d.new}"))
    if not rows:
        return ""
    body = "".join(f"<tr><td>{_e(a)}</td><td><code>{_e(b)}</code></td><td>{_e(c)}</td></tr>" for a, b, c in rows)
    return (
        '<section><h2>Schema changes</h2><table class="plain"><thead><tr><th>Change</th><th>Column</th>'
        f"<th>Detail</th></tr></thead><tbody>{body}</tbody></table></section>"
    )


def _rows_section(r) -> str:
    if r is None:
        return ""
    items = [
        ("Only in old", r.only_in_old),
        ("Only in new", r.only_in_new),
        ("In both", r.in_both),
        ("Duplicate keys in old", r.duplicate_keys_old),
        ("Duplicate keys in new", r.duplicate_keys_new),
    ]
    body = "".join(f"<tr><td>{_e(a)}</td><td>{b:,}</td></tr>" for a, b in items)
    return (
        f'<section><h2>Rows by key <code>{_e(r.key)}</code></h2>'
        f'<table class="plain narrow"><tbody>{body}</tbody></table></section>'
    )


def _tiles(result) -> str:
    tested = [c for c in result.columns if c.severity != "n/a"]
    major = sum(c.severity == "major" for c in result.columns)
    moderate = sum(c.severity == "moderate" for c in result.columns)
    s = result.schema
    schema_n = len(s.added) + len(s.removed) + len(s.renamed) + len(s.dtype_changes)
    null_n = sum(abs(m.delta) >= 0.02 for m in result.missing)
    row_delta = (result.rows_new - result.rows_old) / result.rows_old if result.rows_old else 0.0

    def tile(label, value, sub):
        return f'<div class="tile"><div class="label">{label}</div><div class="value">{value}</div><div class="sub">{sub}</div></div>'

    return '<div class="tiles">' + "".join([
        tile("Drifted columns", f"{major + moderate}<span class='of'> of {len(tested)}</span>", f"{major} major · {moderate} moderate"),
        tile("Rows", f"{_num(result.rows_new)}", f"from {_num(result.rows_old)} ({row_delta:+.1%})"),
        tile("Schema changes", str(schema_n),
             f"{len(s.added)} added · {len(s.removed)} removed · {len(s.renamed)} renamed · {len(s.dtype_changes)} type"),
        tile("Null-rate changes", str(null_n), "columns moving 2+ points"),
    ]) + "</div>"


# ---- page ------------------------------------------------------------------

CSS = """
.dd{color-scheme:light;--page:#f9f9f9;--surface:#fff;--ink:#191919;--ink2:#666;--grid:#e7e7e7;--axis:#c2c2c2;
--border:rgba(11,11,11,.10);--old:#257de0;--new:#f47230;--good:#0aac23;--warn:#fbb315;--crit:#dc3c3d;--wash:rgba(11,11,11,.04)}
@media (prefers-color-scheme:dark){.dd{color-scheme:dark;--page:#0b0b0b;--surface:#191919;--ink:#efefef;--ink2:#9c9c9c;
--grid:#303030;--axis:#474747;--border:rgba(255,255,255,.10);--old:#338ced;--new:#e76624;--wash:rgba(255,255,255,.05)}}
*{box-sizing:border-box}
body{margin:0;background:var(--page)}
.dd{font:14px/1.5 system-ui,-apple-system,"Segoe UI",sans-serif;color:var(--ink);background:var(--page);padding:28px 20px 48px}
.wrap{max-width:900px;margin:0 auto}
header{display:flex;flex-wrap:wrap;align-items:baseline;justify-content:space-between;gap:8px 16px;margin-bottom:6px}
h1{font-size:22px;margin:0}
h2{font-size:16px;margin:28px 0 10px}
.files{color:var(--ink2)}
.verdict{display:inline-flex;align-items:center;gap:6px;font-weight:600;padding:4px 10px;border-radius:999px;background:var(--surface);border:1px solid var(--border)}
.verdict b{font-size:12px}
.verdict.drift b{color:var(--crit)} .verdict.ok b{color:var(--good)}
.summary{background:var(--surface);border:1px solid var(--border);border-radius:10px;padding:14px 16px;margin:16px 0}
.tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(190px,1fr));gap:10px}
.tile{background:var(--surface);border:1px solid var(--border);border-radius:10px;padding:12px 14px}
.tile .label{color:var(--ink2);font-size:13px}
.tile .value{font-size:28px;font-weight:600;line-height:1.25}
.tile .of{font-size:15px;font-weight:400;color:var(--ink2)}
.tile .sub{color:var(--ink2);font-size:12px}
.col{background:var(--surface);border:1px solid var(--border);border-radius:10px;margin-bottom:8px}
.col summary{display:flex;flex-wrap:wrap;align-items:center;gap:6px 14px;padding:10px 14px;cursor:pointer;list-style:none}
.col summary::-webkit-details-marker{display:none}
.col summary:hover{background:var(--wash);border-radius:10px}
.col .name{font-weight:600;font-family:ui-monospace,SFMono-Regular,Consolas,monospace}
.col .kind{color:var(--ink2);font-size:12px;border:1px solid var(--border);border-radius:999px;padding:0 8px}
.col .psi{font-variant-numeric:tabular-nums;margin-left:auto}
.col .nulls{color:var(--ink2);font-size:13px;font-variant-numeric:tabular-nums;min-width:150px;text-align:right}
.col .nulls.flag{color:var(--ink);font-weight:600}
.col .body{padding:4px 14px 14px;border-top:1px solid var(--border)}
.badge{display:inline-flex;align-items:center;gap:5px;font-size:12px;font-weight:600;min-width:118px}
.badge b{font-size:11px}
.sev-major b{color:var(--crit)} .sev-moderate b{color:var(--warn)} .sev-stable b{color:var(--good)} .sev-na b{color:var(--ink2)}
.legend{display:flex;gap:18px;margin:12px 0 4px;font-size:13px}
.legend span{display:inline-flex;align-items:center;gap:6px}
.sw{display:inline-block;width:12px;height:12px;border-radius:3px}
.sw.s-old{background:var(--old)} .sw.s-new{background:var(--new)}
.muted{color:var(--ink2)} .small{font-size:12px}
.chart{width:100%;height:auto;display:block;overflow:visible}
.chart .grid{stroke:var(--grid);stroke-width:1}
.chart .axis{stroke:var(--axis);stroke-width:1}
.chart .tick,.chart .val{fill:var(--ink2);font-size:12px;font-variant-numeric:tabular-nums}
.chart .cat{fill:var(--ink);font-size:13px}
.chart .s-old{fill:var(--old)} .chart .s-new{fill:var(--new)}
.chart .hit{fill:transparent;outline:none}
.chart .mark:hover .hit,.chart .hit:focus{fill:var(--wash)}
.chart .mark:hover path{filter:brightness(1.12)}
table{border-collapse:collapse;font-variant-numeric:tabular-nums;font-size:13px}
th{text-align:left;color:var(--ink2);font-weight:500}
td,th{padding:4px 14px 4px 0;border-bottom:1px solid var(--grid)}
table.stats{margin-top:10px}
table.plain{width:100%;background:var(--surface);border:1px solid var(--border);border-radius:10px;border-collapse:separate;padding:6px 14px}
table.plain tr:last-child td{border-bottom:0}
table.narrow{width:auto;min-width:300px}
details.values{margin-top:8px}
details.values summary{cursor:pointer;color:var(--ink2);font-size:12px}
code{font-family:ui-monospace,SFMono-Regular,Consolas,monospace;font-size:12.5px;background:var(--wash);padding:1px 5px;border-radius:4px}
.help{color:var(--ink2);font-size:12px;margin-top:28px;border-top:1px solid var(--grid);padding-top:12px}
#dd-tip{position:fixed;pointer-events:none;z-index:10;background:var(--surface);color:var(--ink);border:1px solid var(--border);
border-radius:8px;padding:8px 10px;font-size:12px;box-shadow:0 4px 16px rgba(0,0,0,.12);display:none;min-width:150px}
#dd-tip .t{color:var(--ink2);margin-bottom:4px}
#dd-tip .r{display:flex;align-items:center;gap:8px}
#dd-tip .r i{display:inline-block;width:12px;height:2px;border-radius:1px}
#dd-tip .r b{font-variant-numeric:tabular-nums;min-width:48px}
@media print{.col .body{display:block}#dd-tip{display:none!important}}
"""

JS = """
(function(){
  var tip=document.getElementById('dd-tip');
  function row(color,val,name){var r=document.createElement('div');r.className='r';
    var i=document.createElement('i');i.style.background=color;var b=document.createElement('b');b.textContent=val;
    var s=document.createElement('span');s.className='muted';s.textContent=name;r.append(i,b,s);return r}
  function show(el,x,y){var d=JSON.parse(el.getAttribute('data-tip'));var cs=getComputedStyle(el);
    tip.replaceChildren();var t=document.createElement('div');t.className='t';t.textContent=d.t;tip.append(t,
      row(cs.getPropertyValue('--old'),d.o,'old'),row(cs.getPropertyValue('--new'),d.n,'new'));
    tip.style.display='block';var w=tip.offsetWidth,h=tip.offsetHeight;
    tip.style.left=Math.min(x+14,innerWidth-w-8)+'px';tip.style.top=Math.max(8,y-h-10)+'px'}
  document.querySelectorAll('[data-tip]').forEach(function(el){
    el.addEventListener('pointermove',function(e){show(el,e.clientX,e.clientY)});
    el.addEventListener('pointerleave',function(){tip.style.display='none'});
    el.addEventListener('focus',function(){var r=el.getBoundingClientRect();show(el,r.left+r.width/2,r.top)});
    el.addEventListener('blur',function(){tip.style.display='none'});
  });
})();
"""


def render_html(result) -> str:
    nulls = {m.column: m for m in result.missing}
    verdict = (
        '<span class="verdict drift"><b>▲</b>Drift found</span>'
        if result.has_drift
        else '<span class="verdict ok"><b>✓</b>No drift above threshold</span>'
    )
    cards = "".join(_column_card(c, nulls, result) for c in result.columns)
    sampled = " Drift tests ran on a sample of rows." if result.sampled else ""
    generated = datetime.now().strftime("%Y-%m-%d %H:%M")

    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>driftdiff: {_e(result.old_label)} vs {_e(result.new_label)}</title>
<style>{CSS}</style></head>
<body><div class="dd"><div class="wrap">
<header><h1>driftdiff report</h1>{verdict}</header>
<div class="files"><code>{_e(result.old_label)}</code> → <code>{_e(result.new_label)}</code> · generated {generated}</div>
<div class="summary">{_e(result.summary_text())}{_e(sampled)}</div>
{_tiles(result)}
{_schema_section(result.schema)}
{_rows_section(result.rows)}
<section><h2>Columns, worst drift first</h2>{cards}</section>
<div class="help"><b>Reading this report.</b> PSI (Population Stability Index) measures how much a column's
distribution moved: below 0.1 is stable, 0.1–0.25 is moderate, 0.25 and above is major. A column counts as
drifted at PSI ≥ {result.threshold}. Numeric and date columns also get a Kolmogorov–Smirnov test, categorical columns a
chi-square test; with large samples their p-values flag even tiny shifts, so rank by PSI.
Generated by driftdiff {__version__}.</div>
</div><div id="dd-tip" role="tooltip"></div></div>
<script>{JS}</script></body></html>"""
