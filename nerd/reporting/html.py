"""Single-file HTML run report with plots drawn as inline SVG.

The report needs no JavaScript library and no plotting dependency: nerd
writes the SVG itself. A plot is described by a small mapping::

    {"section": "rg 3 · round3_constrained", "title": "site 12 A",
     "x_label": "time", "y_label": "fmod", "log_y": False,
     "series": [{"name": "data", "kind": "points", "points": [[x, y], ...]},
                {"name": "fit", "kind": "line", "points": [[x, y], ...]}]}

Plots sharing a ``section`` are laid out as small multiples under one heading.
"""

from __future__ import annotations

from html import escape
import math
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

WIDTH = 300
HEIGHT = 200
MARGIN = {"left": 52, "right": 12, "top": 26, "bottom": 36}
MAX_SERIES_COLORS = 3

_STYLE = """
:root {
  color-scheme: light;
  --surface: #fcfcfb; --surface-2: #f2f1ee; --text: #0b0b0b; --text-2: #52514e;
  --muted: #8a8984; --grid: #e4e3df; --axis: #b9b8b2;
  --series-1: #2a78d6; --series-2: #eb6834; --series-3: #1baf7a;
  --pass: #0a7d33; --warn: #a15c00; --fail: #c62828; --na: #6b6a66;
}
@media (prefers-color-scheme: dark) {
  :root:where(:not([data-theme="light"])) {
    color-scheme: dark;
    --surface: #1a1a19; --surface-2: #242422; --text: #f0efec; --text-2: #c3c2b7;
    --muted: #8f8e88; --grid: #33332f; --axis: #57564f;
    --series-1: #3987e5; --series-2: #d95926; --series-3: #199e70;
    --pass: #4cbf6b; --warn: #e3a33b; --fail: #ef6b6b; --na: #a3a29b;
  }
}
:root[data-theme="dark"] {
  color-scheme: dark;
  --surface: #1a1a19; --surface-2: #242422; --text: #f0efec; --text-2: #c3c2b7;
  --muted: #8f8e88; --grid: #33332f; --axis: #57564f;
  --series-1: #3987e5; --series-2: #d95926; --series-3: #199e70;
  --pass: #4cbf6b; --warn: #e3a33b; --fail: #ef6b6b; --na: #a3a29b;
}
* { box-sizing: border-box; }
body { margin: 0; padding: 24px 16px 48px; background: var(--surface); color: var(--text);
       font: 14px/1.45 system-ui, -apple-system, "Segoe UI", sans-serif; }
main { max-width: 1100px; margin: 0 auto; }
h1 { font-size: 20px; margin: 0 0 4px; }
h2 { font-size: 16px; margin: 28px 0 8px; }
h3 { font-size: 14px; margin: 18px 0 6px; color: var(--text-2); }
.meta { color: var(--text-2); margin: 0 0 16px; }
.status { font-weight: 600; }
.table-wrap { overflow-x: auto; }
table { border-collapse: collapse; width: 100%; font-size: 13px; }
th, td { text-align: left; padding: 4px 8px; border-bottom: 1px solid var(--grid); vertical-align: top; }
th { color: var(--text-2); font-weight: 600; }
td.num { font-variant-numeric: tabular-nums; text-align: right; }
.badge { display: inline-block; padding: 0 6px; border-radius: 4px; font-weight: 600;
         border: 1px solid currentColor; font-size: 12px; }
.pass { color: var(--pass); } .warn { color: var(--warn); } .fail { color: var(--fail); }
.not_configured { color: var(--na); }
.grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(260px, 1fr)); gap: 12px; }
figure { margin: 0; background: var(--surface-2); border-radius: 6px; padding: 4px; }
svg { width: 100%; height: auto; display: block; }
svg text { fill: var(--text-2); font-size: 11px; }
svg .title { fill: var(--text); font-size: 12px; font-weight: 600; }
svg .gridline { stroke: var(--grid); stroke-width: 1; }
svg .axis { stroke: var(--axis); stroke-width: 1; }
.legend { display: flex; gap: 14px; flex-wrap: wrap; color: var(--text-2); font-size: 12px; margin: 4px 0 8px; }
.swatch { display: inline-block; width: 10px; height: 10px; border-radius: 2px; margin-right: 4px; vertical-align: -1px; }
.note { color: var(--muted); font-size: 12px; }
"""


def _fmt(value: Any) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, bool):
        return str(value).lower()
    if isinstance(value, float):
        if not math.isfinite(value):
            return "n/a"
        return "%.4g" % value
    if isinstance(value, Mapping):
        return ", ".join("%s=%s" % (k, _fmt(v)) for k, v in value.items())
    return str(value)


def _nice_ticks(lo: float, hi: float, count: int = 4) -> List[float]:
    if not (math.isfinite(lo) and math.isfinite(hi)):
        return []
    if hi == lo:
        return [lo]
    raw = (hi - lo) / max(count, 1)
    magnitude = 10 ** math.floor(math.log10(raw))
    step = magnitude
    for factor in (1, 2, 2.5, 5, 10):
        if raw <= factor * magnitude:
            step = factor * magnitude
            break
    start = math.ceil(lo / step) * step
    ticks = []
    value = start
    while value <= hi + step * 1e-9 and len(ticks) < 12:
        ticks.append(round(value, 12))
        value += step
    return ticks


def _tick_label(value: float, log: bool) -> str:
    if log:
        return "1e%d" % round(value) if abs(value) >= 3 else _fmt(10 ** value)
    return _fmt(float(value))


def render_svg(plot: Mapping[str, Any]) -> str:
    """Render one plot mapping as an SVG string."""
    log_y = bool(plot.get("log_y"))
    series = [s for s in plot.get("series") or [] if s.get("points")]
    cleaned: List[Tuple[Mapping[str, Any], List[Tuple[float, float]]]] = []
    for item in series[:MAX_SERIES_COLORS]:
        points = []
        for x, y in item["points"]:
            try:
                xf, yf = float(x), float(y)
            except (TypeError, ValueError):
                continue
            if log_y:
                if yf <= 0:
                    continue
                yf = math.log10(yf)
            if math.isfinite(xf) and math.isfinite(yf):
                points.append((xf, yf))
        cleaned.append((item, points))
    xs = [p[0] for _, pts in cleaned for p in pts]
    ys = [p[1] for _, pts in cleaned for p in pts]
    title = escape(str(plot.get("title") or ""))
    left, right, top, bottom = MARGIN["left"], MARGIN["right"], MARGIN["top"], MARGIN["bottom"]
    inner_w, inner_h = WIDTH - left - right, HEIGHT - top - bottom
    parts = ['<svg viewBox="0 0 %d %d" role="img" aria-label="%s">' % (WIDTH, HEIGHT, title)]
    parts.append('<text class="title" x="%d" y="16">%s</text>' % (left, title))
    if not xs:
        parts.append('<text x="%d" y="%d">no finite data</text>' % (left, top + inner_h // 2))
        parts.append("</svg>")
        return "".join(parts)
    x_lo, x_hi = min(xs), max(xs)
    y_lo, y_hi = min(ys), max(ys)
    if plot.get("y_zero") and not log_y:
        y_lo = min(y_lo, 0.0)
        y_hi = max(y_hi, 0.0)
    if x_hi == x_lo:
        x_lo, x_hi = x_lo - 1, x_hi + 1
    if y_hi == y_lo:
        pad = abs(y_lo) * 0.1 or 1.0
        y_lo, y_hi = y_lo - pad, y_hi + pad
    y_pad = (y_hi - y_lo) * 0.05
    y_lo, y_hi = y_lo - y_pad, y_hi + y_pad

    def sx(x: float) -> float:
        return left + (x - x_lo) / (x_hi - x_lo) * inner_w

    def sy(y: float) -> float:
        return top + inner_h - (y - y_lo) / (y_hi - y_lo) * inner_h

    for tick in _nice_ticks(y_lo, y_hi):
        y = sy(tick)
        parts.append('<line class="gridline" x1="%d" x2="%d" y1="%.1f" y2="%.1f"/>' % (
            left, left + inner_w, y, y))
        parts.append('<text x="%d" y="%.1f" text-anchor="end">%s</text>' % (
            left - 4, y + 4, escape(_tick_label(tick, log_y))))
    for tick in _nice_ticks(x_lo, x_hi):
        x = sx(tick)
        parts.append('<text x="%.1f" y="%d" text-anchor="middle">%s</text>' % (
            x, top + inner_h + 14, escape(_tick_label(tick, False))))
    if plot.get("y_zero") and y_lo < 0 < y_hi:
        parts.append('<line class="axis" x1="%d" x2="%d" y1="%.1f" y2="%.1f"/>' % (
            left, left + inner_w, sy(0.0), sy(0.0)))
    parts.append('<line class="axis" x1="%d" x2="%d" y1="%d" y2="%d"/>' % (
        left, left + inner_w, top + inner_h, top + inner_h))
    parts.append('<text x="%.1f" y="%d" text-anchor="middle">%s</text>' % (
        left + inner_w / 2, HEIGHT - 4, escape(str(plot.get("x_label") or ""))))
    parts.append('<text x="12" y="%.1f" text-anchor="middle" transform="rotate(-90 12 %.1f)">%s</text>' % (
        top + inner_h / 2, top + inner_h / 2,
        escape(str(plot.get("y_label") or "") + (" (log)" if log_y else ""))))
    for index, (item, points) in enumerate(cleaned):
        color = "var(--series-%d)" % (index + 1)
        name = escape(str(item.get("name") or "series %d" % (index + 1)))
        if item.get("kind") == "line":
            ordered = sorted(points)
            path = " ".join("%s%.1f,%.1f" % ("M" if i == 0 else "L", sx(x), sy(y))
                            for i, (x, y) in enumerate(ordered))
            parts.append('<path d="%s" fill="none" stroke="%s" stroke-width="2" '
                         'stroke-linejoin="round"><title>%s</title></path>' % (path, color, name))
        else:
            for x, y in points:
                shown = 10 ** y if log_y else y
                parts.append(
                    '<circle cx="%.1f" cy="%.1f" r="4" fill="%s" stroke="var(--surface-2)" '
                    'stroke-width="2"><title>%s: x=%s, y=%s</title></circle>' % (
                        sx(x), sy(y), color, name, _fmt(x), _fmt(shown)))
    parts.append("</svg>")
    return "".join(parts)


def _legend(series: Sequence[Mapping[str, Any]]) -> str:
    if len(series) < 2:
        return ""
    entries = []
    for index, item in enumerate(series[:MAX_SERIES_COLORS]):
        entries.append('<span><span class="swatch" style="background:var(--series-%d)"></span>%s</span>' % (
            index + 1, escape(str(item.get("name") or "")),))
    return '<div class="legend">%s</div>' % "".join(entries)


def _checks_table(checks: Sequence[Any]) -> str:
    if not checks:
        return '<p class="note">This workflow reported no QC checks.</p>'
    rows = []
    for check in checks:
        rows.append(
            "<tr><td><code>%s</code></td><td>%s</td><td><span class=\"badge %s\">%s</span></td>"
            "<td class=\"num\">%s</td><td>%s</td><td>%s</td><td>%s</td></tr>" % (
                escape(check.name), escape(check.item or "run"), escape(check.status),
                escape(check.status.replace("_", " ")), escape(_fmt(check.observed)),
                escape(check.comparator or ""), escape(_fmt(check.threshold) if check.threshold else "none"),
                escape(check.message or ""),
            )
        )
    return (
        '<div class="table-wrap"><table><thead><tr><th>Check</th><th>Item</th><th>Status</th>'
        '<th>Observed</th><th>Passes when</th><th>Threshold</th><th>Note</th></tr></thead>'
        "<tbody>%s</tbody></table></div>" % "".join(rows)
    )


def _mapping_table(values: Mapping[str, Any]) -> str:
    rows = "".join("<tr><th>%s</th><td>%s</td></tr>" % (escape(str(k)), escape(_fmt(v)))
                   for k, v in sorted(values.items()))
    return '<div class="table-wrap"><table><tbody>%s</tbody></table></div>' % rows


def render_report(summary: Any, plots: Sequence[Mapping[str, Any]]) -> str:
    """Render a complete, self-contained HTML document for one run."""
    title = "%s report" % summary.workflow
    identity = " · ".join(str(part) for part in (
        "task %s" % summary.task_id if summary.task_id is not None else None,
        summary.label, summary.ended_at,
    ) if part)
    configured = [c for c in summary.checks if c.status != "not_configured"]
    body = [
        "<main>",
        "<h1>%s</h1>" % escape(title),
        '<p class="meta">%s · status <span class="status">%s</span></p>' % (
            escape(identity), escape(summary.status.replace("_", " "))),
        "<h2>Checks</h2>",
    ]
    if summary.checks and not configured:
        body.append('<p class="note">No QC thresholds are configured, so every check reports its '
                    "observed value only. Set thresholds in <code>[qc]</code> of "
                    "<code>.nerd/experiment.toml</code> or in the workflow's <code>qc:</code> block.</p>")
    body.append(_checks_table(summary.checks))
    if summary.failures or summary.warnings:
        body.append("<h2>Issues</h2><ul>")
        for issue in list(summary.failures) + list(summary.warnings):
            body.append("<li><code>%s</code>%s: %s</li>" % (
                escape(issue.code), " (%s)" % escape(issue.item) if issue.item else "",
                escape(issue.message)))
        body.append("</ul>")
    body.append("<h2>Counts</h2>")
    body.append(_mapping_table(summary.counts))
    sections: Dict[str, List[Mapping[str, Any]]] = {}
    for plot in plots:
        sections.setdefault(str(plot.get("section") or "Plots"), []).append(plot)
    if sections:
        body.append("<h2>Plots</h2>")
    for section, items in sections.items():
        body.append("<h3>%s</h3>" % escape(section))
        body.append(_legend(items[0].get("series") or []))
        body.append('<div class="grid">')
        for plot in items:
            body.append("<figure>%s</figure>" % render_svg(plot))
        body.append("</div>")
        notes = {str(p["note"]) for p in items if p.get("note")}
        for note in sorted(notes):
            body.append('<p class="note">%s</p>' % escape(note))
    body.append("</main>")
    return (
        "<!doctype html>\n<html lang=\"en\"><head><meta charset=\"utf-8\">"
        "<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">"
        "<title>%s</title><style>%s</style></head><body>%s</body></html>\n" % (
            escape(title), _STYLE, "\n".join(body))
    )
