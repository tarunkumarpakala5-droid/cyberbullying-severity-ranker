"""Look and feel for the dashboard: CSS and small HTML/SVG builders. No Streamlit code here."""
import base64
import html
import math

from nlp_utils import LEVELS, risk_level

BAND_COLORS = {0: "#34D399", 1: "#FBBF24", 2: "#F87171"}  # Low, Medium, High
BLUE, PURPLE = "#4F8CFF", "#8B5CF6"
_FONT = "Segoe UI, Source Sans Pro, Arial, sans-serif"

_CSS = """
:root{--bg:#0B1220;--surface:#111A2E;--surface2:#16223D;--border:#22304F;--text:#E6EDF7;--text2:#A8B5CE;--muted:#8393B2;--blue:#4F8CFF;--purple:#8B5CF6}
.stApp{background:radial-gradient(900px 420px at 92% -8%,rgba(139,92,246,.08),transparent 60%),radial-gradient(800px 420px at -8% 0%,rgba(79,140,255,.08),transparent 55%),#0B1220}
.block-container,[data-testid="stMainBlockContainer"]{max-width:1180px;padding-top:2rem;padding-bottom:3rem}
header[data-testid="stHeader"]{background:transparent}
footer{visibility:hidden}
[data-testid="stSidebar"]{background:#0D1526;border-right:1px solid #22304F}
div.stButton>button,div.stDownloadButton>button{width:100%;border-radius:10px;font-weight:600;border:1px solid #22304F;padding:.55rem 1rem}
div.stButton>button:hover,div.stDownloadButton>button:hover{border-color:#4F8CFF}
div.stButton>button[kind="primary"],div.stButton>button[data-testid="stBaseButton-primary"],div.stDownloadButton>button[kind="primary"],div.stDownloadButton>button[data-testid="stBaseButton-primary"]{background:linear-gradient(135deg,#3B7BFF 0%,#7C5CFA 100%);border:0;color:#fff}
.stTextArea textarea{border-radius:12px;line-height:1.5}
[data-testid="stExpander"]{border:1px solid #22304F;border-radius:12px;background:#111A2E}
.csr-eyebrow{color:var(--blue);font-size:.76rem;font-weight:700;letter-spacing:.14em;text-transform:uppercase;margin-bottom:.4rem}
.csr-title{font-size:2.1rem;font-weight:750;line-height:1.15;color:var(--text);letter-spacing:-.015em}
.csr-sub{color:var(--text2);font-size:1.02rem;margin:.6rem 0 0;max-width:60rem;line-height:1.55}
.csr-rule{height:3px;width:64px;border-radius:99px;background:linear-gradient(90deg,var(--blue),var(--purple));margin:1rem 0 1.4rem}
.csr-label{font-size:.76rem;letter-spacing:.08em;text-transform:uppercase;color:var(--muted);font-weight:650;margin:.1rem 0 .55rem}
.csr-card{background:var(--surface);border:1px solid var(--border);border-radius:16px;padding:1.15rem 1.3rem;box-shadow:0 8px 24px -16px rgba(0,0,0,.7);box-sizing:border-box}
.csr-card h4{margin:0 0 .6rem;padding:0;font-size:1.05rem;font-weight:650;color:var(--text)}
.csr-card p{color:var(--text2);margin:.35rem 0;line-height:1.55;font-size:.95rem}
.csr-card ul{margin:.4rem 0 0;padding-left:1.15rem;color:var(--text2);font-size:.95rem;line-height:1.6}
.csr-card b,.csr-note b{color:var(--text)}
.csr-muted{color:var(--muted);font-size:.82rem;line-height:1.5;margin:.5rem 0 0}
.csr-grid{display:grid;gap:1rem;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));margin:.25rem 0 1.1rem}
.csr-grid.two{grid-template-columns:repeat(auto-fit,minmax(300px,1fr))}
.csr-grid.three{grid-template-columns:repeat(auto-fit,minmax(250px,1fr))}
.csr-grid.five{grid-template-columns:repeat(auto-fit,minmax(165px,1fr))}
.csr-split{display:grid;grid-template-columns:210px 1fr;gap:1.2rem;align-items:center}
.csr-section{font-size:1.15rem;font-weight:650;color:var(--text);margin:1.5rem 0 .75rem}
.csr-note code,.csr-card code{background:#16223D;padding:.1rem .4rem;border-radius:6px;color:#E6EDF7;font-size:.86em}
.csr-kpi__label{font-size:.74rem;letter-spacing:.07em;text-transform:uppercase;color:var(--muted);font-weight:650}
.csr-kpi__value{font-size:2rem;font-weight:700;line-height:1.2;margin-top:.25rem;color:var(--text)}
.csr-kpi__hint{font-size:.8rem;color:var(--text2);margin-top:.2rem}
.csr-pill{display:inline-flex;align-items:center;gap:.45rem;padding:.3rem .8rem;border-radius:999px;font-size:.8rem;font-weight:650;border:1px solid;line-height:1.1}
.csr-dot{width:.55rem;height:.55rem;border-radius:50%;display:inline-block}
.csr-center{text-align:center;margin:.2rem 0 .9rem}
.csr-quote{color:var(--text2);font-size:.9rem;border-left:3px solid var(--purple);padding:.15rem 0 .15rem .75rem;margin:.2rem 0 .8rem;word-break:break-word}
.csr-bar{height:8px;border-radius:99px;background:#1B2742;overflow:hidden}
.csr-bar>span{display:block;height:100%;border-radius:99px;background:linear-gradient(90deg,var(--blue),var(--purple))}
.csr-brow{display:grid;grid-template-columns:minmax(90px,160px) 1fr 62px;align-items:center;gap:.8rem;margin:.6rem 0;font-size:.9rem;color:var(--text2)}
.csr-brow.nov{grid-template-columns:minmax(90px,160px) 1fr}
.csr-brow b{color:var(--text);text-align:right;font-weight:650}
.csr-brow.stk{grid-template-columns:1fr auto;gap:.35rem .8rem}
.csr-brow.stk>span:first-child{order:1}.csr-brow.stk>b{order:2}
.csr-brow.stk .csr-bar{order:3;grid-column:1/-1}
.csr-brow span:first-child{overflow-wrap:anywhere}
.csr-scroll{overflow-x:auto}
.csr-table{width:100%;border-collapse:collapse;font-size:.92rem}
.csr-table th{text-align:left;color:var(--muted);font-size:.72rem;letter-spacing:.07em;text-transform:uppercase;font-weight:650;padding:.6rem .7rem;border-bottom:1px solid var(--border);white-space:nowrap}
.csr-table td{padding:.65rem .7rem;border-bottom:1px solid rgba(34,48,79,.55);color:var(--text2);white-space:nowrap}
.csr-table td:first-child{color:var(--text);font-weight:600}
.csr-table tr:last-child td{border-bottom:0}
.csr-table tr.is-hl td{background:rgba(79,140,255,.09)}
.csr-table .num{text-align:right}
.csr-cm{display:grid;grid-template-columns:minmax(64px,auto) 1fr 1fr;gap:8px;align-items:stretch}
.csr-cm .h{color:var(--muted);font-size:.72rem;letter-spacing:.06em;text-transform:uppercase;font-weight:650;display:flex;align-items:center;justify-content:center;text-align:center;padding:.3rem}
.csr-cm .c{border-radius:12px;padding:1rem .7rem;text-align:center;border:1px solid var(--border)}
.csr-cm .c b{display:block;font-size:1.7rem;line-height:1.15;color:var(--text)}
.csr-cm .c span{display:block;font-size:.78rem;color:var(--text2);margin-top:.3rem}
.csr-flow{display:flex;flex-wrap:wrap;align-items:center;gap:.55rem}
.csr-step{background:var(--surface2);border:1px solid var(--border);border-radius:12px;padding:.55rem .8rem;font-size:.88rem;color:var(--text);font-weight:600}
.csr-arrow{color:var(--blue);font-weight:700}
.csr-seg{display:inline-flex;align-items:center;gap:.55rem}
.csr-note{display:flex;gap:.8rem;align-items:flex-start;background:rgba(139,92,246,.08);border:1px solid rgba(139,92,246,.35);border-radius:14px;padding:.9rem 1.1rem;color:var(--text2);font-size:.92rem;line-height:1.55;margin:.4rem 0 1rem}
.csr-note.warn{background:rgba(251,191,36,.07);border-color:rgba(251,191,36,.35)}
.csr-note__icon{flex:0 0 auto;width:1.35rem;height:1.35rem;border-radius:50%;background:linear-gradient(135deg,#3B7BFF,#7C5CFA);color:#fff;font-weight:700;font-size:.8rem;display:inline-flex;align-items:center;justify-content:center;margin-top:.1rem}
.csr-tech__name{font-weight:650;color:var(--text);font-size:1rem}
.csr-tech__desc{color:var(--text2);font-size:.86rem;margin-top:.2rem;line-height:1.45}
.csr-brand{display:flex;align-items:center;gap:.7rem;margin:.4rem 0 1rem}
.csr-brand .n{font-weight:700;font-size:.98rem;line-height:1.2;color:var(--text)}
.csr-brand .t{font-size:.76rem;color:var(--muted)}
.csr-status{border:1px solid var(--border);border-radius:12px;padding:.7rem .85rem;background:var(--surface);font-size:.84rem;color:var(--text2)}
.csr-status div{display:flex;justify-content:space-between;gap:.6rem;padding:.2rem 0}
.csr-status b{color:var(--text);font-weight:600;text-align:right;overflow-wrap:anywhere}
@media(max-width:640px){.csr-split{grid-template-columns:1fr}.csr-title{font-size:1.65rem}.csr-card{padding:1rem}.csr-brow{grid-template-columns:1fr 58px}.csr-brow.nov{grid-template-columns:1fr}.csr-brow .csr-bar{grid-column:1/-1;order:3}}
"""


def esc(value):
    """HTML-escape any value (all user-provided text must go through this)."""
    return html.escape(str(value), quote=True)


def compact(markup):
    """Join lines so Streamlit's Markdown never mistakes indented HTML for a code block."""
    return "".join(line.strip() for line in markup.strip().splitlines())


def css():
    return "<style>" + compact(_CSS) + "</style>"


def _svg_img(svg, alt, style):
    data = base64.b64encode(svg.encode("utf-8")).decode("ascii")
    return f'<img alt="{esc(alt)}" style="{style}" src="data:image/svg+xml;base64,{data}"/>'


_LOGO = (
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 48 48"><defs>'
    '<linearGradient id="g" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="#4F8CFF"/>'
    '<stop offset="1" stop-color="#8B5CF6"/></linearGradient></defs>'
    '<path d="M24 4 7 10.5v12.2c0 10.2 7.1 18.4 17 21.3 9.9-2.9 17-11.1 17-21.3V10.5z" fill="url(#g)"/>'
    '<path d="m16 24.5 6 6 11-12" fill="none" stroke="#0B1220" stroke-width="4" '
    'stroke-linecap="round" stroke-linejoin="round"/></svg>'
)


def brand():
    logo = _svg_img(_LOGO, "Shield logo", "width:38px;height:38px")
    return (f'<div class="csr-brand">{logo}<div><div class="n">Cyberbullying Severity Ranker</div>'
            '<div class="t">Risk triage dashboard</div></div></div>')


def page_header(title, subtitle, eyebrow="Cyberbullying Severity Ranker"):
    return (f'<div class="csr-eyebrow">{esc(eyebrow)}</div><div class="csr-title">{esc(title)}</div>'
            f'<p class="csr-sub">{esc(subtitle)}</p><div class="csr-rule"></div>')


def card(inner, extra=""):
    return f'<div class="csr-card {extra}">{inner}</div>'


def grid(items, kind=""):
    return f'<div class="csr-grid {kind}">{"".join(items)}</div>'


def kpi(label, value, hint="", color=None):
    style = f' style="color:{color}"' if color else ""
    hint_html = f'<div class="csr-kpi__hint">{esc(hint)}</div>' if hint else ""
    return card(f'<div class="csr-kpi__label">{esc(label)}</div>'
                f'<div class="csr-kpi__value"{style}>{esc(value)}</div>{hint_html}')


def pill(text, color):
    return (f'<span class="csr-pill" style="color:{color};border-color:{color}66;background:{color}1A">'
            f'<span class="csr-dot" style="background:{color}"></span>{esc(text)}</span>')


def band_pill(level, suffix=" risk"):
    return pill(LEVELS[level][0] + suffix, BAND_COLORS[level])


def bar(pct, color=None):
    pct = max(0.0, min(100.0, float(pct)))
    fill = f"background:{color};" if color else ""
    return f'<div class="csr-bar"><span style="width:{pct:.1f}%;{fill}"></span></div>'


def bar_row(label, pct, value_text=None, color=None, stacked=False):
    """A labelled horizontal bar. value_text=None leaves out the value column; stacked=True puts
    the label and value on one line with the bar underneath (better in narrow cards)."""
    value = f"<b>{esc(value_text)}</b>" if value_text is not None else ""
    cls = "csr-brow nov" if value_text is None else ("csr-brow stk" if stacked else "csr-brow")
    return f'<div class="{cls}"><span>{esc(label)}</span>{bar(pct, color)}{value}</div>'


def note(text_html, kind=""):
    """text_html must be trusted markup written in code (escape anything dynamic first)."""
    return f'<div class="csr-note {kind}"><span class="csr-note__icon">i</span><div>{text_html}</div></div>'


def tech_card(name, description):
    return card(f'<div class="csr-tech__name">{esc(name)}</div><div class="csr-tech__desc">{esc(description)}</div>')


def status_box(rows):
    """rows: list of (label, value) pairs."""
    body = "".join(f"<div><span>{esc(k)}</span><b>{esc(v)}</b></div>" for k, v in rows)
    return f'<div class="csr-status">{body}</div>'


def flow(steps):
    parts = []
    for i, step in enumerate(steps):
        arrow = '<span class="csr-arrow">&rarr;</span>' if i else ""
        parts.append(f'<span class="csr-seg">{arrow}<span class="csr-step">{esc(step)}</span></span>')
    return f'<div class="csr-flow">{"".join(parts)}</div>'


def table(headers, rows, numeric=(), highlight=()):
    """Plain table; every cell is escaped. numeric: right-aligned column numbers; highlight: row numbers."""
    head = "".join(f'<th class="{"num" if i in numeric else ""}">{esc(h)}</th>' for i, h in enumerate(headers))
    body = ""
    for r, row in enumerate(rows):
        cls = ' class="is-hl"' if r in highlight else ""
        cells = "".join(f'<td class="{"num" if i in numeric else ""}">{esc(c)}</td>' for i, c in enumerate(row))
        body += f"<tr{cls}>{cells}</tr>"
    return f'<div class="csr-scroll"><table class="csr-table"><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>'


def confusion_matrix_html(matrix, labels):
    """2x2 heat-map. matrix = [[TN, FP], [FN, TP]] with labels = [negative, positive]."""
    (tn, fp), (fn, tp) = matrix
    neg, pos = labels

    def cell(value, row_total, good, title, actual):
        share = value / row_total if row_total else 0.0
        rgb, alpha = ("79,140,255", 0.10 + 0.50 * share) if good else ("248,113,113", 0.08 + 0.75 * share)
        return (f'<div class="c" style="background:rgba({rgb},{alpha:.3f})"><b>{value:,}</b>'
                f'<span>{esc(title)}</span><span>{share:.1%} of actual {esc(actual)}</span></div>')

    return ('<div class="csr-cm"><div class="h"></div>'
            f'<div class="h">Model: {esc(neg)}</div><div class="h">Model: {esc(pos)}</div>'
            f'<div class="h">Actual: {esc(neg)}</div>'
            + cell(tn, tn + fp, True, "Correctly cleared", neg) + cell(fp, tn + fp, False, "False alarm", neg)
            + f'<div class="h">Actual: {esc(pos)}</div>'
            + cell(fn, fn + tp, False, "Missed", pos) + cell(tp, fn + tp, True, "Correctly flagged", pos)
            + "</div>")


def gauge(score):
    """Semicircle gauge (an SVG image) for a 0-100 score, with the 35 and 65 band edges marked."""
    score = max(0.0, min(100.0, float(score)))
    color = BAND_COLORS[risk_level(score)]
    cx, cy, r = 170, 160, 118

    def point(value, radius=r):
        angle = math.pi * (1 - value / 100)
        return cx + radius * math.cos(angle), cy - radius * math.sin(angle)

    def arc(start, end, radius=r):
        (x1, y1), (x2, y2) = point(start, radius), point(end, radius)
        return f"M{x1:.2f} {y1:.2f}A{radius} {radius} 0 0 1 {x2:.2f} {y2:.2f}"

    track = "".join(
        f'<path d="{arc(a, b)}" fill="none" stroke="{BAND_COLORS[i]}" stroke-opacity=".28" stroke-width="16"/>'
        for i, (a, b) in enumerate(((0, 34.5), (35.5, 64.5), (65.5, 100))))
    progress = (f'<path d="{arc(0, score)}" fill="none" stroke="{color}" stroke-width="16" '
                'stroke-linecap="round"/>') if score > 0.5 else ""
    mx, my = point(score)
    ticks = "".join(
        f'<text x="{x:.1f}" y="{y:.1f}" text-anchor="middle" font-size="12" fill="#8393B2">{t}</text>'
        for t, (x, y) in (("35", point(35, r + 24)), ("65", point(65, r + 24)),
                          ("0", (cx - r, cy + 24)), ("100", (cx + r, cy + 24))))
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 340 196" font-family="{_FONT}">'
           f'{track}{progress}<circle cx="{mx:.2f}" cy="{my:.2f}" r="9" fill="#E6EDF7" stroke="{color}" stroke-width="4"/>'
           f'{ticks}<text x="{cx}" y="150" text-anchor="middle" font-size="50" font-weight="700" fill="#E6EDF7">{score:.1f}</text>'
           f'<text x="{cx}" y="176" text-anchor="middle" font-size="14" fill="#8393B2">out of 100</text></svg>')
    return _svg_img(svg, f"Risk gauge showing {score:.1f} out of 100", "width:100%;max-width:340px;display:block;margin:0 auto")


def donut(counts, centre_label="analysed"):
    """Donut chart (an SVG image) of [low, medium, high] counts. An empty ring when all are zero."""
    total = sum(counts)
    r = 70
    circumference = 2 * math.pi * r
    rings = f'<circle cx="100" cy="100" r="{r}" fill="none" stroke="#1B2742" stroke-width="22"/>'
    used = sum(1 for c in counts if c)
    offset = 0.0
    for level, count in enumerate(counts):
        if not count:
            continue
        seg = count / total * circumference
        dash = max(seg - (3 if used > 1 else 0), 0.01)
        rings += (f'<circle cx="100" cy="100" r="{r}" fill="none" stroke="{BAND_COLORS[level]}" stroke-width="22" '
                  f'stroke-dasharray="{dash:.2f} {circumference - dash:.2f}" stroke-dashoffset="{-offset:.2f}" '
                  'transform="rotate(-90 100 100)"/>')
        offset += seg
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 200 200" font-family="{_FONT}">{rings}'
           f'<text x="100" y="108" text-anchor="middle" font-size="38" font-weight="700" fill="#E6EDF7">{total}</text>'
           f'<text x="100" y="130" text-anchor="middle" font-size="13" fill="#8393B2">{esc(centre_label)}</text></svg>')
    alt = f"Donut chart: {counts[0]} low, {counts[1]} medium, {counts[2]} high"
    return _svg_img(svg, alt, "width:100%;max-width:210px;display:block;margin:0 auto")
