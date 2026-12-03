"""Build the README charts as plain SVG (standard library only):  python docs/figures/make_figures.py

Every number below is a measured result from a registered run in the paper "The Anatomy of LLM Inference Nondeterminism on
Edge NPUs" (MobiSys '27 submission); the run id is next to each value. Nothing here is estimated or simulated.
"""
from __future__ import annotations

import os
from xml.sax.saxutils import escape

OUT = os.path.dirname(os.path.abspath(__file__))
DEFAULT, FIX = "#eb6834", "#2a78d6"            # validated pair (CVD dE 24.7, normal dE 33.6, both >= 3:1 on the surface)
SURFACE, BORDER, INK, INK2, MUTED, GRID = "#fcfcfb", "#e2e1dc", "#0b0b0b", "#52514e", "#8a8984", "#ecebe7"
FONT = "-apple-system, BlinkMacSystemFont, 'Segoe UI', Helvetica, Arial, sans-serif"

# ---- data (source run in the comment) -------------------------------------------------------------------------------------------
GSM8K_DEFAULT_PASSES = [0.57, 0.32, 0.33, 0.14, 0.13, 0.57, 0.63, 0.19, 0.38, 0.31]   # M9-41, 8 Elite, Llama 3.2 3B Q4_0, default
GSM8K_FIXB = 0.72                                                                   # M9-41, same, 3 HVX threads: every pass
GSM8K_S149 = [("default", 0.44, DEFAULT), ("default", 0.68, DEFAULT), ("Fix A", 0.70, FIX), ("Fix A", 0.70, FIX)]  # M9-S149
HOT_596 = [("8 Gen 3 · Llama 3.2 3B", 571), ("8 Gen 3 · Qwen3-1.7B", 497), ("8 Gen 3 · Llama 3.2 1B", 427),
           ("8 Elite · Llama 3.2 3B", 553)]                                         # paper §6.1 "Where Fix A holds": hot, back to back; Fix A 0 in each
OVERLAP = [("llama.cpp: two clients, one server", 7, 392, 0, 392),                  # M9-S204, 8 Gen 3 (paper §6.1)
           ("Genie: two processes overlap", 140, 142, 0, 144),                      # 8 Elite, overlapping vs sequential (paper §9, "One remedy")
           ("LiteRT: two processes share the NPU", 114, 1196, 0, 598)]             # 8 Gen 3, two processes vs one (paper §9, "One remedy")
AGENT_TICKS = (86, 0, 3560)                                                         # monitoring agent, 18 episodes twice, 8 Gen 3
ALFWORLD = [("8 Gen 3", 15, 0), ("8 Elite", 19, 0)]                                 # ALFWorld, 20 games twice, default vs Fix A


def t(x, y, s, size=13, fill=INK, anchor="start", weight="normal"):
    return (f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{fill}" text-anchor="{anchor}" font-weight="{weight}">'
            f'{escape(s)}</text>')


def vbar(x, base, w, h, color):     # vertical bar, rounded top, square at the baseline
    if h <= 0:
        return ""
    r = min(4, h, w / 2)
    return (f'<path d="M{x:.1f},{base:.1f} V{base - h + r:.1f} Q{x:.1f},{base - h:.1f} {x + r:.1f},{base - h:.1f} H{x + w - r:.1f} '
            f'Q{x + w:.1f},{base - h:.1f} {x + w:.1f},{base - h + r:.1f} V{base:.1f} Z" fill="{color}"/>')


def hbar(x0, y, w, h, color):        # horizontal bar, rounded right end, square at the baseline
    if w <= 0:
        return ""
    r = min(4, w, h / 2)
    return (f'<path d="M{x0:.1f},{y:.1f} H{x0 + w - r:.1f} Q{x0 + w:.1f},{y:.1f} {x0 + w:.1f},{y + r:.1f} V{y + h - r:.1f} '
            f'Q{x0 + w:.1f},{y + h:.1f} {x0 + w - r:.1f},{y + h:.1f} H{x0:.1f} Z" fill="{color}"/>')


def legend(x, y, items):
    out = []
    for label, color in items:
        out.append(f'<rect x="{x}" y="{y - 10}" width="12" height="12" rx="3" fill="{color}"/>' + t(x + 18, y, label, 12.5, INK2))
        x += 26 + 7.2 * len(label)
    return "".join(out)


def svg(w, h, title, subtitle, body, desc):
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" font-family="{FONT}" '
            f'role="img" aria-label="{escape(desc)}"><title>{escape(title)}</title><desc>{escape(desc)}</desc>'
            f'<rect x="0.5" y="0.5" width="{w - 1}" height="{h - 1}" rx="10" fill="{SURFACE}" stroke="{BORDER}"/>'
            + t(24, 34, title, 17, INK, weight="600") + t(24, 56, subtitle, 12.5, INK2) + body + "</svg>")


def fig_gsm8k():
    W, H, base, top = 900, 376, 300, 104
    sc = (base - top) / 0.8
    b = [legend(24, 86, [("llama.cpp default", DEFAULT), ("with a fix", FIX)])]
    for v in (0, 0.2, 0.4, 0.6, 0.8):
        y = base - v * sc
        b.append(f'<line x1="56" x2="876" y1="{y:.1f}" y2="{y:.1f}" stroke="{GRID}"/>' + t(48, y + 4, f"{v:.1f}", 11, MUTED, "end"))
    x0, bw, gap = 70, 34, 14                       # panel 1: ten identical passes
    for i, v in enumerate(GSM8K_DEFAULT_PASSES):
        x = x0 + i * (bw + gap)
        b.append(vbar(x, base, bw, v * sc, DEFAULT) + t(x + bw / 2, base - v * sc - 6, f"{v:.2f}", 11, INK2, "middle")
                 + t(x + bw / 2, base + 16, str(i + 1), 11, MUTED, "middle"))
    xe = x0 + 10 * (bw + gap) - gap
    y = base - GSM8K_FIXB * sc
    b.append(f'<line x1="{x0}" x2="{xe}" y1="{y:.1f}" y2="{y:.1f}" stroke="{FIX}" stroke-width="2.5"/>'
             + t(x0, y - 8, "Fix B (3 HVX threads): 0.72 on every pass", 12, INK, weight="600"))
    b.append(t((x0 + xe) / 2, base + 34, "ten identical passes, same 100 questions (run M9-41)", 11.5, INK2, "middle"))
    px = 610                                       # panel 2: Fix A, separate run
    b.append(f'<line x1="{px - 22}" x2="{px - 22}" y1="{top - 10}" y2="{base + 40}" stroke="{BORDER}"/>')
    for i, (lab, v, c) in enumerate(GSM8K_S149):
        x = px + i * 64 + (14 if i >= 2 else 0)
        b.append(vbar(x, base, 40, v * sc, c) + t(x + 20, base - v * sc - 6, f"{v:.2f}", 11, INK2, "middle")
                 + t(x + 20, base + 16, lab, 11, MUTED, "middle"))
    b.append(t(px + 135, base + 34, "Fix A, two passes each (run M9-S149)", 11.5, INK2, "middle")
             + t(px + 135, base + 50, "the 0.44 pass hit a burst of @ garbage", 11, MUTED, "middle"))
    return svg(W, H, "Same questions, same model, same settings: GSM8K accuracy",
               "Llama 3.2 3B (4-bit) on the NPU of a Snapdragon 8 Elite, greedy decoding. The default swings; with a fix it repeats.", "".join(b),
               "GSM8K accuracy of ten identical default passes ranges 0.13 to 0.63; with Fix B it is 0.72 every pass. In a separate run "
               "the default scored 0.44 and 0.68 and Fix A 0.70 on both passes.")


def hchart(rows, title, subtitle, desc, xmax, ticks, fmt, label_w=250, fix_label="with the remedy"):
    W = 900
    H = 112 + len(rows) * 62 + 30
    x0, x1 = 24 + label_w, 860
    sc = (x1 - x0) / xmax
    b = [legend(24, 86, [("unprotected default", DEFAULT), (fix_label, FIX)])]
    ybot = 104 + len(rows) * 62
    for v in ticks:
        x = x0 + v * sc
        b.append(f'<line x1="{x:.1f}" x2="{x:.1f}" y1="100" y2="{ybot:.1f}" stroke="{GRID}"/>' + t(x, ybot + 16, fmt(v), 11, MUTED, "middle"))
    for i, (lab, d, dn, f, fn) in enumerate(rows):
        y = 108 + i * 62
        b.append(t(24, y + 15, lab, 12.5, INK, weight="600"))
        dv, fv = d / dn, f / fn
        bw = (dv if xmax == 1 else d) * sc
        lab_d = f"{d:,} of {dn:,}" + (f" ({dv:.1%})" if xmax == 1 else "")
        inside = x0 + bw + 8 + 7 * len(lab_d) > W - 12            # no room right of the bar: label inside its end, dark ink
        b.append(hbar(x0, y, bw, 18, DEFAULT)
                 + (t(x0 + bw - 8, y + 14, lab_d, 11.5, INK, "end", "600") if inside else t(x0 + bw + 6, y + 14, lab_d, 11.5, INK2)))
        b.append(f'<circle cx="{x0 + 3}" cy="{y + 33}" r="4" fill="{FIX}"/>' + t(x0 + 12, y + 37, f"{f:,} of {fn:,}", 11.5, INK2))
    b.append(f'<line x1="{x0}" x2="{x0}" y1="100" y2="{ybot:.1f}" stroke="{MUTED}"/>')
    return svg(W, H, title, subtitle, "".join(b), desc)


def fig_hot():
    rows = [(lab, d, 596, 0, 596) for lab, d in HOT_596]
    return hchart(rows, "Fix A under the worst case we found: a hot chip, calls back to back",
                  "Calls that changed, of 596 per arm (orange: default; blue: the same arm with Fix A).",
                  "With Fix A no call changed in any of the four arms; at the default 427 to 571 of 596 changed.",
                  600, [0, 100, 200, 300, 400, 500, 600], lambda v: f"{v}", fix_label="with Fix A")


def fig_overlap():
    return hchart(OVERLAP, "One remedy for every runtime: run the NPU work one at a time",
                  "Share of calls that changed when two clients or processes overlapped (orange) and when they ran one at a time (blue).",
                  "Overlap changed 1.8 % of llama.cpp replies, 98.6 % of Genie calls and 9.5 % of LiteRT calls; one at a time, none.",
                  1, [0, 0.25, 0.5, 0.75, 1], lambda v: f"{v:.0%}", label_w=270)


def fig_agent():
    W, H, base, top = 900, 330, 270, 110
    b = [legend(24, 86, [("unprotected default", DEFAULT), ("with Fix A", FIX)])]
    d, f, n = AGENT_TICKS                          # panel 1
    sc = (base - top) / 100
    for v in (0, 25, 50, 75, 100):
        y = base - v * sc
        b.append(f'<line x1="70" x2="390" y1="{y:.1f}" y2="{y:.1f}" stroke="{GRID}"/>' + t(62, y + 4, str(v), 11, MUTED, "end"))
    b.append(vbar(130, base, 70, d * sc, DEFAULT) + t(165, base - d * sc - 6, f"{d} ticks", 11.5, INK2, "middle")
             + vbar(260, base, 70, max(f * sc, 0), FIX) + t(295, base - 6, f"{f} ticks", 11.5, INK2, "middle")
             + t(165, base + 16, "default", 11, MUTED, "middle") + t(295, base + 16, "Fix A", 11, MUTED, "middle")
             + t(230, base + 38, f"monitoring agent: steps that differ between two identical runs (of {n:,})", 11, INK2, "middle"))
    px = 500                                       # panel 2
    b.append(f'<line x1="{px - 40}" x2="{px - 40}" y1="{top - 10}" y2="{base + 44}" stroke="{BORDER}"/>')
    sc2 = (base - top) / 20
    for v in (0, 5, 10, 15, 20):
        y = base - v * sc2
        b.append(f'<line x1="{px}" x2="876" y1="{y:.1f}" y2="{y:.1f}" stroke="{GRID}"/>' + t(px - 8, y + 4, str(v), 11, MUTED, "end"))
    for i, (chip, dv, fv) in enumerate(ALFWORLD):
        x = px + 40 + i * 180
        b.append(vbar(x, base, 54, dv * sc2, DEFAULT) + t(x + 27, base - dv * sc2 - 6, f"{dv} of 20", 11.5, INK2, "middle")
                 + vbar(x + 62, base, 54, fv * sc2, FIX) + t(x + 89, base - 6, f"{fv} of 20", 11.5, INK2, "middle")
                 + t(x + 58, base + 16, chip, 11, MUTED, "middle"))
    b.append(t(688, base + 38, "ALFWorld: games that took a different path when replayed", 11, INK2, "middle"))
    return svg(W, H, "Agents: the same task, run twice, takes a different path",
               "Llama 3.2 3B on the NPU (llama.cpp). With Fix A both agents repeat exactly.", "".join(b),
               "Monitoring agent: 86 of 3,560 steps differ at the default, 0 with Fix A. ALFWorld: 15 and 19 of 20 games take a "
               "different path at the default, 0 with Fix A.")


if __name__ == "__main__":
    for name, fn in [("gsm8k", fig_gsm8k), ("hot", fig_hot), ("overlap", fig_overlap), ("agent", fig_agent)]:
        with open(os.path.join(OUT, f"{name}.svg"), "w") as fh:
            fh.write(fn())
        print("wrote", f"docs/figures/{name}.svg")
