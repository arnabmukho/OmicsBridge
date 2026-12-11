"""OmicsBridge architecture diagram, drawn once and written twice:
  docs/architecture.pptx    native, editable PowerPoint shapes (python-pptx)
  figures/architecture.png  the same shapes rendered with matplotlib (used by the README)
Both renderers read the single SHAPES / LINKS specification below (positions in inches, top-left origin).

usage: python -I scripts/architecture_figure.py
"""
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
W, H = 14.2, 6.6                                   # slide size, inches

# Office-style palette
OMICS = {"GEN": "#C0504D", "CNV": "#F79646", "METH": "#8064A2", "EXPR": "#4BACC6"}
TF_C, VAE_C, RC_C, BLEND_C = "#4472C4", "#2E9E8F", "#ED7D31", "#1F3864"
GREY, DARK, LIGHT, WHITE = "#7F7F7F", "#262626", "#F2F2F2", "#FFFFFF"


def S(kind, x, y, w, h, lines, fill=WHITE, line=None, tc=WHITE, dash=False, align="center", lw=1.0):
    """One shape. lines = [(text, bold, size_pt), ...]."""
    return dict(kind=kind, x=x, y=y, w=w, h=h, lines=lines, fill=fill, line=line, tc=tc, dash=dash, align=align, lw=lw)


def T(x, y, w, h, lines, tc=DARK, align="left"):
    return S("text", x, y, w, h, lines, fill=None, tc=tc, align=align)


SHAPES = [
    # column headings
    T(0.35, 0.25, 2.3, 0.35, [("Input omics", True, 13)]),
    T(2.85, 0.25, 2.0, 0.35, [("Preprocessing", True, 13)]),
    T(10.75, 0.25, 1.6, 0.35, [("Blend", True, 13)], align="center"),
    T(12.35, 0.25, 1.5, 0.35, [("Output", True, 13)], align="center"),
    # input omics (cylinders)
    *[S("can", 0.45, 0.85 + i * 1.12, 1.85, 0.95, [(m, True, 12), (sub, False, 9)], fill=OMICS[m])
      for i, (m, sub) in enumerate([("GEN", "somatic mutations"), ("CNV", "copy-number state"),
                                    ("METH", "promoter + body β"), ("EXPR", "expression, TPM")])],
    T(0.3, 5.35, 2.2, 0.6, [("any subset can be the input;", False, 9), ("the rest are predicted", False, 9)], tc=GREY, align="center"),
    # model space
    S("rrect", 2.85, 1.3, 1.95, 3.2, [("Model space", True, 12), ("", False, 5),
                                       ("log2 TPM and M-values,", False, 9), ("z-scored on the", False, 9), ("training cohort", False, 9),
                                       ("", False, 5), ("5,000 genes per block", False, 9), ("371 mutated genes", False, 9),
                                       ("", False, 5), ("+ per-gene cis channels", False, 9)],
      fill=LIGHT, line=GREY, tc=DARK),
    S("rarrow", 4.9, 2.6, 0.5, 0.6, [], fill="#A6A6A6"),
    # network ensemble container
    S("rrect", 5.5, 0.7, 4.75, 4.25, [], fill=WHITE, line=GREY, dash=True, lw=1.25),
    T(5.65, 0.78, 4.5, 0.35, [("Network ensemble: 10 networks, outputs averaged", True, 10.5)]),
    T(5.65, 1.17, 4.5, 0.3, [("Task-conditioned transformer  ×5 seeds", True, 9.5)], tc=TF_C),
    S("pentagon", 5.65, 1.48, 1.55, 0.78, [("Tokens", True, 9.5), ("4 omics × 8, d = 64", False, 8)], fill=TF_C),
    S("chevron", 7.1, 1.48, 1.6, 0.78, [("Transformer", True, 9.5), ("2 layers, 8 heads", False, 8)], fill="#2F5597"),
    S("chevron", 8.6, 1.48, 1.55, 0.78, [("Omics heads", True, 9.5), ("target queries", False, 8)], fill="#203864"),
    T(5.65, 2.42, 4.5, 0.3, [("Multi-omics VAE  ×5 seeds", True, 9.5)], tc=VAE_C),
    S("pentagon", 5.65, 2.73, 1.55, 0.78, [("VAE encoders", True, 9.5), ("one per omics", False, 8)], fill=VAE_C),
    S("chevron", 7.1, 2.73, 1.6, 0.78, [("Product of", True, 9.5), ("experts, latent 128", False, 8)], fill="#217A6E"),
    S("chevron", 8.6, 2.73, 1.55, 0.78, [("Decoders", True, 9.5), ("one per omics", False, 8)], fill="#16544C"),
    T(5.65, 3.67, 4.5, 0.3, [("In every network", True, 9.5)], tc=GREY),
    S("rrect", 5.65, 3.98, 2.2, 0.75, [("Ridge-initialised", True, 9), ("linear skip (rank 128)", False, 8.5)], fill=WHITE, line=TF_C, tc=DARK, lw=1.5),
    S("rrect", 7.95, 3.98, 2.2, 0.75, [("Per-gene cis heads", True, 9), ("same gene, other omics", False, 8.5)], fill=WHITE, line=VAE_C, tc=DARK, lw=1.5),
    # RidgeCis
    S("rrect", 5.5, 5.25, 4.75, 0.8, [("RidgeCis", True, 11), ("closed-form ridge + per-gene cis correction", False, 9)], fill=RC_C),
    # blend
    S("rarrow", 10.32, 2.6, 0.45, 0.6, [], fill="#A6A6A6"),
    S("oval", 10.85, 2.25, 1.3, 1.3, [("Blend", True, 12)], fill=BLEND_C),
    T(10.6, 1.0, 1.8, 1.15, [("w · RidgeCis", False, 9), ("+ (1 − w) · networks", False, 9), ("", False, 4),
                             ("w per tier and target,", False, 8), ("chosen on validation", False, 8)], tc=DARK, align="center"),
    S("rarrow", 12.2, 2.6, 0.4, 0.6, [], fill="#A6A6A6"),
    # outputs
    S("document", 12.65, 1.75, 1.25, 2.3, [("Native", True, 10), ("outputs", True, 10), ("", False, 5), ("TPM", False, 9),
                                            ("β values", False, 9), ("CNV state", False, 9), ("mutation call", False, 9)],
      fill=LIGHT, line=GREY, tc=DARK),
    T(0.3, 6.18, 13.4, 0.35, [("One model serves all 50 input → output combinations of the four omics "
                               "(14 Tier-1 tasks use all four; 36 Tier-2 tasks leave one or two out).", False, 9.5)], tc=GREY, align="center"),
]
# elbow connectors with an arrowhead at the end: list of points (inches)
LINKS = [
    *[[(2.3, 1.32 + i * 1.12), (2.58, 1.32 + i * 1.12), (2.58, 2.9), (2.85, 2.9)] for i in range(4)],
    [(3.83, 4.5), (3.83, 5.65), (5.5, 5.65)],
    [(10.25, 5.65), (11.5, 5.65), (11.5, 3.55)],
]


# ----------------------------------------------------------------------------------------------- PowerPoint
def to_pptx(path):
    from pptx import Presentation
    from pptx.util import Inches, Pt
    from pptx.dml.color import RGBColor
    from pptx.enum.shapes import MSO_SHAPE, MSO_CONNECTOR
    from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
    from pptx.enum.dml import MSO_LINE
    from pptx.oxml.ns import qn
    from lxml import etree
    rgb = lambda h: RGBColor.from_string(h.lstrip("#"))  # noqa: E731
    kinds = {"rrect": MSO_SHAPE.ROUNDED_RECTANGLE, "can": MSO_SHAPE.CAN, "chevron": MSO_SHAPE.CHEVRON,
             "pentagon": MSO_SHAPE.PENTAGON, "rarrow": MSO_SHAPE.RIGHT_ARROW, "oval": MSO_SHAPE.OVAL,
             "document": MSO_SHAPE.FLOWCHART_DOCUMENT}
    prs = Presentation(); prs.slide_width, prs.slide_height = Inches(W), Inches(H)
    sl = prs.slides.add_slide(prs.slide_layouts[6])
    for s in SHAPES:
        if s["kind"] == "text":
            sh = sl.shapes.add_textbox(Inches(s["x"]), Inches(s["y"]), Inches(s["w"]), Inches(s["h"]))
        else:
            sh = sl.shapes.add_shape(kinds[s["kind"]], Inches(s["x"]), Inches(s["y"]), Inches(s["w"]), Inches(s["h"]))
            if s["kind"] == "rrect":
                sh.adjustments[0] = 0.08
            sh.fill.solid(); sh.fill.fore_color.rgb = rgb(s["fill"])
            if s["line"]:
                sh.line.color.rgb = rgb(s["line"]); sh.line.width = Pt(s["lw"])
                if s["dash"]: sh.line.dash_style = MSO_LINE.DASH
            else:
                sh.line.fill.background()
            sh.shadow.inherit = False
        tf = sh.text_frame; tf.word_wrap = True; tf.vertical_anchor = MSO_ANCHOR.MIDDLE
        tf.margin_left = tf.margin_right = Inches(0.05); tf.margin_top = tf.margin_bottom = Inches(0.02)
        for i, (txt, bold, size) in enumerate(s["lines"]):
            p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
            p.alignment = PP_ALIGN.CENTER if s["align"] == "center" else PP_ALIGN.LEFT
            r = p.add_run(); r.text = txt; r.font.size = Pt(size); r.font.bold = bold; r.font.name = "Calibri"
            r.font.color.rgb = rgb(s["tc"])
    for pts in LINKS:   # an elbow connector per pair of consecutive points is not editable as one path,
        for (x0, y0), (x1, y1) in zip(pts[:-1], pts[1:]):   # so each leg is a straight connector
            c = sl.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x0), Inches(y0), Inches(x1), Inches(y1))
            c.line.color.rgb = rgb(GREY); c.line.width = Pt(1.5)
            if (x1, y1) == pts[-1]:
                etree.SubElement(c.line._get_or_add_ln(), qn("a:tailEnd"), {"type": "triangle", "w": "med", "len": "med"})
    prs.save(path)


# ----------------------------------------------------------------------------------------------- matplotlib
def _outline(kind, x, y, w, h):
    """Polygon (inches, y down) approximating each PowerPoint preset shape."""
    if kind == "rarrow":
        t, hw = h * 0.25, w * 0.45
        return [(x, y + t), (x + w - hw, y + t), (x + w - hw, y), (x + w, y + h / 2), (x + w - hw, y + h), (x + w - hw, y + h - t), (x, y + h - t)]
    if kind == "pentagon":
        a = h * 0.5
        return [(x, y), (x + w - a, y), (x + w, y + h / 2), (x + w - a, y + h), (x, y + h)]
    if kind == "chevron":
        a = h * 0.5
        return [(x, y), (x + w - a, y), (x + w, y + h / 2), (x + w - a, y + h), (x, y + h), (x + a, y + h / 2)]
    if kind == "document":
        xs = np.linspace(x + w, x, 60); ys = y + h * 0.9 + h * 0.07 * np.sin((xs - x) / w * 2 * np.pi)
        return [(x, y), (x + w, y)] + list(zip(xs, ys))
    raise ValueError(kind)


def to_png(path, dpi=220):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch, Polygon, Ellipse, Rectangle
    fig = plt.figure(figsize=(W, H)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(H, 0); ax.axis("off")
    sh_off, sh_col = 0.035, (0, 0, 0, 0.18)

    def add(patch_fn, s, shadow=True):
        if shadow:
            ax.add_patch(patch_fn(sh_off, dict(fc=sh_col, ec="none")))
        st = dict(fc=s["fill"], ec=s["line"] or "none", lw=s["lw"] * 1.0, ls=(0, (5, 3)) if s["dash"] else "-")
        ax.add_patch(patch_fn(0, st))

    for s in SHAPES:
        k, x, y, w, h = s["kind"], s["x"], s["y"], s["w"], s["h"]
        if k == "rrect":
            r = min(w, h) * 0.08
            add(lambda o, st: FancyBboxPatch((x + r + o, y + r + o), w - 2 * r, h - 2 * r, boxstyle=f"round,pad={r},rounding_size={r}", **st), s, shadow=not s["dash"])
        elif k == "oval":
            add(lambda o, st: Ellipse((x + w / 2 + o, y + h / 2 + o), w, h, **st), s)
        elif k == "can":
            e = h * 0.22
            ax.add_patch(Ellipse((x + w / 2 + sh_off, y + h - e / 2 + sh_off), w, e, fc=sh_col, ec="none"))
            ax.add_patch(Ellipse((x + w / 2, y + h - e / 2), w, e, fc=s["fill"], ec="none"))
            ax.add_patch(Rectangle((x, y + e / 2), w, h - e, fc=s["fill"], ec="none"))
            top = matplotlib.colors.to_rgb(s["fill"]); top = tuple(c + (1 - c) * 0.35 for c in top)
            ax.add_patch(Ellipse((x + w / 2, y + e / 2), w, e, fc=top, ec=s["fill"], lw=1))
            y, h = y + e, h - e                                  # centre the text on the body
        elif k in ("rarrow", "pentagon", "chevron", "document"):
            pts = _outline(k, x, y, w, h)
            add(lambda o, st: Polygon([(a + o, b + o) for a, b in pts], closed=True, joinstyle="round", **st), s, shadow=k != "rarrow")
            if k == "document":
                h = h * 0.88
        if s["lines"]:
            n = len(s["lines"]); hts = [sz / 72 * 1.25 for _, _, sz in s["lines"]]
            yy = y + h / 2 - sum(hts) / 2
            for (txt, bold, sz), ht in zip(s["lines"], hts):
                xx = x + w / 2 if s["align"] == "center" else x + 0.05
                if k in ("chevron",):
                    xx += h * 0.12
                ax.text(xx, yy + ht / 2, txt, ha=s["align"], va="center", fontsize=sz, fontweight="bold" if bold else "normal",
                        color=s["tc"], family="DejaVu Sans")
                yy += ht
    for pts in LINKS:
        xs, ys = zip(*pts)
        ax.plot(xs[:-1] + (xs[-1],), ys, color=GREY, lw=1.5, solid_joinstyle="miter", zorder=1)
        ax.annotate("", xy=pts[-1], xytext=pts[-2], arrowprops=dict(arrowstyle="-|>,head_length=0.5,head_width=0.25", color=GREY, lw=1.5,
                                                                    shrinkA=0, shrinkB=0), zorder=2)
    fig.savefig(path, dpi=dpi, facecolor="white"); plt.close(fig)


if __name__ == "__main__":
    import matplotlib  # noqa: F401  (to_png imports it lazily)
    (ROOT / "docs").mkdir(exist_ok=True)
    to_pptx(ROOT / "docs/architecture.pptx"); to_png(ROOT / "figures/architecture.png"); print("ok")
