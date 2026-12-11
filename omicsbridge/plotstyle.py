"""Shared matplotlib style for the benchmark figures (steps 21-24).

Colours: the reference categorical palette (fixed slot order, never cycled; one colour per model family),
recessive grey axes/grid, text in ink colours only. Models beyond eight share a colour within a family and are
told apart by marker shape and direct labels.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

INK, INK2, GRID = "#191919", "#666666", "#e5e5e5"
SLOTS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
SEQ = "Blues"          # sequential (magnitude)
DIV = "RdBu_r"         # diverging (delta vs a reference; grey-white midpoint)

plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": INK2,
                     "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
                     "axes.titlesize": 9, "axes.titleweight": "bold", "figure.dpi": 100, "savefig.dpi": 200,
                     "savefig.bbox": "tight", "legend.frameon": False})

# one entry per benchmarked model: key -> (label, colour, marker, family)
MODELS = {
    "omicsbridge":   ("OmicsBridge",                SLOTS[0], "o", "OmicsBridge"),
    "tmonet":        ("TMO-Net",                    SLOTS[4], "D", "Multi-omics DL"),
    "gnn":           ("GNN (patient graph)",        SLOTS[5], "h", "Multi-omics DL"),
    "vae":           ("VAE",                        SLOTS[6], "v", "Deep learning"),
    "vanilla_ae":    ("Autoencoder",                SLOTS[3], "^", "Deep learning"),
    "dae":           ("Denoising AE",               SLOTS[3], "<", "Deep learning"),
    "mlp":           ("MLP",                        SLOTS[3], ">", "Deep learning"),
    "ridge":         ("Ridge",                      SLOTS[1], "s", "Classical ML"),
    "pls":           ("PLS regression",             SLOTS[1], "P", "Classical ML"),
    "rf":            ("Random forest",              SLOTS[1], "X", "Classical ML"),
    "knn":           ("kNN",                        SLOTS[2], "p", "Classical ML"),
    "mean":          ("Cohort mean (floor)",        INK2,     "x", "Floor"),
}
ORDER = list(MODELS)


def label(k):
    return MODELS.get(k, (k,))[0]


def style_ax(ax, axis="x"):
    ax.grid(axis=axis, color=GRID, lw=0.6); ax.set_axisbelow(True)
    return ax
