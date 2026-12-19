"""Build a model from a run config (shared by training and prediction)."""
from .model import OmicsBridge
from .mae import OmicsBridgeMAE


def build_model(c, dims):
    base = _base(c, dims)
    if c.get("cis"):
        from .cis import CisBridge
        return CisBridge(base, dims)
    return base


def _gene_axis():
    """Gene names per modality and the promoter/body split point, for the gene-tokenised model."""
    import json
    import numpy as np
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    cols = json.loads((root / "artifacts/transform_config.json").read_text())["columns"]
    with np.load(root / "data/processed/model_space.npz") as z:
        n_prom = z["METH_promoter"].shape[1]
    return cols, n_prom


def _base(c, dims):
    if c.get("arch") == "genetoken":
        from .gene_token import GeneTokenBridge
        cols, n_prom = _gene_axis()
        return GeneTokenBridge(dims, cols, n_prom, c.get("d", 128), c.get("latents", 64), c.get("layers", 3),
                               c.get("heads", 8), c.get("p_drop", 0.1), c.get("p_in", 0.2),
                               c.get("gene_sample", 2048), c.get("chunk", 4096))
    if c.get("arch", "transformer") == "mae":
        return OmicsBridgeMAE(dims, c["latent"], c["hidden"], c["p_drop"], c["p_in"], c.get("skip_rank", 0),
                              c["beta"], c["align_w"], dec_hidden=c.get("dec_hidden"))
    return OmicsBridge(dims, c["d"], c["K"], c["layers"], c["heads"], c["p_drop"], c["p_in"], c["head_hidden"],
                       c.get("p_head"), c.get("skip_rank", 0))
