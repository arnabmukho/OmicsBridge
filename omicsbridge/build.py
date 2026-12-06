"""Build a model from a run config (shared by training and prediction)."""
from .model import OmicsBridge
from .mae import OmicsBridgeMAE


def build_model(c, dims):
    base = _base(c, dims)
    if c.get("cis"):
        from .cis import CisBridge
        return CisBridge(base, dims)
    return base


def _base(c, dims):
    if c.get("arch", "transformer") == "mae":
        return OmicsBridgeMAE(dims, c["latent"], c["hidden"], c["p_drop"], c["p_in"], c.get("skip_rank", 0),
                              c["beta"], c["align_w"], dec_hidden=c.get("dec_hidden"))
    return OmicsBridge(dims, c["d"], c["K"], c["layers"], c["heads"], c["p_drop"], c["p_in"], c["head_hidden"],
                       c.get("p_head"), c.get("skip_rank", 0))
