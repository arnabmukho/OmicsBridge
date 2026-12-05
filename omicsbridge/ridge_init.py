"""Initialise the reduced-rank linear skip path from closed-form ridge regression (train split only).

For each target modality t, ridge is fit from the concatenation of the other three modalities
(the Tier-1 3->1 setting) in dual form: W = Xc^T (Xc Xc^T + alpha I)^-1 Yc  (D_in x D_t, rank <= n).
W is factorised exactly through a thin QR of Xc^T and a truncated SVD to the skip rank r, split
into per-source row blocks, and written into skip[s2t] = Linear(D_s, r) -> Linear(r, D_t).
The deep model therefore starts at (rank-r) ridge predictions and learns non-linear corrections.
CNV targets use centred one-hot classes (5 logits per gene), GEN uses the centred 0/1 matrix.
"""
import torch

from .model import MODS


@torch.no_grad()
def ridge_init_skip(model, D, alpha=1e3, scale=1.0):
    tr = D.idx["train"]
    for t in MODS:
        srcs = [s for s in MODS if s != t]
        X = torch.cat([D.x[s][tr] for s in srcs], 1).double()
        Xc = X - X.mean(0)
        if t == "CNV":
            Y = torch.nn.functional.one_hot(D.cnv_class[tr], 5).double().reshape(len(tr), -1)
        else:
            Y = D.x[t][tr].double()
        Yc = Y - Y.mean(0)
        M = torch.linalg.solve(Xc @ Xc.T + alpha * torch.eye(len(tr), device=X.device, dtype=X.dtype), Yc)  # n x D_t
        Q, R = torch.linalg.qr(Xc.T)                     # Xc^T = Q R ; W = Q (R M)
        U, S, Vh = torch.linalg.svd(R @ M, full_matrices=False)
        r = model.skip_rank
        U, S, Vh = U[:, :r], S[:r], Vh[:r]
        A = (Q @ U) * S.sqrt()                           # D_in x r
        Bm = S.sqrt()[:, None] * Vh                      # r x D_t
        off = 0
        for s in srcs:
            ds = D.dims[s]
            # the summed per-source maps reproduce W restricted to each source's rows (shared output factor)
            model.skip[f"{s}2{t}"][0].weight.copy_((A[off:off + ds].T * scale).float())
            model.skip[f"{s}2{t}"][1].weight.copy_(Bm.T.float())
            off += ds
