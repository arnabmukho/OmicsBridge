"""Step 28: does sharing weights across genes actually buy sample efficiency at n = 340?

A design check for omicsbridge/gene_token.py, on synthetic data, so the answer does not depend on
any TCGA result. Expression is generated from each gene's OWN copy number and methylation plus a
weak shared factor, and **every gene is given its own cis coefficients**, so a weight-shared model
cannot win by learning one global rule: gene identity has to come from the embedding table.

Three numbers are printed on the same held-out patients:
  ridge              - the model to beat, tuned on a held-out slice of train. It fits 2 x n_genes
                       weights per target gene from 340 patients, which is the regime the real
                       cohort is in.
  per-gene cis oracle - the true 2-feature cis model fitted per gene on the training patients.
                       This is the ceiling any method could reach here.
  gene-token          - omicsbridge.gene_token.GeneTokenBridge.

Caveat: the generating process is deliberately simple, so the ridge-to-oracle gap is much wider
here than on real omics, where ridge also exploits genuine trans correlation. The point of the
check is narrow: whether shared weights can still fit gene-SPECIFIC relations from 340 patients.

Runs on CPU in ~6 minutes. Usage: python -I scripts/28_genetoken_sanity.py
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch, numpy as np, time
from omicsbridge.gene_token import GeneTokenBridge
torch.manual_seed(0); rng=np.random.default_rng(0)
NG=1500; NP=434
allg=[f"G{i}" for i in range(NG)]
cols={"GEN":allg[:200],"CNV":allg,"EXPR":allg,"METH":allg+allg}
dims={"GEN":200,"CNV":NG,"METH":2*NG,"EXPR":NG}
cnv=rng.normal(0,1,(NP,NG)); meth=rng.normal(0,1,(NP,NG))
fac=rng.normal(0,1,(NP,3)); load=rng.normal(0,1,(3,NG))
# HONEST VERSION: every gene has its OWN cis coefficients (shared weights cannot exploit one global rule)
a=rng.normal(0.55,0.45,(1,NG)); b=rng.normal(-0.35,0.45,(1,NG))
expr=a*cnv+b*meth+0.30*(fac@load)+rng.normal(0,0.55,(NP,NG))
T=lambda z: torch.tensor(z,dtype=torch.float32)
x={"GEN":T(rng.normal(0,1,(NP,200))),"CNV":T(cnv),"METH":T(np.concatenate([meth,meth],1)),"EXPR":T(expr)}
tr=slice(0,340); te=slice(340,NP)
roles=torch.tensor([[0,0,0,1]])
def pg(p,o):
    u=p-p.mean(0);v=o-o.mean(0);d=np.sqrt((u*u).sum(0)*(v*v).sum(0))
    return float(np.nanmedian(np.where(d>0,(u*v).sum(0)/d,np.nan)))
from sklearn.linear_model import Ridge
Xtr=np.concatenate([cnv[tr],meth[tr]],1); Xte=np.concatenate([cnv[te],meth[te]],1)
best=(-9,None)
for al in [10,100,1000,1e4,1e5]:
    r=Ridge(alpha=al).fit(Xtr[:280],expr[tr][:280]); s=pg(r.predict(Xtr[280:]),expr[tr][280:])
    if s>best[0]: best=(s,al)
rg=Ridge(alpha=best[1]).fit(Xtr,expr[tr]); rs=pg(rg.predict(Xte),expr[te])
print(f"ridge (alpha={best[1]:g})   per-gene r = {rs:.4f}",flush=True)
# oracle: the true per-gene cis model, fitted per gene on train (2 features each) = achievable ceiling
P=np.zeros((94,NG))
for g in range(NG):
    A=np.c_[cnv[tr,g],meth[tr,g],np.ones(340)]
    w=np.linalg.lstsq(A,expr[tr,g],rcond=None)[0]
    P[:,g]=np.c_[cnv[te,g],meth[te,g],np.ones(94)]@w
print(f"per-gene cis oracle   per-gene r = {pg(P,expr[te]):.4f}",flush=True)
m=GeneTokenBridge(dims,cols,NG,d=96,latents=32,layers=2,gene_sample=512,chunk=1500)
print(f"gene-token params {sum(p.numel() for p in m.parameters())/1e6:.2f} M",flush=True)
opt=torch.optim.AdamW(m.parameters(),lr=3e-3,weight_decay=1e-2)
t0=time.time(); col=m.fp_EXPR.clone()
for ep in range(40):
    m.train(); perm=torch.randperm(340)
    for s in range(0,340,32):
        i=perm[s:s+32]; xb={k:v[:340][i] for k,v in x.items()}
        gsel=torch.randperm(m.n_genes)[:512]
        out=m(xb,roles.expand(len(i),-1),gsel=gsel)
        inv=torch.full((m.n_genes,),-1,dtype=torch.long); inv[gsel]=1
        keep=inv[m.gp_EXPR]>=0; c=col[keep]
        loss=torch.nn.functional.mse_loss(out["EXPR"][:,c],xb["EXPR"][:,c])
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(),1.0); opt.step()
    if ep%10==9:
        m.eval()
        with torch.no_grad(): p=m({k:v[te] for k,v in x.items()},roles.expand(94,-1))["EXPR"].numpy()
        print(f"  epoch {ep+1:3d} per-gene r = {pg(p,expr[te]):.4f}  ({time.time()-t0:.0f}s)",flush=True)
