# Gene-tokenised architecture: negative result

`omicsbridge/gene_token.py` tokenises the input by **gene** instead of by modality and shares every
weight across genes, so the effective sample size becomes patients x genes rather than patients.
Gene identity enters only through an embedding table; genes exchange information through a small set
of Perceiver latents. The motivation was that cross-omics translation is fitted from 340 patients,
which is why shrunken linear models remain competitive with 45-90 M-parameter networks.

**It does not work on this task.** All numbers below are the median per-gene Pearson r of predicted
expression on the primary Tier-1 task (`GEN+CNV+METH->EXPR`), measured on the **same 60 validation
patients** after fitting on the same 340 training patients. The test split was not used.

| model | params | val EXPR per-gene r |
|---|---|---|
| Ridge, alpha = 1000 (chosen on validation) | - | **0.661** |
| Transformer, `06_train.py` defaults | 67.3 M | 0.596 |
| Gene-token, 64 latents, all genes per step | 3.08 M | 0.501 |
| Gene-token, 512 latents | 3.13 M | 0.489 |
| Gene-token, 256 latents | 3.08 M | 0.486 |
| Gene-token, 256 latents, d = 256 | 8.33 M | 0.475 |

Learning rate and the number of genes sampled per step were tuned first on validation
(6 configurations; lr 1e-3 and all genes per step were best). Training was not the limitation: the
curve plateaued by epoch 81 and gained nothing real through epoch 114.

## Why it fails

Widening the latent bottleneck 8x changes nothing, so the bottleneck is not the constraint. The
likely explanation is the inductive bias itself. Sharing weights across genes forces every gene to be
predicted by the same function of its own tokenised context, which encodes **cis** structure well but
cannot express the gene-specific **trans** combinations that ridge fits directly as 5000 free
coefficients per gene. Expression prediction here evidently depends on those trans combinations.

`scripts/28_genetoken_sanity.py` reports the opposite conclusion on synthetic data (0.736 against a
0.738 per-gene oracle, with ridge at 0.192). That simulation contains only cis signal - two causal
features per gene - which the architecture encodes structurally, so it validated the mechanism that
was built in rather than the one the real task needs. It is kept as a record of why the architecture
was tried; it should not be read as support for it.

## Status

The module is retained for reproducibility and is reachable with `06_train.py --arch genetoken`, but
it is not part of the released model and is not expected to be. Reproduce with:

    python -I scripts/06_train.py --arch genetoken --run gt_b --seed 0 --lr 0.001 --gene_sample 13933
