"""Pseudobulk sources for CellGemma from the LAL-D liver cohort (input/LALD/liver_all.h5ad: raw counts, 137,761 nuclei,
3 LAL-D donors + 17 controls). Sums raw counts per (group, dataset, celltype_major) and per (donor, celltype_major),
normalises to 1e4 and log1p -> output/cellgemma/pseudobulk_log1p.csv (genes x pseudobulks) + pseudobulk_meta.csv.
Run in the scFM env (anndata/scanpy): source scfm_env.sh && python scripts/15_cellgemma_prepare_sources.py"""
import os, numpy as np, pandas as pd, anndata as ad, scipy.sparse as sp
ROOT = "/home/NASER/scFM"; OUT = f"{ROOT}/output/cellgemma"; os.makedirs(OUT, exist_ok=True)
if os.path.exists(f"{OUT}/pseudobulk_log1p.csv"):
    print("cached:", f"{OUT}/pseudobulk_log1p.csv"); raise SystemExit
a = ad.read_h5ad(f"{ROOT}/input/LALD/liver_all.h5ad")
print(a.shape, a.obs.group.value_counts().to_dict())
X = sp.csr_matrix(a.X); genes = a.var["gene_name"].astype(str).values if "gene_name" in a.var else a.var_names.values
keys = {"group_ct": a.obs.group.astype(str) + "|" + a.obs.dataset.astype(str) + "|" + a.obs.celltype_major.astype(str),
        "donor_ct": a.obs.group.astype(str) + "|" + a.obs.donor.astype(str) + "|" + a.obs.celltype_major.astype(str),
        "group_all": a.obs.group.astype(str) + "|" + a.obs.dataset.astype(str) + "|Whole_liver",
        "donor_all": a.obs.group.astype(str) + "|" + a.obs.donor.astype(str) + "|Whole_liver"}
cols, meta = {}, []
for level, k in keys.items():
    for name, idx in k.groupby(k.values).indices.items():
        if len(idx) < 20: continue
        s = np.asarray(X[idx].sum(0)).ravel(); cols[f"{level}:{name}"] = np.log1p(s / max(s.sum(), 1) * 1e4)
        g, d, ct = name.split("|"); meta.append(dict(column=f"{level}:{name}", level=level, group=g, dataset_or_donor=d, celltype=ct, n_nuclei=len(idx), total_counts=float(s.sum())))
df = pd.DataFrame(cols, index=genes); df = df.groupby(level=0).max()   # duplicate symbols -> max
df.to_csv(f"{OUT}/pseudobulk_log1p.csv"); pd.DataFrame(meta).to_csv(f"{OUT}/pseudobulk_meta.csv", index=False)
print(df.shape, "->", OUT); print(pd.DataFrame(meta).groupby(["level", "group"]).size())
