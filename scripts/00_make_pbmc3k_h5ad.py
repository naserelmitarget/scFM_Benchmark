"""Build a clean PBMC3k AnnData with Ensembl IDs, counts, and marker-based coarse cell types.
Output: input/pbmc3k/pbmc3k.h5ad  (raw counts in .X, obs: n_counts, cell_type; var: ensembl_id, gene_name)
"""
import scanpy as sc, numpy as np, pandas as pd, os
ROOT = os.environ.get("SCFM_HOME", "/home/NASER/scFM")
ad = sc.read_10x_mtx(f"{ROOT}/input/pbmc3k/filtered_gene_bc_matrices/hg19", var_names="gene_symbols", cache=False)
ad.var_names_make_unique()
ad.var["ensembl_id"] = ad.var["gene_ids"].values
ad.var["gene_name"] = ad.var_names.values
sc.pp.filter_cells(ad, min_genes=200); sc.pp.filter_genes(ad, min_cells=3)
ad.var["mt"] = ad.var_names.str.startswith("MT-")
sc.pp.calculate_qc_metrics(ad, qc_vars=["mt"], inplace=True)
ad = ad[(ad.obs.n_genes_by_counts < 2500) & (ad.obs.pct_counts_mt < 5)].copy()
ad.layers["counts"] = ad.X.copy()
ad.obs["n_counts"] = np.asarray(ad.X.sum(1)).ravel()
# standard clustering for a marker-based coarse annotation (ground truth for the FM tests)
sc.pp.normalize_total(ad, target_sum=1e4); sc.pp.log1p(ad)
sc.pp.highly_variable_genes(ad, n_top_genes=2000); sc.tl.pca(ad, n_comps=40, mask_var="highly_variable")
sc.pp.neighbors(ad, n_pcs=40); sc.tl.leiden(ad, resolution=0.8, key_added="leiden", flavor="igraph", n_iterations=2)
markers = {"CD4 T":["IL7R","CCR7","CD3E"],"CD8 T":["CD8A","CD8B","CD3E"],"NK":["GNLY","NKG7","KLRD1"],
           "B":["MS4A1","CD79A","CD79B"],"CD14 Mono":["CD14","LYZ","S100A8"],"FCGR3A Mono":["FCGR3A","MS4A7"],
           "DC":["FCER1A","CST3","CLEC10A"],"Platelet":["PPBP","PF4"]}
score = pd.DataFrame({k: np.asarray(ad[:, [g for g in v if g in ad.var_names]].X.mean(1)).ravel() for k,v in markers.items()}, index=ad.obs_names)
cl_score = score.groupby(ad.obs["leiden"].values).mean()
ad.obs["cell_type"] = ad.obs["leiden"].map(cl_score.idxmax(axis=1)).astype(str)
ad.X = ad.layers["counts"].copy()   # back to raw counts for the FMs
del ad.layers["counts"]
print(ad); print(ad.obs["cell_type"].value_counts())
ad.write_h5ad(f"{ROOT}/input/pbmc3k/pbmc3k.h5ad")
