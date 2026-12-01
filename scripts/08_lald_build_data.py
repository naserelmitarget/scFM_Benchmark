"""Assemble the LAL-D liver + healthy-control nuclei into one AnnData for the foundation-model tests.
Inputs (read-only copies / exports in input/LALD): counts.mtx + genes/barcodes/metadata exported from
Tertiary_Analysis/objects/LIVER_CONTROLS_14_annotated.rds (QC'd, SoupX-corrected, annotated; 137,761 nuclei, 20 donors),
and LALD_LIVER_scanpy.h5ad (for the symbol -> Ensembl mapping of the Ensembl-116 reference).
Output: input/LALD/liver_all.h5ad   raw counts; obs: group (LALD/Control), control_group, dataset, donor, sex, celltype,
        celltype_major, mixed (bool); var: ensembl_id, gene_name; obs n_counts (Geneformer)."""
import os, numpy as np, pandas as pd, scanpy as sc, scipy.io, scipy.sparse as sp, anndata as ad
ROOT = os.environ.get("SCFM_HOME", "/home/NASER/scFM"); D = f"{ROOT}/input/LALD"
genes = pd.read_csv(f"{D}/controls/genes.tsv", header=None)[0].values
cells = pd.read_csv(f"{D}/controls/barcodes.tsv", header=None)[0].values
md = pd.read_csv(f"{D}/controls/metadata.tsv", sep="\t", index_col="cell", low_memory=False).loc[cells]
X = scipy.io.mmread(f"{D}/controls/counts.mtx").tocsr().T.tocsr().astype(np.float32)   # cells x genes
print("matrix", X.shape, "nnz", X.nnz)
ref = sc.read_h5ad(f"{D}/LALD_LIVER_scanpy.h5ad", backed="r").var
sym2ens = dict(zip(ref.index.str.replace(r"-\d+$", "", regex=True), ref["gene_ids"]))
base = pd.Series(genes).str.replace(r"\.\d+$", "", regex=True)       # Seurat make.unique suffix
ens = base.map(sym2ens); print("genes mapped to Ensembl:", ens.notna().sum(), "/", len(genes))
var = pd.DataFrame({"gene_name": genes, "ensembl_id": ens.values}, index=genes)
obs = pd.DataFrame(index=cells)
obs["group"] = np.where(md["control_group"].astype(str) == "LALD_Oman", "LALD", "Control")
for c in ["control_group", "dataset", "donor", "sex", "library", "sample", "celltype", "celltype_major", "transfer_label", "age_bin", "chemistry"]:
    if c in md.columns: obs[c] = md[c].astype(str).values
obs["mixed"] = obs["celltype"].str.startswith("Mixed")
a = ad.AnnData(X=X, obs=obs, var=var); a.obs["n_counts"] = np.asarray(X.sum(1)).ravel()
a = a[:, a.var["ensembl_id"].notna()].copy()
print(a); print(a.obs.groupby(["group", "celltype_major"]).size().unstack(fill_value=0)); print(a.obs.groupby(["control_group"])["donor"].nunique())
a.write_h5ad(f"{D}/liver_all.h5ad"); print("written", f"{D}/liver_all.h5ad")
