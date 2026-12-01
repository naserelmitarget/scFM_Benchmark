"""Fetch cells from the CELLxGENE Census into a standardised h5ad. Runs WITHOUT torch_npu (TileDB-SOMA segfaults next to it).
Usage: python scripts/fetch_census.py --out FILE.h5ad [--tissue liver] [--cell-types a,b] [--disease normal] [--suspension nucleus]
       [--dataset-id ID] [--tabula-sapiens] [--per-type 500] [--max-cells 20000] [--seed 0]"""
import argparse, os, numpy as np
p = argparse.ArgumentParser(); p.add_argument("--out", required=True); p.add_argument("--tissue"); p.add_argument("--cell-types"); p.add_argument("--disease", default="normal")
p.add_argument("--suspension"); p.add_argument("--dataset-id"); p.add_argument("--tabula-sapiens", action="store_true"); p.add_argument("--per-type", type=int, default=500); p.add_argument("--max-cells", type=int, default=20000); p.add_argument("--seed", type=int, default=0)
a = p.parse_args(); rng = np.random.default_rng(a.seed)
import cellxgene_census as cc, tiledbsoma as soma, scanpy as sc
ctx = soma.SOMATileDBContext(tiledb_config={"vfs.s3.proxy_host": "10.80.20.172", "vfs.s3.proxy_port": "8888", "vfs.s3.proxy_scheme": "http", "vfs.s3.no_sign_request": "true",
                                            "vfs.s3.region": "us-west-2", "vfs.s3.connect_timeout_ms": "30000", "vfs.s3.request_timeout_ms": "300000"})
with cc.open_soma(census_version="2025-11-08", context=ctx) as census:
    filt = ["is_primary_data == True"]
    if a.dataset_id: filt.append(f"dataset_id == '{a.dataset_id}'")
    if a.tissue: filt.append(f"tissue_general == '{a.tissue}'")
    if a.disease and a.disease != "any": filt.append(f"disease == '{a.disease}'")
    if a.suspension: filt.append(f"suspension_type == '{a.suspension}'")
    if a.cell_types: filt.append("cell_type in [" + ", ".join(f"'{c.strip()}'" for c in a.cell_types.split(",")) + "]")
    if a.tabula_sapiens:
        ds = census["census_info"]["datasets"].read().concat().to_pandas(); ids = ds[ds.collection_name.str.contains("Tabula Sapiens", case=False)].dataset_id.tolist()
        filt.append("dataset_id in [" + ", ".join(f"'{i}'" for i in ids) + "]")
    obs = census["census_data"]["homo_sapiens"].obs.read(value_filter=" and ".join(filt), column_names=["soma_joinid", "cell_type"]).concat().to_pandas()
    keep = []
    for _, ii in obs.groupby("cell_type", observed=True).indices.items(): keep.extend(rng.choice(ii, min(len(ii), a.per_type), replace=False))
    keep = np.sort(np.array(keep)); keep = rng.choice(keep, a.max_cells, replace=False) if len(keep) > a.max_cells else keep
    print(f"matched {len(obs)} cells, fetching {len(keep)} (~1 cell/s through the proxy)", flush=True)
    ad_ = cc.get_anndata(census, organism="Homo sapiens", obs_coords=obs.soma_joinid.values[keep].tolist(),
                         column_names={"obs": ["cell_type", "donor_id", "dataset_id", "assay", "suspension_type", "tissue", "disease", "sex"], "var": ["feature_id", "feature_name"]})
ad_.var["ensembl_id"] = ad_.var["feature_id"].astype(str).values; ad_.var["gene_name"] = ad_.var["feature_name"].astype(str).values; ad_.var_names = ad_.var["gene_name"].values; ad_.var_names_make_unique()
for c in ad_.obs.columns: ad_.obs[c] = ad_.obs[c].astype(str)
ad_.obs["sample"] = ad_.obs["dataset_id"] + "_" + ad_.obs["donor_id"]; ad_.obs["n_counts"] = np.asarray(ad_.X.sum(1)).ravel(); ad_ = ad_[ad_.obs.n_counts > 0].copy()
os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True); ad_.write_h5ad(a.out); print("written", a.out, ad_.shape)
