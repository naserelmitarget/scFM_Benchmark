"""In-domain test of Stack prompting on the LAL-D PBMC scRNA-seq (same platform, same lab): prompt = PBMC of affected donors
(D1, D2), synthetic control = PBMC of healthy donors (D7, and D8 as null), query = PBMC of a carrier/healthy donor not used as prompt (D8 or D5).
Real delta = affected (D1-D4) vs healthy (D7-D8) pseudobulk per coarse cell type (and notebook-06 DEGs if present)."""
import sys, os, time, json, subprocess, glob, re
sys.path.insert(0, os.path.dirname(__file__)); import npu_compat

def main():
    npu_compat.report()
    import numpy as np, pandas as pd, scanpy as sc, anndata as ad
    ad.settings.allow_write_nullable_strings = True  # pandas-3 string columns
    from scipy.stats import pearsonr
    ROOT = os.environ.get("SCFM_HOME", "/home/NASER/scFM"); OUT = f"{ROOT}/output/lald_pbmc_stack"; gdir = f"{OUT}/generations"; os.makedirs(gdir, exist_ok=True)
    CKA = f"{ROOT}/models/Stack-Large-Aligned/bc_large_aligned.ckpt"; GL = f"{ROOT}/models/Stack-Large/basecount_1000per_15000max.pkl"; rng = np.random.default_rng(0); t0 = time.time()
    p = sc.read_h5ad(f"{ROOT}/input/LALD/LALD_PBMC_scanpy.h5ad"); p.var["gene_name"] = p.var_names.astype(str)
    fine = p.obs["celescope_predicted_cell_type"].astype(str)
    def coarse(x):
        x = x.lower()
        if "mono" in x: return "Monocyte"
        if " b " in f" {x} " or "b cells" in x or "plasma" in x: return "B"
        if "nk" in x: return "NK"
        if "dc" in x: return "DC"
        if "t cells" in x or "mait" in x or "treg" in x or "gamma" in x: return "T"
        return "Other"
    p.obs["celltype_major"] = fine.map(coarse); p = p[p.obs.celltype_major != "Other"].copy(); print("[0]", p.shape, p.obs.groupby(["group", "celltype_major"], observed=True).size().unstack(fill_value=0))
    def sub(mask, cap):
        idx = []
        for _, ii in p.obs[mask].groupby("celltype_major", observed=True).indices.items(): idx.extend(rng.choice(ii, min(len(ii), cap), replace=False))
        return np.sort(np.array(idx))
    def pb(x): v = np.asarray(x.X.sum(0)).ravel(); return np.log1p(v / max(v.sum(), 1) * 1e4)
    aff_prompt, hea_prompt, query = ["D1", "D2"], ["D7"], "D8"
    if not glob.glob(f"{gdir}/*.h5ad"):
        parts = []
        for d in aff_prompt + hea_prompt + ["D5"]:   # D5 (carrier) as an extra 'null' prompt
            x = p[sub((p.obs.donor == d).values, 500)].copy(); x.obs["prompt_id"] = {"D1": "AFF_D1", "D2": "AFF_D2", "D7": "HEA_D7", "D5": "CAR_D5"}[d]; parts.append(x)
        base = ad.concat(parts); base.obs_names_make_unique(); base.write_h5ad(f"{OUT}/prompt_base.h5ad")
        q = p[sub((p.obs.donor == query).values, 600)].copy(); q.write_h5ad(f"{OUT}/query_{query}.h5ad"); print("[B] prompts", base.obs.prompt_id.value_counts().to_dict(), "query", q.shape)
        r = subprocess.run([sys.executable, f"{ROOT}/scripts/stack_cli_npu.py", "generation", "--device", "cuda", "--checkpoint", CKA, "--base-adata", f"{OUT}/prompt_base.h5ad", "--test-adata", f"{OUT}/query_{query}.h5ad",
                            "--genelist", GL, "--gene-name-col", "gene_name", "--split-column", "prompt_id", "--batch-size", "16", "--num-steps", "5", "--output-dir", gdir, "--prompt-ratio", "0.25", "--context-ratio", "0.4"], text=True, capture_output=True)
        open(f"{OUT}/generation.log", "w").write(r.stdout + r.stderr); r.check_returncode()
    gens = {os.path.basename(f)[:-5]: sc.read_h5ad(f) for f in sorted(glob.glob(f"{gdir}/*.h5ad"))}; q = sc.read_h5ad(f"{OUT}/query_{query}.h5ad"); print("[B] generated", {k: v.shape for k, v in gens.items()}, f"{time.time()-t0:.0f}s")
    for g in gens.values():
        if "celltype_major" not in g.obs: g.obs["celltype_major"] = q.obs["celltype_major"].values[:g.n_obs]   # output rows follow query order
    genes = None
    for g in gens.values(): genes = g.var_names if genes is None else genes.intersection(g.var_names)
    genes = genes.intersection(p.var_names); rows = []
    P = {k: {ct: pb(g[(g.obs.celltype_major == ct).values, genes]) for ct in q.obs.celltype_major.unique()} for k, g in gens.items()}
    for ct in sorted(q.obs.celltype_major.unique()):
        ra = p[(p.obs.group == "Affected") & (p.obs.celltype_major == ct) & (~p.obs.donor.isin(aff_prompt)), genes]; rh = p[(p.obs.group == "Healthy") & (p.obs.celltype_major == ct) & (~p.obs.donor.isin(hea_prompt + [query])), genes]
        rh_all = p[(p.obs.group == "Healthy") & (p.obs.celltype_major == ct), genes]
        if ra.n_obs < 30 or (q.obs.celltype_major == ct).sum() < 20: continue
        real = pb(ra) - pb(rh_all if rh.n_obs < 30 else rh)
        pred = np.mean([P[k][ct] for k in P if k.startswith("AFF")], axis=0) - P["HEA_D7"][ct]; null = P["CAR_D5"][ct] - P["HEA_D7"][ct]
        hv = np.argsort(-np.var(np.vstack([pb(ra), pb(rh_all)]), axis=0))[:2000]; de = np.argsort(-np.abs(real))[:200]
        rows.append({"cell_type": ct, "n_query": int((q.obs.celltype_major == ct).sum()), "pearson_delta_hvg2000": pearsonr(real[hv], pred[hv])[0], "pearson_delta_top200DE": pearsonr(real[de], pred[de])[0],
                     "direction_acc_top200DE": float(np.mean(np.sign(pred[de]) == np.sign(real[de]))), "DE_overlap_top200": len(set(de) & set(np.argsort(-np.abs(pred))[:200])) / 200,
                     "gen_corr_AFF_vs_HEA": float(np.corrcoef(np.mean([P[k][ct] for k in P if k.startswith("AFF")], axis=0), P["HEA_D7"][ct])[0, 1]),
                     "null_pearson_delta_top200DE(carrier_prompt)": pearsonr(real[de], null[de])[0]})
    df = pd.DataFrame(rows); print(df.round(3).to_string()); df.to_csv(f"{OUT}/pbmc_prompting_eval.csv", index=False); print("ALL DONE", f"{time.time()-t0:.0f}s")

if __name__ == "__main__":
    main()
