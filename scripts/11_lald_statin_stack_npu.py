"""Statin effect on LAL-D liver via Stack in-context prompting.
Prompt = OpenProblems PBMC cells treated with a statin (Atorvastatin / Pitavastatin) and with DMSO (synthetic control), one donor;
query = LAL-D liver nuclei (one donor) and, for comparison, healthy liver nuclei (one control donor).
Output: predicted statin-vs-DMSO delta per liver cell type, checked against statin pharmacology (SREBP2 feedback: HMGCR, LDLR,
HMGCS1, INSIG1, SQLE, FDFT1 up; LAL-D context: ABCA1, SREBF2) and, where available, Tahoe-100M HepG2 statin pseudobulk DE.
Env: STATIN (Atorvastatin), PROMPT_PER_TYPE (400), QUERY_PER_TYPE (400), BATCH (16), STEPS (5)"""
import sys, os, time, json, subprocess, glob
sys.path.insert(0, os.path.dirname(__file__)); import npu_compat

def main():
    npu_compat.report()
    import numpy as np, pandas as pd, scanpy as sc, anndata as ad
    ad.settings.allow_write_nullable_strings = True  # pandas-3 string columns
    ROOT = os.environ.get("SCFM_HOME", "/home/NASER/scFM"); OUT = f"{ROOT}/output/lald_statin_stack"; os.makedirs(OUT, exist_ok=True)
    CKA = f"{ROOT}/models/Stack-Large-Aligned/bc_large_aligned.ckpt"; GL = f"{ROOT}/models/Stack-Large/basecount_1000per_15000max.pkl"
    STATIN = os.environ.get("STATIN", "Atorvastatin"); B = os.environ.get("BATCH", "16"); rng = np.random.default_rng(0); t0 = time.time()
    PPT = int(os.environ.get("PROMPT_PER_TYPE", 400)); QPT = int(os.environ.get("QUERY_PER_TYPE", 400))
    def run(sub, args):
        cmd = [sys.executable, f"{ROOT}/scripts/stack_cli_npu.py", sub, "--device", "cuda"] + args; print("running:", " ".join(cmd)[:300])
        r = subprocess.run(cmd, text=True, capture_output=True); open(f"{OUT}/{sub}_{STATIN}.log", "w").write(r.stdout + "\n" + r.stderr); r.check_returncode()
    def sub(obs, mask, key, cap):
        idx = []
        for _, ii in obs[mask].groupby(key, observed=True).indices.items(): idx.extend(rng.choice(ii, min(len(ii), cap), replace=False))
        return np.sort(np.array(idx))
    def pb(x):
        v = np.asarray(x.X.sum(0)).ravel(); return np.log1p(v / max(v.sum(), 1) * 1e4)

    # ---- prompts from OpenProblems (PBMC, 3 donors, 144 drugs) ----
    opb = sc.read_h5ad(f"{ROOT}/input/openproblems/sc_counts.h5ad", backed="r")   # 14 GB raw counts: load only the prompt donor + conditions
    print("[0] OpenProblems", opb.shape, list(opb.obs.columns)[:14])
    donor0 = sorted(opb.obs.donor_id.unique())[0]
    op = opb[(opb.obs.donor_id == donor0) & opb.obs.sm_name.isin([STATIN, "Dimethyl Sulfoxide"])].to_memory()
    if "counts" in op.layers: op.X = op.layers["counts"]
    import numpy as _np; _d = op.X[:50].toarray() if hasattr(op.X, "toarray") else op.X[:50]; assert _np.allclose(_d, _np.round(_d)), "OpenProblems X is not raw counts"
    op.var["gene_name"] = op.var_names.astype(str)
    sel = op.copy()
    print("[0] prompt cells:", sel.obs.groupby(["sm_name", "cell_type"], observed=True).size().to_dict())
    ii = sub(sel.obs, np.ones(sel.n_obs, bool), ["sm_name", "cell_type"], PPT); base = sel[ii].copy(); base.obs["prompt_id"] = base.obs.sm_name.astype(str).str.replace(" ", "_")
    base.write_h5ad(f"{OUT}/prompt_{STATIN}.h5ad")
    # ---- queries: LAL-D liver (donor D1) and healthy liver (one Watson donor) ----
    a = sc.read_h5ad(f"{ROOT}/input/LALD/liver_all.h5ad"); a = a[~a.obs["mixed"]].copy(); a.var["gene_name"] = a.var["gene_name"].astype(str)
    # in-domain positive control: the patients' own PBMC (scRNA-seq, D1 affected) as query
    pb_ad = sc.read_h5ad(f"{ROOT}/input/LALD/LALD_PBMC_scanpy.h5ad"); pb_ad = pb_ad[pb_ad.obs.donor == "D1"].copy()
    pb_ad.obs["celltype_major"] = pb_ad.obs["celescope_predicted_cell_type"].astype(str); pb_ad.var["gene_name"] = pb_ad.var_names.astype(str)
    keep_types = pb_ad.obs.celltype_major.value_counts(); pb_ad = pb_ad[pb_ad.obs.celltype_major.isin(keep_types[keep_types >= 50].index)].copy()
    results = {}
    cq = sorted(a.obs.donor[a.obs.group == "Control"].unique())[0]
    for qname, src, qmask in [("LALD_PBMC_D1", pb_ad, np.ones(pb_ad.n_obs, bool)), ("LALD_liver_D1", a, (a.obs.donor == "D1").values), ("Control_liver_" + cq, a, (a.obs.donor == cq).values)]:
        q = src[sub(src.obs, qmask, "celltype_major", QPT)].copy(); q.write_h5ad(f"{OUT}/query_{qname}.h5ad")
        gdir = f"{OUT}/gen_{STATIN}_{qname}"; os.makedirs(gdir, exist_ok=True)
        if not glob.glob(f"{gdir}/*.h5ad"):
            run("generation", ["--checkpoint", CKA, "--base-adata", f"{OUT}/prompt_{STATIN}.h5ad", "--test-adata", f"{OUT}/query_{qname}.h5ad", "--genelist", GL, "--gene-name-col", "gene_name",
                               "--split-column", "prompt_id", "--batch-size", B, "--num-steps", os.environ.get("STEPS", "5"), "--output-dir", gdir, "--prompt-ratio", "0.25", "--context-ratio", "0.4"])
        gens = {os.path.basename(f)[:-5]: sc.read_h5ad(f) for f in glob.glob(f"{gdir}/*.h5ad")}; print(f"[1] {qname} generated:", {k: v.shape for k, v in gens.items()}, f"{time.time()-t0:.0f}s")
        gs = [k for k in gens if STATIN.split()[0] in k][0]; gc = [k for k in gens if "Dimethyl" in k][0]; genes = gens[gs].var_names.intersection(gens[gc].var_names)
        focus = ["HMGCR", "HMGCS1", "LDLR", "INSIG1", "SQLE", "FDFT1", "MVD", "MVK", "IDI1", "SREBF2", "PCSK9", "ABCA1", "ABCG1", "LIPA", "NPC1", "SCD", "FASN", "APOB", "CYP7A1"]
        tab = {}
        for ct in sorted(q.obs.celltype_major.unique()):
            ms, mc = (gens[gs].obs.celltype_major == ct).values, (gens[gc].obs.celltype_major == ct).values
            if ms.sum() < 20: continue
            delta = pb(gens[gs][ms, genes]) - pb(gens[gc][mc, genes]); d = pd.Series(delta, index=genes)
            top_up = d.sort_values(ascending=False).head(25).round(3).to_dict(); top_dn = d.sort_values().head(25).round(3).to_dict()
            tab[ct] = {"n": int(ms.sum()), "focus_genes_delta": {g: round(float(d[g]), 3) for g in focus if g in d.index}, "top25_up": top_up, "top25_down": top_dn,
                       "SREBP2_targets_mean_delta": float(np.mean([d[g] for g in ["HMGCR", "HMGCS1", "LDLR", "INSIG1", "SQLE", "FDFT1", "MVD", "IDI1"] if g in d.index]))}
            pd.DataFrame({"gene": genes, "pred_log_delta_statin_vs_DMSO": delta}).to_csv(f"{gdir}/pred_delta_{ct.replace('/', '-').replace(' ', '_')}.csv", index=False)
        results[qname] = tab
        for ct, v in tab.items(): print(f"[1] {qname} {ct}: SREBP2 targets mean delta {v['SREBP2_targets_mean_delta']:+.3f}; focus:", v["focus_genes_delta"])
    json.dump(results, open(f"{OUT}/results_{STATIN}.json", "w"), indent=2); print("ALL DONE", f"{time.time()-t0:.0f}s")

if __name__ == "__main__":
    main()
