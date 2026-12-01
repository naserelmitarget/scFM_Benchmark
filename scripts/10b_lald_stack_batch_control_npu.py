"""Positive control for Stack in-context prompting on the liver data: can it transfer the Andrews-vs-Watson LAB difference?
prompt = Andrews donors (C41, C70), query = Watson W24; synthetic control = Watson prompts (W8, W17) -> predicted delta vs real
Andrews-vs-Watson delta per cell type (computed from donors not used as prompt/query)."""
import sys, os, time, json, subprocess, glob
sys.path.insert(0, os.path.dirname(__file__)); import npu_compat

def main():
    npu_compat.report()
    import numpy as np, pandas as pd, scanpy as sc, anndata as ad
    from scipy.stats import pearsonr
    ROOT = os.environ.get("SCFM_HOME", "/home/NASER/scFM"); OUT = f"{ROOT}/output/lald_stack"; gdir = f"{OUT}/generations_batchctrl"; os.makedirs(gdir, exist_ok=True)
    CKA = f"{ROOT}/models/Stack-Large-Aligned/bc_large_aligned.ckpt"; GL = f"{ROOT}/models/Stack-Large/basecount_1000per_15000max.pkl"; rng = np.random.default_rng(0); t0 = time.time()
    a = sc.read_h5ad(f"{ROOT}/input/LALD/liver_all.h5ad"); a = a[~a.obs["mixed"]].copy(); a.var["gene_name"] = a.var["gene_name"].astype(str)
    def sub(mask, cap):
        idx = []
        for _, ii in a.obs[mask].groupby("celltype_major", observed=True).indices.items(): idx.extend(rng.choice(ii, min(len(ii), cap), replace=False))
        return np.sort(np.array(idx))
    def pb(x): v = np.asarray(x.X.sum(0)).ravel(); return np.log1p(v / max(v.sum(), 1) * 1e4)
    A_prompt, W_prompt, query = ["C41", "C70"], ["W8", "W17"], "W24"
    if not glob.glob(f"{gdir}/*.h5ad"):
        parts = []
        for d in A_prompt + W_prompt:
            p = a[sub((a.obs.donor == d).values, 400)].copy(); p.obs["prompt_id"] = ("ANDREWS_" if d in A_prompt else "WATSON_") + d; parts.append(p)
        base = ad.concat(parts); base.obs_names_make_unique(); base.write_h5ad(f"{OUT}/prompt_base_batchctrl.h5ad")
        r = subprocess.run([sys.executable, f"{ROOT}/scripts/stack_cli_npu.py", "generation", "--device", "cuda", "--checkpoint", CKA, "--base-adata", f"{OUT}/prompt_base_batchctrl.h5ad",
                            "--test-adata", f"{OUT}/query_{query}.h5ad", "--genelist", GL, "--gene-name-col", "gene_name", "--split-column", "prompt_id", "--batch-size", "16",
                            "--num-steps", "5", "--output-dir", gdir, "--prompt-ratio", "0.25", "--context-ratio", "0.4"], text=True, capture_output=True)
        open(f"{OUT}/generation_batchctrl.log", "w").write(r.stdout + r.stderr); r.check_returncode()
    gens = {os.path.basename(f)[:-5]: sc.read_h5ad(f) for f in sorted(glob.glob(f"{gdir}/*.h5ad"))}; print("generated", {k: v.shape for k, v in gens.items()}, f"{time.time()-t0:.0f}s")
    q = sc.read_h5ad(f"{OUT}/query_{query}.h5ad"); rows = []
    for ct in sorted(q.obs.celltype_major.unique()):
        genes = None
        for g in gens.values(): genes = g.var_names if genes is None else genes.intersection(g.var_names)
        genes = genes.intersection(a.var_names)
        ra = a[(a.obs.dataset == "Control_Andrews2022") & (a.obs.celltype_major == ct) & (~a.obs.donor.isin(A_prompt)), genes]
        rw = a[(a.obs.dataset.str.startswith("Control_Watson")) & (a.obs.celltype_major == ct) & (~a.obs.donor.isin(W_prompt + [query])), genes]
        if ra.n_obs < 30 or rw.n_obs < 30 or (q.obs.celltype_major == ct).sum() < 20: continue
        real = pb(ra) - pb(rw)
        pred = np.mean([pb(gens[k][gens[k].obs.celltype_major == ct, genes]) for k in gens if k.startswith("ANDREWS")], axis=0) - np.mean([pb(gens[k][gens[k].obs.celltype_major == ct, genes]) for k in gens if k.startswith("WATSON")], axis=0)
        hv = np.argsort(-np.var(np.vstack([pb(ra), pb(rw)]), axis=0))[:2000]; de = np.argsort(-np.abs(real))[:200]
        rows.append({"cell_type": ct, "n_query": int((q.obs.celltype_major == ct).sum()), "pearson_delta_hvg2000": pearsonr(real[hv], pred[hv])[0],
                     "pearson_delta_top200DE": pearsonr(real[de], pred[de])[0], "direction_acc_top200DE": float(np.mean(np.sign(pred[de]) == np.sign(real[de]))),
                     "DE_overlap_top200": len(set(de) & set(np.argsort(-np.abs(pred))[:200])) / 200})
    df = pd.DataFrame(rows); print(df.round(3).to_string()); df.to_csv(f"{OUT}/batch_control_eval.csv", index=False); print("ALL DONE", f"{time.time()-t0:.0f}s")

if __name__ == "__main__":
    main()
