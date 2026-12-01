"""Stack on the LAL-D liver: (A) context-aware embeddings, (B) in-context DISEASE prompting:
prompt = nuclei of one LAL-D donor, query = nuclei of a healthy donor -> predicted "LAL-D state" of the healthy nuclei;
synthetic control = the same query prompted with another healthy donor. Predicted delta vs real LAL-D-vs-control delta per cell type.
Env: EMB_PER_DONOR (2500), PROMPT_PER_TYPE (400), QUERY_PER_TYPE (500), BATCH (16), STEPS (5)"""
import sys, os, time, json, subprocess, glob
sys.path.insert(0, os.path.dirname(__file__)); import npu_compat

def main():
    npu_compat.report()
    import numpy as np, pandas as pd, scanpy as sc, anndata as ad
    from scipy.stats import pearsonr
    from sklearn.linear_model import LogisticRegression; from sklearn.model_selection import GroupKFold
    from sklearn.metrics import balanced_accuracy_score, silhouette_score
    ROOT = os.environ.get("SCFM_HOME", "/home/NASER/scFM"); OUT = f"{ROOT}/output/lald_stack"; os.makedirs(OUT, exist_ok=True)
    CK = f"{ROOT}/models/Stack-Large/bc_large.ckpt"; CKA = f"{ROOT}/models/Stack-Large-Aligned/bc_large_aligned.ckpt"; GL = f"{ROOT}/models/Stack-Large/basecount_1000per_15000max.pkl"
    B = os.environ.get("BATCH", "16"); rng = np.random.default_rng(0); t0 = time.time(); res = {}
    a = sc.read_h5ad(f"{ROOT}/input/LALD/liver_all.h5ad"); a = a[~a.obs["mixed"]].copy(); a.var["gene_name"] = a.var["gene_name"].astype(str)
    def sub(obs_mask, per_key, cap):
        idx = []
        for _, ii in a.obs[obs_mask].groupby(per_key).indices.items(): idx.extend(rng.choice(ii, min(len(ii), cap), replace=False))
        return np.sort(np.array(idx))
    def pb(x):
        v = np.asarray(x.X.sum(0)).ravel(); return np.log1p(v / max(v.sum(), 1) * 1e4)
    def run(sub, args):
        cmd = [sys.executable, f"{ROOT}/scripts/stack_cli_npu.py", sub, "--device", "cuda"] + args; print("running:", " ".join(cmd)[:300])
        r = subprocess.run(cmd, text=True, capture_output=True); open(f"{OUT}/{sub}_last.log", "w").write(r.stdout + "\n" + r.stderr); r.check_returncode()

    # ---------- A: embeddings (cells ordered by donor; context = same-donor nuclei) ----------
    if not os.path.exists(f"{OUT}/emb.npy"):
        full = a.obs.index.values; ids = []
        for d in sorted(a.obs.donor.unique()):
            m = (a.obs.donor == d).values; ii = np.where(m)[0]; ids.extend(rng.choice(ii, min(len(ii), int(os.environ.get("EMB_PER_DONOR", 2500))), replace=False))
        e = a[np.sort(ids)].copy(); e = e[np.argsort(e.obs.donor.values, kind="stable")].copy(); e.write_h5ad(f"{OUT}/emb_in.h5ad")
        run("embedding", ["--checkpoint", CK, "--adata", f"{OUT}/emb_in.h5ad", "--genelist", GL, "--gene-name-col", "gene_name", "--batch-size", B, "--output", f"{OUT}/emb.npy"])
    e = sc.read_h5ad(f"{OUT}/emb_in.h5ad"); X = np.load(f"{OUT}/emb.npy"); print(f"[A] embeddings {X.shape}  {time.time()-t0:.0f}s")
    A = {}
    for ct in sorted(e.obs.celltype_major.unique()):
        m = (e.obs.celltype_major == ct).values; y = (e.obs.group[m] == "LALD").values.astype(int)
        if y.sum() < 30 or (1 - y).sum() < 30: continue
        g = e.obs.donor[m].values; Xi = X[m]; pred = np.zeros_like(y, dtype=float)
        for tr, te in GroupKFold(n_splits=3).split(Xi, y, g):
            if len(set(y[tr])) < 2: continue
            pred[te] = LogisticRegression(max_iter=2000, class_weight="balanced").fit(Xi[tr], y[tr]).predict(Xi[te])
        ctrl = m & (e.obs.group == "Control").values; yl = (e.obs.dataset[ctrl] == "Control_Andrews2022").values.astype(int)
        A[ct] = {"n": int(m.sum()), "silhouette_LALD_vs_Control": float(silhouette_score(Xi, y)), "donor_heldout_balanced_acc": float(balanced_accuracy_score(y, pred)),
                 "silhouette_Andrews_vs_Watson_within_controls": float(silhouette_score(X[ctrl], yl)) if len(set(yl)) == 2 else None}
    res["A_embedding"] = A; print("[A]", json.dumps(A, indent=1))

    # ---------- B: disease prompting ----------
    PPT = int(os.environ.get("PROMPT_PER_TYPE", 400)); QPT = int(os.environ.get("QUERY_PER_TYPE", 500))
    lald_donors = sorted(a.obs.donor[a.obs.group == "LALD"].unique()); ctrl_prompt = ["C72", "W8"]; query_donor = "W24"
    ctrl_donors = sorted(a.obs.donor[a.obs.group == "Control"].unique()); print("control donors:", ctrl_donors)
    ctrl_prompt = [d for d in ctrl_prompt if d in ctrl_donors] or ctrl_donors[:2]; query_donor = query_donor if query_donor in ctrl_donors else [d for d in ctrl_donors if d not in ctrl_prompt][0]
    gdir = f"{OUT}/generations"; os.makedirs(gdir, exist_ok=True)
    if not glob.glob(f"{gdir}/*.h5ad"):
        parts = []
        for d in lald_donors + ctrl_prompt:
            ii = sub((a.obs.donor == d).values, "celltype_major", PPT); p = a[ii].copy(); p.obs["prompt_id"] = ("LALD_" if d in lald_donors else "CTRL_") + d; parts.append(p)
        base = ad.concat(parts); base.obs_names_make_unique(); base.write_h5ad(f"{OUT}/prompt_base.h5ad")
        q = a[sub((a.obs.donor == query_donor).values, "celltype_major", QPT)].copy(); q.write_h5ad(f"{OUT}/query_{query_donor}.h5ad")
        print("[B] prompts:", base.obs.prompt_id.value_counts().to_dict(), "| query", query_donor, q.shape)
        run("generation", ["--checkpoint", CKA, "--base-adata", f"{OUT}/prompt_base.h5ad", "--test-adata", f"{OUT}/query_{query_donor}.h5ad", "--genelist", GL, "--gene-name-col", "gene_name",
                           "--split-column", "prompt_id", "--batch-size", B, "--num-steps", os.environ.get("STEPS", "5"), "--output-dir", gdir, "--prompt-ratio", "0.25", "--context-ratio", "0.4"])
    gens = {os.path.basename(f)[:-5]: sc.read_h5ad(f) for f in sorted(glob.glob(f"{gdir}/*.h5ad"))}; print("[B] generated:", {k: v.shape for k, v in gens.items()}, f"{time.time()-t0:.0f}s")
    q = sc.read_h5ad(f"{OUT}/query_{query_donor}.h5ad")
    deg = pd.read_csv(f"{ROOT}/input/LALD/real_DE/15_7_DEGs_found_by_both_parts.csv")
    ctmap = {"Hepatocyte": "Hepatocyte", "Endothelial": "Endothelial", "Macrophage": "Macrophage", "Stellate_Fibro": "Stellate_Fibro", "Cholangiocyte": "Cholangiocyte", "T_NK": "T_NK"}
    rows = []
    for ct in sorted(q.obs.celltype_major.unique()):
        if ct not in ctmap: continue
        genes = None
        for k, g in gens.items():
            genes = g.var_names if genes is None else genes.intersection(g.var_names)
        genes = genes.intersection(a.var_names)
        real_l = a[(a.obs.group == "LALD") & (a.obs.celltype_major == ct), genes]; real_c = a[(a.obs.group == "Control") & (a.obs.celltype_major == ct) & (~a.obs.donor.isin(ctrl_prompt + [query_donor])), genes]
        if real_l.n_obs < 30 or real_c.n_obs < 30: continue
        real_delta = pb(real_l) - pb(real_c)
        pl = np.mean([pb(gens[k][gens[k].obs.celltype_major == ct, genes]) for k in gens if k.startswith("LALD_")], axis=0)
        pc = np.mean([pb(gens[k][gens[k].obs.celltype_major == ct, genes]) for k in gens if k.startswith("CTRL_")], axis=0)
        pred_delta = pl - pc
        ctrl_keys = [k for k in gens if k.startswith("CTRL_")]
        null_delta = pb(gens[ctrl_keys[0]][gens[ctrl_keys[0]].obs.celltype_major == ct, genes]) - pb(gens[ctrl_keys[1]][gens[ctrl_keys[1]].obs.celltype_major == ct, genes]) if len(ctrl_keys) > 1 else None
        rob = deg[deg.celltype == ctmap[ct]]; gi = {g: i for i, g in enumerate(genes)}
        ridx = np.array([gi[g] for g in rob.gene if g in gi]); rdir = np.array([1 if d.startswith("up") else -1 for g, d in zip(rob.gene, rob.direction) if g in gi])
        hv = np.argsort(-np.var(np.vstack([pb(real_l), pb(real_c)]), axis=0))[:2000]; top = np.argsort(-np.abs(real_delta))[:100]
        r = {"cell_type": ct, "n_query": int((q.obs.celltype_major == ct).sum()), "n_robust_DEGs": int(len(ridx)),
             "pearson_delta_hvg2000": pearsonr(real_delta[hv], pred_delta[hv])[0], "pearson_delta_robustDEGs": pearsonr(real_delta[ridx], pred_delta[ridx])[0] if len(ridx) > 5 else np.nan,
             "direction_acc_robustDEGs": float(np.mean(np.sign(pred_delta[ridx]) == rdir)) if len(ridx) > 5 else np.nan,
             "DE_overlap_top100": len(set(top) & set(np.argsort(-np.abs(pred_delta))[:100])) / 100,
             "null_pearson_delta_robustDEGs(ctrl_vs_ctrl_prompt)": pearsonr(real_delta[ridx], null_delta[ridx])[0] if (null_delta is not None and len(ridx) > 5) else np.nan}
        rows.append(r)
    df = pd.DataFrame(rows); print(df.round(3).to_string()); df.to_csv(f"{OUT}/disease_prompting_eval.csv", index=False); res["B_disease_prompting"] = df.round(4).to_dict("records")
    json.dump(res, open(f"{OUT}/results.json", "w"), indent=2, default=str); print("ALL DONE", f"{time.time()-t0:.0f}s")

if __name__ == "__main__":
    main()
