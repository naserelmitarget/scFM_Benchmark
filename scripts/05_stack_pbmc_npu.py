"""Arc Stack (217M, tabular attention over cell sets) on Ascend NPU.
  Q1  zero-shot context-aware cell embeddings of PBMC3k  (stack-embedding CLI)
  Q2  in-context perturbation prediction: prompt = drug-treated T cells, query = control myeloid/B cells
      (stack-generation CLI with the Stack-Large-Aligned checkpoint and the Arc OpenProblems example)
NOTE license: Stack weights are non-commercial (Arc Research Institute Stack Model License).
"""
import sys, os, time, json, subprocess, glob
sys.path.insert(0, os.path.dirname(__file__)); import npu_compat

def main():
    npu_compat.report()
    import numpy as np, pandas as pd, scanpy as sc
    ROOT = os.environ.get("SCFM_HOME", "/home/NASER/scFM")
    OUT = f"{ROOT}/output/stack_pbmc3k"; os.makedirs(OUT, exist_ok=True)
    CKPT = f"{ROOT}/models/Stack-Large/bc_large.ckpt"; GENES = f"{ROOT}/models/Stack-Large/basecount_1000per_15000max.pkl"
    t0 = time.time()
    # Stack reads raw counts and needs gene symbols in a var column; cells of one sample should be contiguous (they are: one 10x run)
    ad = sc.read_h5ad(f"{ROOT}/input/pbmc3k/pbmc3k.h5ad"); ad.var["gene_name"] = ad.var_names.values
    ad.write_h5ad(f"{OUT}/pbmc3k_in.h5ad")
    cmd = [sys.executable, f"{ROOT}/scripts/stack_cli_npu.py", "embedding", "--device", "cuda", "--checkpoint", CKPT, "--adata", f"{OUT}/pbmc3k_in.h5ad", "--genelist", GENES,
           "--gene-name-col", "gene_name", "--batch-size", os.environ.get("BATCH", "16"), "--output", f"{OUT}/pbmc3k_stack.npy"]
    print("[1] running:", " ".join(cmd)); r = subprocess.run(cmd, text=True, capture_output=True); print(r.stdout[-3000:]); print(r.stderr[-3000:])
    r.check_returncode()
    X = np.load(f"{OUT}/pbmc3k_stack.npy"); print(f"[1] embeddings {X.shape}  {time.time()-t0:.0f}s")
    emb = sc.AnnData(X, obs=ad.obs[["cell_type"]].copy())
    sc.pp.neighbors(emb, use_rep="X"); sc.tl.leiden(emb, resolution=0.5, flavor="igraph", n_iterations=2); sc.tl.umap(emb)
    from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, silhouette_score
    res = {"n_cells": int(emb.n_obs), "emb_dim": int(X.shape[1]),
           "ARI_leiden_vs_markers": float(adjusted_rand_score(emb.obs.cell_type, emb.obs.leiden)),
           "NMI_leiden_vs_markers": float(normalized_mutual_info_score(emb.obs.cell_type, emb.obs.leiden)),
           "ASW_celltype": float(silhouette_score(X, emb.obs.cell_type)), "seconds_embedding": round(time.time()-t0)}
    sc.pl.umap(emb, color=["cell_type", "leiden"], show=False, save="_stack_pbmc3k.png"); print("[1] metrics:", res)
    json.dump(res, open(f"{OUT}/results.json", "w"), indent=2)

    # ---- Q2: in-context perturbation prediction on the Arc example (OpenProblems drug PBMC) ----
    EX = f"{ROOT}/input/stack_drugpbmc_example"; files = glob.glob(f"{EX}/**/*.h5ad", recursive=True); print("[2] example files:", files)
    ctx = [f for f in files if "context" in f]; tst = [f for f in files if "test" in f]
    if ctx and tst and os.path.exists(f"{ROOT}/models/Stack-Large-Aligned/bc_large_aligned.ckpt"):
        gdir = f"{OUT}/generations"; os.makedirs(gdir, exist_ok=True); t1 = time.time()
        cmd = [sys.executable, f"{ROOT}/scripts/stack_cli_npu.py", "generation", "--device", "cuda", "--checkpoint", f"{ROOT}/models/Stack-Large-Aligned/bc_large_aligned.ckpt",
               "--base-adata", ctx[0], "--test-adata", tst[0], "--genelist", GENES, "--split-column", "sm_name",
               "--batch-size", os.environ.get("BATCH", "16"), "--num-steps", "5", "--output-dir", gdir, "--prompt-ratio", "0.25", "--context-ratio", "0.4"]
        print("[2] running:", " ".join(cmd)); r = subprocess.run(cmd, text=True, capture_output=True); print(r.stdout[-3000:]); print(r.stderr[-3000:])
        print(f"[2] generation rc={r.returncode}  {time.time()-t1:.0f}s; outputs:", os.listdir(gdir)[:10])
    print("ALL DONE", f"{time.time()-t0:.0f}s")

if __name__ == "__main__":
    main()
