"""Geneformer V2-104M on Ascend NPU: tokenize PBMC3k -> cell embeddings -> in silico gene deletion.
Queries demonstrated:
  Q1  zero-shot cell embedding + clustering vs marker-based cell types (does the FM separate cell types?)
  Q2  in silico KNOCKOUT of chosen genes: which genes' embeddings shift most (aggregate_gene_shifts)
  Q3  goal-state query: which single-gene deletions push CD14 monocytes toward the DC state (goal_state_shift)
"""
import sys, os, time, json, shutil, pickle
sys.path.insert(0, os.path.dirname(__file__)); import npu_compat

def main():
    npu_compat.report()
    import numpy as np, pandas as pd, scanpy as sc, torch
    from geneformer import TranscriptomeTokenizer, EmbExtractor, InSilicoPerturber, InSilicoPerturberStats
    from geneformer import TOKEN_DICTIONARY_FILE, ENSEMBL_DICTIONARY_FILE

    ROOT = os.environ.get("SCFM_HOME", "/home/NASER/scFM")
    MODEL = os.environ.get("GF_MODEL", f"{ROOT}/models/Geneformer/Geneformer-V2-104M")
    OUT = f"{ROOT}/output/geneformer_pbmc3k"; os.makedirs(OUT, exist_ok=True)
    H5AD_DIR = f"{OUT}/h5ad_in"; os.makedirs(H5AD_DIR, exist_ok=True)
    NPROC = 16
    t0 = time.time()

    # ---- 1. tokenize (rank-value encoding; needs var.ensembl_id and obs.n_counts) ----
    if not os.path.exists(f"{OUT}/pbmc3k.dataset"):
        shutil.copy(f"{ROOT}/input/pbmc3k/pbmc3k.h5ad", f"{H5AD_DIR}/pbmc3k.h5ad")
        tk = TranscriptomeTokenizer({"cell_type": "cell_type"}, nproc=NPROC, model_version="V2")
        tk.tokenize_data(H5AD_DIR, OUT, "pbmc3k", file_format="h5ad")
    print(f"[1] tokenized  {time.time()-t0:.0f}s")

    # ---- 2. zero-shot cell embeddings (CLS token, last layer) ----
    embex = EmbExtractor(model_type="Pretrained", emb_mode="cls", max_ncells=None, emb_layer=-1,
                         emb_label=["cell_type"], forward_batch_size=16, nproc=NPROC, model_version="V2")
    embs = embex.extract_embs(MODEL, f"{OUT}/pbmc3k.dataset", OUT, "pbmc3k_cls_embs")
    print(f"[2] embeddings {embs.shape}  {time.time()-t0:.0f}s")
    X = embs.drop(columns=["cell_type"]).values
    ad = sc.AnnData(X, obs=pd.DataFrame({"cell_type": embs["cell_type"].values}))
    sc.pp.neighbors(ad, use_rep="X"); sc.tl.leiden(ad, resolution=0.5, flavor="igraph", n_iterations=2); sc.tl.umap(ad)
    from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, silhouette_score
    res = {"n_cells": int(ad.n_obs), "emb_dim": int(X.shape[1]),
           "ARI_leiden_vs_markers": float(adjusted_rand_score(ad.obs.cell_type, ad.obs.leiden)),
           "NMI_leiden_vs_markers": float(normalized_mutual_info_score(ad.obs.cell_type, ad.obs.leiden)),
           "ASW_celltype": float(silhouette_score(X, ad.obs.cell_type))}
    sc.pl.umap(ad, color=["cell_type", "leiden"], show=False, save="_geneformer_pbmc3k.png")
    print("[2] zero-shot clustering metrics:", res)

    # ---- 3. in silico deletion of selected genes (cell + gene embeddings) ----
    name2id = pickle.load(open(ENSEMBL_DICTIONARY_FILE, "rb"))
    genes = {g: name2id[g] for g in ["LYZ", "CD74", "GATA3", "SPI1"] if g in name2id}
    print("[3] genes to delete:", genes)
    isp = InSilicoPerturber(perturb_type="delete", genes_to_perturb=list(genes.values()), combos=0,
                            model_type="Pretrained", emb_mode="cls_and_gene", cell_emb_style="mean_pool",
                            max_ncells=300, emb_layer=-1, forward_batch_size=16, nproc=NPROC, model_version="V2")
    ko_dir = f"{OUT}/isp_delete"; shutil.rmtree(ko_dir, ignore_errors=True); os.makedirs(ko_dir)
    isp.perturb_data(MODEL, f"{OUT}/pbmc3k.dataset", ko_dir, "pbmc3k_delete")
    stats = InSilicoPerturberStats(mode="aggregate_gene_shifts", genes_perturbed=list(genes.values()), combos=0, model_version="V2")
    os.makedirs(f"{OUT}/isp_delete_stats", exist_ok=True)
    stats.get_stats(ko_dir, None, f"{OUT}/isp_delete_stats", "pbmc3k_delete")
    print(f"[3] in silico deletion done  {time.time()-t0:.0f}s")

    # ---- 4. goal-state query: deletions that shift CD14 monocytes toward the DC state ----
    cs = {"state_key": "cell_type", "start_state": "CD14 Mono", "goal_state": "DC", "alt_states": ["B", "CD4 T"]}
    embex2 = EmbExtractor(model_type="Pretrained", emb_mode="cls", max_ncells=500, emb_layer=-1,
                          summary_stat="exact_mean", forward_batch_size=16, nproc=NPROC, model_version="V2")
    state_embs = embex2.get_state_embs(cs, MODEL, f"{OUT}/pbmc3k.dataset", OUT, "pbmc3k_state_embs")
    isp2 = InSilicoPerturber(perturb_type="delete", genes_to_perturb="all", combos=0, model_type="Pretrained",
                             emb_mode="cls", cell_states_to_model=cs, state_embs_dict=state_embs,
                             filter_data={"cell_type": ["CD14 Mono"]}, max_ncells=200, emb_layer=-1,
                             forward_batch_size=16, nproc=NPROC, model_version="V2")
    gs_dir = f"{OUT}/isp_goalstate"; shutil.rmtree(gs_dir, ignore_errors=True); os.makedirs(gs_dir)
    isp2.perturb_data(MODEL, f"{OUT}/pbmc3k.dataset", gs_dir, "mono_to_dc")
    stats2 = InSilicoPerturberStats(mode="goal_state_shift", genes_perturbed="all", combos=0, cell_states_to_model=cs, model_version="V2")
    os.makedirs(f"{OUT}/isp_goalstate_stats", exist_ok=True)
    stats2.get_stats(gs_dir, None, f"{OUT}/isp_goalstate_stats", "mono_to_dc")
    print(f"[4] goal-state perturbation done  {time.time()-t0:.0f}s")
    json.dump(res, open(f"{OUT}/metrics.json", "w"), indent=2)
    print("ALL DONE", f"{time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
