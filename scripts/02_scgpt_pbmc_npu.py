"""scGPT whole-human on Ascend NPU: zero-shot cell embeddings of PBMC3k + gene-embedding (GRN-style) query.
Queries demonstrated:
  Q1  zero-shot cell embedding -> clustering vs marker cell types
  Q2  gene embedding similarity: nearest genes to a query gene in scGPT's gene space (context-free GRN proxy)
"""
import sys, os, time, json
sys.path.insert(0, os.path.dirname(__file__)); import npu_compat

def main():
    npu_compat.report()
    import numpy as np, pandas as pd, scanpy as sc, torch
    import scgpt as scg
    from scgpt.tasks import embed_data
    from scgpt.tokenizer import GeneVocab
    from scgpt.model import TransformerModel

    ROOT = os.environ.get("SCFM_HOME", "/home/NASER/scFM")
    MODEL_DIR = os.environ.get("SCGPT_MODEL", f"{ROOT}/models/scGPT_human")
    OUT = f"{ROOT}/output/scgpt_pbmc3k"; os.makedirs(OUT, exist_ok=True)
    dev = npu_compat.device(); t0 = time.time()

    ad = sc.read_h5ad(f"{ROOT}/input/pbmc3k/pbmc3k.h5ad")
    ad.var["gene_name"] = ad.var_names.values
    # ---- Q1: zero-shot cell embeddings (CLS token) ----
    emb_ad = embed_data(ad, MODEL_DIR, gene_col="gene_name", max_length=1200, batch_size=64,
                        obs_to_save=["cell_type"], device=dev, use_fast_transformer=False, return_new_adata=True)
    X = emb_ad.X; print(f"[1] embeddings {X.shape}  {time.time()-t0:.0f}s")
    sc.pp.neighbors(emb_ad, use_rep="X"); sc.tl.leiden(emb_ad, resolution=0.5, flavor="igraph", n_iterations=2); sc.tl.umap(emb_ad)
    from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, silhouette_score
    res = {"n_cells": int(emb_ad.n_obs), "emb_dim": int(X.shape[1]),
           "ARI_leiden_vs_markers": float(adjusted_rand_score(emb_ad.obs.cell_type, emb_ad.obs.leiden)),
           "NMI_leiden_vs_markers": float(normalized_mutual_info_score(emb_ad.obs.cell_type, emb_ad.obs.leiden)),
           "ASW_celltype": float(silhouette_score(X, emb_ad.obs.cell_type))}
    sc.pl.umap(emb_ad, color=["cell_type", "leiden"], show=False, save="_scgpt_pbmc3k.png")
    print("[1] zero-shot clustering metrics:", res)
    emb_ad.write_h5ad(f"{OUT}/pbmc3k_scgpt_embs.h5ad")

    # ---- Q2: gene embeddings from the pretrained gene-token table (zero-shot, context-free) ----
    vocab = GeneVocab.from_file(f"{MODEL_DIR}/vocab.json")
    cfg = json.load(open(f"{MODEL_DIR}/args.json"))
    model = TransformerModel(ntoken=len(vocab), d_model=cfg["embsize"], nhead=cfg["nheads"], d_hid=cfg["d_hid"],
                             nlayers=cfg["nlayers"], vocab=vocab, pad_token="<pad>", pad_value=-2, n_input_bins=cfg["n_bins"],
                             use_fast_transformer=False)
    sd = torch.load(f"{MODEL_DIR}/best_model.pt", map_location="cpu")
    model = scg.utils.load_pretrained(model, sd, verbose=False)  # maps fused Wqkv -> in_proj for the non-flash path
    model = model.to(dev).eval()
    genes_in = [g for g in ad.var_names if g in vocab]
    ids = torch.tensor([vocab[g] for g in genes_in], device=dev)
    with torch.no_grad():
        G = model.encoder(ids).float().cpu().numpy()
    G = G / np.linalg.norm(G, axis=1, keepdims=True)
    gdf = pd.DataFrame(G, index=genes_in)
    def nearest(g, k=10):
        s = gdf.values @ gdf.loc[g].values; o = np.argsort(-s)[1:k+1]; return [(genes_in[i], round(float(s[i]),3)) for i in o]
    near = {g: nearest(g) for g in ["CD3E", "MS4A1", "LYZ", "GATA1", "TP53"] if g in gdf.index}
    for g, v in near.items(): print(f"[2] nearest to {g}: {v}")
    json.dump({"metrics": res, "nearest_genes": near}, open(f"{OUT}/results.json", "w"), indent=2)
    print("ALL DONE", f"{time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
