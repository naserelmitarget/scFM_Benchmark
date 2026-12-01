"""Tahoe-x1 (70M; Apache-2.0; 266M-cell pretraining incl. Tahoe-100M drug screen) on Ascend NPU.
The released code only supports llm-foundry's flash-attention path; here the config is overridden to
llm-foundry's plain-torch attention (`attn_impl: torch`) which exists in the registry and needs no CUDA kernels.
  Q1  zero-shot cell embeddings of PBMC3k (+ gene embeddings)
Env: TX1_SIZE (70m|1b|3b, default 70m), BATCH (default 16), TX1_PRECISION (fp32|bf16, default fp32)
"""
import sys, os, time, json
sys.path.insert(0, os.path.dirname(__file__)); import npu_compat

def main():
    npu_compat.report()
    import numpy as np, scanpy as sc, torch
    from omegaconf import OmegaConf as om
    from safetensors.torch import load_file
    from tahoe_x1.model import ComposerTX
    from tahoe_x1.tokenizer import GeneVocab
    from tahoe_x1.tasks.emb_extractor import get_batch_embeddings
    ROOT = os.environ.get("SCFM_HOME", "/home/NASER/scFM"); SIZE = os.environ.get("TX1_SIZE", "70m")
    MD = f"{ROOT}/models/Tahoe-x1/{SIZE}-model"; OUT = f"{ROOT}/output/tahoe_pbmc3k"; os.makedirs(OUT, exist_ok=True)
    dev = npu_compat.device(); t0 = time.time()
    vocab = GeneVocab.from_file(f"{MD}/vocab.json"); collator_cfg = om.load(f"{MD}/collator_config.yml"); model_cfg = om.load(f"{MD}/model_config.yml")
    print("[0] original attn_config:", dict(model_cfg["attn_config"]), "| precision:", model_cfg.get("precision"))
    model_cfg["attn_config"]["attn_impl"] = "torch"; model_cfg["attn_config"]["use_attn_mask"] = False  # NPU: no flash-attn; keep the trained mask-free setting (padding handled via attn_bias patch in blocks.py)
    model_cfg["do_mlm"] = False; model_cfg["return_gene_embeddings"] = True; model_cfg["precision"] = os.environ.get("TX1_PRECISION", "fp32")
    strict = True
    if collator_cfg.get("use_chem_token", False):
        collator_cfg["use_chem_token"] = False; model_cfg.pop("chemical_encoder", None); collator_cfg.pop("drug_to_id_path", None); strict = False
    model = ComposerTX(model_config=model_cfg, collator_config=collator_cfg)
    res = model.load_state_dict(load_file(f"{MD}/model.safetensors"), strict=strict); print("[0] load_state_dict:", res)
    model = model.to(dev).eval(); n_par = sum(p.numel() for p in model.parameters()); print(f"[0] params {n_par/1e6:.1f}M on {dev}")

    ad = sc.read_h5ad(f"{ROOT}/input/pbmc3k/pbmc3k.h5ad")
    ad.var["id_in_vocab"] = [vocab[g] if g in vocab else -1 for g in ad.var["ensembl_id"]]
    keep = ad.var["id_in_vocab"] >= 0; print(f"[1] {keep.sum()}/{ad.n_vars} genes in Tahoe vocab"); ad = ad[:, keep].copy()
    cell_embs, gene_embs = get_batch_embeddings(adata=ad, model=model.model if hasattr(model, "model") else model, vocab=vocab, model_cfg=model_cfg,
                                                collator_cfg=collator_cfg, batch_size=int(os.environ.get("BATCH", 16)), num_workers=0, prefetch_factor=None,
                                                max_length=2048, return_gene_embeddings=True)
    X = np.asarray(cell_embs); print(f"[1] cell embeddings {X.shape}  {time.time()-t0:.0f}s")
    emb = sc.AnnData(X, obs=ad.obs[["cell_type"]].copy())
    sc.pp.neighbors(emb, use_rep="X"); sc.tl.leiden(emb, resolution=0.5, flavor="igraph", n_iterations=2); sc.tl.umap(emb)
    from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, silhouette_score
    out = {"model": f"Tahoe-x1-{SIZE}", "params_M": round(n_par/1e6, 1), "n_cells": int(emb.n_obs), "emb_dim": int(X.shape[1]),
           "ARI_leiden_vs_markers": float(adjusted_rand_score(emb.obs.cell_type, emb.obs.leiden)),
           "NMI_leiden_vs_markers": float(normalized_mutual_info_score(emb.obs.cell_type, emb.obs.leiden)),
           "ASW_celltype": float(silhouette_score(X, emb.obs.cell_type)), "seconds": round(time.time()-t0)}
    sc.pl.umap(emb, color=["cell_type", "leiden"], show=False, save=f"_tahoe{SIZE}_pbmc3k.png"); print("[1] metrics:", out)
    # gene-embedding neighbours (zero-shot GRN proxy), same genes as the scGPT test
    G = np.asarray(gene_embs); genes = list(ad.var_names)
    if G.shape[0] != len(genes):  # gene embeddings are vocabulary-indexed -> select this dataset's genes
        G = G[ad.var["id_in_vocab"].values.astype(int)]
    if G.shape[0] == len(genes):
        G = np.nan_to_num(G)  # genes absent from every batch have a 0/0 mean embedding
        Gn = G / (np.linalg.norm(G, axis=1, keepdims=True) + 1e-9); near = {}
        for q in ["CD3E", "MS4A1", "LYZ"]:
            if q in genes:
                s = Gn @ Gn[genes.index(q)]; o = np.argsort(-s)[1:11]; near[q] = [(genes[i], round(float(s[i]), 3)) for i in o]; print(f"[2] nearest to {q}:", near[q])
        out["nearest_genes"] = near
    json.dump(out, open(f"{OUT}/results.json", "w"), indent=2); print("ALL DONE", f"{time.time()-t0:.0f}s")

if __name__ == "__main__":
    main()
