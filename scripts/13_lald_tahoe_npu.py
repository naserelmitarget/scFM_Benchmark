"""Tahoe-x1 zero-shot embeddings on the LAL-D liver subsample (same nuclei/metrics as the Geneformer and Stack tests).
Env: TX1_SIZE (70m|1b|3b), BATCH (16), TX1_PRECISION (fp32)"""
import sys, os, time, json
sys.path.insert(0, os.path.dirname(__file__)); import npu_compat

def main():
    npu_compat.report()
    import numpy as np, pandas as pd, scanpy as sc, torch
    from omegaconf import OmegaConf as om
    from safetensors.torch import load_file
    from tahoe_x1.model import ComposerTX
    from tahoe_x1.tokenizer import GeneVocab
    from tahoe_x1.tasks.emb_extractor import get_batch_embeddings
    from sklearn.linear_model import LogisticRegression; from sklearn.model_selection import GroupKFold
    from sklearn.metrics import balanced_accuracy_score, silhouette_score
    ROOT = os.environ.get("SCFM_HOME", "/home/NASER/scFM"); SIZE = os.environ.get("TX1_SIZE", "70m"); MD = f"{ROOT}/models/Tahoe-x1/{SIZE}-model"
    OUT = f"{ROOT}/output/lald_tahoe"; os.makedirs(OUT, exist_ok=True); dev = npu_compat.device(); t0 = time.time()
    vocab = GeneVocab.from_file(f"{MD}/vocab.json"); collator_cfg = om.load(f"{MD}/collator_config.yml"); model_cfg = om.load(f"{MD}/model_config.yml")
    model_cfg["attn_config"]["attn_impl"] = "torch"; model_cfg["attn_config"]["use_attn_mask"] = False
    model_cfg["do_mlm"] = False; model_cfg["return_gene_embeddings"] = False; model_cfg["precision"] = os.environ.get("TX1_PRECISION", "fp32"); strict = True
    if collator_cfg.get("use_chem_token", False):
        collator_cfg["use_chem_token"] = False; model_cfg.pop("chemical_encoder", None); collator_cfg.pop("drug_to_id_path", None); strict = False
    model = ComposerTX(model_config=model_cfg, collator_config=collator_cfg); print("[0]", model.load_state_dict(load_file(f"{MD}/model.safetensors"), strict=strict))
    model = model.to(dev).eval(); n_par = sum(p.numel() for p in model.parameters()); print(f"[0] Tahoe-x1-{SIZE} {n_par/1e6:.0f}M params on {dev}")
    a = sc.read_h5ad(f"{ROOT}/output/lald_geneformer/h5ad_in/lald.h5ad"); a.var["id_in_vocab"] = [vocab[g] if g in vocab else -1 for g in a.var["ensembl_id"]]
    a = a[:, a.var["id_in_vocab"] >= 0].copy(); print(f"[1] {a.shape[0]} nuclei, {a.shape[1]} genes in vocab")
    X = np.asarray(get_batch_embeddings(adata=a, model=model.model if hasattr(model, "model") else model, vocab=vocab, model_cfg=model_cfg, collator_cfg=collator_cfg,
                                        batch_size=int(os.environ.get("BATCH", 16)), num_workers=0, prefetch_factor=None, max_length=2048, return_gene_embeddings=False))
    np.save(f"{OUT}/emb_{SIZE}.npy", X); print(f"[1] embeddings {X.shape}  {time.time()-t0:.0f}s")
    A = {}
    for ct in sorted(a.obs.celltype_major.unique()):
        m = (a.obs.celltype_major == ct).values; y = (a.obs.group[m] == "LALD").values.astype(int)
        if y.sum() < 30 or (1 - y).sum() < 30: continue
        g = a.obs.donor[m].values; Xi = X[m]; pred = np.zeros_like(y, dtype=float)
        for tr, te in GroupKFold(n_splits=3).split(Xi, y, g):
            if len(set(y[tr])) < 2: continue
            pred[te] = LogisticRegression(max_iter=2000, class_weight="balanced").fit(Xi[tr], y[tr]).predict(Xi[te])
        ctrl = m & (a.obs.group == "Control").values; yl = (a.obs.dataset[ctrl] == "Control_Andrews2022").values.astype(int)
        A[ct] = {"n": int(m.sum()), "silhouette_LALD_vs_Control": float(silhouette_score(Xi, y)), "donor_heldout_balanced_acc": float(balanced_accuracy_score(y, pred)),
                 "silhouette_Andrews_vs_Watson_within_controls": float(silhouette_score(X[ctrl], yl)) if len(set(yl)) == 2 else None}
    print(f"[A] Tahoe-x1-{SIZE}:", json.dumps(A, indent=1)); json.dump({"model": f"Tahoe-x1-{SIZE}", "params_M": round(n_par/1e6), "seconds": round(time.time()-t0), "A_zero_shot": A}, open(f"{OUT}/results_{SIZE}.json", "w"), indent=2)
    print("ALL DONE", f"{time.time()-t0:.0f}s")

if __name__ == "__main__":
    main()
