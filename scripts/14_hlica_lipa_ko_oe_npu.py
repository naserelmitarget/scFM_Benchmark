"""LIPA knockout (delete token) and overexpression (move token to rank 1) on every HLiCA nucleus with Geneformer V2-104M.
Direct forward passes (no InSilicoPerturber) so that all 7,866 nuclei, every cell type and every gene are covered in one run.
Outputs in output/hlica_lipa/: cells.csv (per-cell cosine shifts), cls_{base,ko,oe}.npy, mean_{base,ko,oe}.npy,
gene_shift_{ko,oe}.csv (per gene x celltype_major: mean cosine of the gene's contextual embedding before vs after, n cells).
Run: ASCEND_RT_VISIBLE_DEVICES=0 python scripts/14_hlica_lipa_ko_oe_npu.py  (about 10-15 min on one NPU)."""
import os, sys, time, pickle
ROOT = "/home/NASER/scFM"; os.chdir(ROOT); sys.path.insert(0, f"{ROOT}/scripts")
OUT = f"{ROOT}/output/hlica_lipa"; DS = f"{ROOT}/output/hlica/hlica.dataset"; MODEL = f"{ROOT}/models/Geneformer/Geneformer-V2-104M"
GENE = "LIPA"; BATCH = 16; MAXLEN = 4096

def run(gene=GENE, out=OUT, batch=BATCH, log=print):
    import npu_compat
    import numpy as np, pandas as pd, torch, torch.nn.functional as F
    from datasets import load_from_disk
    from transformers import BertForMaskedLM
    import geneformer
    from geneformer import TOKEN_DICTIONARY_FILE, ENSEMBL_DICTIONARY_FILE
    os.makedirs(out, exist_ok=True)
    done = all(os.path.exists(f"{out}/{f}") for f in ["cells.csv", "cls_base.npy", "cls_ko.npy", "cls_oe.npy", "gene_shift_ko.csv", "gene_shift_oe.csv"])
    if done: log(f"[14] cached results in {out}"); return out
    td = pickle.load(open(TOKEN_DICTIONARY_FILE, "rb")); name2id = pickle.load(open(ENSEMBL_DICTIONARY_FILE, "rb"))
    tok = td[name2id[gene]]; V = len(td); id2name = {v: k for k, v in pickle.load(open(os.path.join(os.path.dirname(geneformer.__file__), "gene_name_id_dict_gc104M.pkl"), "rb")).items()}
    tok2ens = {v: k for k, v in td.items()}
    ds = load_from_disk(DS); n = len(ds); ct = np.array(ds["celltype_major"]); types = sorted(set(ct)); t_idx = {t: i for i, t in enumerate(types)}
    seqs = ds["input_ids"]; lengths = np.array([len(s) for s in seqs]); order = np.argsort(-lengths)
    dev = npu_compat.device(); model = BertForMaskedLM.from_pretrained(MODEL).bert.to(dev).eval()
    H = model.config.hidden_size
    cls_b, cls_k, cls_o = (np.zeros((n, H), np.float32) for _ in range(3)); mean_b, mean_k, mean_o = (np.zeros((n, H), np.float32) for _ in range(3))
    has = np.array([tok in s for s in seqs]); cos_cls_k = np.full(n, np.nan); cos_cls_o = np.full(n, np.nan); cos_mean_k = np.full(n, np.nan); cos_mean_o = np.full(n, np.nan)
    sums = {k: torch.zeros(len(types), V, device=dev) for k in ("ko", "oe")}; cnts = {k: torch.zeros(len(types), V, device=dev) for k in ("ko", "oe")}

    def perturbed(s, mode):
        s = list(s)
        if tok in s: s.remove(tok)
        if mode == "oe":
            s.insert(1, tok)                       # rank 1, right after <cls>
            if len(s) > MAXLEN: s = s[:MAXLEN - 1] + [s[-1]]   # keep <eos>
        return s

    def forward(batch_seqs):
        L = max(len(s) for s in batch_seqs); ids = torch.zeros(len(batch_seqs), L, dtype=torch.long); am = torch.zeros(len(batch_seqs), L, dtype=torch.long)
        for i, s in enumerate(batch_seqs): ids[i, :len(s)] = torch.tensor(s); am[i, :len(s)] = 1
        with torch.no_grad(): h = model(input_ids=ids.to(dev), attention_mask=am.to(dev)).last_hidden_state
        return h, am.to(dev)

    def pool(h, am):   # mean over gene tokens (exclude <cls>, <eos>, pad)
        m = am.clone().float(); m[:, 0] = 0; m[torch.arange(h.shape[0]), am.sum(1) - 1] = 0
        return (h * m[..., None]).sum(1) / m.sum(1, keepdim=True)

    def gene_shift(h0, s0, h1, s1, key, row):
        a = {t: i for i, t in enumerate(s0)}; common = [(a[t], j, t) for j, t in enumerate(s1) if t in a and t > 3]
        io = torch.tensor([c[0] for c in common], device=dev); ip = torch.tensor([c[1] for c in common], device=dev); tt = torch.tensor([c[2] for c in common], device=dev)
        c = F.cosine_similarity(h0[io], h1[ip], dim=-1)
        sums[key][row].index_add_(0, tt, c); cnts[key][row].index_add_(0, tt, torch.ones_like(c))

    t0 = time.time()
    for bi in range(0, n, batch):
        idx = order[bi:bi + batch]; S = [seqs[i] for i in idx]
        hb, amb = forward(S); cb = hb[:, 0]; mb = pool(hb, amb)
        cls_b[idx] = cb.cpu().numpy(); mean_b[idx] = mb.cpu().numpy()
        # overexpression: every cell
        So = [perturbed(s, "oe") for s in S]; ho, amo = forward(So); co = ho[:, 0]; mo = pool(ho, amo)
        cls_o[idx] = co.cpu().numpy(); mean_o[idx] = mo.cpu().numpy()
        cos_cls_o[idx] = F.cosine_similarity(cb, co).cpu().numpy(); cos_mean_o[idx] = F.cosine_similarity(mb, mo).cpu().numpy()
        for j, i in enumerate(idx): gene_shift(hb[j], S[j], ho[j], So[j], "oe", t_idx[ct[i]])
        # knockout: only cells that carry the gene
        sel = [j for j, i in enumerate(idx) if has[i]]
        if sel:
            Sk = [perturbed(S[j], "ko") for j in sel]; hk, amk = forward(Sk); ck = hk[:, 0]; mk = pool(hk, amk)
            ii = idx[sel]; cls_k[ii] = ck.cpu().numpy(); mean_k[ii] = mk.cpu().numpy()
            cos_cls_k[ii] = F.cosine_similarity(cb[sel], ck).cpu().numpy(); cos_mean_k[ii] = F.cosine_similarity(mb[sel], mk).cpu().numpy()
            for q, j in enumerate(sel): gene_shift(hb[j], S[j], hk[q], Sk[q], "ko", t_idx[ct[idx[j]]])
        if (bi // batch) % 50 == 0: log(f"[14] {bi + len(idx)}/{n} cells, {time.time() - t0:.0f}s")
    cls_k[~has] = cls_b[~has]; mean_k[~has] = mean_b[~has]   # unperturbed cells keep their baseline embedding
    meta = ds.remove_columns(["input_ids"]).to_pandas()
    meta["has_" + gene] = has; meta["cos_cls_ko"] = cos_cls_k; meta["cos_cls_oe"] = cos_cls_o; meta["cos_mean_ko"] = cos_mean_k; meta["cos_mean_oe"] = cos_mean_o
    meta.to_csv(f"{out}/cells.csv")
    for nm, arr in [("cls_base", cls_b), ("cls_ko", cls_k), ("cls_oe", cls_o), ("mean_base", mean_b), ("mean_ko", mean_k), ("mean_oe", mean_o)]: np.save(f"{out}/{nm}.npy", arr)
    for key in ("ko", "oe"):
        s = sums[key].cpu().numpy(); c = cnts[key].cpu().numpy(); rows = []
        for ti, t in enumerate(types):
            nz = np.where(c[ti] > 0)[0]
            rows.append(pd.DataFrame({"celltype_major": t, "token": nz, "ensembl": [tok2ens[k] for k in nz], "gene": [id2name.get(tok2ens[k], tok2ens[k]) for k in nz], "cos_mean": s[ti, nz] / c[ti, nz], "n_cells": c[ti, nz].astype(int)}))
        pd.concat(rows).to_csv(f"{out}/gene_shift_{key}.csv", index=False)
    log(f"[14] done in {time.time() - t0:.0f}s -> {out}"); return out

if __name__ == "__main__":
    os.environ.setdefault("ASCEND_RT_VISIBLE_DEVICES", "0"); run()
