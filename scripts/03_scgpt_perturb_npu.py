"""scGPT perturbation prediction on Ascend NPU (adapted from tutorials/Tutorial_Perturbation.ipynb).
Fine-tunes the whole-human checkpoint on the Adamson Perturb-seq (CRISPRi, K562) dataset via GEARS data
loaders, then predicts post-perturbation expression for held-out knockdowns.
Query demonstrated: "what happens to the transcriptome if gene X is knocked down/out?" (supervised, needs Perturb-seq)
Env: EPOCHS (default 3), MAX_SEQ_LEN (1536), BATCH (64)
"""
import sys, os, time, json, copy, warnings
sys.path.insert(0, os.path.dirname(__file__)); import npu_compat

def main():
    npu_compat.report()
    from pathlib import Path
    import numpy as np, torch
    from torch import nn
    from torch_geometric.loader import DataLoader
    from gears import PertData
    from gears.inference import deeper_analysis, non_dropout_analysis
    from gears.utils import create_cell_graph_dataset_for_prediction
    import scgpt as scg
    from scgpt.model import TransformerGenerator
    from scgpt.loss import masked_mse_loss
    from scgpt.tokenizer.gene_tokenizer import GeneVocab
    from scgpt.utils import set_seed, map_raw_id_to_vocab_id, compute_perturbation_metrics
    warnings.filterwarnings("ignore"); set_seed(42)

    ROOT = os.environ.get("SCFM_HOME", "/home/NASER/scFM")
    MODEL_DIR = Path(os.environ.get("SCGPT_MODEL", f"{ROOT}/models/scGPT_human"))
    DATA = f"{ROOT}/input/gears"; data_name = "adamson"
    save_dir = Path(f"{ROOT}/output/scgpt_perturb_{data_name}"); save_dir.mkdir(parents=True, exist_ok=True)
    EPOCHS = int(os.environ.get("EPOCHS", 3)); max_seq_len = int(os.environ.get("MAX_SEQ_LEN", 1536))
    batch_size = eval_batch_size = int(os.environ.get("BATCH", 64))
    pad_token, special_tokens, pad_value, pert_pad_id, include_zero_gene = "<pad>", ["<pad>", "<cls>", "<eoc>"], 0, 0, "all"
    lr, amp, log_interval, early_stop = 1e-4, True, 50, 10
    device = npu_compat.device()
    logger = scg.logger; scg.utils.add_file_handler(logger, save_dir / "run.log")

    pert_data = PertData(DATA); pert_data.load(data_name=data_name)
    pert_data.prepare_split(split="simulation", seed=1)
    pert_data.get_dataloader(batch_size=batch_size, test_batch_size=eval_batch_size)

    vocab = GeneVocab.from_file(MODEL_DIR / "vocab.json")
    for s in special_tokens:
        if s not in vocab: vocab.append_token(s)
    genes = pert_data.adata.var["gene_name"].tolist()
    logger.info(f"match {sum(g in vocab for g in genes)}/{len(genes)} genes in vocab of size {len(vocab)}")
    vocab.set_default_index(vocab["<pad>"])
    gene_ids = np.array([vocab[g] if g in vocab else vocab["<pad>"] for g in genes], dtype=int); n_genes = len(genes)
    cfg = json.load(open(MODEL_DIR / "args.json"))
    model = TransformerGenerator(len(vocab), cfg["embsize"], cfg["nheads"], cfg["d_hid"], cfg["nlayers"],
                                 nlayers_cls=cfg["n_layers_cls"], n_cls=1, vocab=vocab, dropout=0, pad_token=pad_token,
                                 pad_value=pad_value, pert_pad_id=pert_pad_id, use_fast_transformer=False)
    sd = torch.load(MODEL_DIR / "best_model.pt", map_location="cpu")
    # scg.utils.load_pretrained renames flash-attn's fused self_attn.Wqkv.* -> nn.MultiheadAttention in_proj_* (needed on NPU)
    model = scg.utils.load_pretrained(model, sd, prefix=["encoder", "value_encoder", "transformer_encoder"], verbose=False)
    n_loaded = sum(1 for k in model.state_dict() if k.startswith(("encoder", "value_encoder", "transformer_encoder")))
    logger.info(f"loaded pretrained tensors into {n_loaded} encoder/value_encoder/transformer_encoder params")
    model.to(device)
    criterion = masked_mse_loss
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, 1, gamma=0.9)
    scaler = torch.cuda.amp.GradScaler(enabled=amp)  # transfer_to_npu maps this to torch.npu.amp.GradScaler (generic torch.amp scaler fails on NPU)

    def train(model, loader, epoch):
        model.train(); total, t0 = 0.0, time.time()
        for b, bd in enumerate(loader):
            bs = len(bd.y); bd.to(device); x = bd.x
            ori = x[:, 0].view(bs, n_genes); flags = x[:, 1].long().view(bs, n_genes); tgt = bd.y
            ids = torch.arange(n_genes, device=device, dtype=torch.long)
            if len(ids) > max_seq_len: ids = torch.randperm(len(ids), device=device)[:max_seq_len]
            iv, ipf, tv = ori[:, ids], flags[:, ids], tgt[:, ids]
            mids = map_raw_id_to_vocab_id(ids, gene_ids).repeat(bs, 1)
            mask = torch.zeros_like(iv, dtype=torch.bool, device=device)
            with torch.cuda.amp.autocast(enabled=amp):  # -> torch.npu.amp.autocast via shim
                out = model(mids, iv, ipf, src_key_padding_mask=mask, CLS=False, CCE=False, MVC=False, ECS=False)
                loss = criterion(out["mlm_output"], tv, torch.ones_like(iv, dtype=torch.bool))
            model.zero_grad(); scaler.scale(loss).backward(); scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=False)
            scaler.step(optimizer); scaler.update(); total += loss.item()
            if b % log_interval == 0 and b > 0:
                logger.info(f"| epoch {epoch} | {b}/{len(loader)} | ms/batch {(time.time()-t0)*1000/log_interval:.1f} | loss {total/log_interval:.3f}"); total, t0 = 0, time.time()

    def eval_perturb(loader, model):
        model.eval(); pc, pred, truth, pde, tde = [], [], [], [], []
        for bt in loader:
            bt.to(device); pc.extend(bt.pert)
            with torch.no_grad():
                p = model.pred_perturb(bt, include_zero_gene=include_zero_gene, gene_ids=gene_ids, amp=amp); t = bt.y
                pred.extend(p.cpu()); truth.extend(t.cpu())
                for i, de in enumerate(bt.de_idx): pde.append(p[i, de]); tde.append(t[i, de])
        r = {"pert_cat": np.array(pc)}
        for k, v in [("pred", pred), ("truth", truth), ("pred_de", pde), ("truth_de", tde)]: r[k] = torch.stack(v).float().cpu().numpy()
        return r

    ctrl = pert_data.adata[pert_data.adata.obs["condition"] == "ctrl"]
    best_corr, best_model, patience = 0, None, 0
    for epoch in range(1, EPOCHS + 1):
        t0 = time.time(); train(model, pert_data.dataloader["train_loader"], epoch)
        vm = compute_perturbation_metrics(eval_perturb(pert_data.dataloader["val_loader"], model), ctrl)
        logger.info(f"epoch {epoch} val {vm} | {time.time()-t0:.0f}s")
        if vm["pearson"] > best_corr: best_corr, best_model, patience = vm["pearson"], copy.deepcopy(model), 0
        else:
            patience += 1
            if patience >= early_stop: break
        scheduler.step()
    torch.save(best_model.state_dict(), save_dir / "best_model.pt")

    test_res = eval_perturb(pert_data.dataloader["test_loader"], best_model)
    test_metrics = compute_perturbation_metrics(test_res, ctrl); logger.info(f"TEST {test_metrics}")
    deeper = deeper_analysis(pert_data.adata, test_res); nd = non_dropout_analysis(pert_data.adata, test_res)
    sub = {}
    for name, perts in pert_data.subgroup["test_subgroup"].items():
        sub[name] = {m: float(np.mean([deeper[p][m] for p in perts])) for m in ["pearson_delta", "pearson_delta_de"]}
        sub[name].update({m: float(np.mean([nd[p][m] for p in perts])) for m in ["pearson_delta_top20_de_non_dropout", "pearson_top20_de_non_dropout"]})
    logger.info(f"subgroups {sub}")

    # ---- example query: predicted expression change for a knockdown not seen in training ----
    def predict(model, pert_list, pool_size=300):
        gl = pert_data.gene_names.values.tolist(); model.eval(); out = {}
        with torch.no_grad():
            for pert in pert_list:
                cg = create_cell_graph_dataset_for_prediction(pert, ctrl, gl, device, num_samples=pool_size)
                preds = [model.pred_perturb(bd, include_zero_gene, gene_ids=gene_ids, amp=amp) for bd in DataLoader(cg, batch_size=eval_batch_size, shuffle=False)]
                out["_".join(pert)] = np.mean(torch.cat(preds).cpu().numpy(), axis=0)
        return out
    test_perts = [p for p in pert_data.subgroup["test_subgroup"].get("unseen_single", [])][:3]
    example = {}
    for q in test_perts:
        g = q.split("+")[0]; pr = predict(best_model, [[g]])[g]; cm = ctrl.to_df().mean().values
        de_genes = pert_data.adata.uns["top_non_dropout_de_20"][dict(pert_data.adata.obs[["condition", "condition_name"]].values)[q]]
        gene_raw2id = dict(zip(pert_data.adata.var.index.values, pert_data.adata.var.gene_name.values))
        idx = [pert_data.node_map[gene_raw2id[i]] for i in de_genes]
        truth = pert_data.adata[pert_data.adata.obs.condition == q].X.toarray()[:, idx].mean(0) - cm[idx]
        example[q] = {"genes": [gene_raw2id[i] for i in de_genes], "pred_delta": (pr[idx] - cm[idx]).round(3).tolist(), "true_delta": truth.round(3).tolist(),
                      "pearson_delta_top20": float(np.corrcoef(pr[idx] - cm[idx], truth)[0, 1])}
    json.dump({"test_metrics": test_metrics, "subgroups": sub, "examples": example, "epochs": EPOCHS}, open(save_dir / "results.json", "w"), indent=2, default=float)
    print("ALL DONE", test_metrics, sub)


if __name__ == "__main__":
    main()
