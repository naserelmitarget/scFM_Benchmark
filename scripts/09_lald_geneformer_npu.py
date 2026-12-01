"""Geneformer V2-104M on the LAL-D liver (3 homozygous LIPA c.607G>A donors) vs healthy liver nuclei (17 donors).
 A  zero-shot CLS embeddings: does LAL-D separate from controls inside each cell type? (donor-held-out)
 B  fine-tune a LAL-D-vs-Control cell classifier (donor-split)
 C  in silico LIPA deletion in CONTROL hepatocytes with the fine-tuned model: does it shift cells toward the LAL-D
    state, and where does LIPA rank among all genes? which genes move when LIPA is deleted vs the real DEGs?
 D  reverse scan: which single-gene deletions move LAL-D hepatocytes back toward Control (candidate targets)?
Env: CELLS_PER_DONOR (300), SCAN_CELLS (100), EPOCHS (1), FREEZE (6)"""
import sys, os, time, json, shutil, pickle, glob
sys.path.insert(0, os.path.dirname(__file__)); import npu_compat

def main():
    npu_compat.report()
    import numpy as np, pandas as pd, scanpy as sc, torch
    from scipy.stats import fisher_exact
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold
    from sklearn.metrics import balanced_accuracy_score, silhouette_score
    from geneformer import TranscriptomeTokenizer, EmbExtractor, InSilicoPerturber, InSilicoPerturberStats, Classifier
    from geneformer import ENSEMBL_DICTIONARY_FILE
    ROOT = os.environ.get("SCFM_HOME", "/home/NASER/scFM"); MODEL = f"{ROOT}/models/Geneformer/Geneformer-V2-104M"
    OUT = f"{ROOT}/output/lald_geneformer"; os.makedirs(OUT, exist_ok=True); NPROC = 8; t0 = time.time()
    CPD = int(os.environ.get("CELLS_PER_DONOR", 300)); SCAN = int(os.environ.get("SCAN_CELLS", 100))
    rng = np.random.default_rng(0)

    # ---------- data: balanced subsample per donor x major cell type ----------
    if not os.path.exists(f"{OUT}/lald.dataset"):
        a = sc.read_h5ad(f"{ROOT}/input/LALD/liver_all.h5ad"); a = a[~a.obs["mixed"]].copy()
        keep = []
        for (d, ct), idx in a.obs.groupby(["donor", "celltype_major"]).indices.items():
            cap = CPD * (3 if a.obs["group"].iloc[idx[0]] == "LALD" else 1)   # 3 LAL-D donors vs 17 controls
            keep.extend(rng.choice(idx, min(len(idx), cap), replace=False))
        a = a[np.sort(keep)].copy(); a.var.index = a.var["ensembl_id"].values
        print("[0] subsample", a.shape); print(a.obs.groupby(["group", "celltype_major"]).size().unstack(fill_value=0))
        os.makedirs(f"{OUT}/h5ad_in", exist_ok=True); a.write_h5ad(f"{OUT}/h5ad_in/lald.h5ad")
        tk = TranscriptomeTokenizer({"group": "group", "donor": "donor", "celltype_major": "celltype_major", "dataset": "dataset"}, nproc=NPROC, model_version="V2")
        tk.tokenize_data(f"{OUT}/h5ad_in", OUT, "lald", file_format="h5ad")
    print(f"[0] tokenized  {time.time()-t0:.0f}s")

    # ---------- A: zero-shot embeddings ----------
    res = {}
    if not os.path.exists(f"{OUT}/lald_cls_embs.csv"):
        EmbExtractor(model_type="Pretrained", emb_mode="cls", max_ncells=None, emb_layer=-1, emb_label=["group", "donor", "celltype_major", "dataset"],
                     forward_batch_size=16, nproc=NPROC, model_version="V2").extract_embs(MODEL, f"{OUT}/lald.dataset", OUT, "lald_cls_embs")
    embs = pd.read_csv(f"{OUT}/lald_cls_embs.csv", index_col=0)
    lab = embs[["group", "donor", "celltype_major", "dataset"]]; X = embs.drop(columns=lab.columns).values
    A = {}
    for ct in sorted(lab.celltype_major.unique()):
        m = (lab.celltype_major == ct).values
        if (lab.group[m] == "LALD").sum() < 30 or (lab.group[m] == "Control").sum() < 30: continue
        y = (lab.group[m] == "LALD").values.astype(int); g = lab.donor[m].values; Xi = X[m]
        pred = np.zeros_like(y, dtype=float)
        for tr, te in GroupKFold(n_splits=3).split(Xi, y, g):
            if len(set(y[tr])) < 2: continue
            pred[te] = LogisticRegression(max_iter=2000, class_weight="balanced").fit(Xi[tr], y[tr]).predict(Xi[te])
        ctrl = m & (lab.group == "Control").values; yl = (lab.dataset[ctrl] == "Control_Andrews2022").values.astype(int)
        lab_sil = float(silhouette_score(X[ctrl], yl)) if len(set(yl)) == 2 else np.nan
        A[ct] = {"n": int(m.sum()), "silhouette_LALD_vs_Control": float(silhouette_score(Xi, y)),
                 "donor_heldout_balanced_acc": float(balanced_accuracy_score(y, pred)), "silhouette_Andrews_vs_Watson_within_controls": lab_sil}
    print("[A] zero-shot:", json.dumps(A, indent=1)); res["A_zero_shot"] = A

    # ---------- B: fine-tune LAL-D vs Control classifier with donor split ----------
    donors = sorted(lab.donor.unique()); lald_d = [d for d in donors if d.startswith("D")]; ctrl_d = [d for d in donors if d not in lald_d]
    test_ids = [lald_d[-1]] + ctrl_d[::4]; eval_ids = [lald_d[-2]] + ctrl_d[1::4]; train_ids = [d for d in donors if d not in test_ids + eval_ids]
    print("[B] donors train/eval/test:", train_ids, eval_ids, test_ids)
    cdir = f"{OUT}/classifier"; os.makedirs(cdir, exist_ok=True); pref = "lald_vs_ctrl"
    model_dirs = glob.glob(f"{cdir}/*_geneformer_cellClassifier_{pref}/ksplit1")
    if not model_dirs:
        cc = Classifier(classifier="cell", cell_state_dict={"state_key": "group", "states": "all"},
                        training_args={"num_train_epochs": float(os.environ.get("EPOCHS", 1)), "learning_rate": 5e-5, "lr_scheduler_type": "linear", "warmup_steps": 50,
                                       "weight_decay": 0.01, "per_device_train_batch_size": 2, "gradient_accumulation_steps": 4, "per_device_eval_batch_size": 4, "gradient_checkpointing": True, "seed": 42, "report_to": "none"},
                        max_ncells=None, max_ncells_per_class=4000, freeze_layers=int(os.environ.get("FREEZE", 6)), num_crossval_splits=1,
                        forward_batch_size=16, model_version="V2", nproc=NPROC)
        cc.prepare_data(input_data_file=f"{OUT}/lald.dataset", output_directory=cdir, output_prefix=pref,
                        split_id_dict={"attr_key": "donor", "train": train_ids + eval_ids, "test": test_ids})
        cc.validate(model_directory=MODEL, prepared_input_data_file=f"{cdir}/{pref}_labeled_train.dataset", id_class_dict_file=f"{cdir}/{pref}_id_class_dict.pkl",
                    output_directory=cdir, output_prefix=pref, split_id_dict={"attr_key": "donor", "train": train_ids, "eval": eval_ids})
        model_dirs = glob.glob(f"{cdir}/*_geneformer_cellClassifier_{pref}/ksplit1")
    CLS = model_dirs[0]; print("[B] classifier:", CLS, f"{time.time()-t0:.0f}s")
    cc2 = Classifier(classifier="cell", cell_state_dict={"state_key": "group", "states": "all"}, forward_batch_size=16, model_version="V2", nproc=NPROC)
    mt = cc2.evaluate_saved_model(model_directory=CLS, id_class_dict_file=f"{cdir}/{pref}_id_class_dict.pkl", test_data_file=f"{cdir}/{pref}_labeled_test.dataset",
                                  output_directory=cdir, output_prefix=pref)
    res["B_classifier_test_heldout_donors"] = {k: (float(v) if isinstance(v, (int, float, np.floating)) else str(v)[:300]) for k, v in mt.items() if k != "all_roc_metrics"}
    print("[B] held-out donor test metrics:", res["B_classifier_test_heldout_donors"])

    # ---------- real DEGs for comparison ----------
    name2id = pickle.load(open(ENSEMBL_DICTIONARY_FILE, "rb")); id2name = {v: k for k, v in name2id.items()}
    deg = pd.read_csv(f"{ROOT}/input/LALD/real_DE/15_7_DEGs_found_by_both_parts.csv")
    hep_up = set(deg[(deg.celltype == "Hepatocyte") & deg.direction.str.startswith("up")].gene); hep_dn = set(deg[(deg.celltype == "Hepatocyte") & deg.direction.str.startswith("down")].gene)
    def enrich(top, universe, truth):
        top, universe, truth = set(top), set(universe), set(truth) & set(universe)
        a = len(top & truth); b = len(top - truth); c = len(truth - top); d = len(universe - top - truth)
        odds, p = fisher_exact([[a, b], [c, d]], alternative="greater"); return {"overlap": a, "n_top": len(top), "n_truth_in_universe": len(truth), "odds_ratio": float(odds), "p": float(p)}
    LIPA = name2id["LIPA"]
    cs_fwd = {"state_key": "group", "start_state": "Control", "goal_state": "LALD", "alt_states": []}
    def state_embs(cs, filt):
        return EmbExtractor(model_type="CellClassifier", num_classes=2, filter_data=filt, max_ncells=2000, emb_layer=0, summary_stat="exact_mean",
                            forward_batch_size=16, nproc=NPROC, model_version="V2").get_state_embs(cs, CLS, f"{OUT}/lald.dataset", OUT, "state_embs_" + cs["goal_state"])
    def scan(tag, cs, filt, genes, n_cells, emb_mode="cls"):
        d = f"{OUT}/isp_{tag}"; shutil.rmtree(d, ignore_errors=True); os.makedirs(d); os.makedirs(d + "_stats", exist_ok=True)
        # goal-state runs: the state embeddings need cells of BOTH states (no filter on the state key); the perturbation itself keeps the full filter
        se = state_embs(cs, {k: v for k, v in filt.items() if k != cs["state_key"]}) if cs else None
        InSilicoPerturber(perturb_type="delete", genes_to_perturb=genes, combos=0, model_type="CellClassifier", num_classes=2, emb_mode=emb_mode,
                          filter_data=filt, cell_states_to_model=cs, state_embs_dict=se, max_ncells=n_cells, emb_layer=0, forward_batch_size=16,
                          nproc=NPROC, model_version="V2").perturb_data(CLS, f"{OUT}/lald.dataset", d, tag)
        mode = "goal_state_shift" if cs else "aggregate_gene_shifts"
        InSilicoPerturberStats(mode=mode, genes_perturbed=genes, combos=0, cell_states_to_model=cs, model_version="V2").get_stats(d, None, d + "_stats", tag)
        return pd.read_csv(glob.glob(d + "_stats/*.csv")[0])
    hep_ctrl = {"group": ["Control"], "celltype_major": ["Hepatocyte"]}; hep_lald = {"group": ["LALD"], "celltype_major": ["Hepatocyte"]}

    # ---------- C1: all-gene deletion scan in control hepatocytes toward LAL-D: where does LIPA rank? ----------
    df = scan("ctrl_hep_toward_LALD", cs_fwd, hep_ctrl, "all", SCAN)
    df = df.sort_values("Shift_to_goal_end", ascending=False).reset_index(drop=True); df["rank"] = np.arange(1, len(df) + 1)
    lipa = df[df.Ensembl_ID == LIPA]
    res["C1_LIPA_rank_toward_LALD"] = {"n_genes": int(len(df)), "LIPA_rank": int(lipa["rank"].iloc[0]) if len(lipa) else None,
                                       "LIPA_shift": float(lipa.Shift_to_goal_end.iloc[0]) if len(lipa) else None, "LIPA_FDR": float(lipa.Goal_end_FDR.iloc[0]) if len(lipa) else None,
                                       "LIPA_n_cells": int(lipa.N_Detections.iloc[0]) if len(lipa) else 0, "top20": df.Gene_name.head(20).tolist()}
    univ = [id2name.get(e, e) for e in df.Ensembl_ID]
    res["C1_top200_vs_real_hep_DEGs_down"] = enrich(df.Gene_name.head(200), univ, hep_dn); res["C1_top200_vs_real_hep_DEGs_up"] = enrich(df.Gene_name.head(200), univ, hep_up)
    print("[C1]", json.dumps(res["C1_LIPA_rank_toward_LALD"]), res["C1_top200_vs_real_hep_DEGs_down"], f"{time.time()-t0:.0f}s")

    # ---------- C2: LIPA-only deletion in control hepatocytes, which genes move? (cls_and_gene) ----------
    df2 = scan("ctrl_hep_LIPA_del", None, hep_ctrl, [LIPA], 1000, emb_mode="cls_and_gene")
    g2 = df2[df2.Affected != "cell_emb"].sort_values("Cosine_sim_mean").reset_index(drop=True)
    res["C2_LIPA_deletion_affected_genes"] = {"n_cells_with_LIPA": int(df2[df2.Affected == "cell_emb"].N_Detections.iloc[0]) if (df2.Affected == "cell_emb").any() else 0,
                                              "cell_emb_cosine": float(df2[df2.Affected == "cell_emb"].Cosine_sim_mean.iloc[0]) if (df2.Affected == "cell_emb").any() else None,
                                              "top30_most_shifted": g2.Affected_gene_name.head(30).tolist(),
                                              "top200_vs_real_hep_DEGs_all": enrich(g2.Affected_gene_name.head(200), g2.Affected_gene_name, hep_up | hep_dn)}
    print("[C2]", json.dumps(res["C2_LIPA_deletion_affected_genes"])[:800], f"{time.time()-t0:.0f}s")

    # ---------- D: reverse scan, LAL-D hepatocytes toward Control ----------
    cs_rev = {"state_key": "group", "start_state": "LALD", "goal_state": "Control", "alt_states": []}
    df3 = scan("lald_hep_toward_Control", cs_rev, hep_lald, "all", SCAN).sort_values("Shift_to_goal_end", ascending=False).reset_index(drop=True)
    univ3 = [id2name.get(e, e) for e in df3.Ensembl_ID]
    res["D_reverse_top30"] = df3.Gene_name.head(30).tolist(); res["D_top200_vs_real_hep_DEGs_up"] = enrich(df3.Gene_name.head(200), univ3, hep_up)
    res["D_n_sig_FDR05"] = int((df3.Goal_end_FDR < 0.05).sum())
    print("[D]", res["D_reverse_top30"][:15], res["D_top200_vs_real_hep_DEGs_up"], f"{time.time()-t0:.0f}s")
    json.dump(res, open(f"{OUT}/results.json", "w"), indent=2, default=str); print("ALL DONE", f"{time.time()-t0:.0f}s")

if __name__ == "__main__":
    main()
