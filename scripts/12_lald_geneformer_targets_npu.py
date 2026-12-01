"""Geneformer (pretrained V2-104M, no fine-tuning) single-gene deletions in LAL-D vs healthy hepatocytes, cls_and_gene mode:
HMGCR deletion = mechanistic statin proxy; LIPA deletion = disease-gene loss. Readout: which genes' embeddings shift most,
and whether the shifted set is enriched for SREBP2/cholesterol genes and for your real LAL-D hepatocyte DEGs.
Uses the tokenized dataset of script 09 (output/lald_geneformer/lald.dataset). Env: N_CELLS (800)."""
import sys, os, time, json, shutil, pickle, glob
sys.path.insert(0, os.path.dirname(__file__)); import npu_compat

def main():
    npu_compat.report()
    import numpy as np, pandas as pd
    from scipy.stats import fisher_exact
    from geneformer import InSilicoPerturber, InSilicoPerturberStats, ENSEMBL_DICTIONARY_FILE
    ROOT = os.environ.get("SCFM_HOME", "/home/NASER/scFM"); MODEL = f"{ROOT}/models/Geneformer/Geneformer-V2-104M"
    DS = f"{ROOT}/output/lald_geneformer/lald.dataset"; OUT = f"{ROOT}/output/lald_geneformer_targets"; os.makedirs(OUT, exist_ok=True); N = int(os.environ.get("N_CELLS", 800)); t0 = time.time()
    name2id = pickle.load(open(ENSEMBL_DICTIONARY_FILE, "rb"))
    deg = pd.read_csv(f"{ROOT}/input/LALD/real_DE/15_7_DEGs_found_by_both_parts.csv"); hep = deg[deg.celltype == "Hepatocyte"]
    hep_up, hep_dn = set(hep[hep.direction.str.startswith("up")].gene), set(hep[hep.direction.str.startswith("down")].gene)
    srebp = {"HMGCR", "HMGCS1", "LDLR", "INSIG1", "SQLE", "FDFT1", "MVD", "MVK", "IDI1", "FDPS", "LSS", "CYP51A1", "DHCR7", "DHCR24", "SC5D", "MSMO1", "NSDHL", "HSD17B7", "ACAT2", "PCSK9", "SREBF2", "STARD4", "TMEM97", "ACLY", "FASN", "SCD", "ELOVL6"}
    def enrich(top, universe, truth):
        top, universe, truth = set(top), set(universe), set(truth) & set(universe); a = len(top & truth); b = len(top - truth); c = len(truth - top); d = len(universe - top - truth)
        o, p = fisher_exact([[a, b], [c, d]], alternative="greater"); return {"overlap": a, "n_top": len(top), "n_truth": len(truth), "odds": round(float(o), 2), "p": float(p)}
    res = {}
    for gene in ["HMGCR", "LIPA"]:
        for grp in ["LALD", "Control"]:
            tag = f"{gene}_del_{grp}_hep"; d = f"{OUT}/isp_{tag}"; shutil.rmtree(d, ignore_errors=True); os.makedirs(d); os.makedirs(d + "_stats", exist_ok=True)
            InSilicoPerturber(perturb_type="delete", genes_to_perturb=[name2id[gene]], combos=0, model_type="Pretrained", emb_mode="cls_and_gene",
                              filter_data={"group": [grp], "celltype_major": ["Hepatocyte"]}, max_ncells=N, emb_layer=-1, forward_batch_size=16, nproc=8, model_version="V2").perturb_data(MODEL, DS, d, tag)
            InSilicoPerturberStats(mode="aggregate_gene_shifts", genes_perturbed=[name2id[gene]], combos=0, model_version="V2").get_stats(d, None, d + "_stats", tag)
            df = pd.read_csv(glob.glob(d + "_stats/*.csv")[0]); cell = df[df.Affected == "cell_emb"]; g = df[df.Affected != "cell_emb"].sort_values("Cosine_sim_mean").reset_index(drop=True)
            g = g[g.N_Detections >= max(5, int(cell.N_Detections.iloc[0]) // 10)] if len(cell) else g
            r = {"n_cells_expressing": int(cell.N_Detections.iloc[0]) if len(cell) else 0, "cell_emb_cosine_after_deletion": float(cell.Cosine_sim_mean.iloc[0]) if len(cell) else None,
                 "top30_shifted_genes": g.Affected_gene_name.head(30).tolist(),
                 "top200_vs_SREBP2_cholesterol_set": enrich(g.Affected_gene_name.head(200), g.Affected_gene_name, srebp),
                 "top200_vs_real_hep_DEGs_up": enrich(g.Affected_gene_name.head(200), g.Affected_gene_name, hep_up), "top200_vs_real_hep_DEGs_down": enrich(g.Affected_gene_name.head(200), g.Affected_gene_name, hep_dn),
                 "SREBP2_genes_in_top200": sorted(set(g.Affected_gene_name.head(200)) & srebp)}
            res[tag] = r; print(f"[{tag}]", json.dumps(r)[:900], f"{time.time()-t0:.0f}s"); json.dump(res, open(f"{OUT}/results.json", "w"), indent=2, default=str)
    print("ALL DONE", f"{time.time()-t0:.0f}s")

if __name__ == "__main__":
    main()
