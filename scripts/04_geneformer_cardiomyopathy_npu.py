"""Geneformer DISEASE -> THERAPEUTIC-TARGET demo on Ascend NPU (reproduces examples/in_silico_perturbation.ipynb).
Data: human heart snRNA-seq cardiomyocytes, disease in {dcm, hcm, nf} (dilated / hypertrophic cardiomyopathy / non-failing),
      already tokenized with the V1 (30M) dictionary.   Model: V1-10M fine-tuned 3-class disease classifier.
Query: "which single-gene deletions shift DCM cardiomyocytes toward the non-failing state?"  (=> candidate targets)
Env: MAX_CELLS (default 300) controls how many DCM cells are perturbed (all ~20k genes x cells => cost).
"""
import sys, os, time, shutil
sys.path.insert(0, os.path.dirname(__file__)); import npu_compat

def main():
    npu_compat.report()
    from geneformer import EmbExtractor, InSilicoPerturber, InSilicoPerturberStats
    ROOT = os.environ.get("SCFM_HOME", "/home/NASER/scFM")
    MODEL = f"{ROOT}/models/Geneformer/fine_tuned_models/Geneformer-V1-10M_CellClassifier_cardiomyopathies_220224"
    DATA = f"{ROOT}/input/geneformer_cardiomyopathy/human_dcm_hcm_nf.dataset"
    OUT = f"{ROOT}/output/geneformer_cardiomyopathy"; os.makedirs(OUT, exist_ok=True)
    MAX_CELLS = int(os.environ.get("MAX_CELLS", 300)); NPROC = 16; t0 = time.time()
    cs = {"state_key": "disease", "start_state": "dcm", "goal_state": "nf", "alt_states": ["hcm"]}
    filt = {"cell_type": ["Cardiomyocyte1", "Cardiomyocyte2", "Cardiomyocyte3"]}

    embex = EmbExtractor(model_type="CellClassifier", num_classes=3, filter_data=filt, max_ncells=1000, emb_layer=0,
                         summary_stat="exact_mean", forward_batch_size=32, model_version="V1", nproc=NPROC)
    state_embs = embex.get_state_embs(cs, MODEL, DATA, OUT, "cm_state_embs")
    print(f"[1] state embeddings {list(state_embs.keys())}  {time.time()-t0:.0f}s")

    isp = InSilicoPerturber(perturb_type="delete", genes_to_perturb="all", combos=0, model_type="CellClassifier", num_classes=3,
                            emb_mode="cell", cell_emb_style="mean_pool", filter_data=filt, cell_states_to_model=cs,
                            state_embs_dict=state_embs, max_ncells=MAX_CELLS, emb_layer=0, forward_batch_size=32,
                            model_version="V1", nproc=NPROC)
    import glob
    isp_dir = f"{OUT}/isp"
    if os.environ.get("STATS_ONLY") and glob.glob(f"{isp_dir}/*.pickle"):
        print("[2] STATS_ONLY: reusing existing perturbation outputs in", isp_dir)
    else:
        shutil.rmtree(isp_dir, ignore_errors=True); os.makedirs(isp_dir)
        isp.perturb_data(MODEL, DATA, isp_dir, "dcm_to_nf")
    print(f"[2] perturbation done  {time.time()-t0:.0f}s")

    stats = InSilicoPerturberStats(mode="goal_state_shift", genes_perturbed="all", combos=0, cell_states_to_model=cs, model_version="V1")
    os.makedirs(f"{OUT}/stats", exist_ok=True)
    stats.get_stats(isp_dir, None, f"{OUT}/stats", "dcm_to_nf")
    print(f"[3] stats done  {time.time()-t0:.0f}s")
    import pandas as pd, glob
    f = glob.glob(f"{OUT}/stats/*.csv")[0]; df = pd.read_csv(f)
    print(df.head(25).to_string()); print("ALL DONE", f"{time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
