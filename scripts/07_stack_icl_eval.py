"""Score Stack in-context perturbation predictions (output of 05 / stack-generation) against measured data.
Prompt = donor-1 T/NK cells under drug X; query = donor-1 DMSO B + myeloid cells; prediction = those cells under drug X.
Ground truth = donor-1 B + myeloid cells actually treated with drug X (openproblems_donor1.h5ad).
Metrics per cell type (cell-eval style): Pearson delta of pseudobulk log-normalised change vs control on
(a) top-2000 HVGs, (b) the true top-100 DE genes by |logFC|; plus a 'control' baseline (predict no change)."""
import os, glob, json, numpy as np, pandas as pd, scanpy as sc
from scipy.stats import pearsonr
ROOT = os.environ.get("SCFM_HOME", "/home/NASER/scFM"); EX = f"{ROOT}/input/stack_drugpbmc_example"; GEN = f"{ROOT}/output/stack_pbmc3k/generations"
d1 = sc.read_h5ad(f"{EX}/openproblems_donor1.h5ad"); tst = sc.read_h5ad(f"{EX}/openproblems_test.h5ad")
def pb(a):  # pseudobulk log1p(CPM-like) profile
    x = np.asarray(a.X.sum(0)).ravel(); return np.log1p(x / x.sum() * 1e4)
GEN = os.environ.get("GEN_DIR", GEN)
syn = next((p for p in [f"{GEN}/Dimethyl_Sulfoxide.h5ad", f"{GEN}/Dimethyl Sulfoxide.h5ad"] if os.path.exists(p)), f"{GEN}/none")   # synthetic control = model's own prediction for the DMSO prompt (as in the paper)
syn_ctrl = sc.read_h5ad(syn) if os.path.exists(syn) and os.path.getsize(syn) else None
print("synthetic control available:", syn_ctrl is not None)
rows = []
for f in sorted(glob.glob(f"{GEN}/*.h5ad")):
    drug = os.path.basename(f)[:-5]
    if drug == "Dimethyl Sulfoxide" or not os.path.getsize(f): continue
    try: gen = sc.read_h5ad(f)
    except Exception as e: print("skip", drug, e); continue
    genes = gen.var_names.intersection(d1.var_names); gen = gen[:, genes]; D = d1[:, genes]; T = tst[:, genes]
    for ct in ["B cells", "Myeloid cells"]:
        truth = D[(D.obs.sm_name == drug) & (D.obs.cell_type == ct)]; ctrl = D[(D.obs.sm_name == "Dimethyl Sulfoxide") & (D.obs.cell_type == ct)]
        pred = gen[gen.obs.cell_type == ct]
        qctrl = (syn_ctrl[:, genes][syn_ctrl.obs.cell_type == ct] if syn_ctrl is not None else T[T.obs.cell_type == ct])
        if truth.n_obs < 20 or pred.n_obs < 20: continue
        true_delta = pb(truth) - pb(ctrl); pred_delta = pb(pred) - pb(qctrl)
        hv = np.argsort(-np.var(np.vstack([pb(truth), pb(ctrl)]), axis=0))[:2000]
        de = np.argsort(-np.abs(true_delta))[:100]
        rows.append({"drug": drug, "cell_type": ct, "control": "synthetic" if syn_ctrl is not None else "input_query", "n_true": truth.n_obs, "n_pred": pred.n_obs,
                     "pearson_delta_hvg2000": pearsonr(true_delta[hv], pred_delta[hv])[0],
                     "pearson_delta_top100DE": pearsonr(true_delta[de], pred_delta[de])[0],
                     "n_true_DE_|logFC|>0.5": int((np.abs(true_delta) > 0.5).sum()),
                     "DE_overlap_top100": len(set(de) & set(np.argsort(-np.abs(pred_delta))[:100])) / 100})
df = pd.DataFrame(rows); print(df.round(3).to_string()); df.to_csv(f"{ROOT}/output/stack_pbmc3k/icl_eval.csv", index=False)
print("mean pearson_delta_top100DE:", round(df["pearson_delta_top100DE"].mean(), 3), "| mean DE overlap:", round(df["DE_overlap_top100"].mean(), 3))
