"""CellGemma tests for the LAL-D project (run in the CellGemma env: source cellgemma_env.sh; one NPU).
Every prompt is cached as output/cellgemma/preds/<key>.json  {key, perturbation, source, text, up, down, n_prompt_genes}.

Experiments
  E0  sanity: Panobinostat on the shipped A549 (tahoe) control cell; MYC knockdown on the shipped K562 cell (model-card examples)
  E1  LIPA knockdown on the shipped K562 cell (in-domain prompt format)
  E2  LIPA knockdown on YOUR control liver pseudobulks: hepatocyte / macrophage / whole liver per control dataset, and per control donor (hepatocytes)
  E3  statins (atorvastatin, simvastatin, rosuvastatin) on the A549 cell, on control hepatocytes and on LAL-D hepatocytes (treating the patients)
  E4  LIPA knockdown + atorvastatin on control hepatocytes (combination prompt)
"""
import os, sys, json, time
ROOT = "/home/NASER/scFM"; sys.path.insert(0, f"{ROOT}/scripts"); os.chdir(ROOT)
import numpy as np, pandas as pd
import cellgemma_npu as cg
OUT = f"{ROOT}/output/cellgemma"; PRED = f"{OUT}/preds"; os.makedirs(PRED, exist_ok=True)
MAX_NEW = int(os.environ.get("CG_MAX_NEW", 1000))   # ~2 tokens per gene: 1000 tokens = ~250 up + ~250 down, ~3 min per prompt on a 910B
STATINS = {"Atorvastatin": "CC(C)C1=C(C(=C(N1CC[C@H](C[C@H](CC(=O)O)O)O)C2=CC=C(C=C2)F)C3=CC=CC=C3)C(=O)NC4=CC=CC=C4",
           "Simvastatin": "CCC(C)(C)C(=O)O[C@H]1C[C@H](C=C2[C@H]1[C@H]([C@H](C=C2)C)CC[C@@H]3C[C@H](CC(=O)O3)O)C",
           "Rosuvastatin": "CC(C)C1=NC(=NC(=C1/C=C/[C@H](C[C@H](CC(=O)O)O)O)C2=CC=C(C=C2)F)N(C)S(=O)(=O)C"}   # PubChem isomeric SMILES


def run(key, perturbation, source, genes, ctrl, base, temperature=0.0, seed=0):
    f = f"{PRED}/{key}.json"
    if os.path.exists(f):
        return json.load(open(f))
    text, up, down = cg.predict(perturbation, genes, ctrl, base, max_new_tokens=MAX_NEW, temperature=temperature, seed=seed)
    rec = dict(key=key, perturbation=perturbation.split("\n")[0][:80], source=source, text=text, up=up, down=down, n_prompt_genes=int((ctrl > 0).sum()), temperature=temperature, seed=seed)
    json.dump(rec, open(f, "w")); print(f"[{key}] {len(up)} up / {len(down)} down; first: {' '.join(text.split()[:12])}")
    return rec


def main():
    pb = pd.read_csv(f"{OUT}/pseudobulk_log1p.csv", index_col=0); meta = pd.read_csv(f"{OUT}/pseudobulk_meta.csv").set_index("column")
    def src(col, decoder="hepg2"):
        return cg.source_from_vector(pb[col].to_dict(), decoder_name=decoder)
    t0 = time.time()
    # E0 sanity
    g, c, b = cg.source_from_controls("tahoe", 0); run("E0_panobinostat_A549", cg.drug_text("Panobinostat", "Cc1[nH]c2ccccc2c1CCNCc1ccc(/C=C/C(=O)NO)cc1", 0.5), "tahoe_cell0", g, c, b)
    g, c, b = cg.source_from_controls("k562", 0); run("E0_MYC_kd_K562", cg.knockdown_text("MYC"), "k562_cell0", g, c, b)
    # E1 LIPA knockdown, in-domain source
    run("E1_LIPA_kd_K562", cg.knockdown_text("LIPA"), "k562_cell0", g, c, b)
    for i in (1, 2): run(f"E1_LIPA_kd_K562_cell{i}", cg.knockdown_text("LIPA"), f"k562_cell{i}", *cg.source_from_controls("k562", i))
    # E2 LIPA knockdown on your control liver pseudobulks
    for ds in ["Control_Andrews2022", "Control_Watson2025"]:
        for ct in ["Hepatocyte", "Macrophage", "Whole_liver", "Endothelial", "Stellate_Fibro", "Cholangiocyte", "T_NK"]:
            col = f"group_ct:Control|{ds}|{ct}" if ct != "Whole_liver" else f"group_all:Control|{ds}|Whole_liver"
            if col in pb: run(f"E2_LIPA_kd_{ds}_{ct}", cg.knockdown_text("LIPA"), col, *src(col))
    for col in [c_ for c_ in pb.columns if c_.startswith("donor_ct:Control|") and c_.endswith("|Hepatocyte")]:
        run(f"E2_LIPA_kd_donor_{col.split('|')[1]}_Hepatocyte", cg.knockdown_text("LIPA"), col, *src(col))
    # sampling replicates on one source (prompt stochasticity)
    col = "group_ct:Control|Control_Watson2025|Hepatocyte"
    for s in range(3): run(f"E2_LIPA_kd_Watson_Hepatocyte_sample{s}", cg.knockdown_text("LIPA"), col, *src(col), temperature=0.7, seed=s)
    # also on the LAL-D hepatocytes themselves (LIPA already deficient: expect little)
    run("E2_LIPA_kd_LALD_Hepatocyte", cg.knockdown_text("LIPA"), "group_ct:LALD|LALD_Oman|Hepatocyte", *src("group_ct:LALD|LALD_Oman|Hepatocyte"))
    # E3 statins
    g, c, b = cg.source_from_controls("tahoe", 0)
    for name, smi in STATINS.items():
        run(f"E3_{name}_1uM_A549", cg.drug_text(name, smi, 1.0), "tahoe_cell0", g, c, b)
    run("E3_Atorvastatin_10uM_A549", cg.drug_text("Atorvastatin", STATINS["Atorvastatin"], 10.0), "tahoe_cell0", g, c, b)
    for label, col in [("ControlWatson_Hepatocyte", "group_ct:Control|Control_Watson2025|Hepatocyte"), ("ControlAndrews_Hepatocyte", "group_ct:Control|Control_Andrews2022|Hepatocyte"),
                       ("LALD_Hepatocyte", "group_ct:LALD|LALD_Oman|Hepatocyte"), ("LALD_Macrophage", "group_ct:LALD|LALD_Oman|Macrophage"), ("LALD_Whole_liver", "group_all:LALD|LALD_Oman|Whole_liver")]:
        for name in ["Atorvastatin", "Simvastatin", "Rosuvastatin"]:
            run(f"E3_{name}_1uM_{label}", cg.drug_text(name, STATINS[name], 1.0), col, *src(col, decoder="tahoe"))
        run(f"E3_Atorvastatin_10uM_{label}", cg.drug_text("Atorvastatin", STATINS["Atorvastatin"], 10.0), col, *src(col, decoder="tahoe"))
    for d in ["D1", "D2", "D3"]:
        col = f"donor_ct:LALD|{d}|Hepatocyte"; run(f"E3_Atorvastatin_1uM_LALD_{d}_Hepatocyte", cg.drug_text("Atorvastatin", STATINS["Atorvastatin"], 1.0), col, *src(col, decoder="tahoe"))
    # E4 combination
    col = "group_ct:Control|Control_Watson2025|Hepatocyte"
    run("E4_LIPA_kd_plus_Atorvastatin_1uM_ControlWatson_Hepatocyte", cg.combo_text(cg.knockdown_text("LIPA"), cg.drug_text("Atorvastatin", STATINS["Atorvastatin"], 1.0)), col, *src(col))
    print(f"all prompts done in {(time.time() - t0) / 60:.1f} min -> {PRED}")


if __name__ == "__main__":
    os.environ.setdefault("ASCEND_RT_VISIBLE_DEVICES", "5"); main()
