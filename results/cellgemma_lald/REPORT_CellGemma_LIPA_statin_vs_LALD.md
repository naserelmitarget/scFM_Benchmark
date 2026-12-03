# CellGemma (Google) on LIPA knockdown and statins, compared with the LAL-D patient livers

Date: 3 December 2026. Notebook: `notebooks/11_cellgemma_lipa_statin_lald.ipynb`; prompts: `scripts/16_cellgemma_lald_npu.py` (cached in `output/cellgemma/preds/`, copied to `predictions/` here); wrapper: `scripts/cellgemma_npu.py`. Figures in `figures/`, tables in `tables/`.

## 1. What CellGemma is and how it was installed

`google/cellgemma-e4b` (released by Google DeepMind, December 2026; Apache-2.0; HF Space `google/cellgemma`, Colab `cellgemma-inference.ipynb`) is Gemma 4 E4B (8 B parameters, 42 layers) fine-tuned so that every human protein-coding gene is one token. It is not an encoder of counts like Geneformer, scGPT, Stack or Tahoe-x1: the input is a **text prompt** (fixed preamble + perturbation + the 1,000 most expressed genes of a control cell + a dataset mean-shift baseline) and the output is a **ranked list of `+GENE` / `-GENE` tokens** (up / down beyond the mean shift). Perturbations are written as text: a small molecule as *name + SMILES + concentration in µM*, a gene knockdown as the gene's STRING knowledge-graph sentence (19,881 genes, LIPA included), cytokines, clinical treatments, and combinations by concatenation. Training data: Tahoe-100M, L1000, sci-Plex, EmeraldBay (drugs), Nadig/Replogle K562 / HepG2 / Jurkat / RPE1, VCC, Norman (CRISPR), Parse, Dong, TISCH. Per-dataset MLP decoders (13) convert ranks to expression deltas; they do not transfer to new assays, so only the ranked lists are used here.

On the HUVYA server it needs transformers 5 (Gemma 4), so it has its own venv (`env_cellgemma`, `source cellgemma_env.sh`, Jupyter kernel *CellGemma (transformers 5, Ascend NPU)*). Weights (15.6 GB) were fetched with a resumable curl loop because the Hugging Face downloader stalls behind the proxy. It loads in 12 s on one Ascend 910B (bf16, 16 GB HBM, eager attention) and generates ~6 tokens/s; a 1,000-token answer (≈ 250 up + 250 down genes) takes ~3 min. 68 prompts were run in 104 min.

## 2. The patients and the measured reference

Three LAL-D patients (D1 male, D2 female, D3 male; all LIPA c.607G>A homozygous; liver snRNA-seq, 29,303 nuclei) versus 17 healthy control livers (Andrews 2022, 4 donors; Watson 2025, 13 donors), re-counted with one pipeline; pseudobulk DESeq2 per donor × cell type. The measured signature is the SREBP2 / lipogenic programme up in hepatocytes and macrophages (HMGCS1 +2.1 to +2.8, FDFT1 +2.1 / +3.1, IDI1 +2.2 / +2.5, SQLE +1.9 / +2.2, HMGCR +1.5 / +1.6, PCSK9 +1.4 / +3.1, SCD +3.1, FASN +2.4 / +4.9), ABCA1 down (−2.5), foam-cell genes up in macrophages (GPNMB +3 to +4, TREM2 +3.5), plus a halving of stellate/fibroblast nuclei. Sources for CellGemma were pseudobulks (log1p, 1e4 per pseudobulk) of the control and LAL-D nuclei per dataset × cell type and per donor (`scripts/15_cellgemma_prepare_sources.py`).

## 3. Experiments

| Set | Prompts | Source cells |
|---|---|---|
| E0 sanity | Panobinostat 0.5 µM; MYC knockdown | shipped A549 (Tahoe) and K562 cells |
| E1 | LIPA knockdown | 3 shipped K562 cells |
| E2 | LIPA knockdown | your control nuclei: 7 cell types × 2 control datasets, 17 control donors (hepatocytes), 3 sampled replicates, LAL-D hepatocytes |
| E3 | atorvastatin / simvastatin / rosuvastatin 1 µM, atorvastatin 10 µM | A549, control hepatocytes (both datasets), LAL-D hepatocytes / macrophages / whole liver, each patient's hepatocytes |
| E4 | LIPA knockdown + atorvastatin | control hepatocytes |

## 4. Results

### 4.1 Sanity checks pass

| Prompt | Up (first genes) | Down (first genes) |
|---|---|---|
| Panobinostat, A549 | HSP90AA1, H1-0, H3-3B, MKI67, TOP2A, RRM2, CENPF | MDM2, CA12, SMAD3, SERPINE1, NDRG1 |
| MYC knockdown, K562 | GYPB, HBZ, ALAS2, HEMGN, HBG2 (erythroid differentiation) | MYC, NPM1, NCL, ODC1, NME1, PA2G4, HSPD1, SRM, EIF4A1 (MYC targets) |

These are the expected responses of an HDAC inhibitor and of MYC loss in K562.

### 4.2 LIPA knockdown in K562 (in-domain)

LIPA itself is never in the down list. The three control cells give similar lists (Jaccard 0.53 of the down lists) with the same erythroid / differentiation flavour as the MYC knockdown (HBZ, GYPB, BLVRB up; ribosome biogenesis genes down), i.e. a generic "K562 under CRISPRi" answer. Lipid genes present: PCSK9, ABCA1, HMGCS1, SQLE, all **up** in one or two cells. For HMGCS1, SQLE and PCSK9 that is the LAL-D direction; for ABCA1 it is the opposite.

### 4.3 LIPA knockdown on the patients' control nuclei

![lipid panel](figures/E2_lipid_panel_predicted_vs_measured.png)

| Finding | Value |
|---|---|
| Liver-source knockdown prompts whose answer has no `-` gene (degenerate "+"-only lists) | 29 of 35 (shipped-cell prompts: 0 of 9) |
| Content of the degenerate lists | generic proliferation set: PTTG1, CCNB1, CKS1B, KIFC1, H1-5, DDX49 (2–455 genes) |
| Genes called up / down in ≥ 50 % of the 17 control donors (hepatocytes) | 0 / 0 |
| Sampled replicates (T = 0.7) vs greedy, Jaccard | 0.00 |
| Lipid / lysosome panel called after knockdown (hepatocytes, macrophages, both datasets) | only LDLR (down, one prompt); HMGCR, HMGCS1, SQLE, FDFT1, IDI1, SREBF2, PCSK9, SCD, FASN, ABCA1, CD36, GPNMB never called |

The one full answer (pooled Watson-2025 hepatocytes: 408 up / 87 down) is compared with the measured LAL-D-vs-Watson contrast in `tables/E2_LIPA_kd_vs_real_LALD_DE.csv`:

| Metric | Predicted up | Predicted down |
|---|---|---|
| direction accuracy (null) | 0.50 (0.44), n = 316 | **0.77 (0.56)**, n = 84 |
| mean measured log2FC | −0.34 | −1.16 |
| overlap with measured DEGs (expected), Fisher p | 53 (49), 0.31 | **39 (22), 7 × 10⁻⁵** |

The down list (FGG, CP, FGA, FN1, SLC7A2, LPIN2, PTP4A1, PPARGC1A, SLC38A2, AKR1C1, …) is real: these hepatocyte secreted / metabolic genes are lower in the LAL-D nuclei. But the same list is returned for every perturbation on a liver source, statins included (CPS1, SORBS2, ADH1A, FKBP5, NR1H4 down), and for the LIPA knockdown on the LAL-D hepatocytes themselves. It is a generic hepatocyte-identity / stress axis along which the LAL-D nuclei also differ from controls (partly disease, partly lab and platform), not a LIPA-specific prediction. The lipid programme that actually defines the disease is absent.

### 4.4 Statins

![summary](figures/summary_direction_and_reversal.png)

| Finding | Value |
|---|---|
| Canonical statin response (HMGCR, LDLR, HMGCS1, INSIG1, SQLE, FDFT1, IDI1 up) | never reproduced; single hits only (FDFT1 up in A549; LDLR, HMGCR, INSIG1 *down* in several liver prompts) |
| Statin signature on hepatocytes | HIF-1 / glycolysis: NDRG1, HK2, PGK1, ENO1, SLC2A1, BHLHE40, BNIP3L, VEGFA, HILPDA up; CPS1, SORBS2, ADH1A down (the generic Tahoe drug-stress response) |
| Consistency: atorvastatin vs simvastatin (A549) / 1 vs 10 µM / between the three patients | Jaccard 0.05 / 0.30 / 0.06–0.14 |
| Statin on LAL-D hepatocytes vs measured LAL-D change (reversal fraction; 0.5 = none) | 0.39 (goes *with* the disease; 86 measured up-DEGs predicted further up, 16 predicted down) |
| LIPA knockdown + atorvastatin | the statin's hypoxia list (Jaccard with knockdown alone 0.03), SREBF1 up |

## 5. Interpretation

1. **Inside its training domain CellGemma is credible**: the model-card examples and the LIPA knockdown on K562 give coherent, direction-resolved lists in minutes on the NPU, something none of the other four models provides (Geneformer gives undirected embedding shifts; scGPT needs Perturb-seq fine-tuning in the same cell context; Stack needs a measured response as prompt; Tahoe-x1 only embeds).
2. **It does not generalise to liver nuclei.** A pseudobulk of nuclei ranked by expression is far from the cell-line sources the model saw, and the decoder's output collapses (no `-` tokens, generic proliferation genes, zero donor consensus, zero replicate agreement).
3. **It does not predict the LAL-D signature.** No LIPA-knockdown prompt, on any source, lists the SREBP2 / lipogenic programme or ABCA1; the only statistically significant agreement with the patients is a generic "hepatocyte functional genes down" list that every perturbation triggers. This is the same conclusion as for Geneformer (notebook 10): the LAL-D profile is a secondary metabolic response to lysosomal cholesterol trapping that no public model has learned from its training data.
4. **It does not predict the statin pharmacology** (SREBP2 activation) on any source, and it predicts that statins would push the patients' hepatocytes further along their disease axis rather than normalise them; this should not be read as a therapeutic prediction, it is the same generic stress response again.
5. **What would make it useful for the cohort:** fine-tuning (and a new decoder) on perturbation outcomes measured in hepatocytes or liver nuclei, or using it only for cell-line proxies (HepG2 LIPA CRISPRi is in its training domain) with the caveat that cell lines lack the lysosomal lipid load of the disease.

## 6. Files

| Path | Content |
|---|---|
| `figures/E2_lipid_panel_predicted_vs_measured.png` | predicted sign after LIPA knockdown vs measured LAL-D sign, lipid / lysosome panel |
| `figures/summary_direction_and_reversal.png` | direction accuracy of the knockdown lists vs measured log2FC; statin reversal fractions on LAL-D nuclei |
| `tables/all_predictions_summary.csv` | every prompt: source, number of up / down genes, first tokens |
| `tables/E2_LIPA_kd_vs_real_LALD_DE.csv`, `E2_*_annotated.csv`, `E2_consensus_17_control_donors_hepatocyte.csv`, `E2_lipid_panel.csv` | knockdown vs measured DEGs |
| `tables/E3_statins_lists.csv`, `E3_statin_on_LALD_reversal.csv` | statin lists, canonical-response hits, reversal test |
| `predictions/*.json` | raw model outputs (`text`, parsed `up` / `down` lists) for all 68 prompts |
