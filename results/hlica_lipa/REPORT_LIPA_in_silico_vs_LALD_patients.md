# In-silico LIPA knockout / overexpression on the HLiCA liver versus the measured LAL-D patient livers

Date: 2 December 2026. Notebook: `notebooks/10_hlica_lipa_knockout_vs_overexpression.ipynb` (compute script `scripts/14_hlica_lipa_ko_oe_npu.py`, Geneformer V2-104M on one Ascend NPU, 8 min). Figures: `figures/`, tables: `tables/`.

## 1. Question

Three LAL-D patients (lysosomal acid lipase deficiency, LIPA c.607G>A homozygous) were profiled by liver single-nucleus RNA-seq and compared with 17 healthy control livers. Can a single-cell foundation model, given only healthy liver nuclei and the instruction "remove LIPA" (or "force LIPA to the top"), predict what was measured in the patients: the change in cell-type distribution and the differentially expressed genes?

## 2. The measured data (real LAL-D results)

| Item | Value |
|---|---|
| Patients | D1 (male), D2 (female), D3 (male); all homozygous LIPA c.607G>A; liver snRNA-seq |
| Nuclei after QC | D1 12,438; D2 9,607; D3 7,258 (29,303); 7,501 of them embedded with Geneformer in the case study (hepatocyte, endothelial, cholangiocyte, stellate/fibroblast, T/NK) |
| Controls | Andrews 2022 (4 donors, Toronto) and Watson 2025 (13 donors ≤ 50 y, Boston), re-counted with the same pipeline (GRCh38 Ensembl 116, exons + introns) |
| DE method | pseudobulk per donor × cell type, DESeq2, DEG = padj < 0.05 and abs(log2FC) > 1; cell-level tests only for ranking |
| Cell types tested | Hepatocyte, Macrophage, Endothelial, Cholangiocyte, Stellate_Fibro, T_NK (+ whole liver) |

**Composition (per donor, % of nuclei; `tables/B_composition_real_vs_predicted.csv`)**

| Category | LAL-D mean % | Control mean % | log2(LAL-D / control) | Mann–Whitney p |
|---|---|---|---|---|
| B | 0.77 | 0.34 | +1.16 | 0.18 |
| Cholangiocyte | 3.08 | 2.64 | +0.22 | 0.77 |
| Endothelial | 8.92 | 9.10 | −0.03 | 0.92 |
| Hepatocyte | 73.8 | 73.5 | +0.00 | 1.00 |
| Macrophage | 4.93 | 5.22 | −0.08 | 0.77 |
| Stellate_Fibro | 3.02 | 6.64 | −1.14 | 0.04 |
| T_NK | 5.54 | 2.52 | +1.14 | 0.31 |

**DEGs.** Pseudobulk LAL-D vs each control group gives thousands of DEGs per cell type (hepatocytes 3,100–3,300 up and 3,500–5,400 down per contrast), most of which are lab/platform effects: the control-vs-control arm shows that only 2,029 gene × cell-type pairs are found by both the cell-level and the pseudobulk analysis (`15_7`) and 635 survive the control-vs-control correction as disease candidates (`21_5`). The biologically coherent core is the lipid response:

| Programme | Direction in LAL-D | Example genes (hepatocyte log2FC vs Andrews / vs Watson 18–30) |
|---|---|---|
| Cholesterol synthesis (SREBP2) | up | HMGCS1 +2.6 / +1.5, FDFT1 +1.9 / +2.9, IDI1 +2.2 / +2.0, SQLE +1.8 / +1.2, HMGCR +1.3 / +1.0, PCSK9 +1.2 / +2.8 |
| Lipogenesis | up | SCD +2.8 / +2.9, FASN +2.1 / +4.8 |
| LXR efflux | down | ABCA1 −2.4 / −2.5 |
| Foam-cell / LAM (macrophages) | up | GPNMB +4.0 / +2.7, HMGCS1 +2.4 / +2.6, SCD +2.2 / +1.8, FASN +1.7 / +3.7 |
| Uptake | up | CD36 +3.4 / +0.5 (hepatocyte) |

This is the expected physiology of LAL deficiency: cholesteryl esters are trapped in lysosomes, free cholesterol does not reach the ER, SREBP2 is de-repressed and the cell synthesises cholesterol and fatty acids while switching off efflux.

## 3. The in-silico experiment

| Item | Value |
|---|---|
| Model | Geneformer V2-104M, pretrained, no fine-tuning (rank-value encoding of each cell's genes, 4,096 tokens) |
| Tissue | HLiCA healthy liver nuclei, 7,866 nuclei, 500 per major type, 32 donors (notebook 06) |
| Knockout | LIPA token deleted. Possible only where LIPA is detected: 1,249 nuclei (15.9 %); 19 % of hepatocytes, 57 % of Kupffer cells |
| Overexpression | LIPA removed and inserted at rank 1 (after `<cls>`); all 7,866 nuclei |
| Read-outs | cosine shift of the cell embedding; self-excluded k-NN re-assignment (predicted composition); drift to cell-type centroids; UMAP displacement; projection on the measured LAL-D axis; LAL-D-vs-control classifier trained on the real nuclei; per-gene contextual-embedding shift for every gene (DEG proxy) |

The measured LAL-D axis and the classifier use the Geneformer embeddings of the real cohort computed in the case study (`output/lald_geneformer/lald_cls_embs.csv`, same model), so in-silico shifts and measured disease differences live in the same space.

## 4. Results side by side

### 4.1 Cell distribution

![cell shift](figures/A_cell_shift_by_type.png)

![centroid drift](figures/B_centroid_drift_heatmaps.png)

![umap](figures/B_umap_displacement.png)

| Read-out | Knockout | Overexpression | Measured |
|---|---|---|---|
| cosine distance moved by a hepatocyte (`<cls>`) | 5.8 × 10⁻⁴ | 1.7 × 10⁻⁴ | distance of a nucleus to its own type centroid ≈ 0.05–0.2 |
| nuclei whose k-NN cell-type label changes | 0–4 % of LIPA⁺ nuclei (zonation sub-labels only) | 1–8 % (inside hepatocyte and myeloid groups) | — |
| predicted composition change, every category | log2 = 0.00 | log2 = 0.00 | stellate/fibroblast −1.14 (p = 0.04); B +1.16, T/NK +1.14 (n.s.) |

The perturbation moves nuclei by two orders of magnitude less than the distance between cell types; no nucleus is relocated to another lineage, so the model predicts no composition change. In-silico token deletion cannot create or remove cells; it can only relocate them, and here it does not.

### 4.2 Direction: towards or away from the measured LAL-D state?

| Cell type | cos(KO shift, LAL-D axis) | cos(OE shift, LAL-D axis) | cos(lab axis, LAL-D axis) | KO: fraction of LAL-D distance covered (p) | OE: fraction (p) | P(LAL-D) before → after KO | before → after OE |
|---|---|---|---|---|---|---|---|
| Hepatocyte | −0.02 | −0.06 | +0.20 | −1.4 % (0.08) | −3.9 % (< 1e-10) | 0.056 → 0.054 | 0.090 → 0.084 |
| Endothelial | +0.05 | −0.03 | +0.36 | +0.6 % (0.01) | −1.8 % (< 1e-10) | 0.000 → 0.000 | 0.001 → 0.001 |
| Cholangiocyte | −0.02 | +0.02 | +0.01 | −0.5 % (0.39) | +1.3 % (< 1e-10) | 0.053 → 0.052 | 0.071 → 0.068 |
| Stellate_Fibro | +0.01 | +0.03 | +0.27 | +0.2 % (0.59) | +1.7 % (< 1e-10) | 0.353 → 0.357 | 0.376 → 0.383 |
| T_NK | −0.03 | +0.06 | +0.35 | −2.2 % (0.12) | +5.2 % (< 1e-10) | 0.322 → 0.324 | 0.397 → 0.392 |

(`tables/C_disease_axis_alignment.csv`, `tables/C_classifier_P_LALD.csv`.) Random directions in this 768-dimensional space give |cos| ≈ 0.04, so none of the alignments is distinguishable from chance, whereas the lab/platform axis (Andrews vs Watson controls) aligns with the disease axis at 0.2–0.36. The knockout moves hepatocytes 1.4 % of the way *away* from LAL-D; the overexpression moves them 3.9 % away. The classifier trained on real LAL-D vs control nuclei does not become more "LAL-D" after either perturbation in any cell type.

### 4.3 Genes: are the in-silico "affected genes" the measured DEGs?

![gene shift](figures/D_gene_shift_KO_vs_OE.png)

| Cell type | genes tested | measured DEGs among them (both parts) | AUROC KO | AUROC OE | real DEGs in the 100 most-shifted (KO) | expected by chance |
|---|---|---|---|---|---|---|
| Hepatocyte | 8,569 | 614 | 0.47 | 0.50 | 5 | 7.2 |
| Macrophage | 9,144 | 366 | 0.41 | 0.43 | 1 | 4.0 |
| Endothelial | 2,248 | 113 | 0.50 | 0.41 | 9 | 5.0 |
| Cholangiocyte | 1,519 | 68 | 0.48 | 0.40 | 4 | 4.5 |
| Stellate_Fibro | 503 | 55 | 0.39 | 0.36 | 6 | 10.9 |
| T_NK | 1,452 | 58 | 0.47 | 0.32 | 2 | 4.0 |

(`tables/D_DEG_recovery.csv`; one-sided Mann–Whitney p ≥ 0.4 everywhere.) An AUROC of 0.5 means the shift carries no information about which genes changed in the patients; values below 0.5 mean the measured DEGs are, if anything, *less* affected than other genes. Over-representation of the 200 most-shifted hepatocyte genes under knockout in the measured DEG set is not significant (19 found, 14 expected, Fisher p = 0.13), and none of the cholesterol-synthesis or lysosome programme genes is among them.

**The lipid core of the measured signature, hepatocytes** (`tables/D_gene_table_Hepatocyte.csv`, rank 1 = most affected of 8,569 genes):

![lipid panel](figures/D_hepatocyte_lipid_panel.png)

| Gene | measured log2FC (vs Andrews / vs Watson) | measured call | KO rank | OE rank |
|---|---|---|---|---|
| HMGCS1 | +2.6 / +1.5 | up, disease candidate | 8,402 | 6,228 |
| FDFT1 | +1.9 / +2.9 | up, disease candidate | 7,409 | 7,137 |
| IDI1 | +2.2 / +2.0 | up, disease candidate | 8,004 | 7,023 |
| SQLE | +1.8 / +1.2 | up | 6,047 | 5,898 |
| HMGCR | +1.3 / +1.0 | up, disease candidate | 6,493 | 5,766 |
| SREBF2 | +0.9 / +0.8 | up, disease candidate | 7,970 | 6,487 |
| PCSK9 | +1.2 / +2.8 | up | 6,735 | 2,242 |
| SCD | +2.8 / +2.9 | up, disease candidate | 3,809 | 6,288 |
| FASN | +2.1 / +4.8 | up, disease candidate | 5,404 | 4,105 |
| ABCA1 | −2.4 / −2.5 | down, disease candidate | 8,338 | 5,574 |
| CD36 | +3.4 / +0.5 | up | 1,007 | 7,343 |

Every gene of the SREBP2 / lipogenic programme sits in the least-affected quarter of the genome under both perturbations (programme median rank percentile 86 under knockout, 73 under overexpression; `tables/D_programme_shift.csv`). In macrophages the foam-cell genes behave the same way (GPNMB measured +4.0, KO rank 6,536 of 9,144; HMGCS1 +2.4, rank 7,624).

The genes the model does move most after the knockout are rarely detected genes with no lipid or lysosomal theme (hepatocytes: TMED7-TICAM2, SELENOT, ELK1, GPX2, NUP85; macrophages: SELENOT, ELK1, FECH, CIITA, MCOLN3), and the knockout and overexpression rankings are uncorrelated (Spearman 0.03 in hepatocytes, −0.5 in cholangiocytes and endothelium): the overexpression effect is dominated by shifting every other token one rank down, not by LIPA biology.

![summary](figures/E_summary_vs_real_LALD.png)

## 5. Interpretation

1. **The model does not reproduce the patients' cell-type distribution.** It predicts no change at all; the patients show fewer stellate/fibroblast nuclei and more lymphocytes. A rank-encoding model perturbed by deleting one token has no mechanism for proliferation, recruitment or loss of cells.
2. **The model does not move healthy nuclei towards the measured LAL-D state.** Alignment with the measured disease axis is at chance level for the knockout and slightly negative for the overexpression; a classifier that separates real LAL-D from control nuclei is unmoved. Lab/platform differences between the control datasets are a far larger direction in this space than anything the perturbation produces.
3. **The model does not predict the measured DEGs.** The SREBP2 / lipogenic response that defines LAL-D in the patients is a *secondary* metabolic consequence of lysosomal cholesterol trapping. LIPA is a lowly ranked enzyme transcript in nuclei (detected in 19 % of hepatocyte nuclei), and removing its token barely changes the context of the other genes. Geneformer learned co-occurrence statistics of healthy and diseased transcriptomes; it did not learn the metabolic causality that links loss of LAL activity to SREBP2 activation.
4. **Knockout and overexpression are not opposites in this model**, so "overexpress LIPA" cannot be read as a prediction of enzyme replacement or gene therapy.
5. This matches the case study (report §9): the same model recognises LAL-D nuclei after fine-tuning (97.5 % held-out donor accuracy) but cannot derive the LAL-D state from the LIPA deletion. It also matches the Stack result that a cell-set prompt without a measured LIPA-loss response does not produce the signature.

## 6. What would be needed to predict the patients' profile from "LIPA loss"

- Perturbation-outcome training data in liver cells (Perturb-seq / CRISPRi of lipid genes in hepatocytes or macrophages) for a model like scGPT's perturbation head or Stack; nothing of that kind exists in the public corpora used here.
- Or a *measured* LIPA-deficient response as an in-context prompt (Stack): the patients' own nuclei would be the prompt, which answers "what does this response look like on other cells" rather than "predict it de novo".
- Or fine-tuning Geneformer on the cohort, which gives a recogniser of the state and, through goal-state scans, a ranking of genes whose deletion pushes LAL-D nuclei back towards control (report §9.1), but again not a de-novo prediction of the LAL-D profile.

## 7. Files

| Path | Content |
|---|---|
| `figures/A_cell_shift_by_type.png` | cosine distance moved per cell type, KO and OE |
| `figures/B_centroid_drift_heatmaps.png` | change of distance to every cell-type centroid |
| `figures/B_umap_displacement.png` | baseline UMAP with mean displacement arrows |
| `figures/D_gene_shift_KO_vs_OE.png` | per-gene shift KO vs OE, measured DEGs and lipid genes marked |
| `figures/D_hepatocyte_lipid_panel.png` | lipid / lysosome panel: in-silico rank vs measured log2FC |
| `figures/E_summary_vs_real_LALD.png` | composition, disease-axis alignment, classifier, DEG AUROC |
| `tables/A_…`, `B_…`, `C_…`, `D_…`, `E_summary.csv` | all numbers above |
| `tables/gene_shift_ko.csv.gz`, `gene_shift_oe.csv.gz` | per gene × HLiCA cell type: mean cosine before/after, number of nuclei |
