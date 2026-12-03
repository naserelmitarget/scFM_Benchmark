# Single-cell foundation models (scFMs) on the HUVYA Ascend NPU server: feasibility study

Date: 2026-11-30 · Project folder: `/home/NASER/scFM` · Author: Claude (for Naser Elmi)

## 1. What the three papers in `papers/` say

| Paper | Type | Take-away for this study |
|---|---|---|
| Baek, Song & Lee, *Exp Mol Med* 2025 (s12276-025-01547-5) | Review of scFMs | Catalogue of models (scBERT, Geneformer V1/V2, tGPT, CellLM, CellPLM, scGPT, scFoundation, UCE, GeneCompass, Nicheformer, SCimilarity, scPRINT). Tasks: cell-type annotation, batch/multi-omics integration, imputation, gene-function prediction, GRN inference, **in silico perturbation (knockout / overexpression)**. Warns: zero-shot scFMs often do not beat task-specific tools; fine-tuning closes the gap; attention-derived networks need orthogonal validation; rare cell types are under-served. |
| Wang et al., *Nat Commun* 2026, SCMBench (s41467-026-72570-x) | Benchmark, 19 domain-specific models + 4 FMs (scGPT, UCE, Geneformer, scFoundation) for RNA+ATAC integration | FMs **underperform** GLUE / scJoint / Seurat4 zero-shot on multi-omics integration. Among FMs: scGPT best on human, UCE best cross-species. Pretrained weights gave little benefit over training from scratch for this task; an **FM-embedding + scVI adapter** recovers most of the gap (UCE-scVI +65 % integration accuracy). scGPT zero-shot is surprisingly good at biomarker detection and FMs preserve trajectories well on RNA-only data. |
| Liu et al., *Nat Methods* 2025, scMultiBench (s41592-025-02856-3) | Registered-report benchmark of 40 multimodal integration methods (vertical / diagonal / mosaic / cross / spatial) | No foundation models included. Gives the recommended *conventional* baselines to compare scFM outputs against: Seurat WNN, Multigrate, Matilda (vertical); scBridge, scJoint, GLUE (diagonal); StabMap, MultiVI, Cobolt (mosaic); totalVI, Multigrate (cross); PASTE / PASTE2 (spatial). |

Conclusion from the literature: scFMs are the right tool for **embedding, annotation, gene-level reasoning and in silico perturbation**; they are *not* (yet) the right tool for multi-omics integration, where the Nature Methods / SCMBench winners (GLUE, scJoint, Seurat WNN, Multigrate) should be used, optionally fed with scFM embeddings.

## 2. Models selected for the test

| | Geneformer V2 (104M / 316M) | scGPT whole-human (~51M) |
|---|---|---|
| Source | HF `ctheodoris/Geneformer` (Apache-2.0) | GitHub bowang-lab/scGPT, weights on Google Drive (MIT) |
| Pretraining | 104 M human cells (Genecorpus-104M), rank-value encoding, BERT encoder | 33 M human cells (CELLxGENE), binned values, generative masked attention |
| Built-in queries | zero-shot cell/gene embeddings; **in silico delete / overexpress / inhibit / activate** of any gene(s), goal-state shift (e.g. disease → healthy); cell & gene classification fine-tuning; multitask fine-tuning | zero-shot cell embeddings & reference mapping; cell-type annotation (fine-tune); batch + **multi-omics integration**; **GRN from attention / gene embeddings**; **perturbation-response prediction** (fine-tuned on Perturb-seq, GEARS loaders); reverse perturbation |
| Why picked | Only model with a *turn-key* knockout → cell-state shift pipeline and the published disease → target use-case (cardiomyopathy). Pure HF BERT → best odds of running unmodified on Ascend. | The most complete task set, the FM that SCMBench found best on human data, has a native perturbation model and multi-omics path. Falls back to plain PyTorch attention when flash-attn is absent (it is on NPU). |
| Not picked (and why) | scFoundation (drug-response head is interesting but 100M-param model code is less maintained, weights on Biomap servers); UCE (cross-species only, 650M, slow ESM2 tokens); scPRINT (GRN-centric); SCimilarity (cell search only) | |

## 2b. Two further models added on request (2026-12-01): Stack and Tahoe-x1

| | **Stack** (Arc Institute) | **Tahoe-x1** (Tahoe Therapeutics) |
|---|---|---|
| Paper | Dong et al., *bioRxiv* 2026-01-09, "Stack: In-Context Learning of Single-Cell Biology" (PMC12803207; full text saved as `papers/stack_PMC12803207_fulltext.txt`) | Gandhi et al., *bioRxiv* 2025-10-23, "Tahoe-x1: Scaling Perturbation-Trained Single-Cell Foundation Models to 3 Billion Parameters" |
| Architecture | Encoder-decoder with **tabular attention**: each cell → 100 learned "gene-module tokens" (d=16); blocks alternate intra-cell attention (over tokens) and **inter-cell attention (over the set of ~256 cells from one sample)**; masked-gene reconstruction with a negative-binomial decoder plus a sliced-Wasserstein latent regulariser. The embedding of a cell therefore depends on the other cells of its sample (its "context"). | scGPT-style masked-expression transformer (binned values, 51 bins, CLS cell embedding), built on MosaicML llm-foundry with grouped-query attention; sizes 70M (12 L × 512), 1.3B, 3B. Chemical (drug) encoder present in the 3B config. |
| Pretraining data | human scBaseCount: 149M cells / 19,978 SRA samples (10 epochs, 2–3 days on one H100). Post-trained ("Aligned") on CELLxGENE 45M + Parse 10M PBMC (90 cytokines) for in-context prompting. | 266M cells: CELLxGENE (61M) + scBaseCamp (112M) + **Tahoe-100M** (96M cells, 50 cancer lines × 1,100 drugs). |
| Released weights | HF `arcinstitute/Stack-Large` (217M, 2.6 GB ckpt) and `arcinstitute/Stack-Large-Aligned` (post-trained). Downloaded to `models/Stack-Large*`. | HF `tahoebio/Tahoe-x1` folders `70m-model`, `1b-model`, `3b-model` (safetensors; 70M = 284 MB, 3B = 10.9 GB). 70M downloaded to `models/Tahoe-x1/70m-model`. |
| License | **Non-commercial** (code CC BY-NC-SA 4.0; weights/outputs "Arc Research Institute Stack Model Non-Commercial License", excludes work sponsored by a commercial entity; commercial licence via legal@arcinstitute.org). | **Apache-2.0** for code and weights. |
| Native tasks | zero-shot context-aware cell embeddings; **in-context perturbation / condition prediction** ("cell prompting": prompt = cells under a condition, query = your cells → predicted expression of your cells under that condition); fine-tuning; no gene-embedding API. CLI: `stack-embedding`, `stack-generation`, `stack-finetune`. | cell & gene embeddings (`predict_embeddings`), DepMap essentiality and MSigDB pathway benchmarks, perturbation prediction via Arc STATE transition model, fine-tuning with Composer. Drug-response claims rely on the chemical encoder + post-training (not in the public inference API). |
| Published performance | Beats scGPT, UCE, State, TranscriptFormer and scVI (fine-tuned and from scratch) on donor-held-out disease/condition probing and scIB integration in 21/25 Tabula Sapiens tissues; ~2× better perturbation classification on Tahoe/Parse; zero-shot in-context prediction best in 28/31 settings vs State/scVI/mean baselines. Generated Perturb-Sapiens (103M predicted cells, 28 tissues, 201 drug/cytokine conditions; HF dataset, 1.3 TB). | Blog/preprint: SOTA on DepMap gene-essentiality and MSigDB hallmark-program benchmarks, 3–30× compute efficiency; no numeric head-to-head vs scGPT/Geneformer in README/blog (preprint only). |
| NPU port | `pip install arc-stack` (pytorch-lightning, scvi-tools, geomloss; no flash-attn). Runs unmodified on Ascend when the CLI is launched through `scripts/stack_cli_npu.py` (loads the shim, `--device cuda` → npu). One library bug fixed: unmask-rate clipped to [0,1] in `stack/models/core/inference.py` (float32 schedule gave 1+ε → `np.quantile` error on any hardware). | Declared CUDA/flash-attn only. Ported by installing `llm-foundry` + `composer` with `--no-deps` (+ ~40 small deps), switching `attn_config.attn_impl` to llm-foundry's `torch` implementation and patching `tahoe_x1/model/blocks.py` to skip flash-only padding info and mask padded keys through the attention bias. Weights load with all keys matched. |

### Arc Virtual Cell Atlas / Perturb-Sapiens (data you linked)
- `gs://arc-institute-virtual-cell-atlas` (public GCS bucket, no account needed): scBaseCount (502M observational cells, 39.5 TiB), Tahoe-100M (100.6M cells, 316 GiB), Virtual Cell Challenge (300 CRISPR targets in H1 hESC, h5ad train/val/test). These are the pretraining / evaluation corpora for Stack and Tahoe-x1 and the natural fine-tuning data for perturbation tasks.
- `arcinstitute/Perturb-Sapiens` (HF, CC BY 4.0, 1.34 TB, one ~6.5 GB h5ad per condition): **not measured data** but Stack-Aligned *predictions* of 111 drugs + 90 cytokines applied to all Tabula Sapiens cell types. Useful as a prior / hypothesis atlas ("what would IFN-γ do to hepatocytes?"), not as ground truth; filter cells by `gen_logit < 2.5` as the authors do.

## 2c. A fifth model added on request (2026-12-03): CellGemma (Google)

**What it is.** `google/cellgemma-e4b` (gemma.ai/models/cellgemma; HF Space `google/cellgemma`; Colab `cellgemma-inference.ipynb`) is Gemma 4 E4B (8 B parameters incl. embeddings, 4.5 B effective, 42 layers, 16 k context) fine-tuned so that each of ~20 k human protein-coding genes is a single token. Unlike the four encoder models above it does not embed counts: the input is a *text prompt* = fixed preamble + perturbation + `Source:` (the 1,000 most expressed genes of a control cell, ranked) + `Mean Global prediction:` (the same for control + a dataset-wide mean shift) + `Target:`; the output is a ranked list of `+GENE` / `-GENE` tokens = the residual change beyond the mean shift. A shipped per-dataset MLP (`ExpressionDecoder`, 13 datasets) maps rank and direction to expression deltas. Perturbation formats: small molecule (*name + SMILES + concentration in µM*), CRISPRi knockdown (the gene's STRING knowledge-graph sentence from `kg_sentences.json`, 19,881 genes incl. LIPA), cytokine, clinical treatment, and combinations by concatenation. Training data: Tahoe-100M, L1000, sci-Plex, EmeraldBay; Nadig/Replogle (K562, HepG2, Jurkat, RPE1), VCC, Norman; Parse, Dong, TISCH. Reported Pearson-Δ on held-out splits: Tahoe unseen perturbation/cell 0.76 (mean-shift baseline 0.56), Replogle K562 unseen perturbation 0.45 (0.34), Norman 0.55 (0.48), VCC 0.16 (0.11). Apache-2.0, weights not gated, 15.6 GB bf16.

**Why it matters for this project.** It is the only model here that (a) accepts an arbitrary drug as a molecule (SMILES + dose), so statins can be asked for directly, (b) returns a *directional* gene list (up/down) rather than an embedding shift, and (c) can take any expression profile, including a pseudobulk of your own nuclei, as the source. Its weaknesses: it was trained on cell lines and a few primary datasets, never on liver nuclei; the decoders do not transfer to new assays (only the ranked lists are usable on new data); generation is autoregressive (minutes per prompt on a 910B).

**Install on the server.** Separate venv `env_cellgemma` (transformers 5.25.1 is required for Gemma 4 and would break the Geneformer/scGPT env), `cellgemma_env.sh` to activate, Jupyter kernel *CellGemma (transformers 5, Ascend NPU)*, wrapper `scripts/cellgemma_npu.py` (bf16, eager attention, single NPU, ~18 GB HBM), prompt runner `scripts/16_cellgemma_lald_npu.py` with a JSON cache per prompt, pseudobulk sources from the LAL-D cohort by `scripts/15_cellgemma_prepare_sources.py`. The Hugging Face downloader stalls through the proxy; the shards were fetched with a resumable curl loop. Results: §10.3 and notebook 11.

## 3. Server environment (as built)

- Hardware: Kunpeng 920 aarch64, 192 cores, 1.5 TB RAM, **8 × Ascend 910B3 (64 GB HBM each)**; CANN 9.1.0; `torch 2.10.0 + torch_npu 2.10.0` found in `/opt/py311`.
- Project venv: `/home/NASER/scFM/env` (inherits torch_npu; activate with `source /home/NASER/scFM/scfm_env.sh`, which also sources the CANN `set_env.sh`).
- NPU shim: `scripts/npu_compat.py` imports `torch_npu.contrib.transfer_to_npu`, so the hard-coded `"cuda"` calls in Geneformer run on `npu:0` without patching the libraries.
- Models: `models/Geneformer` (V1-10M, V2-104M, V2-316M, V2-104M_CLcancer, V1 cardiomyopathy classifier), `models/scGPT_human` (whole-human checkpoint), `models/scGPT_repo` (source, v0.2.5).
- Data: `input/pbmc3k` (10x PBMC 3k), `input/gears` (Adamson Perturb-seq via GEARS), `input/geneformer_cardiomyopathy` (DCM/HCM/NF heart snRNA-seq, pre-tokenized).

## 4. Test results (measured on this server)

All runs used one Ascend 910B3 (64 GB) each, via `scripts/npu_compat.py` (no CUDA, no flash-attention). Status as of 2026-11-30 20:40.

| Test | Script | Result | Status |
|---|---|---|---|
| Geneformer V2-104M zero-shot embedding, PBMC3k (2,638 cells) | `01` step 2 | 37 s; Leiden on embeddings vs marker cell types: ARI 0.60, NMI 0.75, ASW 0.11 | done |
| Geneformer in silico deletion (LYZ+CD74+GATA3+SPI1, 300 cells, cls+gene mode) | `01` step 3 | 67 s incl. embeddings; most-shifted genes HLA-DRA, HLA-DQB1, HLA-DMA, COTL1 (MHC-II response to losing CD74/SPI1, biologically coherent). Note: a gene *list* is treated as a combination KO, only cells expressing all genes are scored (12 here). | done, table in `output/geneformer_pbmc3k/isp_delete_stats/` |
| Geneformer goal-state scan (all genes, 200 CD14 monocytes → DC state) | `01` step 4 | 10,930 s (3.0 h) for 200 cells × 9,805 expressed genes ≈ 2.0 M single-gene deletions (~180 deletions/s on one NPU, batch 16). 679 genes pass FDR < 0.05 toward the DC state (top by shift with ≥10 cells: PPBP, S100A8, SERPINA1, TXNIP), but effect sizes are tiny (cosine shifts ~1e-4) because the *pretrained* CLS embedding is not tuned to the cell-type axis; this confirms the authors' guidance to fine-tune a classifier for the states of interest before goal-state scans (as done in `04`). Table: `output/geneformer_pbmc3k/isp_goalstate_stats/` | done |
| scGPT whole-human zero-shot embedding, PBMC3k | `02` | 32 s; ARI 0.59, NMI 0.75, ASW 0.28. Gene-embedding neighbours: CD3E→CD3D/CD3G/LCK/CD8B; MS4A1→CD79A/BANK1/CD19/CD79B; LYZ→S100A8/S100A9/FCN1 | done, `output/scgpt_pbmc3k/results.json` |
| scGPT perturbation fine-tune, Adamson Perturb-seq (2 epochs, batch 16) | `03` | 2 epochs, ~25 min per epoch (316 ms/batch of 16, 3,397 batches); held-out test: Pearson 0.989 (all genes), 0.979 (DE genes), Pearson-delta 0.61 (all) / 0.80 (DE genes). The paper reports ~0.72 Pearson-delta on DE genes after 15 epochs, so 2 epochs on NPU already reproduces the published range. Results in `output/scgpt_perturb_adamson/results.json` | done |
| **Stack-Large** (217M) zero-shot context-aware embedding, PBMC3k | `05` | 62 s on one NPU (incl. 2.6 GB checkpoint load); **ARI 0.82, NMI 0.82** vs marker labels (best of all models; the 1,600-d embedding uses the other cells of the sample as context), ASW 0.04 | done, `output/stack_pbmc3k/results.json` |
| **Stack-Large-Aligned** in-context perturbation prediction (prompt: donor-1 T/NK cells under drug; query: donor-1 DMSO B + myeloid cells; 5-step mask-diffusion) | `05` / `07` | ~2.5 min per drug condition per NPU. **NPU output is bit-identical to the CPU run** (pseudobulk Pearson 1.0000). Belinostat, scored against the measured drug-treated B/myeloid cells with the paper's synthetic-control protocol: Pearson-delta 0.39 (B) / 0.40 (myeloid) on the true top-100 DE genes, 0.23 / 0.29 on 2,000 HVGs, top-100 DE overlap 25 % (random 0.7 %). Scoring against the raw query cells instead of the synthetic control collapses Pearson-delta to ~0, so always generate the control condition too. All 14 drugs of the example (28 drug × cell-type cases, ~35 min on one NPU): mean Pearson-delta 0.38 on true top-100 DE genes, mean top-100 DE overlap 0.27 (random 0.007); best Idelalisib myeloid 0.77 / Dactolisib myeloid 0.61 / Crizotinib 0.57; weakest are drugs with <20 true DE genes (Palbociclib, Penfluridol B cells, 0.06–0.09), i.e. where there is little effect to predict. Full table: `output/stack_pbmc3k/icl_eval.csv` | done |
| **Tahoe-x1 70M** zero-shot embedding, PBMC3k (llm-foundry `torch` attention, fp32) | `06` | 51 s; ARI 0.62, NMI 0.78, **ASW 0.34** (tightest cell-type clusters of the four models); 13,393/13,714 genes in vocabulary. Gene-embedding extraction runs but the aggregated gene vectors came back empty in this quick test (not debugged; use the cell embeddings). 1.3B/3B weights are available on HF for the same script (`TX1_SIZE=1b|3b`, ~5 GB / 11 GB fp32). | done, `output/tahoe_pbmc3k/results.json` |
| Geneformer disease → target scan (V1-10M cardiomyopathy classifier, DCM → NF, 300 cardiomyocytes, all genes) | `04` | ~13 s per cell (genome-wide deletion of ~2,000 expressed genes per cell); ~280/300 cells completed before an NPU OOM caused by sharing NPU 7 with the `03` fine-tune (one job per NPU from now on). Stats computed on the saved outputs (`STATS_ONLY=1`, 20 min): 12,376 genes ranked; with the disease-fine-tuned classifier the shifts toward the non-failing state are ~0.01–0.035 cosine (300× the pretrained PBMC toy run). Top hits by shift (≥50 cells): UTY, USP9Y, EFCAB2, PROS1, WSB1, PLCE1, SORBS2, PRRX1 (12 genes FDR<0.05). **UTY/USP9Y are Y-linked**: the DCM and NF donors differ in sex, so the scan partly learns sex — any real target scan must use sex-balanced or sex-matched states. Table: `output/geneformer_cardiomyopathy/stats/dcm_to_nf.csv` | done |

### NPU porting issues found and fixed (all in `scripts/`, none in model weights)
1. Hard-coded `"cuda"` in Geneformer → handled by `torch_npu.contrib.transfer_to_npu` (no library edits).
2. No flash-attention on Ascend → full attention matrices; Geneformer batch 128 → 16, scGPT batch 64 works; ~8× smaller batches than A100.
3. scGPT pure-Python vocab fallback was O(n²) (hours to load 60k genes) → one-line patch in `models/scGPT_repo/scgpt/tokenizer/vocab_compat.py` (append path).
4. `nn.TransformerEncoder` inference fast-path needs NestedTensor ops missing on NPU → `torch.backends.mha.set_fastpath_enabled(False)` in `npu_compat.py`.
5. scGPT checkpoints use flash-attn fused `Wqkv` names → must load through `scgpt.utils.load_pretrained` (renames to `in_proj_*`), otherwise attention weights stay random.
6. Generic `torch.amp.GradScaler` fails on NPU (`aclnnAmpUpdateScale` shape error) → use `torch.cuda.amp.GradScaler` which the shim maps to the NPU scaler.
7. Geneformer's `datasets` multiprocessing uses *spawn* → scripts must be wrapped in `if __name__ == "__main__"` and must not touch `torch.npu` at import time, otherwise each worker initialises an NPU context (~0.8 GB each) and killed runs leave orphans holding HBM (kill parent-less `multiprocess.spawn` processes listed by `npu-smi info -t proc-mem -i N`).
8. Do not share one NPU between a fine-tune and a perturbation scan; keep one job per device.

## 5. Which queries you can ask, and how

Both models work on the same input: a cell × gene **count matrix** (10x / snRNA-seq, human). Everything below is a function of that matrix plus the pretrained weights; no other modality is needed.

### 5.1 Query catalogue (what is actually implemented, and where)

| # | Question you can ask | Model / function | Mode | What you get back | Script here |
|---|---|---|---|---|---|
| Q1 | *What cell types / states are in my sample? How does a disease sample differ from control?* | Geneformer `EmbExtractor`; scGPT `embed_data` | zero-shot | 768-d (GF) / 512-d (scGPT) cell embeddings → cluster, UMAP, label transfer, distance between disease and control cells per cell type | `01`, `02` |
| Q2 | *Annotate cell types automatically* | scGPT `Tutorial_Annotation` (fine-tune classifier head); Geneformer `Classifier(classifier="cell")` | fine-tune on a labelled reference (e.g. a CELLxGENE atlas of the same organ) | per-cell label + confidence | tutorials in `models/` |
| Q3 | *If I knock out / overexpress gene X, how does each cell's state shift?* | Geneformer `InSilicoPerturber(perturb_type="delete" / "overexpress" / "inhibit" / "activate")` | zero-shot (pretrained) or on a fine-tuned classifier | cosine shift of cell embedding per cell, aggregated by cell type; with `emb_mode="cls_and_gene"` also which *other* genes' embeddings move (= downstream effect ranking) | `01` step 3 |
| Q4 | *Which genes, when deleted (or activated), push diseased cells back toward the healthy state?*  (target discovery) | Geneformer `cell_states_to_model` + `InSilicoPerturberStats(mode="goal_state_shift")` | fine-tuned disease classifier (recommended) or pretrained | ranked gene list with shift-to-goal, p-values vs random, N cells; the cardiomyopathy demo is the published use-case | `04` (`01` step 4 is a toy version: monocyte → DC) |
| Q5 | *What is the full post-perturbation expression profile of gene X knockdown in this cell type?* | scGPT `TransformerGenerator` fine-tuned on Perturb-seq (GEARS loader); scFoundation+GEARS likewise | **needs Perturb-seq training data in the same cell context** (e.g. Adamson/Norman/Replogle K562, RPE1) | predicted expression vector for seen and *unseen* single/double perturbations; Pearson δ on top-20 DE genes | `03` |
| Q6 | *Which perturbation would move cells from state A to state B?* (reverse perturbation) | scGPT perturbation model, iterate candidates; Geneformer Q4 | fine-tuned (scGPT) / zero-shot (GF) | ranked candidate genes | `04` pattern |
| Q7 | *Which genes act together / what is the regulatory network in this cell type?* | scGPT `Tutorial_GRN` / `Tutorial_Attention_GRN` (gene-embedding similarity, attention maps); Geneformer gene embeddings | zero-shot | gene–gene similarity graph, attention-derived edges; must be validated against ChIP/ATAC/known TF targets | `02` step 2 (nearest genes) |
| Q8 | *Is this gene a TF target / dosage-sensitive / disease gene?* | Geneformer `Classifier(classifier="gene")` fine-tuning on gene labels | fine-tune | per-gene class probability | `examples/gene_classification.ipynb` |
| Q9 | *Integrate many batches / datasets of my organ* | scGPT `Tutorial_Integration` (fine-tune with DSBN), or FM embedding + scVI adapter (SCMBench) | fine-tune | batch-corrected embedding | tutorials |
| Q10 | *Integrate RNA + ATAC (multiome) or RNA + protein (CITE-seq)* | scGPT `Tutorial_Multiomics` | fine-tune | joint embedding — but SCMBench shows GLUE / scJoint / Seurat WNN do this better | tutorials |
| Q11 | *Map my cells onto a reference atlas / find the closest known cell state* | scGPT `Tutorial_Reference_Mapping` (FAISS index over CELLxGENE embeddings) | zero-shot | nearest reference cells & labels | tutorials |
| Q13 | *What would my cells look like under condition X (drug, cytokine, disease donor, age) for which I only have *other* cells measured?*  ("cell prompting") | **Stack-Large-Aligned** `stack-generation`: prompt = any measured cells under X, query = your control cells of any cell type | zero-shot in-context (no fine-tuning) | predicted expression matrix of your cells under X + confidence logit per cell; generate the control condition too and compare against it | `05`, `07` |
| Q14 | *Context-aware embedding / integration of many donors or disease samples* | **Stack** `stack-embedding` (cells grouped by sample) | zero-shot | 1,600-d embeddings that encode sample-level state; best donor-held-out disease probing in the paper | `05` |
| Q15 | *Drug-exposure-aware embeddings / cancer-line context* | **Tahoe-x1** (pretrained on Tahoe-100M, 50 cancer lines × 1,100 drugs; 3B has a chemical encoder) | zero-shot / fine-tune | cell & gene embeddings; drug-conditioned outputs need the 3B model + post-training (not exposed in the public inference script) | `06` |
| Q12 | *Organ-level profile: how does the cell-type composition and per-type state change with disease / KO?* | Not a single model call. Recipe: Q1/Q2 per sample → composition table; Q3/Q4 per cell type → state shifts; summarise per organ | composed | per-organ tables + UMAPs | compose from `01`/`04` |

### 5.2 How "disease" and "knockout" enter the model

- **Disease is not a token.** The models never see a disease label during pretraining; disease enters either (a) as *data* (you embed disease and control cells and compare), or (b) as a *label* used to fine-tune a classifier whose embedding space is then used for Q4 goal-state shifts (the cardiomyopathy pipeline). Geneformer's own paper used (b): 3-class fine-tune (DCM/HCM/NF) → delete each gene in DCM cardiomyocytes → rank genes whose deletion moves cells toward NF → experimental validation of the top hits in iPSC cardiomyocytes.
- **Knockout is modelled as token removal (Geneformer) or a perturbation flag (scGPT).** Geneformer's "delete" removes the gene's token from the rank-ordered input; "overexpress" moves it to the top rank. This is a *representation-level* approximation: no dosage, no time, no cell-cell signalling, and effects of genes that are not expressed in the cell cannot be modelled (a non-expressed gene has no token to delete). scGPT's perturbation head is trained on real Perturb-seq outcomes and predicts expression values, so it is quantitative, but only within the cell context it was trained on (K562 for Adamson/Norman).
- **Cell type / organ** context is implicit: the model infers it from the expression profile. To ask organ-level questions you run the per-cell queries on all cells of the organ sample and aggregate by annotated cell type (Q12).

## 6. Variants as input, and targeted-therapy prediction

### 6.1 Can variant (DNA) data be an input?  Short answer: not directly.

Neither Geneformer nor scGPT (nor scFoundation, UCE, scPRINT) takes nucleotide sequence or genotype as input; their vocabulary is **gene identity + expression rank/value**. There is no token for "TP53 R175H" or "rs12345". Three practical bridges exist, in increasing fidelity:

1. **Variant → effect → perturbation type.** Classify the variant first (ClinVar/VEP/AlphaMissense: LoF, GoF, regulatory) and translate it into a Geneformer perturbation: LoF/nonsense/frameshift → `delete`; hypomorphic → `inhibit`; GoF/amplification → `overexpress`/`activate`; heterozygous LoF ≈ `inhibit` with `perturb_rank_shift`. This is coarse (no allele-specific effect) but it is the only zero-shot path, and it is what people actually do with scFMs today.
2. **Regulatory / non-coding variant → expression change → scFM input.** Use a sequence model (AlphaGenome, Enformer, Borzoi) to predict the variant's effect on expression/accessibility of nearby genes in the relevant cell type, then apply that change to the cell's expression vector before embedding it (or feed it as a scGPT value-level perturbation). The `/alphagenome-single-variant-analysis` skill on this server can produce the first step. This gives cell-type-resolved, quantitative input, but it chains two models and the uncertainty compounds.
3. **Genotype as a label for fine-tuning.** If you have scRNA-seq from carriers vs non-carriers (e.g. your rare-disease / transplant cohorts), fine-tune a cell classifier on genotype; then Q4 (goal-state shift) finds genes whose perturbation moves carrier cells toward non-carrier state. This is the cardiomyopathy recipe with genotype instead of diagnosis, and it is the most defensible use of patient variants with these models.

What is *not* feasible with these two models: predicting the effect of a novel missense variant from sequence, allele-specific expression modelling, somatic clonal structure, or any direct VCF ingestion. Models that do read DNA (Enformer/Borzoi/AlphaGenome, Evo 2, Nucleotide Transformer) are a different family and must be composed with the scFM as in (2).

### 6.2 Targeted-therapy prediction

What the scFMs can contribute, honestly:

- **Target discovery (gene level): yes, as a hypothesis generator.** Q4 is literally "which gene, if knocked out/activated, reverts the disease cell state". Geneformer's authors validated this for cardiomyopathy and for malignant → benign shifts; it is also the logic behind the `Geneformer-V2-104M_CLcancer` model (continually pretrained on cancer cells, in `models/`). Output is a ranked gene list with statistics, not a mechanism — every hit needs orthogonal evidence (Open Targets tractability, STRING, literature; the `/opentargets-database` and `/string-database` skills exist here) and wet-lab validation.
- **Drug-response prediction: only with a dedicated head and drug data.** scFoundation ships a DeepCDR drug-response head (cell-line IC50 from bulk expression + drug SMILES) and GeneCompass does similar; scGPT/Geneformer have no drug representation at all. For a patient's single-cell sample the honest pipeline is: scFM embedding of the tumour cells → match to the closest cell lines / reference states (Q11) → look up measured drug sensitivities (GDSC/DepMap) for those states. This is retrieval, not prediction.
- **Perturbation-response (Q5) as a therapy proxy: yes, but context-bound.** A fine-tuned scGPT perturbation model predicts the transcriptional consequence of knocking down a drug's target, including unseen combinations, which is a useful in-silico screen for combination targets. It is only reliable in the cell context of the Perturb-seq training set; transferring a K562-trained model to patient hepatocytes is not supported by current evidence.
- **Patient stratification / biomarker: yes.** Embedding-space distances and fine-tuned classifiers (Q1/Q2) give cell-type-resolved disease scores that can be used as biomarkers; SCMBench found scGPT zero-shot embeddings competitive for marker-gene recovery.

Bottom line: scFMs can *prioritise targets* and *simulate target knockout* at the cell-state level; they cannot by themselves predict which approved drug a patient should receive. Treat them as the hypothesis layer in a pipeline whose other layers are variant annotation (AlphaGenome / ClinVar), target databases (Open Targets, DepMap/GDSC) and experimental validation.

## 7. Recommendation

- **Feasible on this server**: both models run on Ascend 910B with the shims above; zero-shot embedding/annotation and in silico knockout queries take seconds to minutes; genome-wide goal-state scans ~13 s/cell (V1-10M) so budget hours per few hundred cells, or run cells across the 8 NPUs in parallel.
- **Use Geneformer** for knockout / overexpression / disease-to-healthy target ranking (Q3, Q4); fine-tune a disease classifier on your own cohort first (cardiomyopathy recipe) for trustworthy goal-state shifts.
- **Use scGPT** for annotation, integration, GRN and quantitative perturbation prediction (Q5), but only after fine-tuning on Perturb-seq of a matching cell context; use GLUE/scJoint/Seurat for multi-omics integration (SCMBench, Nature Methods benchmark).
- **Use Stack-Large-Aligned** for in-context condition prediction (drug, cytokine, donor/disease prompts) and Stack-Large for context-aware embeddings; **use Tahoe-x1** when an Apache-2.0 model with drug-screen pretraining is required.
- **Variants** enter only indirectly (variant → predicted effect → perturbation type, or genotype as a fine-tuning label); **therapy** output is a ranked target hypothesis list, not a drug recommendation. Combine with AlphaGenome, Open Targets, DepMap/GDSC and wet-lab validation.
- **Stack** is the strongest zero-shot embedding model on this server (ARI 0.82 vs ~0.6 for the others) and the only one that answers "what would *my* cells do under condition X" without fine-tuning (Q13), with NPU output identical to CPU. Its blocker is the **non-commercial licence**; for company use, obtain a licence from Arc or restrict it to internal research/evaluation. **Tahoe-x1** is Apache-2.0, runs on the NPU after small patches, gives the tightest cell-type clusters, and is the natural choice when drug/cancer-line context matters; the 1.3B/3B models are one environment variable away but need ~5/11 GB fp32 and smaller batches.
- Suggested pairing for your queries: Geneformer (knockout / goal-state target ranking) + Stack or Tahoe-x1 (embeddings, condition/drug prompting) + scGPT (Perturb-seq-trained knockdown prediction, GRN); keep GLUE/scJoint/Seurat for multi-omics integration.
- Next steps: re-run `04` logic on one of your own disease cohorts (e.g. MASLD liver or transplant data under `/home/NASER`) with a fine-tuned V2-104M classifier, and compare Geneformer vs scGPT target lists.

## 8. Design: a multi-model perturbation predictor (drug / gene knockout / CNV → tissue expression and composition)

Goal as stated: for a tissue, predict the expected expression and the cell-type abundances **before and after** a perturbation (drug, knockout, copy-number variant), run DGE + enrichment on the result, study dosing by modulating a target gene's expression, and do this with several foundation models whose outputs can be fused or extended with an extra layer.

### 8.1 What each piece maps to (measured on this server)

| Capability needed | Supported today? | Backend(s) | Notes / gap |
|---|---|---|---|
| Baseline tissue profile (cell types, per-type expression) | yes | any of the four embedders + marker/reference annotation (Stack best: ARI 0.82) | Input = your own tissue scRNA-seq, or public atlas cells (Tabula Sapiens / scBaseCount) when you have none. |
| **Gene knockout → per-cell expression change** | yes (two flavours) | scGPT perturbation model (quantitative, needs Perturb-seq in a matching context; Pearson-delta 0.80 on DE genes after 2 epochs on Adamson); Geneformer `delete` (representation-level shift, zero-shot, any gene expressed in the cell) | Geneformer gives embedding shifts, not expression; expression must be decoded via nearest-cell lookup or a trained decoder. Stack can also do KO by prompting if you have *measured* KO cells for any cell type (Q13). |
| **Drug → expression change** | yes, context-bound | Stack-Aligned in-context prompting (zero-shot across cell types; Belinostat Pearson-delta 0.39 on DE genes); Tahoe-x1 (pretrained on Tahoe-100M; drug-conditioned generation needs 3B + post-training); scGPT fine-tuned on drug-response Perturb-seq | Prompt data exist for ~1,100 drugs × 50 cancer lines (Tahoe-100M) and 144 drugs in PBMC (OpenProblems); outside those, drug→target→knockout proxy (next row). |
| **Dose** (e.g. 25 %, 50 % inhibition of a target) | partly | Geneformer `inhibit`/`activate` with `perturb_rank_shift` (rank-based, coarse); scGPT value-level perturbation flags are binary; Stack: scale the target gene in the prompt cells before prompting | No model has a calibrated dose axis. Realistic path: map dose → fractional target-expression change (from pharmacology / Tahoe-100M dose series: 5 doses per drug), apply as a graded expression edit, read out the response curve. |
| **CNV → expression** | by proxy only | Treat a deletion as `inhibit`/0.5× and an amplification as `overexpress`/2× of every gene in the segment, then run the KO/overexpression machinery per gene or as a combination (Geneformer supports multi-gene combos) | Dosage compensation and cis/trans effects are not modelled; validate against your own CNV cohorts (NGDB_CNV_SV) by embedding carriers vs non-carriers. |
| **Cell-type abundance after perturbation** | **no model predicts this** | Must be an added layer: (i) proliferation/apoptosis proxies from predicted expression (cell-cycle, apoptosis scores) → composition change; (ii) per-cell "state-transfer" via Stack prompting, then re-annotate and count; (iii) supervised layer trained on perturbation atlases that measured composition (Tahoe-100M, VCC, Parse PBMC) | This is the main research component of your predictor; treat it as a separate model. |
| DGE + enrichment on predictions | yes, standard | scanpy `rank_genes_groups` / PyDESeq2 on predicted vs predicted-control pseudobulks, then `/reactome-database`, decoupleR/PROGENy | Always compare prediction-vs-*predicted*-control (synthetic control), never prediction-vs-raw-input: the Belinostat test showed Pearson-delta 0.40 vs 0.0 depending on this choice. |
| Fusion across models | yes, cheap | Rank-level fusion of DE gene lists (RRA / Borda), z-scored log-FC averaging weighted by each model's validation score, or a small stacking regressor on held-out Perturb-seq | Models disagree systematically (Geneformer = rank space, scGPT/Stack = expression space); fuse at the DE-gene / pathway level, not at the embedding level. |

### 8.2 Proposed architecture

```
                    ┌────────────────────────────────────────────────────────┐
 tissue h5ad ──►    │ 1. Baseline: QC → annotation (Stack/Geneformer embed +  │
 (own or atlas)     │    reference labels) → per-type pseudobulk & composition │
                    └───────────────┬────────────────────────────────────────┘
 perturbation spec ─► 2. Perturbation adapter (one schema → per-model edits)
   {type: drug|KO|CNV|dose,            drug  → prompt cells (Tahoe-100M / OpenProblems / Parse) for Stack
    target(s), magnitude,                    → target genes (ChEMBL/OpenTargets) → KO/inhibit for GF & scGPT
    tissue, cell types}                KO    → GF delete / scGPT pert flag / Stack prompt (if measured KO exists)
                                       CNV   → segment genes → graded inhibit/overexpress (GF), value edits (scGPT)
                                       dose  → fractional expression edit of target (all backends)
                    ┌────────────────────────────────────────────────────────┐
                    │ 3. Backends run on NPUs (one job per device):           │
                    │    Geneformer V2 | scGPT-pert | Stack-Aligned | Tahoe-x1│
                    │    each returns predicted cells (or shifts) + predicted │
                    │    CONTROL under the same pipeline                      │
                    └───────────────┬────────────────────────────────────────┘
                    4. Harmoniser: decode shifts → expression where needed; per-type pseudobulk;
                       DE (pred vs pred-control); composition layer (added model); confidence
                    5. Fusion: weighted/rank fusion of DE lists per model → consensus DE, pathways
                    6. Outputs: per-tissue / per-cell-type tables, DGE, enrichment, dose curves, QC flags
```

Implementation notes
- Keep the **perturbation spec** model-agnostic (JSON) so a new backend is a plug-in; the four scripts in `scripts/` already show each backend's native call.
- Run every backend on its own NPU (8 available) and always produce the **synthetic control** in the same run.
- Validation set before trusting fusion weights: Adamson/Norman (genetic, K562), Tahoe-100M dose series (drug, cancer lines), VCC H1-hESC (300 CRISPR targets), Parse PBMC cytokines, and your own cohorts (MASLD liver, transplant) for disease/CNV. Compute cell-eval metrics (Pearson-delta, DE overlap, direction match) per backend; use them as fusion weights.
- The **composition layer** is the piece to build: start with a supervised model on Tahoe-100M (composition per drug × cell line) and VCC, with inputs = baseline composition + fused predicted DE/pathway scores.
- Licensing: Geneformer, scGPT, Tahoe-x1 are permissive; Stack is non-commercial — plan the product path without it, or license it from Arc.

## 9. Case study: LAL-D liver nuclei (LIPA c.607G>A homozygous) — can the models predict the real expression pattern?

**Data used (copied read-only into `input/LALD/`)**: the three LAL-D liver snRNA-seq donors (D1–D3; 24,533 QC'd nuclei) merged with 17 healthy-liver nucleus donors (Andrews 2022, Watson 2025 ≤ 50 y; 113,228 nuclei), i.e. the annotated object of your notebook 14, with your notebook-15/21 DE tables as ground truth: 2,029 robust DEGs found at both nucleus and pseudobulk level (hepatocyte 816, macrophage 407, stellate 288, endothelial 260, cholangiocyte 144, T/NK 114) and the known biology (SREBP2 synthesis programme up, ABCA1 down, foamy LAM macrophage programme). Caveat inherited from the design: LAL-D vs control is also Singleron vs 10x and Oman vs North America; every model result below carries the same confound.

**Questions and how they are tested** (scripts `08`–`11`, all on the NPUs):

| Question | Test | Model |
|---|---|---|
| Q-A Do the models "see" the LAL-D state? | zero-shot embeddings; within each cell type: LAL-D vs control silhouette and donor-held-out classification; Andrews-vs-Watson silhouette as the batch yardstick | Geneformer (`09`A), Stack (`10`A) |
| Q-B Can a LAL-D-vs-healthy liver classifier be learned and transferred to a held-out patient? | fine-tune Geneformer cell classifier, donor-split (D3 + 4 control donors held out) | Geneformer (`09`B) |
| Q-C **Does LIPA knockout move healthy hepatocytes toward the LAL-D state?** | delete every expressed gene in 100 control hepatocytes with the fine-tuned model; rank genes by shift toward LAL-D; report LIPA's rank; LIPA-only deletion in 1,000 control hepatocytes → which genes' embeddings move, overlap with your real hepatocyte DEGs (Fisher) | Geneformer (`09`C) |
| Q-D Which gene deletions move LAL-D hepatocytes back toward healthy (candidate targets)? | reverse scan in 100 LAL-D hepatocytes; overlap of the top-200 with "up in LAL-D" DEGs | Geneformer (`09`D) |
| Q-E **Can the LAL-D profile be predicted from cells?** | Stack prompting: prompt = one LAL-D donor's nuclei, query = a healthy donor's nuclei → predicted LAL-D version of healthy nuclei; synthetic control = same query prompted with another healthy donor; per cell type Pearson-delta / direction accuracy against the real LAL-D-vs-control delta on your robust DEGs, with a control-vs-control prompt as null | Stack-Aligned (`10`B) |
| Q-F **Statin effect on the LAL-D liver** | Stack prompting with OpenProblems PBMC cells treated with atorvastatin (and pitavastatin) + DMSO as prompts, LAL-D nuclei (and healthy nuclei) as queries → predicted statin-vs-DMSO delta per liver cell type; checked against statin pharmacology (SREBP2 feedback induction of HMGCR/LDLR/HMGCS1/INSIG1) and, optionally, Tahoe-100M HepG2 pitavastatin/pravastatin dose series (0.05–5 µM) | Stack-Aligned (`11`) |

Notes on what the models cannot do here: LIPA carries a *missense* variant (c.607G>A, residual activity), whereas Geneformer's "delete" models a complete loss of the LIPA token; the Geneformer scan therefore approximates a null allele. The statin test has no measured statin-treated liver nuclei in your data, so it is a prediction with pharmacological plausibility checks, not a validation, unless some donors were on statins at biopsy (then their nuclei would be the ground truth).

### 9.1 Results

**Stack (script `10`)**

| Cell type | nuclei (emb) | LAL-D vs control silhouette | donor-held-out balanced acc. | Andrews vs Watson silhouette (batch yardstick) |
|---|---|---|---|---|
| Hepatocyte | 34,766 | 0.038 | 0.996 | 0.026 |
| Endothelial | 5,861 | 0.029 | 0.982 | 0.027 |
| Stellate/fibro | 3,884 | 0.037 | 0.992 | 0.014 |
| Cholangiocyte | 1,635 | 0.044 | 0.970 | 0.029 |
| T/NK | 1,921 | 0.047 | 0.989 | 0.011 |

Q-A: LAL-D nuclei are linearly separable from healthy nuclei in every cell type on held-out donors, but the separation is of the same magnitude as the Andrews-vs-Watson lab difference, so with the platform/population confound this cannot be read as "the model sees LAL-D biology". 48,067 nuclei were embedded in 44 s on one NPU.

Q-E (in-context disease prompting; prompts D1/D2/D3, query = healthy W24, synthetic control = healthy prompts C72/W8; 5 generations in 10 min):

| Cell type | n query | robust DEGs | Pearson-Δ HVG2000 | Pearson-Δ robust DEGs | direction acc. | DE overlap top-100 | null (ctrl-vs-ctrl prompt) |
|---|---|---|---|---|---|---|---|
| Hepatocyte | 1,449 | 531 | −0.17 | −0.25 | 0.38 | 0.13 | −0.09 |
| Endothelial | 191 | 184 | 0.04 | 0.09 | 0.55 | 0.05 | 0.10 |
| Stellate/fibro | 42 | 219 | 0.00 | −0.04 | 0.47 | 0.05 | −0.03 |
| Cholangiocyte | 46 | 102 | −0.01 | −0.01 | 0.50 | 0.03 | 0.28 |
| T/NK | 34 | 88 | 0.01 | 0.07 | 0.49 | 0.09 | 0.19 |

**Stack cannot transfer the LAL-D state from your nuclei onto healthy nuclei**: direction accuracy on your robust DEGs is at chance and the hepatocyte prediction is anti-correlated with the real change. This is the opposite of the PBMC drug benchmark (Pearson-Δ 0.4–0.8), and the difference is the setting: cross-platform (Singleron nuclei → 10x nuclei), cross-population, hepatocyte-dominated tissue that is rare in the model's immune-heavy post-training data, and a disease effect that is subtle relative to lab effects. The lab-transfer positive control (`10b`) is reported below.

**Positive control (script `10b`, lab-difference transfer: prompts Andrews C41/C70 vs Watson W8/W17, query Watson W24)**: Pearson-Δ on the top-200 real Andrews-vs-Watson genes −0.08 to −0.00, direction accuracy 0.45–0.50, DE overlap 0.05–0.13 in all five cell types. Stack does not transfer the lab difference either, so on these liver nuclei its in-context generation is not following the prompt condition at all (diagnostics below), rather than specifically missing LAL-D biology.

**Diagnostics of the liver generations**: the nine generated versions of the W24 query (prompted with 3 LAL-D donors, 2 Watson and 2 Andrews donors) are nearly identical to one another (pairwise pseudobulk r ≥ 0.997, mean |Δ| 0.02 log units) and all sit at r ≈ 0.92 to the input query; the model's own confidence logits are as favourable as in the PBMC benchmark (100 % of nuclei below the 2.5 threshold). Stack-Aligned therefore reconstructs liver nuclei with prompt-independent noise instead of transferring the prompt condition. Likely causes: snRNA-seq liver nuclei (hepatocyte-dominated, intron-rich counts) are far from its immune-cell post-training distribution, and the prompt/query come from different platforms. Conclusion for your question: **Stack cannot predict the LAL-D liver expression pattern from cells in this setting**; an in-domain PBMC test (same platform, immune cells; script `10c`) is reported next.

**In-domain PBMC test (script `10c`; your PBMC scRNA-seq: prompts = affected D1/D2, healthy D7 as synthetic control, carrier D5 as null; query = healthy D8, 2,527 cells; 4 generations in 9 min)**

| Cell type | n query | Pearson-Δ HVG2000 | Pearson-Δ top-200 real DE | direction acc. | DE overlap top-200 | r(affected-prompt output, healthy-prompt output) |
|---|---|---|---|---|---|---|
| T | 1,628 | −0.10 | −0.17 | 0.47 | 0.18 | 0.995 |
| Monocyte | 381 | −0.02 | 0.00 | 0.46 | 0.20 | 0.994 |
| B | 307 | 0.02 | 0.01 | 0.43 | 0.22 | 0.977 |
| NK | 170 | −0.03 | −0.05 | 0.47 | 0.11 | 0.978 |
| DC | 41 | −0.04 | −0.08 | 0.48 | 0.15 | 0.952 |

Same picture as in the liver: the affected-donor prompt barely changes the output and the predicted direction of your real affected-vs-healthy DEGs is at chance. **Conclusion for Q-E: Stack's in-context prompting does not reproduce the LAL-D expression pattern, neither in liver nuclei nor in same-platform PBMC.** Its documented strength is transferring strong acute perturbations (drugs, cytokines) across cell types; a chronic, metabolic, donor-level disease signature of modest size is not something the model picks up from a few thousand prompt cells.

**Geneformer fine-tuned scans (script `09`; V2-104M; 26,393 nuclei subsampled 300 per donor × cell type, 900 for LAL-D donors; total 3.1 h on one NPU)**

Q-A zero-shot (CLS embeddings): LAL-D vs control silhouette 0.07–0.11 per cell type, donor-held-out balanced accuracy 0.96–0.99, Andrews-vs-Watson silhouette 0.01–0.04. Same reading as for Stack: separable, but of batch-like magnitude under the platform confound (Geneformer's rank encoding gives a somewhat larger LAL-D silhouette than Stack's, 0.08 vs 0.04 in hepatocytes).

Q-B classifier: 1 epoch, 6 frozen layers, 15 min; held-out donors (patient D3 + C41, W8, W17, W26, W39): accuracy 0.975, macro-F1 0.975 (confusion: 1,174/1,186 LAL-D nuclei and 1,152/1,200 control nuclei correct). A LAL-D-vs-healthy liver classifier therefore transfers to an unseen patient, with the caveat that platform is perfectly collinear with disease in this design.

Q-C LIPA knockout → LAL-D state? **No.** In the genome-wide deletion scan of 100 control hepatocytes (12,705 genes ranked by shift toward the LAL-D state embedding), LIPA ranks 6,846th with a shift of −0.0001 (FDR 0.89), and LIPA was present in only 13 of the 100 nuclei (it is detected in 17 % of nuclei overall). The top of the ranking is dominated by macrophage/ambient genes (CD163, C1QB, MS4A4A) and mitochondrial transcripts; the top-200 is weakly enriched for your "down in LAL-D" hepatocyte DEGs (7 of 187, odds 2.5, p = 0.03) and not for "up" genes. LIPA-only deletion in 595 control hepatocytes (`cls_and_gene`) leaves the cell embedding unchanged (cosine 0.9999) and the genes whose embeddings move are not enriched for your DEGs (1 of 657, p ≈ 1).

Q-D reverse scan (100 LAL-D hepatocytes toward healthy): 76 genes pass FDR < 0.05 but the top-200 is not enriched for "up in LAL-D" DEGs (3 of 470, p = 0.98) and the top hits (NUFIP1, GOLGA6L4, GUCY1B1, KLF5, GGT1, CDKN1C …) are not interpretable as LAL-D targets.

**Tahoe-x1 (script `13`; same 26,393-nucleus subsample as the Geneformer test; embeddings only, no perturbation API)**

| Model | time (1 NPU) | hepatocyte LAL-D vs control silhouette | hepatocyte Andrews-vs-Watson silhouette | donor-held-out acc. (range over 5 cell types) |
|---|---|---|---|---|
| Tahoe-x1 70M | 7.9 min | 0.22 | 0.11 | 0.97–0.99 |
| Geneformer V2-104M | (above) | 0.08 | 0.03 | 0.96–0.99 |
| Stack-Large | (above) | 0.04 | 0.03 | 0.97–0.996 |

Tahoe-x1 gives the most separated LAL-D state of the three (hepatocytes 0.22, other types 0.13–0.16) but also the largest lab effect, i.e. its embedding is the most sensitive to sample-level differences in general; disease-to-batch ratio ≈ 2 in hepatocytes vs ≈ 3 for Geneformer and ≈ 1.5 for Stack. For your questions it adds no perturbation capability (the public code has no knockout, prompting or drug-conditioning entry point); its value is as an Apache-2.0 embedding backbone pretrained on a drug screen, to be fine-tuned if hepatocyte drug-response data become available. The 1.3B model (24 layers, d = 2048; 60 min for the same 26,393 nuclei at fp32, batch 8) gives the same picture as the 70M: hepatocyte LAL-D silhouette 0.16 vs lab 0.08, other types 0.10–0.15 vs 0.02–0.11, held-out-donor accuracy 0.96–0.99; scaling the model does not change what can be concluded from your data.

### 9.2 Answers to your three questions

1. **Can the models predict the LAL-D liver expression pattern?** Not from first principles. Both Geneformer and Stack *learn* to recognise LAL-D nuclei when shown them (held-out-donor accuracy 0.96–0.99), but neither reproduces your DEG pattern from a LIPA perturbation or from cell prompts: Stack's in-context generation is prompt-insensitive on liver nuclei and fails even in-domain on your PBMC; Geneformer's LIPA deletion is a no-op because LIPA is a low-rank, rarely detected token in nuclei and a missense allele is not a token deletion anyway. The robust LAL-D signature you measured (SREBP2 programme up, ABCA1 down, foamy macrophages) is not recoverable from these models' zero-shot perturbation machinery.
2. **LIPA knockout on the liver profile vs real data**: Geneformer ranks LIPA deletion as inert (rank 6,846 / 12,705; no overlap of affected genes with your DEGs). Models that reason at the pathway level (lysosomal lipase loss → lysosomal cholesteryl-ester accumulation → SREBP2 activation) do not exist in this family; the knockout question needs a mechanistic/metabolic layer or Perturb-seq data with LIPA knockdown in hepatocyte-like cells (none public; Tahoe-100M has HepG2 but no LIPA perturbation).
3. **Statin effect**: untestable with the available prompts (the public atorvastatin PBMC data carries no SREBP2 response) and inert as a Geneformer HMGCR deletion. The usable route is Tahoe-100M HepG2 pitavastatin/pravastatin (3 doses) as prompt and ground truth, or, better, statin-treated patient tissue.

What *is* usable from this exercise: (i) Stack/Geneformer embeddings as fast, robust features for classifying nuclei by disease state across donors (a biomarker/stratification use), (ii) the fine-tuned Geneformer classifier as a scorer of "how LAL-D-like" a new liver sample is, and (iii) the pipeline itself (scripts `08`–`12`), which runs end-to-end on the NPUs and can be pointed at Perturb-seq or drug-screen data when such data for hepatocytes become available.

**Statin (Q-F, script `11`)**: prompts = OpenProblems donor-1 PBMC treated with atorvastatin (n = 100/41/61/150 B/myeloid/NK/CD4 T cells) vs DMSO; queries = your LAL-D PBMC (D1), LAL-D liver nuclei (D1) and healthy liver nuclei (C41); 6 generations in ~20 min on one NPU. Predicted statin-vs-DMSO change of the SREBP2 feedback programme (HMGCR, HMGCS1, LDLR, INSIG1, SQLE, FDFT1, MVD, IDI1) was ≈ 0 in every PBMC type (−0.06 to +0.09 log units), −0.17 in LAL-D hepatocytes (INSIG1 −0.69, SQLE −0.42, i.e. the *wrong* direction) and +0.03 in healthy hepatocytes, with isolated large swings (SCD −1.5, APOB +1.6) that are generation noise. **Important control**: the atorvastatin-treated prompt cells themselves show no SREBP2 induction either (mean −0.05 to +0.05), so this public PBMC dataset carries essentially no statin signal to transfer; the test is inconclusive for the prompt-based route rather than a verdict on statins. Routes that can answer the statin question: (i) Tahoe-100M HepG2/C3A cells treated with pitavastatin or pravastatin at 0.05/0.5/5 µM (hepatocyte-like, strong SREBP2 response expected) as prompts and as ground truth (cells live in the 340 GB parquet shards; the pseudobulk-DE shards are an alternative); (ii) a mechanistic proxy with Geneformer, deleting/inhibiting HMGCR in LAL-D vs healthy hepatocytes (script `12`, below); (iii) ideally, snRNA-seq of a statin-treated LAL-D liver, which would be the only real validation.

**Geneformer pretrained deletion readouts (script `12`; HMGCR = statin-target proxy, LIPA; 800 LAL-D and 800 healthy hepatocytes each, V2-104M without fine-tuning, 15 min on one NPU)**: deleting either gene changes the hepatocyte embedding by almost nothing (cosine 0.9999–1.0 to the unperturbed cell), the top-30 "most shifted" genes (e.g. PIEZO1, DDC, IL1RN, CEMIP) contain no SREBP2/cholesterol genes (0 of ~25 in the top-200 for all four runs), and the top-200 lists of *both* genes show the same modest enrichment for "up in LAL-D" DEGs (odds 1.4–3.1) and none for "down" genes, i.e. a detection-frequency artefact, not target-specific biology. Conclusion: with the *pretrained* model, single-gene deletion in hepatocytes gives no usable statin or LIPA readout; the fine-tuned goal-state scan (next) is the informative Geneformer test.

## 10. Notebooks for perturbation analysis (run from your laptop via JupyterLab)

Folder `notebooks/`, kernel **scFM (Ascend NPU)** (registered system-wide; activates the project venv with the CANN toolkit and the NPU shim). Start JupyterLab on the server with `bash /home/NASER/scFM/notebooks/start_jupyter.sh` (port 8890) and tunnel `ssh -N -L 8890:127.0.0.1:8890 <server>`.

| Notebook | What it does |
|---|---|
| `00_setup_and_which_model` | NPU/model/data check, the model-choice table, `prepare_tissue()` to standardise any h5ad (executed successfully on the kernel) |
| `01_geneformer_knockout_and_targets` | tokenise a tissue; zero-shot map; `knockout()` for delete / overexpress / inhibit / activate of one gene or a combination with per-gene readout; `train_state_classifier()` + `goal_state_scan()` for target ranking between two states (demo on the LAL-D classifier) |
| `02_scgpt_perturbation_prediction` | load the Perturb-seq-trained scGPT; `predict_perturbation(["GENE"])` and double perturbations; comparison to held-out measured conditions; gene-neighbour queries from the pretrained gene space |
| `03_stack_in_context_drug_prompting` | build a drug + vehicle prompt from OpenProblems (144 drugs), generate your cells under the drug, per-cell-type delta vs the synthetic control, scanpy DE on generated cells; notes on disease prompts |
| `04_tahoe_x1_embeddings` | Tahoe-x1 cell/gene embeddings on the NPU (70m/1b/3b) |
| `05_tissue_perturbation_pipeline` | a perturbation **spec** (knockout, overexpress, CNV segment → genes via Ensembl REST, dose → graded inhibition, drug → Stack prompt) → backend adapters → per-cell-type affected-gene tables → ORA enrichment (local GMT or gseapy) → composition proxy from proliferation/apoptosis scores |

### 10.1 HLiCA liver notebooks (06–09): what the models answer on a public, annotated liver
Executed on the HLiCA nucleus subset (7,866 nuclei, 500 per major type, 32 donors, zonated hepatocyte labels), so every question is asked on cells that are not from your lab.

- **Stack drug prompts (notebook 08)**: Dabrafenib, Belinostat and Atorvastatin prompts (OpenProblems PBMC) applied to HLiCA nuclei. The generations differ from the DMSO generation only at the noise level (hepatocyte pseudobulk r 0.86–0.88 with n = 68 hepatocytes; top "changed" genes are ambient/contaminant transcripts such as SCGB1A1, SFTPC, IGHG2), and the in-domain **zonation positive control fails** (prompt = pericentral hepatocytes from half the donors, query = periportal hepatocytes from the other half: Pearson −0.15 on the 200 strongest zonation genes, direction accuracy 0.48; GLUL predicted down instead of up). This confirms, on an independent dataset, that Stack's in-context prompting does not transfer conditions onto liver nuclei.
- **Geneformer (notebook 07)**: `inhibit`/`activate` are declared "under development" in the current library and raise, so only knockout (`delete`) and `overexpress` are available (no graded dose). Pretrained-model results on HLiCA: LIPA knockout in hepatocytes (274 nuclei carry LIPA) and Kupffer cells, HMGCR knockout vs overexpression, PPARA/SREBF2 overexpression and the ABCA1+ABCG1 combination all leave the cell embedding essentially unchanged (cosine 0.9998–1.0000) and the "most shifted genes" are low-detection noise (lipid-pathway genes rank 900–11,000 of ~12,000); combination vs single knockouts share only 17–45 of their top-100 affected genes. Zonation target scan with a periportal-vs-pericentral classifier (donor split): the top-ranked convincing hit is **HAL** (periportal marker; rank 2, FDR 0.001, 24 of 30 nuclei), the rest of the top-25 are single-nucleus artefacts (N = 1–2). Reading: Geneformer's goal-state scan can surface a true state-defining gene, but single-gene perturbation readouts on nuclei are dominated by detection noise and need ≥ 10 % detection and the random-gene null before interpretation.
- **Tahoe-x1 / scGPT / Geneformer embeddings (notebook 09)**, same 7,866 HLiCA nuclei: cell-type silhouette vs study (Watson-vs-Andrews) silhouette = scGPT 0.055 / 0.010, Geneformer 0.024 / 0.019, Tahoe-x1 70M −0.021 / 0.114. On liver nuclei scGPT keeps the most biology per unit of batch, Tahoe-x1 70M is batch-dominated. scGPT's pretrained gene space is biologically coherent without any liver data: LIPA's nearest genes are lysosomal (PLD3, MCOLN1, TPP1, ASAH1, LAMP2, CREG1), HMGCR's are the SREBP2 sterol-synthesis pathway (HMGCS1, MSMO1, MVD, SQLE, IDI1, FDFT1, STARD4, DHCR24, CYP51A1, ACAT2), ABCA1's are macrophage/efflux genes (PLPP3, TLR4, MAFB, LGMN). This gene-level knowledge is the most directly useful zero-shot output of these models for pathway reasoning about LIPA and statin targets.

### 10.2 LIPA knockout vs overexpression on the whole HLiCA liver, compared with the LAL-D cohort (notebook 10, 2 December 2026)
Direct Geneformer V2-104M forward passes over all 7,866 HLiCA nuclei (`scripts/14_hlica_lipa_ko_oe_npu.py`, 8 min on one NPU): LIPA token deleted (knockout; possible only in the 1,249 nuclei = 16 % where LIPA is detected) or moved to rank 1 (overexpression; all nuclei). Read-outs: cell-embedding shift, self-excluded k-NN composition before/after, drift towards cell-type centroids, alignment with the measured LAL-D-minus-control axis (same model, embeddings from §9), a LAL-D-vs-control classifier trained on the real nuclei, and the genome-wide per-gene embedding shift compared with the measured DEG lists (`15_7`, `21_5`) and programmes (`15_8`).

| Read-out | LIPA knockout | LIPA overexpression | Measured LAL-D |
|---|---|---|---|
| `<cls>` cosine distance moved (hepatocytes) | 5.8 × 10⁻⁴ | 1.7 × 10⁻⁴ | distance to own centroid ≈ 0.05–0.2 |
| k-NN label flips | 0–4 % of LIPA⁺ nuclei, zonation sub-labels only | 1–8 %, inside hepatocyte / myeloid groups | — |
| Composition (log2 after/before, every category) | 0.00 | 0.00 | stellate/fibroblast −1.1 (p = 0.04), B +1.2, T/NK +1.1 (n.s.) |
| cos(mean shift, disease axis), hepatocytes | −0.02 | −0.06 | lab/platform axis: +0.20 |
| fraction of the LAL-D distance covered | −1.4 % (n.s.) | −3.9 % (away, p < 10⁻¹⁰) | 100 % |
| P(LAL-D) from a classifier trained on real nuclei | 0.056 → 0.054 | 0.090 → 0.084 | — |
| AUROC of gene shift for the both-parts DEGs (hepatocyte / macrophage) | 0.47 / 0.41 | 0.50 / 0.43 | 1.0 by definition |
| cholesterol-synthesis programme, median rank percentile (0 = most affected) | 86 (hepatocyte) | 73 | the dominant real signature (HMGCS1, FDFT1, IDI1, SCD, FASN up; ABCA1 down) |
| Spearman(KO gene shift, OE gene shift) | 0.03 hepatocytes, −0.5 cholangiocytes / endothelium | | |

Conclusion: on healthy nuclei the pretrained model's knockout operator barely changes the context (two orders of magnitude below between-type distances), relocates no cells, does not move nuclei towards the measured LAL-D state (if anything slightly away) and does not rank the measured DEGs above background; overexpression is dominated by the positional displacement of every other token and is not the inverse of the knockout. This confirms §9 genome-wide: Geneformer recognises LAL-D after fine-tuning but cannot derive the secondary SREBP2/lipogenic response from the loss of a single lowly ranked enzyme token. Predicting it needs perturbation-outcome training data in liver cells, a measured response as a prompt (Stack), or fine-tuning on the cohort. Tables in `output/hlica_lipa/`.

### 10.3 CellGemma on LIPA knockdown and statins, compared with the LAL-D cohort (notebook 11, 3 December 2026)
68 prompts on one 910B (104 min; 12 s load, ~6 tokens/s, 1,000-token answers ≈ 250 up + 250 down genes). Full write-up: `results/cellgemma_lald/REPORT_CellGemma_LIPA_statin_vs_LALD.md`.

| Test | Result |
|---|---|
| Model-card sanity (Panobinostat on A549, MYC knockdown on K562) | correct: histone/proliferation genes up and MDM2 down; MYC, NPM1, NCL, ODC1, NME1, HSPD1, SRM down and erythroid genes up |
| LIPA knockdown on K562 (in-domain) | stable across cells (Jaccard 0.53), generic K562 differentiation response; PCSK9 / ABCA1 / HMGCS1 / SQLE up in one or two cells; LIPA itself never listed |
| LIPA knockdown on the patients' control nuclei (35 prompts: 7 cell types × 2 datasets, 17 donors, replicates) | 29 of 35 answers degenerate ("+"-only lists of generic proliferation genes); no gene called in ≥ 50 % of the 17 donors; replicates Jaccard 0.0; lipid / lysosome panel never called (one LDLR down) |
| The one full liver answer (Watson hepatocytes) vs measured LAL-D DEGs | down list 77 % direction-concordant (null 56 %), 39 of 84 in measured down-DEGs (22 expected, p = 7e-5); up list at chance. But the same "hepatocyte secreted / metabolic genes down" list is returned for every perturbation on liver sources, statins included: a generic hepatocyte-identity axis, not LIPA biology |
| Statins (24 prompts) | canonical SREBP2 response never reproduced (LDLR / HMGCR / INSIG1 even down in several liver prompts); hepatocytes get a HIF-1 / glycolysis list (NDRG1, HK2, PGK1, SLC2A1, BHLHE40, VEGFA) = the Tahoe drug-stress signature; atorvastatin vs simvastatin Jaccard 0.05, 1 vs 10 µM 0.30, between the three patients 0.06–0.14; on LAL-D hepatocytes the prediction goes with the disease (reversal fraction 0.39) |

Conclusion: CellGemma is the only model here that takes a drug as a molecule and returns directional gene lists, and it is credible inside its cell-line training domain. On liver nuclei its outputs collapse, and on the LAL-D question it fails like the other four: no model has learned the lysosomal-cholesterol → SREBP2 causality, and the only agreement with the patients is a generic stress/identity axis. Making it useful for the cohort would need fine-tuning on perturbation outcomes measured in hepatocytes or liver nuclei.
