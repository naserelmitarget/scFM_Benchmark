# scFM_Benchmark: single-cell foundation models for perturbation analysis on an Ascend NPU server

A feasibility study and working toolkit for running single-cell foundation models (scFMs) on the HUVYA server
(Kunpeng 920 aarch64, 8 × Ascend 910B3 NPUs, CANN 9.1) and asking perturbation questions:
*what happens to a tissue when a gene is knocked out or overexpressed, when a drug is applied, when a patient carries
a disease variant?* Five models were installed, ported to the NPU, benchmarked on public data and tested on an in-house
LAL-D (lysosomal acid lipase deficiency, LIPA c.607G>A) liver/PBMC cohort. Twelve Jupyter notebooks expose every capability.

Full results and discussion: [`FEASIBILITY_REPORT.md`](FEASIBILITY_REPORT.md).

---

## 1. The models

| Model | Developer / paper | What it is and how it was built | Size, licence, weights |
|---|---|---|---|
| **Geneformer V2** | Theodoris lab (Gladstone/Broad); *Nature* 2023, V2 bioRxiv 2024 | BERT encoder. A cell is tokenised as its genes **ranked by expression** (no values); pretrained by masked-gene prediction on **104 M human cells** (Genecorpus-104M). Perturbations are edits of the ranked list: `delete` (knockout) removes a gene token, `overexpress` moves it to rank 1. With a fine-tuned cell-state classifier, the shift of a cell toward a *goal state* can be measured for every gene → target ranking. | 10M / 104M / 316M params; Apache-2.0; HF `ctheodoris/Geneformer` |
| **scGPT** | Bo Wang lab (Toronto); *Nature Methods* 2024 | Generative transformer over gene tokens with **binned expression values** (51 bins), masked-value prediction with iterative attention masking; pretrained on **33 M human cells** (CELLxGENE). Fine-tunable heads for annotation, batch/multi-omics integration, GRN and **Perturb-seq perturbation prediction** (predicts post-perturbation expression of every gene). | ~51M params; MIT; weights on the authors' Google Drive (whole-human and organ-specific) |
| **Stack** | Arc Institute; bioRxiv Jan 2026 (Dong et al.) | Encoder-decoder with **tabular attention**: each cell → 100 learned gene-module tokens; blocks alternate attention within a cell and **across the cells of a sample**, so a cell's embedding depends on its context. Pretrained on **149 M scBaseCount cells**; the *Aligned* checkpoint is post-trained for **in-context prompting** (prompt = cells under a condition, query = your cells → predicted expression of your cells under that condition). | 217M params; **non-commercial** licence; HF `arcinstitute/Stack-Large`, `Stack-Large-Aligned` |
| **Tahoe-x1** | Tahoe Therapeutics; bioRxiv Oct 2025 | scGPT-style masked-expression transformer on MosaicML llm-foundry; pretrained on **266 M cells** including **Tahoe-100M** (50 cancer lines × 1,100 drugs). Public inference code gives cell/gene embeddings only. | 70M / 1.3B / 3B; Apache-2.0; HF `tahoebio/Tahoe-x1` |
| **CellGemma** | Google DeepMind; released Dec 2026 (gemma.ai/models/cellgemma) | **Gene-language model**: Gemma 4 E4B fine-tuned so that each of ~20 k human protein-coding genes is one token. The prompt is text: the 1,000 most expressed genes of a control cell ("Source"), a dataset mean-shift baseline, and the perturbation (drug **name + SMILES + concentration**; gene **knockdown** as a STRING knowledge-graph sentence; cytokine; clinical treatment; combinations). Output is a **ranked list of `+GENE` / `-GENE`** tokens (up / down); a shipped per-dataset MLP decoder converts ranks into expression deltas. Trained on Tahoe-100M, L1000, sci-Plex, EmeraldBay (drugs), Nadig/Replogle K562-HepG2-Jurkat-RPE1, VCC, Norman (CRISPR), Parse, Dong, TISCH (cytokines/clinical). | 8 B params (4.5 B effective), bf16 15.6 GB; Apache-2.0, not gated; HF `google/cellgemma-e4b` |

Literature basis (in `papers/` references): Baek et al. 2025 (scFM review), SCMBench (Nat Commun 2026, FMs vs domain-specific models for multi-omics integration), Liu et al. 2025 (Nat Methods multimodal integration benchmark), Dong et al. 2026 (Stack).

## 2. Which question can each model answer?

| Question | Model | Needs | Notebook |
|---|---|---|---|
| Knock out / overexpress one gene or a combination; which cells and which other genes move | Geneformer | your counts (Ensembl IDs); zero-shot | `01`, `07`, `10` |
| Does an in-silico knockout / overexpression reproduce a measured disease cohort (composition, embedding direction, DEGs) | Geneformer + your cohort's embeddings and DE tables | the cohort and controls embedded with the same model; DE tables | `10` |
| Which gene perturbation moves cells from state A to state B (disease → healthy, zonation, …) | Geneformer + fine-tuned classifier | labelled cells for both states, ≥ 2 donors each | `01`, `07` |
| Expression of every gene after a knockdown, incl. unseen single/double perturbations | scGPT perturbation model | Perturb-seq of the same cell context for fine-tuning (K562 model included) | `02` |
| What would my cells look like under drug / cytokine / donor condition X | Stack-Aligned in-context prompting | measured cells under X as prompt | `03`, `08` |
| Gene-level reasoning: which genes belong with LIPA, HMGCR, ABCA1 … (zero-shot gene space) | scGPT (best), Geneformer, Tahoe-x1 | nothing but the model | `02`, `09` |
| Cell-type annotation, batch-robust embeddings, disease-state scoring across donors | Stack (best zero-shot), Geneformer, scGPT, Tahoe-x1 | counts; labels for supervised use | `00`, `04`, `09` |
| Whole-tissue report: knockout / drug / CNV / dose → per-cell-type DE, enrichment, composition proxy | pipeline over the backends | a tissue h5ad + a perturbation spec | `05` |
| **Ranked up / down gene list** after a gene knockdown, a drug (any SMILES + dose), a cytokine or a combination, for any cell or pseudobulk given as a gene list | CellGemma | a control expression profile (your own data works) | `11` |

What no model does out of the box: predict cell-type **abundance** changes (handled as a proliferation/apoptosis proxy in `05`),
take **DNA variants** as input (variants enter as knockout/overexpression proxies or as fine-tuning labels), or simulate a
**graded dose** (Geneformer's `inhibit`/`activate` modes are declared "under development" and raise).

## 3. Measured performance on this server (one NPU each)

| Test | Geneformer V2-104M | scGPT | Stack-Large | Tahoe-x1 70M |
|---|---|---|---|---|
| PBMC3k zero-shot embedding (2,638 cells): time / ARI vs marker labels | 37 s / 0.60 | 32 s / 0.59 | 62 s / **0.82** | 51 s / 0.62 |
| In silico knockout | yes (CD74/SPI1 deletion shifts MHC-II genes) | via Perturb-seq fine-tune (Pearson-δ **0.80** on DE genes, Adamson) | via prompting (drug effects on PBMC: Pearson-δ 0.38–0.77) | no API |
| Genome-wide goal-state scan | ~13 s per cell (V1-10M), ~180 deletions/s (V2-104M) | – | – | – |
| LAL-D liver: did the model reproduce the disease signature? | no (LIPA deletion inert; classifier learns the state, 97.5 % on held-out patient) | n/a | no (prompting prompt-insensitive on liver nuclei and on PBMC) | n/a (embeddings only) |
| HLiCA liver, cell-type vs study silhouette | 0.024 / 0.019 | **0.055 / 0.010** | – | −0.02 / 0.11 |

CellGemma (8 B, separate env): loads in 12 s (bf16, 16 GB HBM), ~6 tokens/s, a 1,000-token answer (≈ 250 up + 250 down genes) takes ~3 min; the model-card examples are reproduced, but on liver-nucleus pseudobulks 29 of 35 LIPA-knockdown answers are degenerate, there is no donor consensus, and neither the LAL-D lipid programme nor the statin SREBP2 response is predicted (notebook 11, `results/cellgemma_lald/`).

Applications that work today: cell-type annotation and cross-donor disease-state classification (all), gene-network
hypotheses from the pretrained gene spaces (scGPT), knockout → affected-gene lists and target rankings when a state
classifier exists (Geneformer), drug-effect transfer for strong acute perturbations in immune cells (Stack), Perturb-seq-trained
knockdown prediction in the trained context (scGPT). Applications that do not work yet: predicting a chronic metabolic disease
signature from a variant, dose-response, composition changes, and statin effects without hepatocyte drug-response data.

## 4. Setup on the NPU server

Everything lives in `/home/NASER/scFM`:

```
env/                  Python 3.11 venv on top of /opt/py311 (torch 2.10 + torch_npu); activate: source scfm_env.sh
scripts/              npu_compat.py (Ascend shim) + 00–13 test scripts + stack_cli_npu.py + fetch_census.py
notebooks/            00–09 Jupyter notebooks (kernel "scFM (Ascend NPU)") + start_jupyter.sh
models/               Geneformer, scGPT_human, scGPT_repo, Stack-Large(-Aligned), Tahoe-x1, tahoe_x1_repo   (not in git)
input/                pbmc3k, gears/adamson, openproblems, HLiCA, LALD, tahoe100m_meta                       (not in git)
output/               results, logs, generated cells                                                           (not in git)
FEASIBILITY_REPORT.md full report
```

### 4.1 Environment (already built; to rebuild)
```bash
/opt/py311/bin/python -m venv --system-site-packages /home/NASER/scFM/env     # inherits torch_npu
source /home/NASER/scFM/scfm_env.sh                                            # also sources the CANN set_env.sh
export PIP_CONFIG_FILE=/home/NASER/scFM/env/pip.conf                           # Aliyun PyPI mirror (pypi.org is very slow here)
pip install "scanpy>=1.10" anndata "transformers==4.46.3" "datasets>=2.20,<3" peft loompy scikit-learn umap-learn leidenalg igraph \
            scib einops scikit-misc torch_geometric "cell-gears<0.0.3" arc-stack cellxgene-census jupyterlab ipykernel
CC=gcc pip wheel accumulation-tree && pip install accumulation_tree-*.whl tdigest           # Geneformer dependency, needs gcc
pip install --no-deps -e models/Geneformer -e models/scGPT_repo
pip install --no-deps llm-foundry composer mosaicml-streaming omegaconf torchvision==0.25.0  # Tahoe-x1 (+ ~40 small deps, see report §2b)
```

### 4.2 Models
```bash
# Geneformer (HF, no git-lfs on the server: fetch files with curl)
GIT_LFS_SKIP_SMUDGE=1 git clone https://huggingface.co/ctheodoris/Geneformer models/Geneformer
for f in Geneformer-V2-104M/model.safetensors geneformer/token_dictionary_gc104M.pkl geneformer/gene_median_dictionary_gc104M.pkl \
         geneformer/gene_name_id_dict_gc104M.pkl geneformer/ensembl_mapping_dict_gc104M.pkl; do
  curl -sL -o models/Geneformer/$f https://huggingface.co/ctheodoris/Geneformer/resolve/main/$f; done
# scGPT whole-human (Google Drive) + source
git clone https://github.com/bowang-lab/scGPT models/scGPT_repo
python -m gdown --folder https://drive.google.com/drive/folders/1oWh_-ZRdhtoGQ2Fw24HP41FgLoomVo-y -O models/scGPT_human
# Stack (non-commercial licence) and Tahoe-x1 (Apache-2.0)
python -c "from huggingface_hub import snapshot_download as s; s('arcinstitute/Stack-Large', local_dir='models/Stack-Large'); \
           s('arcinstitute/Stack-Large-Aligned', local_dir='models/Stack-Large-Aligned'); \
           s('tahoebio/Tahoe-x1', local_dir='models/Tahoe-x1', allow_patterns=['70m-model/*'])"
git clone https://github.com/tahoebio/tahoe-x1 models/tahoe_x1_repo
```

CellGemma needs **transformers ≥ 5** (Gemma 4), which is incompatible with the Geneformer/scGPT env, so it lives in its own venv:
```bash
/opt/py311/bin/python -m venv --system-site-packages env_cellgemma && cp env/pip.conf env_cellgemma/pip.conf
source env_cellgemma/bin/activate      # cellgemma_env.sh does this and sources the CANN set_env.sh
pip install "transformers==5.25.1" "accelerate>=1.2" "safetensors>=0.5" "huggingface_hub>=1.0" pandas scipy matplotlib seaborn scikit-learn ipykernel nbconvert
python -c "from huggingface_hub import snapshot_download as s; s('google/cellgemma-e4b', local_dir='models/CellGemma/cellgemma-e4b', max_workers=2)"   # 15.6 GB
```
Wrapper `scripts/cellgemma_npu.py` loads it in bf16 with eager attention on one NPU (~18 GB HBM) and builds prompts from the shipped
control cells or from your own pseudobulk; Jupyter kernel **CellGemma (transformers 5, Ascend NPU)**. Greedy decoding of ~1,500 tokens
takes a few minutes per prompt on a 910B.

### 4.3 NPU specifics (handled by `scripts/npu_compat.py`, but good to know)
- Import `npu_compat` first: it loads `torch_npu.contrib.transfer_to_npu` (so `"cuda"` means NPU) and disables PyTorch's
  MultiheadAttention fast path (NestedTensor ops are missing on Ascend).
- No flash-attention: attention memory grows with the square of the gene context, so batches are ~8× smaller than on an A100
  (Geneformer 16, scGPT 64, Stack 16, Tahoe-x1 8–16). One job per NPU; check free devices with `npu-smi info`.
- Library patches applied in this checkout: scGPT vocab fallback O(n²) → O(n); scGPT fused-QKV checkpoint keys loaded through
  `scgpt.utils.load_pretrained`; Stack unmask-rate clipped to [0,1]; Tahoe-x1 `blocks.py` skips flash-only padding info and
  masks padded keys through the attention bias; Geneformer scripts wrapped in `if __name__ == "__main__"` (spawn workers).
- TileDB-SOMA (CELLxGENE Census) segfaults next to torch_npu → Census fetches run in a clean subprocess (`scripts/fetch_census.py`).

### 4.4 Data used
PBMC3k (10x), Adamson Perturb-seq (GEARS), OpenProblems NeurIPS-2023 PBMC drug perturbations (144 drugs), Geneformer
cardiomyopathy example, HLiCA liver nuclei (local atlas subset), CELLxGENE Census / Tabula Sapiens via `fetch_tissue()`,
Tahoe-100M metadata (HepG2 statin dose series located, cells not downloaded), in-house LAL-D liver + PBMC (not in git).

## 5. Running the notebooks from your laptop

1. On the server: `bash /home/NASER/scFM/notebooks/start_jupyter.sh` (JupyterLab on port 8890, project folder as root).
2. On your laptop: `ssh -N -L 8890:127.0.0.1:8890 <user>@<server>` and open the URL printed in step 1.
3. Choose the kernel **scFM (Ascend NPU)** (registered system-wide; it activates the venv and the CANN toolkit).
4. In the first cell of each notebook set `ASCEND_RT_VISIBLE_DEVICES` to a free NPU (0–7); keep one notebook per NPU.

| Notebook | Content |
|---|---|
| `00_setup_and_which_model` | NPU/model/data check, model-choice table, `prepare_tissue()`, `fetch_tissue()` (HLiCA / Census / Tabula Sapiens), `list_cellxgene_datasets()`, `fetch_cellxgene_dataset()` |
| `01_geneformer_knockout_and_targets` | tokenise, zero-shot map, `knockout()` (delete / overexpress, combinations), `train_state_classifier()`, `goal_state_scan()` |
| `02_scgpt_perturbation_prediction` | Perturb-seq-trained scGPT: `predict_perturbation()` for single/double knockdowns, comparison with measured data, gene neighbours |
| `03_stack_in_context_drug_prompting` | drug + vehicle prompts from OpenProblems, generation of your cells under the drug, synthetic-control deltas, DE |
| `04_tahoe_x1_embeddings` | Tahoe-x1 cell/gene embeddings (70m/1b/3b) |
| `05_tissue_perturbation_pipeline` | perturbation spec (knockout, overexpress, CNV segment, dose, drug) → backends → per-cell-type tables, ORA enrichment, composition proxy |
| `06_hlica_liver_prepare` | HLiCA liver subset (7,866 nuclei, 32 donors, zonated hepatocytes), baseline map, Geneformer tokens |
| `07_hlica_geneformer_questions` | LIPA knockout in hepatocytes vs Kupffer cells, HMGCR knockout vs overexpression, PPARA/SREBF2 overexpression, ABCA1+ABCG1 combination, periportal→pericentral zonation target scan, CD74 across cell types |
| `08_hlica_stack_drugs` | Dabrafenib / Belinostat / Atorvastatin prompts on liver nuclei, prompt-sensitivity check, zonation-transfer positive control |
| `09_hlica_tahoe_scgpt` | Tahoe-x1, scGPT and Geneformer liver embeddings; cell-type vs study silhouettes; LIPA/HMGCR/ABCA1 gene neighbourhoods |
| `10_hlica_lipa_knockout_vs_overexpression` | LIPA knockout and LIPA overexpression on all 7,866 HLiCA nuclei (direct Geneformer forward passes, `scripts/14_*`): cell shifts, k-NN composition before/after, centroid drift, UMAP displacement, alignment with the real LAL-D disease axis and a LAL-D-vs-control classifier, genome-wide affected-gene ranking vs the measured LAL-D DEGs and lipid programmes |
| `11_cellgemma_lipa_statin_lald` | CellGemma: model-card sanity checks, LIPA knockdown on K562 and on your control liver nuclei (per dataset / per donor / sampled replicates) compared direction-aware with the measured LAL-D DEGs, statins (atorvastatin, simvastatin, rosuvastatin; 1 and 10 µM) on A549, control and LAL-D hepatocytes, knockdown + statin combination |

Results kept in git: `results/hlica_lipa/` holds the figures and tables of the LIPA knockout / overexpression analysis on the HLiCA liver and the written comparison with the LAL-D patients (`REPORT_LIPA_in_silico_vs_LALD_patients.md`). `results/cellgemma_lald/` holds the CellGemma LIPA-knockdown / statin results (figures, tables, raw predictions) and the comparison with the patients (`REPORT_CellGemma_LIPA_statin_vs_LALD.md`).

Scripts `scripts/00–16_*.py` are the batch versions (`15`/`16` and `cellgemma_npu.py` run in the CellGemma env) used for the report (PBMC benchmarks, Perturb-seq fine-tune, cardiomyopathy
target scan, LAL-D tests, statin prompting); run them with `source scfm_env.sh && ASCEND_RT_VISIBLE_DEVICES=<n> python scripts/<name>.py`.

## 6. Licences
Geneformer (Apache-2.0), scGPT (MIT), Tahoe-x1 (Apache-2.0) and CellGemma (Apache-2.0) are permissive. Stack code is CC BY-NC-SA 4.0 and its weights carry
the Arc Research Institute non-commercial licence: use for internal research/evaluation only, or obtain a licence from Arc.
Perturb-Sapiens predictions (Arc) are CC BY 4.0. Public datasets keep their own terms; the in-house LAL-D data are not distributed.
