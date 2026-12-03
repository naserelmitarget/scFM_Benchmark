"""CellGemma (google/cellgemma-e4b) on the Ascend NPU.

Wraps the reference code of the model card (Apache-2.0) and adds:
  * NPU loading (bf16, eager attention, one device) through the torch_npu shim in scripts/npu_compat.py,
  * sources from your own data: a pseudobulk (or a single cell) given as a {GENE: log1p-normalised expression} vector,
  * greedy decoding (temperature 0) for reproducible comparisons, sampling for replicates,
  * parsing into ranked up / down gene lists plus the optional ExpressionDecoder reconstruction.

Use from the env with transformers >= 5 (source /home/NASER/scFM/cellgemma_env.sh), not from the Geneformer/scGPT env.
"""
import os, sys, json, re, time
import numpy as np
ROOT = os.environ.get("SCFM_HOME", "/home/NASER/scFM")
MODEL_DIR = f"{ROOT}/models/CellGemma/cellgemma-e4b"
PREAMBLE = ("Examine how the single-cell sample, captured in 'Source:', responds transcriptionally to the perturbation under the "
            "stated experimental conditions. You are given the dataset-wide average prediction in 'Mean Global prediction:' and "
            "you need to predict the residual from that mean to the true final expression.")

_model = _tok = None
_json_cache = {}


def _load_json(name):
    if name not in _json_cache:
        with open(f"{MODEL_DIR}/{name}", encoding="utf-8") as f:
            _json_cache[name] = json.load(f)
    return _json_cache[name]


def kg_sentences():
    return _load_json("kg_sentences.json")


def controls_sample():
    return _load_json("controls_sample.json")


def load_model(device=None, dtype=None):
    """Loads tokenizer + model once (bf16, eager attention) on the NPU (or CPU if no NPU)."""
    global _model, _tok
    if _model is not None:
        return _tok, _model
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    sys.path.insert(0, f"{ROOT}/scripts")
    try:
        import npu_compat  # noqa: F401  (torch_npu + cuda->npu shim)
        device = device or npu_compat.device()
    except Exception as e:  # pragma: no cover
        print("[cellgemma] npu_compat not available:", e); device = device or "cpu"
    dtype = dtype or (torch.bfloat16 if str(device) != "cpu" else torch.float32)
    t0 = time.time()
    _tok = AutoTokenizer.from_pretrained(MODEL_DIR)
    _model = AutoModelForCausalLM.from_pretrained(MODEL_DIR, dtype=dtype, attn_implementation="eager", low_cpu_mem_usage=True).to(device).eval()
    print(f"[cellgemma] model loaded on {device} ({dtype}) in {time.time() - t0:.0f}s; {sum(p.numel() for p in _model.parameters()) / 1e9:.2f} B params")
    return _tok, _model


# ----------------------------------------------------------------------------- prompts
def drug_text(name, smiles, concentration_um=0.5):
    return f"Drug name: {name}\nDrug SMILES: {smiles}\nConcentration: {concentration_um} uM"


def knockdown_text(gene):
    kg = kg_sentences()
    if gene not in kg:
        raise KeyError(f"{gene} has no knowledge-graph sentence in CellGemma (not a perturbable protein-coding gene for this model)")
    return f"Gene knockdown: {kg[gene].strip()}"


def combo_text(*parts):
    return "\n".join(parts)


def top_genes(vec, genes, k=1000):
    vec = np.asarray(vec); order = np.argsort(-vec, kind="stable")
    ranked = [genes[i] for i in order if vec[i] > 0]
    return " ".join(ranked[:k])


def build_prompt(perturbation_text, genes, ctrl_expr, baseline):
    return (f"{PREAMBLE}\n\n{perturbation_text}\n\n" f"Source: {top_genes(ctrl_expr, genes)}\n\n" f"Mean Global prediction: {top_genes(baseline, genes)}\n" "Target: ")


# ----------------------------------------------------------------------------- sources
def source_from_controls(dataset, cell_idx=0, decoder_name=None):
    """A control cell shipped with the model (dataset = 'tahoe' (A549) or 'k562'); returns genes, ctrl_expr, baseline."""
    c = controls_sample()[dataset]
    genes = [g.upper() for g in c["genes"]]
    ctrl = np.array(c["cells"][cell_idx]["expression"], dtype=np.float32)
    md = {k.upper(): float(v) for k, v in _load_json(f"decoders/{decoder_name or dataset}/mean_delta_global.json").items()}
    mean_vec = np.array([md.get(g, 0.0) for g in genes], dtype=np.float32)
    return genes, ctrl, np.maximum(0.0, ctrl + mean_vec)


def source_from_vector(expr, decoder_name="hepg2", restrict_to_model_genes=True):
    """Your own source: expr = {GENE_SYMBOL: log1p(normalised counts)} (pseudobulk or one cell).
    Genes are restricted to the model's gene vocabulary (kg_sentences keys, ~19.9k protein-coding genes) and the
    mean-shift baseline of the chosen decoder is added where it exists (0 elsewhere)."""
    vocab = set(kg_sentences().keys())
    md = {k.upper(): float(v) for k, v in _load_json(f"decoders/{decoder_name}/mean_delta_global.json").items()}
    items = [(g.upper(), float(v)) for g, v in expr.items() if (g.upper() in vocab or not restrict_to_model_genes)]
    genes = [g for g, _ in items]; ctrl = np.array([v for _, v in items], dtype=np.float32)
    mean_vec = np.array([md.get(g, 0.0) for g in genes], dtype=np.float32)
    return genes, ctrl, np.maximum(0.0, ctrl + mean_vec)


def pseudobulk_log1p(counts_sum, gene_names, scale=1e4):
    """counts_sum: 1-D array of summed raw counts; returns {GENE: log1p(cpm-like)} with the given scale."""
    v = np.asarray(counts_sum, dtype=np.float64); v = np.log1p(v / max(v.sum(), 1) * scale)
    return {str(g).upper(): float(x) for g, x in zip(gene_names, v) if x > 0}


# ----------------------------------------------------------------------------- generation
def generate(prompt, max_new_tokens=1500, temperature=0.0, seed=0):
    """Returns the raw '+GENE -GENE ...' text. temperature 0 -> greedy (reproducible); >0 -> sampling with top_k 64 / top_p 0.95."""
    import torch
    tok, model = load_model()
    inputs = tok(f"<bos><|turn>user\n{prompt}<turn|>\n<|turn>model\n", return_tensors="pt", add_special_tokens=False).to(model.device)
    eot = tok.convert_tokens_to_ids("<turn|>")
    kw = dict(max_new_tokens=max_new_tokens, pad_token_id=tok.pad_token_id, eos_token_id=[tok.eos_token_id, eot])
    if temperature and temperature > 0:
        torch.manual_seed(seed); kw.update(do_sample=True, temperature=temperature, top_k=64, top_p=0.95)
    else:
        kw.update(do_sample=False)
    t0 = time.time()
    with torch.no_grad():
        out = model.generate(**inputs, **kw)
    text = tok.decode(out[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()
    n_new = out.shape[1] - inputs["input_ids"].shape[1]
    print(f"[cellgemma] prompt {inputs['input_ids'].shape[1]} tokens -> {n_new} new tokens in {time.time() - t0:.0f}s")
    return text


def parse_genes(text, gene_set=None):
    """Ranked up and down gene lists from the output text; unknown genes dropped if gene_set is given."""
    up, down = [], []
    for t in text.split():
        if t.startswith("+") and len(t) > 1: up.append(t[1:].upper())
        elif t.startswith("-") and len(t) > 1: down.append(t[1:].upper())
    if gene_set is not None:
        gs = set(gene_set); up = [g for g in up if g in gs]; down = [g for g in down if g in gs]
    # de-duplicate keeping first occurrence
    seen = set(); up = [g for g in up if not (g in seen or seen.add(g))]; seen = set(); down = [g for g in down if not (g in seen or seen.add(g))]
    return up, down


# ----------------------------------------------------------------------------- decoder (reference implementation)
class ExpressionDecoder:
    def __init__(self, name):
        import torch, safetensors.torch
        from torch import nn
        cfg = _load_json(f"decoders/{name}/config.json")
        d = cfg["input_dim"] + 1
        layers = [nn.BatchNorm1d(d)]
        for h in cfg["hidden_dims"]:
            layers += [nn.Linear(d, h), nn.ReLU()]; d = h
        self.mlp = nn.Sequential(*layers, nn.Linear(d, 1))
        sd = safetensors.torch.load_file(f"{MODEL_DIR}/decoders/{name}/model.safetensors")
        sd = {k.replace("bn0.", "mlp.0.") if k.startswith("bn0.") else k: v for k, v in sd.items()}
        self.mlp.load_state_dict(sd); self.mlp.eval(); self.max_exp_arg = 88.0

    def __call__(self, feats, ctrl):
        import torch
        with torch.no_grad():
            feats = torch.tensor(feats, dtype=torch.float32); ctrl = torch.tensor(ctrl, dtype=torch.float32).view(-1, 1)
            x = self.mlp(torch.cat([feats, ctrl], dim=1)); eps = 1e-6
            ctrl_safe = ctrl - torch.where(x >= 0, eps, -eps)
            neg = ctrl_safe * (torch.exp((x / ctrl_safe).clamp(max=self.max_exp_arg)) - 1.0)
            return (torch.where(x > 0, x, neg) + eps).numpy().ravel()


def reconstruct(text, genes, ctrl_expr, baseline, decoder):
    """Predicted expression and log-fold-change vectors (model-card procedure) from the output text."""
    g2i = {g: i for i, g in enumerate(genes)}; up, down = parse_genes(text, g2i)
    resid = np.zeros_like(baseline)
    if up or down:
        feats, cv, idx = [], [], []
        for is_up, lst in ((1.0, up), (0.0, down)):
            for rank, g in enumerate(lst):
                feats.append([is_up, float(rank), float(len(up)), float(len(down))] + [0.0] * 7 + [1.0]); cv.append(baseline[g2i[g]]); idx.append(g2i[g])
        resid[idx] = decoder(feats, cv)
    pred = baseline + resid
    return pred, pred - ctrl_expr


def predict(perturbation_text, genes, ctrl_expr, baseline, max_new_tokens=1500, temperature=0.0, seed=0):
    """One prompt -> (text, up_list, down_list)."""
    text = generate(build_prompt(perturbation_text, genes, ctrl_expr, baseline), max_new_tokens=max_new_tokens, temperature=temperature, seed=seed)
    up, down = parse_genes(text, genes)
    return text, up, down
