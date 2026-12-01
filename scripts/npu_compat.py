"""Import this first in every script: makes torch.cuda / .to("cuda") transparently use the Ascend NPU."""
import os
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
import torch
import torch_npu  # noqa: F401
from torch_npu.contrib import transfer_to_npu  # noqa: F401  (monkey-patches torch.cuda -> torch.npu)
# nn.TransformerEncoder's inference "fast path" builds NestedTensors (aten::_nested_tensor_from_mask), which the
# NPU backend does not implement -> force the regular (slow) path. Needed by scGPT; harmless for HF BERT.
try:
    torch.backends.mha.set_fastpath_enabled(False)
except Exception as _e:  # pragma: no cover
    print("[npu_compat] could not disable MHA fastpath:", _e)


# pandas>=3 stores string columns as nullable arrays; anndata refuses to write them unless opted in (needed by Stack CLI outputs)
try:
    import anndata as _ad
    _ad.settings.allow_write_nullable_strings = True
except Exception:
    pass

def device():
    return torch.device("npu:0") if torch.npu.is_available() else torch.device("cpu")

def report():
    """Call only from main(): touching torch.npu initialises a device context (spawned workers must not)."""
    print(f"[npu_compat] torch {torch.__version__} torch_npu {torch_npu.__version__} "
          f"npu_available={torch.npu.is_available()} n_devices={torch.npu.device_count()} "
          f"cuda_shim_available={torch.cuda.is_available()}")
