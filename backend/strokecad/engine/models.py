"""Model folders: nnU-Net (v1/v2) or SymUNet++, all run with ONNX Runtime."""
from __future__ import annotations

from . import nnunet_np, symunetpp_np


def load_any_bundle(folder: str):
    """Loads a model folder of either engine (decided by model.json "engine")."""
    if symunetpp_np.is_symunetpp(folder):
        return symunetpp_np.load_bundle(folder)
    return nnunet_np.load_bundle(folder)


def engine_label(bundle) -> str:
    if isinstance(bundle, symunetpp_np.SymBundle):
        return "SymUNet++"
    return f"nnU-Net v{bundle.meta.get('nnunet_version', 2)}"
