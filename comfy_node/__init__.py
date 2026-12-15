"""Ferrite-DiT opt-in ComfyUI custom nodes (Windows + Linux, zero core modifications).

Wave 5A: complete 14-node suite supporting BOTH Local CUDA (`libferrite_dit.so` /
`ferrite_dit.dll`) AND Remote Networked `ferrite-server` (`/v1/*` HTTP + Bearer auth +
`/v1/assets` + SSE step ProgressBar), while preserving 100% backward compatibility with
all 4 legacy nodes.
"""
from .nodes import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS

__version__ = "0.2.0"

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS", "__version__"]
