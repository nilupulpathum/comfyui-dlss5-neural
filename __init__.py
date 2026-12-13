"""ComfyUI-DLSS5-Neural: DLSS 5 Neural Rendering (feature 18) frames-only nodes."""

from .nodes import DLSS5_Neural_Image, DLSS5_Neural_Video

NODE_CLASS_MAPPINGS = {
    "DLSS5_Neural_Image": DLSS5_Neural_Image,
    "DLSS5_Neural_Video": DLSS5_Neural_Video,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "DLSS5_Neural_Image": "DLSS5 Neural Image",
    "DLSS5_Neural_Video": "DLSS5 Neural Video",
}

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
