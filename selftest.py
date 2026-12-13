"""Deployed-copy smoke test: run from the ComfyUI embedded python.

python.exe -c "import sys; sys.path.insert(0, r'<ComfyUI>/custom_nodes/comfyui-dlss5-neural'); exec(open('selftest.py').read())"
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch  # noqa: E402

from nodes.dlss5_image import DLSS5_Neural_Image  # noqa: E402
from nodes.dlss5_video import DLSS5_Neural_Video  # noqa: E402
from nodes.shared import check_gpu, check_runtime_files_frames_only  # noqa: E402

check_runtime_files_frames_only()
gpu = check_gpu()
print("GPU:", gpu.get("display_name", gpu.get("name")))

img_out, img_info = DLSS5_Neural_Image().enhance(
    torch.rand(1, 128, 128, 3),
    "1x (DLAA / native)", "Default", "Default",
    1.0, 1.0, 1.0, -1.0, False, 0,
)
print("image out:", tuple(img_out.shape))
print(img_info)

vid_out, vid_info = DLSS5_Neural_Video().enhance(
    torch.rand(2, 128, 128, 3),
    "1x (DLAA / native)", "Default", "Default",
    1.0, 1.0, 1.0, -1.0, False, 0,
)
print("video out:", tuple(vid_out.shape))
print(vid_info)
print("SELFTEST-OK")
