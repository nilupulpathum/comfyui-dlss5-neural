# ComfyUI-DLSS5-Neural (v1, frames-only)

> Independent ComfyUI adaptation building on
> [Merserk/dlss5-visual-enhancer](https://github.com/Merserk/dlss5-visual-enhancer)
> (MIT). See `NOTICE.md`. Native binaries are NOT included.

Two nodes that run the parent project's DLSS 5 Neural Rendering feature-18
pipeline on ComfyUI tensors. No audio, no containers, no FFmpeg here —
**VHS Video Combine owns all encoding/muxing.**

## Nodes

- `DLSS5 Neural Image`: `IMAGE` in -> `IMAGE` out. Zero motion + history reset
  per frame (matches `src/images.py`). Input alpha is used internally and
  re-attached at output size; the ComfyUI output itself is RGB.
- `DLSS5 Neural Video`: `IMAGE` frame batch in -> `IMAGE` batch out. OpenCV DIS
  optical-flow motion guides + scene-change resets (matches `src/video.py`).

Both return `(image, info)` where `info` is a STRING with GPU, DLSS mode,
render/output dims, and feature-18 verification status.

## Requirements

- Windows 11 + Direct3D 12, NVIDIA RTX 30/40/50 (`nvidia-smi` must report RTX).
  RTX 30 is an experimental slow path and requires the pinned Ampere runtime pair.
- ComfyUI (torch/numpy/opencv/PIL provided by its embedded Python).
- Authorized native files in `bin/runtime/` (see `bin/runtime/BINARIES.md`)
  or `DLSS5_RUNTIME_DIR` env var. Never commit real binaries.

## Install

1. Copy this folder to `ComfyUI/custom_nodes/comfyui-dlss5-neural/`
   (or symlink it during development).
2. Copy the authorized `bin/runtime/` files in.
3. Install deps into ComfyUI's Python: `numpy`, `opencv-python`
   (usually already present; `requirements.txt` covers the rest).
4. Restart ComfyUI. Nodes appear under category `DLSS5`.

## Workflows

- Image: `Load Image -> DLSS5 Neural Image -> Save Image / Preview`.
- Video: `VHS Load Video -> DLSS5 Neural Video -> VHS Video Combine`.
  Keep batches uniform-size; split long clips (VRAM + 120-frame warmup default).

## Notes / limits (v1)

- One GPU render at a time: a second concurrent run fails fast instead of queuing.
- SDR RGBA8 path only; inputs < 64px rejected; outputs capped at 7680x4320,
  rounded to even dims. Every frame must return feature-18 success or the run fails.
- `warmup_frames` default 120 (0-240). ComfyUI Cancel aborts the worker session.
