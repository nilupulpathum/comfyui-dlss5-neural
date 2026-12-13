"""Shared tensor helpers + runtime validation for frames-only v1."""

from __future__ import annotations

from pathlib import Path

import numpy as np

try:
    import torch
except ImportError:  # pragma: no cover - ComfyUI always provides torch
    torch = None  # type: ignore[assignment]

try:
    from ..dlss5_core import neural as _neural
    from ..dlss5_core import runtime as _rt
except ImportError:  # loaded outside the node package (tests, tools)
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from dlss5_core import neural as _neural
    from dlss5_core import runtime as _rt

NODE_ROOT = Path(__file__).resolve().parents[1]
NODE_RUNTIME_DIR = _rt.RUNTIME


def check_runtime_files_frames_only() -> None:
    """Validate the native files needed for frames-only rendering.

    Unlike src validate_runtime_files(), this does NOT require FFmpeg:
    VHS owns all encoding/muxing in v1.
    """
    required = [
        NODE_RUNTIME_DIR / "nvngx.dll",
        NODE_RUNTIME_DIR / "dxgi.dll",
        NODE_RUNTIME_DIR / "renodx-dlss5.addon64",
        NODE_RUNTIME_DIR / "nvngx_dlss.dll",
        NODE_RUNTIME_DIR / "nvngx_dlssnr.dll",
        NODE_RUNTIME_DIR / "ReShade.ini",
    ]
    missing = [str(p) for p in required if not p.exists()]
    if missing:
        raise RuntimeError(
            "DLSS5 runtime is incomplete. Copy the authorized native files into "
            f"{NODE_RUNTIME_DIR} (or set DLSS5_RUNTIME_DIR):\n" + "\n".join(missing)
        )


def check_gpu() -> dict:
    gpu = _rt.detect_gpu()
    bundle = _rt.inspect_runtime_bundle(
        addon_path=NODE_RUNTIME_DIR / "renodx-dlss5.addon64",
        neural_path=NODE_RUNTIME_DIR / "nvngx_dlssnr.dll",
    )
    _rt.validate_gpu_runtime(gpu, bundle)
    return gpu


def image_to_rgba_batch(image) -> list[np.ndarray]:
    """ComfyUI IMAGE (B,H,W,C float 0-1) -> list of uint8 RGBA arrays."""
    if torch is not None and isinstance(image, torch.Tensor):
        arr = image.detach().to("cpu", dtype=torch.float32).clamp(0.0, 1.0).numpy()
    else:
        arr = np.asarray(image, dtype=np.float32)
        arr = np.clip(arr, 0.0, 1.0)
    if arr.ndim != 4:
        raise ValueError(f"Expected IMAGE batch (B,H,W,C), got shape {arr.shape}.")
    batch, height, width, channels = arr.shape
    if batch < 1:
        raise ValueError("Empty IMAGE batch.")
    if height < 64 or width < 64:
        raise ValueError(
            f"Input is {width}x{height}; DLSS requires both dimensions >= 64px."
        )
    out: list[np.ndarray] = []
    rgb = (arr * 255.0 + 0.5).astype(np.uint8)
    for i in range(batch):
        frame = rgb[i]
        if channels >= 4:
            rgba = frame[:, :, :4]
        else:
            alpha = np.full((height, width, 1), 255, dtype=np.uint8)
            rgba = np.concatenate([frame[:, :, :3], alpha], axis=2)
        out.append(np.ascontiguousarray(rgba))
    return out


def rgba_batch_to_image(frames: list[np.ndarray]):
    """List of RGBA/RGB uint8 arrays -> ComfyUI IMAGE tensor (B,H,W,C float)."""
    rgb_frames = []
    for frame in frames:
        if frame.shape[2] == 4:
            rgb_frames.append(frame[:, :, :3])
        else:
            rgb_frames.append(frame[:, :, :3])
    stacked = np.stack(rgb_frames, axis=0).astype(np.float32) / 255.0
    if torch is not None:
        return torch.from_numpy(np.ascontiguousarray(stacked))
    return stacked


def build_neural_settings(
    nr_preset: str,
    nr_style: str,
    nr_intensity: float,
    local_tone_strength: float,
    local_structure_strength: float,
    skin_structure_strength: float,
    automatic_mask: bool,
) -> tuple[_neural.NeuralSettings, dict]:
    settings = _neural.NeuralSettings(
        nr_preset=nr_preset,
        nr_style=nr_style,
        nr_intensity=float(nr_intensity),
        local_tone_strength=float(local_tone_strength),
        local_structure_strength=float(local_structure_strength),
        skin_structure_strength=float(skin_structure_strength),
        automatic_mask=bool(automatic_mask),
    )
    return settings, _neural.resolve_native_settings(settings)


def progress_bar(total: int):
    try:
        from comfy.utils import ProgressBar

        return ProgressBar(total)
    except Exception:
        return None
