"""Neural-rendering settings + sizing + motion guides, extracted from src/video.py.

Frames-only v1: no FFmpeg/PyAV imports. The native worker protocol lives in
dlss5_core.runtime (DLSSFrameSession).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np


NR_PRESETS = {
    "Default": 0,
    "Preset #1": 1,
    "Preset #2": 2,
    "Preset #3": 3,
}

NR_STYLES = {
    "Default": 0,
    "Natural": 1,
    "Cinematic": 2,
}

UPSCALING_MODES = {
    1.0: {"label": "1x (DLAA / native)", "name": "DLAA", "perf_quality": 5},
    1.5: {"label": "1.5x (Quality)", "name": "Quality", "perf_quality": 2},
    1.724: {"label": "1.724x (Balanced)", "name": "Balanced", "perf_quality": 1},
    2.0: {"label": "2x (Performance)", "name": "Performance", "perf_quality": 0},
    3.0: {
        "label": "3x (Ultra Performance)",
        "name": "Ultra Performance",
        "perf_quality": 3,
    },
}

UPSCALING_LABELS = tuple(mode["label"] for mode in UPSCALING_MODES.values())
LABEL_TO_FACTOR = {mode["label"]: factor for factor, mode in UPSCALING_MODES.items()}


@dataclass(slots=True)
class NeuralSettings:
    nr_preset: str = "Default"
    nr_style: str = "Default"
    nr_intensity: float = 1.0
    local_tone_strength: float = 1.0
    local_structure_strength: float = 1.0
    skin_structure_strength: float = -1.0
    automatic_mask: bool = False


def resolve_upscaling_mode(raw_factor: float) -> tuple[float, dict]:
    try:
        factor = float(raw_factor)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "Upscaling factor must be one of the supported NVIDIA DLSS modes."
        ) from exc
    if not math.isfinite(factor):
        raise ValueError("Upscaling factor must be one of the supported NVIDIA DLSS modes.")
    for supported, mode in UPSCALING_MODES.items():
        if math.isclose(factor, supported, rel_tol=0.0, abs_tol=1e-9):
            return supported, mode
    choices = ", ".join(f"{factor:g}x" for factor in UPSCALING_MODES)
    raise ValueError(f"Unsupported upscaling factor {factor:g}x. Choose one of: {choices}.")


def resolve_factor_from_label(label: str) -> tuple[float, dict]:
    try:
        return LABEL_TO_FACTOR[label], UPSCALING_MODES[LABEL_TO_FACTOR[label]]
    except KeyError as exc:
        raise ValueError(f"Unknown upscaling mode: {label!r}.") from exc


def _nearest_even(value: float) -> int:
    return max(2, int(math.floor(value / 2.0 + 0.5)) * 2)


def resolve_output_size(width: int, height: int, factor: float) -> tuple[int, int]:
    factor, _ = resolve_upscaling_mode(factor)
    output_width = _nearest_even(int(width) * factor)
    output_height = _nearest_even(int(height) * factor)
    long_edge = max(output_width, output_height)
    short_edge = min(output_width, output_height)
    if long_edge > 7680 or short_edge > 4320:
        raise ValueError(
            f"The requested {output_width}x{output_height} output exceeds the supported "
            "7680x4320 boundary. Choose a lower upscaling factor."
        )
    return output_width, output_height


def resolve_native_settings(settings: NeuralSettings) -> dict:
    try:
        preset = NR_PRESETS[settings.nr_preset]
    except KeyError as exc:
        raise ValueError(f"Unknown NR Preset: {settings.nr_preset!r}.") from exc
    try:
        style = NR_STYLES[settings.nr_style]
    except KeyError as exc:
        raise ValueError(f"Unknown NR Style: {settings.nr_style!r}.") from exc

    controls = {
        "NR Intensity": (settings.nr_intensity, 0.0, 2.0),
        "Local Tone Strength": (settings.local_tone_strength, 0.0, 2.0),
        "Local Structure Strength": (settings.local_structure_strength, 0.0, 2.0),
        "Skin Structure Strength": (settings.skin_structure_strength, -1.0, 2.0),
    }
    validated: dict[str, float] = {}
    for label, (raw_value, minimum, maximum) in controls.items():
        try:
            value = float(raw_value)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"{label} must be a number between {minimum:g} and {maximum:g}."
            ) from exc
        if not math.isfinite(value) or not minimum <= value <= maximum:
            raise ValueError(f"{label} must be between {minimum:g} and {maximum:g}.")
        validated[label] = value

    if not isinstance(settings.automatic_mask, bool):
        raise ValueError("Automatic Mask must be a boolean value.")

    return {
        "profile": 0,
        "preset": preset,
        "style": style,
        "auto_mask": int(settings.automatic_mask),
        "ui_correction": 0,
        "intensity": validated["NR Intensity"],
        "local_tone": validated["Local Tone Strength"],
        "local_structure": validated["Local Structure Strength"],
        "skin_structure": validated["Skin Structure Strength"],
    }


@dataclass(slots=True)
class GuideFrame:
    motion: np.ndarray
    reset: bool
    scene_score: float


class TemporalGuideGenerator:
    """Estimate motion guides for video frames (ported from src/video.py)."""

    def __init__(self, width: int, height: int, flow_width: int = 640) -> None:
        self.width = width
        self.height = height
        scale = min(1.0, flow_width / width)
        self.flow_width = max(64, int(round(width * scale / 2) * 2))
        self.flow_height = max(64, int(round(height * scale / 2) * 2))
        self.previous_gray: np.ndarray | None = None
        self.dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
        self.dis.setUseSpatialPropagation(True)
        self.dis.setFinestScale(1)

    def _small_gray(self, rgba: np.ndarray) -> np.ndarray:
        gray = cv2.cvtColor(rgba, cv2.COLOR_RGBA2GRAY)
        return cv2.resize(
            gray,
            (self.flow_width, self.flow_height),
            interpolation=cv2.INTER_AREA,
        )

    def process(self, rgba: np.ndarray) -> GuideFrame:
        current = self._small_gray(rgba)
        pixels = self.width * self.height
        if self.previous_gray is None:
            motion = np.zeros((self.height, self.width, 2), dtype=np.float32)
            reset = True
            scene_score = 1.0
        else:
            scene_score = float(np.mean(cv2.absdiff(current, self.previous_gray))) / 255.0
            reset = scene_score > 0.24
            if reset:
                motion = np.zeros((self.height, self.width, 2), dtype=np.float32)
            else:
                cur_to_prev = self.dis.calc(current, self.previous_gray, None)
                motion = cv2.resize(
                    cur_to_prev,
                    (self.width, self.height),
                    interpolation=cv2.INTER_LINEAR,
                )
                motion[..., 0] *= self.width / self.flow_width
                motion[..., 1] *= self.height / self.flow_height
        self.previous_gray = current
        assert motion.size == pixels * 2
        return GuideFrame(
            motion=np.ascontiguousarray(motion.astype(np.float16)),
            reset=reset,
            scene_score=scene_score,
        )
