"""DLSS5_Neural_Video: frames-only video enhancement. VHS Video Combine muxes."""

from __future__ import annotations

import numpy as np

try:
    from ..dlss5_core import (
        Cancelled,
        DLSSFrameSession,
        TemporalGuideGenerator,
        active_job,
        inspect_runtime_bundle,
        resize_fit,
        resolve_factor_from_label,
        resolve_output_size,
        verify_feature_18,
    )
    from ..dlss5_core.neural import NR_PRESETS, NR_STYLES, UPSCALING_LABELS
    from .shared import (
        NODE_RUNTIME_DIR,
        build_neural_settings,
        check_gpu,
        check_runtime_files_frames_only,
        image_to_rgba_batch,
        progress_bar,
        rgba_batch_to_image,
    )
except ImportError:  # loaded outside the node package (tests, tools)
    import sys
    from pathlib import Path as _Path

    sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
    from dlss5_core import (
        Cancelled,
        DLSSFrameSession,
        TemporalGuideGenerator,
        active_job,
        inspect_runtime_bundle,
        resize_fit,
        resolve_factor_from_label,
        resolve_output_size,
        verify_feature_18,
    )
    from dlss5_core.neural import NR_PRESETS, NR_STYLES, UPSCALING_LABELS
    from nodes.shared import (
        NODE_RUNTIME_DIR,
        build_neural_settings,
        check_gpu,
        check_runtime_files_frames_only,
        image_to_rgba_batch,
        progress_bar,
        rgba_batch_to_image,
    )


class DLSS5_Neural_Video:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE",),
                "upscaling": (list(UPSCALING_LABELS), {"default": UPSCALING_LABELS[0]}),
                "nr_preset": (list(NR_PRESETS.keys()), {"default": "Default"}),
                "nr_style": (list(NR_STYLES.keys()), {"default": "Default"}),
                "nr_intensity": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 2.0, "step": 0.05}),
                "local_tone_strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 2.0, "step": 0.05}),
                "local_structure_strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 2.0, "step": 0.05}),
                "skin_structure_strength": ("FLOAT", {"default": -1.0, "min": -1.0, "max": 2.0, "step": 0.05}),
                "automatic_mask": ("BOOLEAN", {"default": False}),
                "warmup_frames": ("INT", {"default": 120, "min": 0, "max": 240}),
            }
        }

    RETURN_TYPES = ("IMAGE", "STRING")
    RETURN_NAMES = ("images", "info")
    FUNCTION = "enhance"
    CATEGORY = "DLSS5"

    def enhance(
        self,
        images,
        upscaling,
        nr_preset,
        nr_style,
        nr_intensity,
        local_tone_strength,
        local_structure_strength,
        skin_structure_strength,
        automatic_mask,
        warmup_frames,
    ):
        check_runtime_files_frames_only()
        factor, mode = resolve_factor_from_label(upscaling)
        settings, native = build_neural_settings(
            nr_preset, nr_style, nr_intensity, local_tone_strength,
            local_structure_strength, skin_structure_strength, automatic_mask,
        )
        rgba_frames = image_to_rgba_batch(images)
        in_h, in_w = rgba_frames[0].shape[:2]
        for frame in rgba_frames:
            if frame.shape[:2] != (in_h, in_w):
                raise ValueError("Mixed frame sizes in one batch are not supported in v1.")
        out_w, out_h = resolve_output_size(in_w, in_h, factor)

        gpu = check_gpu()
        bundle = inspect_runtime_bundle(
            addon_path=NODE_RUNTIME_DIR / "renodx-dlss5.addon64",
            neural_path=NODE_RUNTIME_DIR / "nvngx_dlssnr.dll",
        )
        bar = progress_bar(len(rgba_frames))
        enhanced: list[np.ndarray] = []
        scene_resets = 0
        with active_job() as controller:
            session = DLSSFrameSession(
                input_width=in_w,
                input_height=in_h,
                output_width=out_w,
                output_height=out_h,
                frame_count=len(rgba_frames),
                warmup_frames=int(warmup_frames),
                factor=factor,
                mode=mode,
                native_settings=native,
                gpu=gpu,
                runtime_bundle=bundle,
                controller=controller,
            )
            try:
                guides = TemporalGuideGenerator(session.render_width, session.render_height)
                for index, rgba in enumerate(rgba_frames):
                    if controller.cancel.is_set():
                        raise Cancelled("Render stopped by user.")
                    render_rgba = resize_fit(rgba, session.render_width, session.render_height)
                    guide = guides.process(render_rgba)
                    scene_resets += int(guide.reset and index != 0)
                    out_frame, _pts = session.process(
                        index=index,
                        rgba=render_rgba,
                        motion=guide.motion,
                        reset=guide.reset,
                        pts=index,
                    )
                    enhanced.append(out_frame)
                    if bar is not None:
                        bar.update(1)
                session.close()
                evidence = verify_feature_18(session.worker_logs, session.reshade_log_text())
            except BaseException:
                if not session.closed:
                    session.abort()
                raise
        info = (
            f"DLSS5 video: {len(enhanced)} frame(s) on {gpu.get('display_name', gpu.get('name'))}; "
            f"DLSS {mode['name']}: {session.render_width}x{session.render_height} -> "
            f"{out_w}x{out_h}; scene resets {scene_resets}; feature-18 verified "
            f"({len(evidence.get('evidence', []))} evidence lines)."
        )
        return (rgba_batch_to_image(enhanced), info)
