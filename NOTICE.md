# NOTICE — provenance and third-party terms

## This project

`comfyui-dlss5-neural` (frames-only ComfyUI nodes) is an independent adaptation.
`nodes/`, packaging, docs, and workflows are original work.

## Upstream

`dlss5_core/` ports logic from
[Merserk/dlss5-visual-enhancer](https://github.com/Merserk/dlss5-visual-enhancer)
(`src/runtime.py`, `src/video.py` concepts), used under its MIT License
(Copyright (c) 2026 Merserk). The upstream MIT notice is preserved in `LICENSE`.

## Native runtime (NOT included)

`bin/runtime/` ships only `BINARIES.md`. These files are never committed:

- `nvngx.dll` — project-specific standalone D3D12 worker (name is contract-checked;
  it is NOT NVIDIA's NGX core DLL)
- `dxgi.dll` — ReShade carrier with add-on support (ReShade: BSD-3-Clause)
- `renodx-dlss5.addon64` — third-party DLSS 5 add-on (verify its own license)
- `nvngx_dlss.dll`, `nvngx_dlssnr.dll` — DLSS/NGX components (NVIDIA proprietary terms)
- `ReShade.log` — local log output

Restore only files you are authorized to use, from sources permitted by their
controlling licenses. Do not use unauthorized binary mirrors.

This project is not affiliated with, sponsored by, or endorsed by NVIDIA,
ReShade, RenoDX, or FFmpeg. NVIDIA, GeForce RTX, NGX, and DLSS are trademarks
of NVIDIA Corporation; other names belong to their respective owners.
