# Proprietary runtime layout (same contract as the parent project)

Copy the authorized files here (or point `DLSS5_RUNTIME_DIR` at them):

- `nvngx.dll` - project-specific standalone D3D12 worker (name is contract-checked)
- `dxgi.dll` - ReShade carrier with add-on support
- `renodx-dlss5.addon64` - DLSS 5 Neural Rendering add-on
- `nvngx_dlss.dll`, `nvngx_dlssnr.dll` - DLSS/NGX runtime components
- `ReShade.ini` - local ReShade configuration

Frames-only v1 does NOT need FFmpeg: VHS Video Combine owns encoding/muxing.
See the parent README for license obligations (NVIDIA SDK, ReShade BSD-3,
RenoDX terms). Restore only files you are authorized to use.
