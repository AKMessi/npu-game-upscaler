# npu-play — Real-Time Qualcomm Hexagon NPU Game Upscaler

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Platform: Windows 11 ARM64](https://img.shields.io/badge/Platform-Windows%2011%20ARM64-0078D6.svg)](https://github.com/AKMessi/npu-game-upscaler/releases)
[![Build ARM64](https://github.com/AKMessi/npu-game-upscaler/actions/workflows/build-arm64.yml/badge.svg)](https://github.com/AKMessi/npu-game-upscaler/actions/workflows/build-arm64.yml)
[![Release](https://img.shields.io/github/v/release/AKMessi/npu-game-upscaler)](https://github.com/AKMessi/npu-game-upscaler/releases)

A native Windows 11 ARM64 C++20, ultra-low-latency, zero-DLL-injection real-time game upscaler that offloads neural super-resolution to the **45 TOPS Qualcomm Hexagon HTP v73 NPU** — leaving **`~93–95%` of Adreno GPU headroom free** for the game while working across **any windowed/borderless game** (DX9/10/11/12, Vulkan, OpenGL, emulators) with **end-to-end native HDR10 (`G2084_NONE_P2020`) & scRGB (`FP16`) support** (something Windows Auto SR still cannot do on OLED ARM laptops!), per-game profiles, and live hot-swappable NPU models.

---

## Visual Proof (Mad Max on Snapdragon X Plus)

![Mad Max 4-Way Comparison: Native 900p vs Auto SR vs npu-play 900p Normal vs npu-play 720p Ultra](docs/comparison_madmax.png)

**Real-world game recordings (`1920×1200 @ 60 Hz` Adreno Recorder captures on Snapdragon X Plus `X1P-42-100`, Adreno `X1-45`):**

| Configuration | In-Game Settings | Pipeline Path | Identical UI Edge Crispness (Laplacian) | Adreno GPU Overhead | NPU Time | Real Delivered FPS (Steam FPS) | Silky `16.7 ms` Share |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| **Native 900p** | `1600×900` Normal | Bilinear stretch → `1080p` | `8.35` *(blurry)* | Baseline | — | **`56.7 FPS`** *(54–59)* | `94.3%` |
| **Windows Auto SR** | `1600×900` Normal | In-process OS DirectX NPU hook | `14.70` | OS hook | OS NPU | **`52.0 FPS`** *(52–58)* | `85.1%` |
| **`npu-play` v4 Sharp** | `1600×900` Normal | `900p → 1800p SSAA → 1080p` | `15.65` | **`0.77 ms`** | `4.7 ms` | `40.8 FPS` *(51–56)* | `65.3%` |
| **`npu-play` v4 Quality** | `1600×900` Normal | `900p → 1800p SSAA → 1080p` | `14.03` | **`0.76 ms`** | `6.8 ms` | `40.6 FPS` *(49–54)* | `62.8%` |
| **`npu-play` v4 Quality (Sweet Spot)** | **`1280×720` Very High (Ultra)** *(+2 tiers!)* | **`720p → 1440p SSAA → 1080p`** | **`16.26`** *(#1 sharpest)* | **`0.74 ms`** | **`4.1 ms`** | **`41.6 FPS`** *(51–55)* | **`68.5%`** |

> **Honest Trade-Off Note:** Windows Auto SR hooks directly inside the game's exclusive DirectX swapchain (so it delivers smoother `~52 FPS` frame pacing in allowlisted DX11/12 titles, while lowering internal render resolution). `npu-play` runs 100% externally via Windows Graphics Capture (zero DLL injection, anti-cheat safe, works on DX9/10/11/12, Vulkan, OpenGL, and emulators), preserves ~95% Adreno GPU headroom (`0.72–0.77 ms` GPU), and lets you drop to `720p` to unlock **Ultra (+2 tiers)** in-game graphics while producing **sharper UI/text than Auto SR 900p**.

---

## Quick Start (Prebuilt ARM64 Release — No Compiler Required)

1. Download the latest **`npu-play-v*-win-arm64.zip`** (and verify with `SHA256SUMS.txt`) from [**GitHub Releases**](https://github.com/AKMessi/npu-game-upscaler/releases).
   - Standalone static-CRT ARM64 binary (no Visual Studio or VC++ Redistributable required).
   - Bundles the 3 BSD-3-Clause ONNX models (`QuickSRNet-Small INT8`, `QuickSRNet-Medium INT8`, `Real-ESRGAN AnimeVideo v3 x4`) in `models/` — see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
2. Extract the zip anywhere and verify your Hexagon NPU & Windows ML QNN runtime:
   ```powershell
   .\npu-play.exe doctor
   ```
3. *(Optional, recommended once)* Pre-compile persistent QNN context caches for instant `<500 ms` startup:
   ```powershell
   .\npu-play.exe prepare-models --res 720p,900p
   ```
4. Launch the hotkey daemon, set your game to **Windowed** (`1280×720` or `1600×900`), focus the game, and press **`Ctrl+Alt+S`**:
   ```powershell
   .\npu-play.exe
   ```
   Press **`Ctrl+Alt+M`** anytime to switch between `NPU-Sharp` and `NPU-Quality` (recommended at `720p` — only `4.1 ms` NPU!).

---

## Key Architecture & Features

- **Native End-to-End HDR10 & scRGB NPU Upscaling (Zero Extra GPU Cost!):** Automatically detects Windows HDR monitors (`IDXGIOutput6` + `DISPLAYCONFIG_SDR_WHITE_LEVEL`), captures linear `R16G16B16A16_FLOAT` scRGB via WGC, packs **Rec.709 → Rec.2020 → SMPTE ST.2084 (PQ)** with static spatial IGN sub-LSB dither into the 3-slot UMA zero-copy ring for the Hexagon NPU, and outputs either **10-bit HDR10 (`DXGI_FORMAT_R10G10B10A2_UNORM` + `G2084_NONE_P2020` + `SetHDRMetaData`)** at the exact same **`~1.02 ms`** Adreno GPU cost as SDR (`264.3 FPS` ceiling!) or **linear scRGB (`R16G16B16A16_FLOAT` + `G10_NONE_P709`)**. HUD, OSD toasts, split badges, and virtual cursor automatically tone-match Windows' SDR paper-white slider so OLED displays stay crisp without glare. Cycle live with **`Ctrl+Alt+D`** or `--hdr auto|hdr10|scrgb|off`.
- **100% Anti-Cheat Safe & Recordable:** Pure external per-window Windows Graphics Capture (`CreateForWindow`) + DXGI `FLIP_DISCARD` overlay. Recordable out of the box by Adreno Recorder, OBS, and Game Bar (`allow_screen_capture = true`, toggleable via `--exclude-capture` for `WDA_EXCLUDEFROMCAPTURE`). Zero DLL injection or DirectX/Vulkan hooking.
- **Per-Game Profiles, Smart Auto-Preset & Seamless Alt-Tab Auto-Rescale:** Configure `[profile.<name>]` sections in `config.toml` matching `.exe` names or window titles (custom preset, RCAS, HDR mode, temporal, or hands-free `auto_scale = true`). Use `--preset auto` to automatically pick `npu-quality` (Deep 6-layer INT8) at `≤720p` / `800p@60Hz` and `npu-sharp` at `≥900p` / `120 Hz` / battery. Returning from Alt-Tab automatically re-attaches scaling (`auto_rescale_on_return = true`).
- **Snapdragon X UMA Zero-Copy, Adreno TBDR `DiscardView`, & True 3-Slot Async GPU || NPU Pipeline (`0.72–0.77 ms` GPU):** Detects `D3D11_FEATURE_D3D11_OPTIONS1::MapOnDefaultBuffers` on Adreno X1-45 to overlap Adreno GPU Pack CS (`pack_rgb8.hlsl`, `0.05–0.16 ms`), a **Dedicated Hexagon NPU Worker Thread** (3-slot pre-bound ORT `IoBinding`), and **zero-branch viewport-only FP16 specialist shaders** (`PSNpuSsaaFast` / `PSNpu1To1Fast` / `PSNpuSsaaFastScrgb` / `PSNpuTemporal`) in parallel. Uses Adreno TBDR `ID3D11DeviceContext1::DiscardView` (skipping `9.2–18.4 MB` GMEM loads), hardware fast-clear for black letterbox bars, tiny hardware-blended `PSHudQuad` / `PSCursorQuad` overlays, fused 1-batch Pack+Present submission, and **3-buffer WGC capture** with immediate frame release — leaving **`93–95%` of Adreno GPU free for the game**.
- **VBlank-Paced `Present(1, 0)` FIFO & Tuned WDDM Scheduling (`HIGH / prio=4`):** Live overlays default to VBlank-paced `Present(1, 0)` (`BufferCount=3, MaxFrameLatency=2`) with semaphore-safe non-blocking `latency_waitable_` integrated into `MsgWaitForMultipleObjectsEx` and decoupled NPU completion harvesting — cutting `NPU-Quality` `≥50 ms` hitches by **38%** while eliminating CPU spin-wait burn and GPU TDR hangs (`DeviceLostError` auto-recovery + `%LOCALAPPDATA%\npu-play\npu-play.log`).
- **Strict 100% Hexagon NPU Proof & Cross-Driver 5-Tier QNN HTP Compatibility:** Enforces `session.disable_cpu_ep_fallback=1` bound explicitly to `QNNExecutionProvider` (`OrtHardwareDeviceType_NPU`, progressive `tuned → standard → compat → minimal → winml-default` fallback preventing `QNN_DEVICE_ERROR_INVALID_CONFIG` across Snapdragon drivers/SoCs), verified on every load via ORT Chrome Trace profiling (`QNNExecutionProvider=1`).
- **Zero-Python Dynamic Resolution Specialization:** Built-in native C++20 ONNX protobuf rewriter dynamically specializes static NCHW models to resolution-adaptive NHWC `uint8`-IO graphs (`540p`, `720p`, `800p`, `900p`, `800×600`, etc.) with persistent SHA-256-keyed QNN context binary caching (`~500 ms` warm startup).
- **Live Gaming UX & Visual Quality Stack:**
  - **5 Live Hot-Swappable Presets (+ `auto`):** `npu-sharp` (Fast 3-layer AIMET QAT INT8), `npu-quality` (Deep 6-layer AIMET QAT INT8), `npu-anime` (Real-ESRGAN Compact v3), `gpu-sgsr` (12-tap Qualcomm SGSR v1), and `gpu-bicubic` (16-tap Catmull-Rom reference).
  - **Free SSAA Anti-Aliasing with Ratio-Adaptive Anti-Moiré Filtering:** `720p → 1440p` or `900p → 1800p` on Hexagon NPU → zero-branch FP16 `PSNpuSsaaFast` (`0.64–0.79 ms` GPU) + true AMD FidelityFX RCAS + bit-depth-adaptive single-IGN triangular dither (`±0.5/255` SDR, `±0.5/1023` HDR10).
  - **Instant HDR-Aware PNG Screenshots (`Ctrl+Alt+P`), 3-State HUD (`Full / Compact / Off`), Zero-Cost OSD Toasts, & System Tray Quick Menu:** Capture upscaled SDR/HDR frames to PNG via Windows WIC (with hue-preserving luminance shoulder HDR tone-mapping), get crisp on-screen toast confirmations even with the HUD hidden, and tweak presets/HDR/HUD from the system tray (`--no-tray` to disable).
  - **Optional Anti-Shimmer Temporal Stabilizer (`Ctrl+Alt+T`)** & **HDR-Aware Live Split-Screen A/B Compare (`Ctrl+Alt+C`)**.
  - **Single Zero-Overhead Scaled Cursor:** Safely hides the duplicate OS hardware cursor via `user32!ShowSystemCursor` (auto-restored by `win32k` on exit/crash) with idle auto-hide (`cursor_idle_hide_sec = 1.5`).

---

## Synthetic & Stress Hardware Benchmarks

**Test Machine:** Acer Swift SFG14-01 — Qualcomm Snapdragon X Plus `X1P-42-100` (8-core Oryon ARM64), 16 GB LPDDR5X-8448 unified memory, Qualcomm Hexagon HTP `v73` (`45 TOPS`), Qualcomm Adreno `X1-45` GPU (`1920×1200`), Windows 11 ARM64 Build `26300`, Qualcomm NPU Driver `30.0.219.1000`, Windows App Runtime `2.7.0.0` (`onnxruntime.dll` `1.28.3`), Windows ML QNN EP `2.2510.57.0`.

### Unthrottled Pipeline Ceiling (3-Slot Async Overlapped GPU || Hexagon NPU)

| Preset / Model | Pipeline Path | NPU P50 / P95 | **Adreno GPU P50 (Mean)** | **Adreno Free @60** | Throughput | PDH NPU % |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| **`npu-sharp`** (`QuickSRNet-Small INT8`) | `540p → 1080p → 1200p` | `1.42 / 1.52 ms` | **`0.94 ms`** *(0.99 ms)* | **94.1% free** | **581.4 FPS** | **92–100%** |
| **`npu-sharp` SSAA** (`QuickSRNet-Small INT8`) | `720p → 1440p → 1200p` | `2.69 / 2.81 ms` | **`1.03 ms`** *(1.11 ms)* | **93.3% free** | **347.8 FPS** | **99.8%** |
| **`npu-sharp` SSAA** (`QuickSRNet-Small INT8`, 16:10) | `800p → 1600p → 1200p` | `2.99 / 3.21 ms` | **`1.01 ms`** *(1.09 ms)* | **93.5% free** | **313.2 FPS** | **99.9%** |
| **`npu-sharp` SSAA** (`QuickSRNet-Small INT8`) | `900p → 1800p → 1200p` | `4.19 / 4.36 ms` | **`0.90 ms`** *(1.02 ms)* | **93.9% free** | **223.5 FPS** | **99.5%** |
| **`npu-quality` SSAA** (`QuickSRNet-Medium Deep INT8`) | `720p → 1440p → 1200p` | `3.53 / 3.67 ms` | **`1.13 ms`** *(1.17 ms)* | **93.0% free** | **267.5 FPS** | **99.9%** |
| **`npu-quality` SSAA** (`QuickSRNet-Medium Deep INT8`) | `900p → 1800p → 1200p` | `6.19 / 6.35 ms` | **`0.90 ms`** *(1.03 ms)* | **93.8% free** | **155.9 FPS** | **100.0%** |

### Native HDR10 & scRGB vs SDR Overhead (`720p → 1440p SSAA → 1200p`, `npu-quality` Deep INT8, 300 frames)

| Color Pipeline | Capture → NPU → SwapChain | NPU P50 / P95 | **Adreno GPU P50 (Mean)** | **Adreno Free @60** | Throughput | PDH NPU % |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| **SDR (`BGRA8`)** | `BGRA8 → NPU → BGRA8` | `3.55 / 3.69 ms` | **`0.97 ms`** *(1.04 ms)* | **93.8% free** | **266.0 FPS** | **100.0%** |
| **Native HDR10 (`PQ Rec.2020`)** | `FP16 scRGB → PQ ST.2084 NPU → R10G10B10A2` | `3.58 / 3.72 ms` | **`0.95 ms`** *(1.02 ms)* | **93.9% free** | **264.3 FPS** | **100.0%** |
| **Native HDR scRGB (`FP16`)** | `FP16 scRGB → PQ ST.2084 NPU → R16G16B16A16F` | `3.59 / 3.70 ms` | **`1.03 ms`** *(1.11 ms)* | **93.3% free** | **263.7 FPS** | **99.9%** |

### Heavy 99% AAA 3D GPU Stress Soaks (`--gpu-stress`, v4 `HIGH / prio=4`)

| Stress Workload & Preset | Pipeline Path | **Adreno GPU P50 / P95 (Mean)** | **Adreno Free @60** | Throughput | PDH NPU % | Stability |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| **99% `--gpu-stress`** — `npu-sharp` (SDR) | `900p → 1800p → 1200p` | **`0.76 / 1.28 ms`** *(0.91 ms, P99 `1.40 ms`)* | **94.5% free** | **139.7 FPS** | **97.8%** | `-4.9 MiB` RSS, 0 skips |
| **99% `--gpu-stress`** — `npu-sharp` (**HDR10 PQ**) | `900p FP16 → PQ NPU → R10G10B10A2` | **`0.86 / 1.45 ms`** *(1.10 ms)* | **93.4% free** | **143.7 FPS** | **98.1%** | `-4.7 MiB` RSS, 0 skips |
| **99% `--gpu-stress`** — `npu-quality` (Deep INT8) | `900p → 1800p → 1200p` | **`0.77 / 1.26 ms`** *(0.95 ms)* | **94.3% free** | **123.5 FPS** | **99.2%** | `-4.2 MiB` RSS, 0 skips |

---

## Pipeline Architecture

```text
Target Windowed/Borderless Game (540p / 720p / 800p / 900p / any resolution)
  │
  ▼ 1. WGC Capture (Direct3D11CaptureFramePool::CreateFreeThreaded, 3 Buffers)
       SDR: B8G8R8A8_UNORM | HDR: R16G16B16A16_FLOAT linear scRGB (auto-detected via IDXGIOutput6)
       IsBorderRequired=false | IsCursorCaptureEnabled=false | Drop-to-Latest
       Immediate RAII FrameHolder release on GPU Pack completion
  │
  ▼ 2. 2D Coalesced GPU Pack CS (shaders/pack_rgb8.hlsl -> main_2d / main_2d_hdr_pq, 0.05–0.16 ms)
       SDR: direct BGRA8 -> NHWC uint8 RGB8 | HDR: scRGB -> Rec.2020 -> PQ ST.2084 + IGN dither -> uint8
       3-slot UMA Zero-Copy DEFAULT+UAV+CPU_ACCESS_READ ring (zero CopyResource)
       Fused into Present's D3D11 command batch -> 1 WDDM GPU submit per frame
  │
  ▼ 3. Zero-Stall Async 3-Slot GPU || Hexagon NPU Pipeline (MapOnDefaultBuffers)
       Non-blocking D3D11_QUERY_EVENT + Map(DO_NOT_WAIT) + decoupled NPU harvest FIFO
       Event-driven MsgWaitForMultipleObjectsEx (NPU + DXGI VBlank + WGC + hotkeys)
       -> Dedicated Hexagon NPU Worker Thread (3-slot pre-bound ORT IoBinding)
       -> Direct Map(WRITE) into stable 3-slot DEFAULT+SRV+CPU_ACCESS_WRITE output ring
  │
  ▼ 4. Hexagon NPU HTP v73 Inference (ORT C API + QNNExecutionProvider)
       session.disable_cpu_ep_fallback=1 | burst | high priority | vtcm_mb=8 | opt_mode=3
       Persistent embedded QNN context cache (%LOCALAPPDATA%\npu-play\cache\qnn)
  │
  ▼ 5. Zero-Branch Specialized FP16 Present Shader (shaders/upscaler_present.hlsl)
       Adreno TBDR DiscardView + fast-clear bars + viewport-only rasterization
       PSNpuSsaaFast / PSNpu1To1Fast (SDR & zero-extra-cost HDR10 PQ) | PSNpuSsaaFastScrgb (FP16 scRGB)
       -> AMD RCAS + 8/10-bit IGN Dither -> Paper-White HDR-aware PSHudQuad / OSD Toasts / PSCursorQuad
  │
  ▼ 6. VBlank-Paced Overlay Present (SDR / HDR10 G2084_P2020 / scRGB G10_P709 + TDR Auto-Recovery)
       WS_POPUP | WS_EX_TOPMOST | WS_EX_NOACTIVATE | WS_EX_LAYERED | WS_EX_TRANSPARENT
       Recordable by default (WDA_NONE; optional --exclude-capture) | DisableProcessWindowsGhosting
       DXGI_SWAP_EFFECT_FLIP_DISCARD (BufferCount=3, MaxLatency=2) | Present(1, 0) FIFO | SetHDRMetaData
```

---

## Build From Source

### Prerequisites
- Windows 11 ARM64 (Build `26100+` / 24H2 or 26H2) on Qualcomm Snapdragon X Plus / X Elite
- Visual Studio 2022 with MSVC ARM64 C++20 toolset, CMake `3.24+`, Windows SDK `10.0.22621.0+`
- Windows App Runtime 2.x + Windows ML Qualcomm QNN EP package (auto-discovered via Win32 AppModel)
- Model ONNX weights in `./models` or `%LOCALAPPDATA%\npu-sr\models` (`quicksrnet-small-rgb-x2-int8.onnx`, `quicksrnet-medium-rgb-x2-int8.onnx`, `realesr-animevideov3-x4.onnx` — included in the prebuilt release zip)

### Build Native ARM64 Binary
```powershell
cmake -B build -G "Visual Studio 17 2022" -A ARM64
cmake --build build --config Release --parallel
ctest --test-dir build -C Release --output-on-failure
```

### CLI Commands & Hotkeys
```powershell
.\build\Release\npu-play.exe doctor
.\build\Release\npu-play.exe prepare-models --res 720p,900p
.\build\Release\npu-play.exe                                  # Start hotkey daemon + tray (auto HDR!)
.\build\Release\npu-play.exe --preset auto --hdr auto         # Res/Hz-aware preset + automatic HDR10
.\build\Release\npu-play.exe scale --window "Mad Max"         # Attach immediately by window title/exe
.\build\Release\npu-play.exe --bench --res 720p --preset npu-quality --hdr hdr10 --frames 300
```

| Hotkey (Configurable via `config.toml`) | Action |
| --- | --- |
| `Ctrl+Alt+S` | Scale / unscale currently focused game window |
| `Ctrl+Alt+M` | Cycle preset (`npu-sharp` → `npu-quality` → `npu-anime` → `gpu-sgsr` → `gpu-bicubic`) |
| `Ctrl+Alt+D` | Cycle HDR pipeline (`auto` → `hdr10` PQ Rec.2020 → `scrgb` FP16 → `off` SDR) |
| `Ctrl+Alt+P` | Save instant upscaled PNG screenshot (with hue-preserving HDR tone-mapping) |
| `Ctrl+Alt+T` | Toggle Anti-Shimmer Temporal Stabilizer |
| `Ctrl+Alt+C` | Toggle Split-Screen A/B Compare (`Ctrl+Alt+Left/Right` slides divider) |
| `Ctrl+Alt+Up` / `Down` | Adjust AMD FidelityFX RCAS sharpness (`±0.05`) |
| `Ctrl+Alt+H` | Cycle live Telemetry HUD (`Full` → `Compact` → `Off`) |
| `Ctrl+Alt+Esc` | Emergency unscale & exit (cursor clip + overlay + tray guaranteed restored) |

Auto-unscaling triggers safely on Alt-Tab, focus loss, game minimize, or target window exit — and **Smart Auto-Rescale** (`auto_rescale_on_return = true`) seamlessly re-attaches when you Alt-Tab back into the game, all backed by RAII + `SetConsoleCtrlHandler` + SEH crash guards.

---

## License

`npu-play` is licensed under the [MIT License](LICENSE). Third-party header and bundled model licenses (`BSD-3-Clause` / `MIT`) are documented in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
