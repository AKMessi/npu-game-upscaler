# npu-play — Real-Time Qualcomm Hexagon NPU Game Upscaler

A native Windows 11 ARM64 C++20, ultra-low-latency, zero-DLL-injection real-time game upscaler that offloads neural super-resolution to the **45 TOPS Qualcomm Hexagon HTP v73 NPU** — preserving Adreno iGPU headroom for the game while outperforming Microsoft Auto SR in sharpness, API compatibility (DX9/10/11/12, Vulkan, OpenGL, emulators), model flexibility, and live user controls.

---

## Why `npu-play` Beats Auto SR & GPU-Bound Upscalers

- **100% Anti-Cheat Safe & Recordable:** Pure external per-window Windows Graphics Capture (`CreateForWindow`) + DXGI `FLIP_DISCARD` overlay. Recordable out of the box by Adreno Recorder, OBS, and Game Bar (`allow_screen_capture = true`, toggleable via `--exclude-capture` for `WDA_EXCLUDEFROMCAPTURE`). Zero DLL injection or DirectX/Vulkan hooking.
- **Single Zero-Overhead Scaled Cursor & Zero Ghosting:** Hides the duplicate OS hardware cursor safely via `user32!ShowSystemCursor` (auto-restored by `win32k` even on crash), disables Windows Ghosting (`DisableProcessWindowsGhosting`), auto-hides the cursor when idle during 3D gameplay (`cursor_idle_hide_sec = 1.5`), and renders the pointer as a tiny hardware-blended `20×26` quad (`PSCursorQuad`, `<0.001 ms`, zero per-frame Direct2D flush).
- **Snapdragon X UMA Zero-Copy, Adreno TBDR `DiscardView`, & True 3-Slot Async GPU || NPU Pipeline (`0.75–0.94 ms` GPU):** Detects `D3D11_FEATURE_D3D11_OPTIONS1::MapOnDefaultBuffers` on Adreno X1-45 to run a **3-slot async overlapped ring** where Adreno GPU Pack CS (`pack_rgb8.hlsl`, `0.05–0.12 ms`), a **Dedicated Hexagon NPU Worker Thread** (3-slot pre-bound ORT `IoBinding`), and **zero-branch viewport-only FP16 specialist shaders** (`PSNpuSsaaFast` / `PSNpu1To1Fast` / `PSNpuTemporal`) run **100% in parallel**. Uses Adreno TBDR `ID3D11DeviceContext1::DiscardView` (skipping `9.2–18.4 MB` GMEM unresolve loads), hardware fast-clear for black letterbox bars (skipping 230k letterbox pixels), tiny hardware-blended `PSHudQuad` / `PSCursorQuad` overlays (zero HUD/cursor registers on game pixels), fused 1-submit-per-frame GPU batching, and **3-buffer WGC capture** with immediate frame release — leaving **`93.8–94.7%` of Adreno GPU free for the game**!
- **Rock-Solid Under 99.9% Heavy 3D Game Load:** Uses event-driven `MsgWaitForMultipleObjectsEx` (zero CPU spin-wait burn, zero per-frame heap allocations!), `BufferCount=3` + `MaxFrameLatency=2` (eliminating DWM VBlank stalls), gentle GPU thread priority (`+2`), 2 Hz cached HUD, automatic `DeviceLostError` / GPU TDR auto-recovery, debounced window-resize handling, async background `pdh.dll` telemetry, and persistent crash/lifecycle diagnostics at `%LOCALAPPDATA%\npu-play\npu-play.log`.
- **Strict 100% Hexagon NPU Proof & Gaming HTP Tuning:** Enforces `session.disable_cpu_ep_fallback=1` bound explicitly to `QNNExecutionProvider` (`OrtHardwareDeviceType_NPU`, `backend_type=htp`, `htp_performance_mode=burst`, `qnn_context_priority=high`, `vtcm_mb=8`, `rpc_control_latency=10`, `htp_graph_finalization_optimization_mode=3`, ORT thread spinning disabled), verified on every load via ORT Chrome Trace profiling (`QNNExecutionProvider=1`, zero CPU fallback).
- **Zero-Python Dynamic Resolution Specialization:** Built-in native C++20 ONNX protobuf rewriter dynamically specializes static NCHW models to resolution-adaptive NHWC `uint8`-IO graphs (`540p`, `720p`, `800p`, `900p`, `800×600`, etc.) with persistent SHA-256-keyed QNN context binary caching (`~500 ms` warm startup).
- **Visual Quality Superiority Stack:**
  - **5 Live Hot-Swappable Presets:** `npu-sharp` (Fast 3-layer AIMET QAT INT8 RGB), `npu-quality` (Deep 6-layer AIMET QAT INT8 RGB — 2× deeper neural quality at `120–183 FPS`!), `npu-anime` (Real-ESRGAN Compact v3), `gpu-sgsr` (12-tap edge-directed Qualcomm SGSR v1), and `gpu-bicubic` (16-tap Catmull-Rom reference).
  - **Free SSAA Anti-Aliasing with Ratio-Adaptive Anti-Moiré Filtering:** e.g., `720p → 1440p`, `800p → 1600p`, or `900p → 1800p` on Hexagon NPU → zero-branch FP16 `PSNpuSsaaFast` (`0.64 ms` GPU!) with ratio-adaptive anti-moiré footprint widening (`0.12` at `1.33×` for crisp `720p/800p`, `0.20` at `1.67×` for moiré-free `900p`) + true AMD FidelityFX RCAS directly from the NPU output buffer!
  - **True AMD FidelityFX RCAS (Bright-Edge Anti-Halo Fixed):** Live adjustable sharpness (`0.00`–`1.00`, step `0.05`) with accurate highlight and shadow halo clamping on HUD text and bright edges.
  - **Optional Anti-Shimmer Temporal Stabilizer (`Ctrl+Alt+T`):** Off by default for maximum Adreno headroom (`92–94%` GPU free); toggle ON anytime via dedicated `PSNpuTemporal` shader (`1.85 ms` P50 GPU @ 900p) for branchless 5-tap LR motion/variance check + strict `3×3` local HR color AABB clamping on static foliage/HUD.
  - **Triangular IGN Dither (±0.5/255):** Eliminates 8-bit dark gradient banding.
  - **Live Split-Screen A/B Compare:** Slide a real-time vertical divider comparing `Bicubic / SGSR v1` vs `Hexagon NPU SR + RCAS + Temporal` inside any running game.
- **Future-Ready Frame Generation Seam:** `INpuUpscaler` accepts `(curr_rgb, optional prev_rgb, interp_t)` so v2 Hexagon NPU Frame Generation (`30 → 60 FPS` INT8 optical-flow/RIFE-lite) plugs in cleanly without rewriting capture or presentation.

---

## Real Measured Hardware Benchmarks

**Test Machine & Conditions:**
- **Hardware:** Acer Swift SFG14-01 — Qualcomm Snapdragon X Plus `X1P-42-100` (8-core Oryon ARM64), 16 GB LPDDR5X-8448 unified memory, Qualcomm Hexagon HTP `v73` (`45 TOPS`), Qualcomm Adreno `X1-45` GPU (`1920×1200 @ 120 Hz` display).
- **OS & Runtime:** Windows 11 ARM64 Build `26300`, Qualcomm NPU Driver `30.0.219.1000`, Windows App Runtime `2.7.0.0` (`onnxruntime.dll` `1.28.3`), Windows ML QNN EP `2.2510.57.0`.
- **Power State:** Measured on **Balanced power plan** (idle & stress tables below measured on **battery @ 80–82%** with `UMA Zero-Copy: IN=ON | OUT=ON`, `Async GPU||NPU=ON`, `vtcm_mb=8`, `rpc_control_latency=10`, `GPU Scheduling: HIGH/+2`, and strict `QNNExecutionProvider=1` proof).
- **Capture Disclosure:** All benchmarks below ran the complete live pipeline (separate animated D3D11 game device → cross-device BGRA8 surface → 2D coalesced GPU Pack CS → 3-slot Async Overlapped UMA Zero-Copy Ring → Dedicated Hexagon NPU Worker Thread with 3-slot Pre-bound `IoBinding` → 1-Pass Specialized FP16 Present Shader + RCAS + Single-IGN Dither + 2 Hz Cached Direct2D Telemetry HUD → DXGI 1.6 `FLIP_DISCARD` 3-Buffer Waitable Tearing SwapChain `Present` with fused 1-submit-per-frame Pack piggybacking). Because automated validation ran on an isolated non-active Windows desktop where WGC returns `0x8007139F`, the harness transparently used its cross-device shared D3D11 BGRA8 texture feed; on the interactive `Default` desktop, WGC `CreateFreeThreaded` (3-buffer pool) adds ~`0.2–0.4 ms` capture acquisition.

### Idle GPU Performance (3-Slot Async Overlapped GPU || Hexagon NPU, Measured on Battery)

| Preset / Model | Pipeline Path | NPU P50 / P95 | **Adreno GPU P50 (Mean)** | **Adreno Free @60** | Throughput | PDH NPU % |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| **`npu-sharp`** (`QuickSRNet-Small INT8`) | `540p → 1080p → 1200p` | `1.42 / 1.52 ms` | **`0.94 ms`** *(0.99 ms)* | **94.1% free** | **581.4 FPS** | **92.1–100%** |
| **`npu-sharp` SSAA** (`QuickSRNet-Small INT8`) | `720p → 1440p → 1200p` | `2.69 / 2.81 ms` | **`1.03 ms`** *(1.11 ms)* | **93.3% free** | **347.8 FPS** | **99.8%** |
| **`npu-sharp` SSAA** (`QuickSRNet-Small INT8`, 16:10) | `800p → 1600p → 1200p` | `2.99 / 3.21 ms` | **`1.01 ms`** *(1.09 ms)* | **93.5% free** | **313.2 FPS** | **99.9%** |
| **`npu-sharp` SSAA** (`QuickSRNet-Small INT8`) | `900p → 1800p → 1200p` | `4.19 / 4.36 ms` | **`0.90 ms`** *(1.02 ms)* | **93.9% free** | **223.5 FPS** | **99.5%** |
| **`npu-sharp` SSAA** (`QuickSRNet-Small INT8`, Temporal ON) | `900p → 1800p → 1200p` | `4.17 / 4.34 ms` | **`1.65 ms`** *(1.81 ms)* | **89.1% free** | **228.2 FPS** | **99.7%** |
| **`npu-quality` SSAA** (`QuickSRNet-Medium Deep INT8`) | `720p → 1440p → 1200p` | `3.53 / 3.67 ms` | **`1.13 ms`** *(1.17 ms)* | **93.0% free** | **267.5 FPS** | **99.9%** |
| **`npu-quality` SSAA** (`QuickSRNet-Medium Deep INT8`) | `900p → 1800p → 1200p` | `6.19 / 6.35 ms` | **`0.90 ms`** *(1.03 ms)* | **93.8% free** | **155.9 FPS** | **100.0%** |

### Heavy 99% AAA 3D GPU Stress Soaks (600-Frame `--gpu-stress`)

| Stress Workload & Preset | Pipeline Path | **Adreno GPU P50 (Pack + Present)** | **Adreno Free @60** | Throughput | PDH NPU % | Stability |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| **600-Frame 99% `--gpu-stress` Soak** — `npu-sharp` | `900p → 1800p → 1200p` | **`0.75 ms`** (`0.11 + 0.64 ms`, P99 `1.76 ms`) | **94.7% free** | **136.3 FPS** | **97.5%** | `-4.7 MiB` RSS, 0 skips |
| **600-Frame 99% `--gpu-stress` Soak** — `npu-quality` (Deep INT8) | `900p → 1800p → 1200p` | **`0.77 ms`** (`0.12 + 0.64 ms`) | **93.9% free** | **119.8 FPS** | **97.1%** | `-4.2 MiB` RSS, 0 skips |

**Verification Gate Summary:**
- `540p → 1080p` INT8 Async 3-Slot (`PSNpu1To1Fast`) → **`581.4 FPS`** (`1.42 ms` NPU P50, **`0.94 ms` Adreno GPU P50**, `94.1%` Adreno free)
- `900p → 1800p` INT8 Async 3-Slot (`PSNpuSsaaFast`) → **`223.5 FPS` idle / `136.3 FPS` under 600-frame 99% 3D stress** (**`0.75 ms` Adreno GPU P50**, `P99 1.76 ms` — **`94.7%` Adreno free!**)
- `900p → 1800p` Deep 6-Layer INT8 (`npu-quality`) → **`155.9 FPS` idle / `119.8 FPS` under 600-frame 99% 3D stress** (**`0.77 ms` Adreno GPU P50**, **`93.9%` Adreno free**)
- Adreno GPU overhead slashed from `4.22 ms` initial baseline down to **`0.75–0.77 ms` P50** under heavy 3D game load (**82% reduction**, within ~10% of Adreno X1-45's physical LPDDR5X bandwidth floor!).
- Zero memory leaks across 600-frame 99% GPU stress soaks (`-4.5 MiB` net RSS delta).
- Zero CPU fallback (`QNNExecutionProvider=1`, live `pdh.dll` NPU utilization `96.9–100.0%`).

---

## Pipeline Architecture

```text
Target Windowed/Borderless Game (540p / 720p / 800p / 900p / any resolution)
  │
  ▼ 1. WGC Capture (Direct3D11CaptureFramePool::CreateFreeThreaded, 3 Buffers!)
       IsBorderRequired=false | IsCursorCaptureEnabled=false | Drop-to-Latest
       Immediate RAII FrameHolder release on GPU Pack completion (never starves WGC!)
  │
  ▼ 2. 2D Coalesced GPU Pack CS (shaders/pack_rgb8.hlsl -> main_2d, 0.05–0.12 ms)
       Direct-SRV crop on WGC BGRA8 -> tightly packed NHWC uint8 RGB8 directly into
       3-slot UMA Zero-Copy DEFAULT+UAV+CPU_ACCESS_READ ring (zero CopyResource!)
       Piggybacked into Present's D3D11 command batch -> 1 WDDM GPU submit per frame!
  │
  ▼ 3. Zero-Stall Async 3-Slot GPU || Hexagon NPU Pipeline (MapOnDefaultBuffers)
       Non-blocking D3D11_QUERY_EVENT + Map(DO_NOT_WAIT) -> 0 ms CPU spin-wait!
       Event-driven MsgWaitForMultipleObjectsEx (WGC + NPU + hotkeys, <1% CPU!)
       -> Dedicated Hexagon NPU Worker Thread (3-slot pre-bound ORT IoBinding, 0 allocs!)
       -> Direct Map(WRITE) into stable 3-slot DEFAULT+SRV+CPU_ACCESS_WRITE output ring
  │
  ▼ 4. Hexagon NPU HTP v73 Inference (ORT C API + QNNExecutionProvider)
       session.disable_cpu_ep_fallback=1 | burst | vtcm_mb=8 | rpc_control_latency=10 | opt_mode=3
       Persistent embedded QNN context cache (%LOCALAPPDATA%\npu-play\cache\qnn)
  │
  ▼ 5. 1-Pass Specialized FP16 Present Shader (shaders/upscaler_present.hlsl)
       PSNpuFast (1-RT, 0.78-0.90 ms) / PSNpuTemporal (2-RT) / PSMain (Split/GPU modes)
       Branchless FP16 2-Load3 SSAA + anti-moiré + True AMD RCAS (anti-halo fixed)
       -> Optional 3x3 AABB Temporal Stabilizer -> Single-IGN Triangular Dither
       -> Analytical AA Cursor + 2 Hz Cached Direct2D Telemetry HUD (0 per-frame D2D flush)
  │
  ▼ 6. Crash-Proof Overlay Present (WDDM GPU Scheduling: HIGH/+2 + TDR Auto-Recovery)
       WS_POPUP | WS_EX_TOPMOST | WS_EX_NOACTIVATE | WS_EX_LAYERED | WS_EX_TRANSPARENT
       Recordable by default (WDA_NONE; optional --exclude-capture) | DisableProcessWindowsGhosting
       DXGI_SWAP_EFFECT_FLIP_DISCARD (BufferCount=3) | FRAME_LATENCY_WAITABLE_OBJECT (MaxLatency=2) | ALLOW_TEARING
```

---

## Build & Run

### Prerequisites
- Windows 11 ARM64 (Build `26100+` / 24H2 or 26H2) on Qualcomm Snapdragon X Plus / X Elite
- Visual Studio 2022 with MSVC ARM64 C++20 toolset, CMake `3.24+`, Windows SDK `10.0.22621.0+`
- Windows App Runtime 2.x + Windows ML Qualcomm QNN EP package (auto-discovered via Win32 AppModel)
- Model ONNX weights in `%LOCALAPPDATA%\npu-sr\models` or `./models` (`quicksrnet-small-rgb-x2-int8.onnx`, `quicksrnet-medium-rgb-x2-int8.onnx`, `realesr-animevideov3-x4.onnx`)

### Build Native ARM64 Binary
```powershell
cmake -B build -G "Visual Studio 17 2022" -A ARM64
cmake --build build --config Release --parallel
ctest --test-dir build -C Release --output-on-failure
```

### Usage
```powershell
# 1. Verify NPU drivers, WinML/QNN registration, shaders, models, and strict NPU proof
.\build\Release\npu-play.exe doctor

# 2. Pre-compile persistent QNN context caches for instant <500 ms game startup
.\build\Release\npu-play.exe prepare-models --res 540p,720p

# 3. Start background hotkey daemon (focus any windowed/borderless game and press Ctrl+Alt+S!)
.\build\Release\npu-play.exe

# 4. Or immediately attach to a running game window by title substring
.\build\Release\npu-play.exe scale --window "Hades"

# 5. Run real end-to-end hardware benchmarks (and 99% GPU stress test)
.\build\Release\npu-play.exe --bench --res 720p --preset npu-sharp --frames 300
.\build\Release\npu-play.exe --bench --res 900p --preset npu-quality --frames 300
.\build\Release\npu-play.exe --bench --res 900p --preset npu-sharp --frames 600 --gpu-stress
.\build\Release\npu-play.exe --bench --res 540p --preset npu-sharp --compare --save-frame compare.bmp
```

### Global Hotkeys (Configurable via `config.toml`)
| Hotkey | Action |
| --- | --- |
| `Ctrl+Alt+S` | Scale / unscale currently focused game window |
| `Ctrl+Alt+M` | Cycle preset (`npu-sharp` → `npu-quality` → `npu-anime` → `gpu-sgsr` → `gpu-bicubic`) |
| `Ctrl+Alt+T` | Toggle Anti-Shimmer Temporal Stabilizer |
| `Ctrl+Alt+C` | Toggle Split-Screen A/B Compare (`Ctrl+Alt+Left/Right` slides divider) |
| `Ctrl+Alt+Up` / `Down` | Adjust AMD FidelityFX RCAS sharpness (`±0.05`) |
| `Ctrl+Alt+H` | Toggle minimal live Telemetry HUD |
| `Ctrl+Alt+Esc` | Emergency unscale & exit (cursor clip + overlay guaranteed restored) |

Auto-unscaling also triggers automatically on Alt-Tab, focus loss, game minimize, or target window exit, backed by RAII + `SetConsoleCtrlHandler` + SEH crash guards so the user can never get stuck behind a frozen overlay or trapped cursor.
