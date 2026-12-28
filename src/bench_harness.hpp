#pragma once

#include "config.hpp"
#include "hdr_display.hpp"
#include "telemetry_pdh.hpp"

#include <cstdint>
#include <filesystem>
#include <string>

namespace npu_play {

struct BenchOptions {
    UINT width = 960;
    UINT height = 540;
    UpscalePreset preset = UpscalePreset::NpuSharp;
    std::filesystem::path model_override;
    int warmup_frames = 30;
    int measured_frames = 300;
    bool temporal_enabled = true;
    float rcas_sharpness = 0.35f;
    bool split_compare = false;
    bool show_hud = true;
    bool direct_output_map = true;
    bool test_cursor = false;
    bool gpu_stress = false;
    bool vblank_paced = false;
    HdrMode hdr_mode = HdrMode::Off;
    std::filesystem::path save_frame_bmp;
    bool verbose = false;
};

struct BenchReport {
    UINT src_w = 0;
    UINT src_h = 0;
    UINT npu_in_w = 0;
    UINT npu_in_h = 0;
    UINT npu_out_w = 0;
    UINT npu_out_h = 0;
    UINT disp_w = 0;
    UINT disp_h = 0;
    std::string preset_name;
    std::string model_name;
    std::string capture_backend = "WGC (CreateFreeThreaded)";
    bool context_cache_hit = false;
    double startup_ms = 0.0;
    int measured_frames = 0;
    double elapsed_sec = 0.0;
    double effective_fps = 0.0;
    LatencyPercentiles capture_ms;
    LatencyPercentiles pack_copy_ms;
    LatencyPercentiles npu_ms;
    LatencyPercentiles shader_present_ms;
    LatencyPercentiles total_e2e_ms;
    LatencyPercentiles adreno_gpu_ms;
    LatencyPercentiles pack_gpu_ms;
    LatencyPercentiles present_gpu_ms;
    bool uma_input = false;
    bool uma_output = false;
    bool async_overlapped = false;
    bool vblank_paced = false;
    HdrOutputMode hdr_output_mode = HdrOutputMode::Sdr;
    bool hdr_capture_fp16 = false;
    LatencyPercentiles present_interval_ms;
    int skipped_frames = 0;
    double stress_game_baseline_fps = 0.0;
    double stress_game_during_fps = 0.0;
    LatencyPercentiles stress_game_frame_ms;
    double mean_npu_util_pct = 0.0;
    double peak_npu_util_pct = 0.0;
    double mean_gpu_proc_pct = 0.0;
    uint64_t rss_start_bytes = 0;
    uint64_t rss_end_bytes = 0;
    int64_t rss_delta_bytes = 0;
    int qnn_kernels = 0;
    bool passed = false;
};

// Runs a real end-to-end hardware benchmark:
//   Live animated D3D11 game window (540p/720p/custom)
//   -> WGC CreateFreeThreaded
//   -> GPU Pack CS -> Double-Buffered Staging Ring
//   -> Hexagon NPU QNN HTP (IoBinding, strict zero CPU fallback)
//   -> GPU Unpack CS -> Visual Enhancement Shader -> Overlay SwapChain Present
BenchReport run_end_to_end_benchmark(const AppConfig& cfg, const BenchOptions& opts);
void print_bench_report(const BenchReport& r);

}  // namespace npu_play
