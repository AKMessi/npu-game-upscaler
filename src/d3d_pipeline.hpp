#pragma once

#include "config.hpp"
#include "hdr_display.hpp"
#include "hud_d2d.hpp"
#include "npu_runner.hpp"

#include <d3d11_4.h>
#include <dxgi1_6.h>
#include <wrl/client.h>

#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <functional>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <vector>

namespace npu_play {

// Distinct exception for DXGI_ERROR_DEVICE_REMOVED / DXGI_ERROR_DEVICE_RESET (GPU TDR)
// so LiveScalingSession can seamlessly recreate the D3D11 pipeline and keep playing!
class DeviceLostError : public std::runtime_error {
public:
    explicit DeviceLostError(const std::string& msg) : std::runtime_error(msg) {}
};

struct ViewportRect {
    float left = 0.0f;
    float top = 0.0f;
    float width = 1920.0f;
    float height = 1080.0f;
};

struct FrameTimingsMs {
    double capture_ms = 0.0;
    double pack_copy_ms = 0.0;
    double npu_ms = 0.0;
    double shader_present_ms = 0.0;
    double adreno_gpu_ms = 0.0;    // Total hardware D3D11 timestamp GPU time (pack + present)
    double pack_gpu_ms = 0.0;      // Hardware D3D11 timestamp for Pack CS (+ CopyResource if non-UMA)
    double present_gpu_ms = 0.0;   // Hardware D3D11 timestamp for Present PS (+ HUD)
    bool skipped = false;          // True if GPU Map timed out under extreme stall (safe recovery)
};

struct VisualState {
    UpscalePreset preset = UpscalePreset::NpuSharp;
    UpscalePreset split_reference = UpscalePreset::GpuBicubic;
    FitMode fit_mode = FitMode::Aspect;
    HdrMode hdr_mode = HdrMode::Auto;
    HudMode hud_mode = HudMode::Full;
    float rcas_sharpness = 0.35f;
    bool temporal_enabled = false;
    float temporal_strength = 0.70f;
    float temporal_motion_threshold = 0.035f;
    bool split_compare = false;
    float split_position = 0.50f;
    bool dither_enabled = true;
    bool show_hud = true;
    bool direct_output_map = true;  // Proven faster on Snapdragon X unified LPDDR5X (zero output memcpy!)
};

// Optional callback passed into try_present_completed_async() to piggyback the next captured
// frame's pack_rgb8 CS into the EXACT SAME D3D11 GPU command batch as PSNpuFast + Present!
// (Cuts WDDM GPU preemptions on heavy 3D games in HALF: 1 submit/frame instead of 2!)
struct PiggybackFrame {
    ID3D11Texture2D* texture = nullptr;
    D3D11_BOX crop{};
    std::shared_ptr<void> frame_guard;
    double capture_ms = 0.0;
    uint64_t game_frames_covered = 1;
};
using PiggybackAcquireFn = std::function<bool(PiggybackFrame& out)>;

// Pure geometry helper (unit-testable): computes display viewport rect for Aspect / Integer / Fill fit.
ViewportRect compute_viewport_rect(UINT src_w, UINT src_h, UINT disp_w, UINT disp_h, FitMode fit);

// Computes optimal NPU input resolution for a given game client resolution and model scale.
// For 2x models: exact 1:1 native client resolution (e.g. 960x540 -> 1920x1080, 1280x720 -> 2560x1440 SSAA!).
// For 4x models (e.g. realesr-animevideov3-x4): native 4x up to 480x270, or clean 2x pack-downsample
// when src > 480p so 540p/720p anime games stay real-time while outputting full 1080p/1440p!
void choose_npu_input_dims(UINT client_w,
                           UINT client_h,
                           int model_scale,
                           UINT& out_npu_in_w,
                           UINT& out_npu_in_h);

// End-to-end Zero-CPU-Pixel-Loop D3D11 + DXGI 1.6 GPU Pipeline with True 3-Slot Async Overlapped
// GPU Pack || Hexagon NPU HTP || GPU Present Execution!
class D3DPipeline {
public:
    D3DPipeline() = default;
    ~D3DPipeline();

    D3DPipeline(const D3DPipeline&) = delete;
    D3DPipeline& operator=(const D3DPipeline&) = delete;

    // Initializes D3D11 device (BGRA + multithread-safe) and compiles all HLSL shaders.
    void initialize_device(const std::filesystem::path& shader_dir = {});
    // Tears down and cleanly recreates D3D11 device + shaders after a GPU driver TDR / device reset.
    void reinitialize_device(const std::filesystem::path& shader_dir = {});
    bool is_device_removed() const noexcept;

    // Creates ultra-low-latency DXGI 1.6 FLIP_DISCARD waitable swapchain for overlay_hwnd.
    // Supports SDR (BGRA8), HDR10 (R10G10B10A2_UNORM + G2084_NONE_P2020), and scRGB (FP16 + G10_NONE_P709)!
    // vblank_paced=true uses Present(1, 0) (FIFO=2) to eliminate DWM mailbox drops on layered overlays;
    // vblank_paced=false uses Present(0, ALLOW_TEARING) for uncapped throughput benchmarks.
    void create_swap_chain(HWND overlay_hwnd,
                           UINT disp_w,
                           UINT disp_h,
                           bool allow_tearing,
                           bool vblank_paced = true,
                           HdrOutputMode hdr_mode = HdrOutputMode::Sdr,
                           const DisplayHdrInfo* disp_hdr = nullptr);
    void release_swap_chain() noexcept;

    // Configures whether incoming WGC/source frames are FP16 linear scRGB (triggers HDR PQ Pack CS!).
    void set_hdr_capture_active(bool active) noexcept { hdr_capture_active_ = active; }
    bool hdr_capture_active() const noexcept { return hdr_capture_active_; }
    HdrOutputMode active_hdr_mode() const noexcept { return active_hdr_mode_; }
    float sdr_white_nits() const noexcept { return sdr_white_nits_; }
    bool hdr_colorspace_set() const noexcept { return hdr_colorspace_set_; }

    // Ensures GPU pack/staging/unpack/history buffers match current client & NPU geometry.
    void ensure_frame_resources(UINT client_w,
                                UINT client_h,
                                UINT npu_in_w,
                                UINT npu_in_h,
                                UINT npu_out_w,
                                UINT npu_out_h,
                                FitMode fit_mode);

    // Resets temporal history (e.g. after preset/RCAS change or resize).
    void reset_temporal_history() noexcept {
        temporal_history_valid_ = false;
        prev_presented_slot_ = -1;
    }

    // ------------------------------------------------------------------------
    // TRUE 3-SLOT ASYNC OVERLAPPED GPU + HEXAGON NPU ENGINE (ZERO Map(READ) STALL!)
    //   Slot A: Adreno GPU Pack CS (non-blocking)
    //   Slot B: Hexagon NPU HTP Worker Thread (runs in parallel with GPU + WGC!)
    //   Slot C: Adreno GPU Present PS (fused with next Pack CS -> 1 GPU submit/frame!)
    // ------------------------------------------------------------------------

    // Win32 auto-reset event signaled the microsecond the NPU Worker Thread finishes a frame.
    HANDLE npu_done_event() const noexcept { return npu_done_event_; }
    // DXGI frame-latency waitable semaphore (signaled by DWM on VBlank when a backbuffer slot opens).
    HANDLE present_waitable() const noexcept { return latency_waitable_; }
    // Lock-free check: true when the Dedicated NPU Worker Thread has a completed frame.
    bool has_completed_npu() const noexcept {
        return npu_job_done_fast_.load(std::memory_order_acquire);
    }
    // True when a completed NPU frame is queued or ready to be presented.
    bool has_ready_present() const noexcept {
        return ready_present_count_ > 0 || has_completed_npu();
    }
    // Semaphore-safe non-blocking check/tracking for DXGI frame-latency waitable object.
    bool present_slot_acquired() const noexcept { return present_slot_acquired_; }
    bool try_acquire_present_slot() noexcept;
    void mark_present_slot_acquired() noexcept { present_slot_acquired_ = true; }

    // True if a slot is currently waiting on Adreno GPU Pack CS (main loop should arm 0.4ms poll timer).
    bool has_packing_slot() const noexcept;
    // True if any slot is currently in Packing, NpuRunning, or NpuDone.
    bool has_in_flight_work() const noexcept;
    // True if no slot is currently Packing and a clean Free slot (retired present) is ready.
    bool can_accept_pack(bool temporal_enabled) noexcept;

    // Dispatches GPU Pack CS into a free ring slot WITHOUT blocking on Map(READ)!
    // Releases wgc_guard automatically the microsecond GPU Pack completes (never starves WGC!).
    bool submit_pack_async(ID3D11Texture2D* wgc_tex,
                           const D3D11_BOX& client_box,
                           std::shared_ptr<void> wgc_guard,
                           const VisualState& state,
                           double capture_ms,
                           uint64_t game_frames_covered,
                           bool flush_now = true);

    // Non-blocking check: if any Packing slot finished on GPU, releases its wgc_guard immediately,
    // and if the Hexagon NPU worker is idle, maps input/output UMA pointers (0ms!) and launches NPU!
    bool pump_packed_to_npu(INpuUpscaler* npu_runner, const VisualState& state);

    // Non-blocking check: if the Hexagon NPU worker finished a frame, unmaps buffers, renders
    // PSNpuFast/PSNpuTemporal + HUD, optionally fuses the next WGC pack_rgb8 into the EXACT SAME
    // command batch via try_piggyback, and calls Present() (1 WDDM GPU submit per frame!).
    bool try_present_completed_async(const VisualState& state,
                                     const HudMetrics& hud_metrics,
                                     FrameTimingsMs& out_timings,
                                     uint64_t& out_game_frames,
                                     const PiggybackAcquireFn& try_piggyback = nullptr,
                                     const std::filesystem::path& capture_bmp_path = {});

    // Waits for any in-flight NPU job (<7ms), unmaps all buffers, and releases all WGC frame guards.
    void drain_async_pipeline() noexcept;

    // Legacy direct path (used for pure GPU SGSR/Bicubic presets and unit tests).
    FrameTimingsMs process_and_present(ID3D11Texture2D* wgc_tex,
                                       const D3D11_BOX& client_box,
                                       INpuUpscaler* npu_runner,
                                       const VisualState& state,
                                       const HudMetrics& hud_metrics,
                                       const std::filesystem::path& capture_bmp_path = {});

    ID3D11Device* device() const noexcept { return device_.Get(); }
    ID3D11DeviceContext* context() const noexcept { return context_.Get(); }
    IDXGIFactory6* factory() const noexcept { return factory_.Get(); }
    ViewportRect viewport_rect() const noexcept { return viewport_rect_; }
    UINT display_width() const noexcept { return disp_w_; }
    UINT display_height() const noexcept { return disp_h_; }
    bool tearing_supported() const noexcept { return tearing_supported_; }
    bool vblank_paced() const noexcept { return vblank_paced_; }
    bool map_on_default_buffers() const noexcept { return map_on_default_buffers_; }
    bool uma_input_active() const noexcept { return uma_input_active_; }
    bool uma_output_active() const noexcept { return uma_output_active_; }
    bool ssaa_active() const noexcept { return ssaa_active_; }
    double last_adreno_gpu_ms() const noexcept { return last_adreno_gpu_ms_; }
    const std::string& adapter_description() const noexcept { return adapter_desc_; }
    const std::string& gpu_priority_label() const noexcept { return gpu_priority_label_; }

    // Static utility for tests & doctor: compiles all HLSL shaders on an existing D3D11 device.
    static std::filesystem::path find_shader_dir();

private:
    static constexpr int kRingSize = 3;
    static constexpr int kGpuQuerySlots = 3;

    enum class SlotState { Free, Packing, NpuRunning, NpuDone };

    struct AsyncSlot {
        SlotState state = SlotState::Free;
        bool present_pending = false;
        bool pack_ready = false;
        bool has_lr_copy = false;
        bool direct_output_map = true;
        bool in_mapped = false;
        bool out_mapped = false;
        D3D11_MAPPED_SUBRESOURCE mapped_in{};
        D3D11_MAPPED_SUBRESOURCE mapped_out{};
        std::shared_ptr<void> wgc_guard;
        std::chrono::steady_clock::time_point t_pack_submit{};
        double capture_ms = 0.0;
        double pack_wait_ms = 0.0;
        double npu_ms = 0.0;
        uint64_t game_frames_covered = 1;
    };

    void compile_shaders(const std::filesystem::path& shader_dir);
    void ensure_npu_worker_started();
    void stop_npu_worker() noexcept;
    void harvest_completed_npu();
    void refresh_present_retirements() noexcept;
    int find_free_slot(bool temporal_enabled) noexcept;
    void harvest_pack_timestamps() noexcept;
    void harvest_present_timestamps() noexcept;
    void dispatch_pack_into_slot(int slot,
                                 ID3D11Texture2D* wgc_tex,
                                 const D3D11_BOX& client_box,
                                 const VisualState& state);
    void draw_and_present_slot(int slot,
                               bool use_npu,
                               const VisualState& state,
                               const HudMetrics& hud_metrics,
                               const PiggybackAcquireFn& try_piggyback,
                               const std::filesystem::path& capture_bmp_path);
    void capture_backbuffer_image(const std::filesystem::path& capture_path);

    Microsoft::WRL::ComPtr<ID3D11Device> device_;
    Microsoft::WRL::ComPtr<ID3D11DeviceContext> context_;
    Microsoft::WRL::ComPtr<ID3D11DeviceContext1> context1_;
    Microsoft::WRL::ComPtr<IDXGIFactory6> factory_;
    Microsoft::WRL::ComPtr<IDXGISwapChain3> swap_chain_;
    Microsoft::WRL::ComPtr<ID3D11RenderTargetView> backbuffer_rtv_;
    HANDLE latency_waitable_ = nullptr;
    HANDLE map_poll_timer_ = nullptr;
    bool present_slot_acquired_ = false;
    bool tearing_supported_ = false;
    bool vblank_paced_ = true;
    bool allow_tearing_ = true;
    HdrOutputMode active_hdr_mode_ = HdrOutputMode::Sdr;
    bool hdr_capture_active_ = false;
    bool hdr_colorspace_set_ = false;
    float sdr_white_nits_ = 240.0f;
    DXGI_FORMAT lr_tex_format_ = DXGI_FORMAT_UNKNOWN;
    DXGI_FORMAT spatial_tex_format_ = DXGI_FORMAT_UNKNOWN;
    bool map_on_default_buffers_ = false;
    bool uma_input_active_ = false;
    bool uma_output_active_ = false;
    std::string adapter_desc_;
    std::string gpu_priority_label_ = "NORMAL";
    std::filesystem::path shader_dir_cached_;

    // Compiled specialized shaders, blend states & constant buffers
    Microsoft::WRL::ComPtr<ID3D11ComputeShader> cs_pack_2d_;
    Microsoft::WRL::ComPtr<ID3D11ComputeShader> cs_pack_1d_;
    Microsoft::WRL::ComPtr<ID3D11ComputeShader> cs_pack_2d_hdr_pq_;
    Microsoft::WRL::ComPtr<ID3D11ComputeShader> cs_pack_1d_hdr_pq_;
    Microsoft::WRL::ComPtr<ID3D11VertexShader> vs_fullscreen_;
    Microsoft::WRL::ComPtr<ID3D11PixelShader> ps_spatial_;
    Microsoft::WRL::ComPtr<ID3D11PixelShader> ps_npu_ssaa_fast_;
    Microsoft::WRL::ComPtr<ID3D11PixelShader> ps_npu_1to1_fast_;
    Microsoft::WRL::ComPtr<ID3D11PixelShader> ps_npu_ssaa_fast_scrgb_;
    Microsoft::WRL::ComPtr<ID3D11PixelShader> ps_npu_1to1_fast_scrgb_;
    Microsoft::WRL::ComPtr<ID3D11PixelShader> ps_npu_fast_;
    Microsoft::WRL::ComPtr<ID3D11PixelShader> ps_npu_temporal_;
    Microsoft::WRL::ComPtr<ID3D11PixelShader> ps_present_;
    Microsoft::WRL::ComPtr<ID3D11PixelShader> ps_hud_quad_;
    Microsoft::WRL::ComPtr<ID3D11PixelShader> ps_cursor_quad_;
    Microsoft::WRL::ComPtr<ID3D11BlendState> blend_premul_;
    Microsoft::WRL::ComPtr<ID3D11Buffer> cb_pack_;
    Microsoft::WRL::ComPtr<ID3D11Buffer> cb_present_;
    Microsoft::WRL::ComPtr<ID3D11SamplerState> samp_linear_;
    Microsoft::WRL::ComPtr<ID3D11SamplerState> samp_point_;

    // Resolution-dependent GPU resources
    UINT disp_w_ = 0;
    UINT disp_h_ = 0;
    UINT client_w_ = 0;
    UINT client_h_ = 0;
    UINT npu_in_w_ = 0;
    UINT npu_in_h_ = 0;
    UINT npu_out_w_ = 0;
    UINT npu_out_h_ = 0;
    ViewportRect viewport_rect_{};
    bool ssaa_active_ = false;

    // 3-slot LR cropped textures (prev_lr & curr_lr + 1 in flight for Temporal/Split/GPU modes)
    std::array<Microsoft::WRL::ComPtr<ID3D11Texture2D>, kRingSize> lr_tex_;
    std::array<Microsoft::WRL::ComPtr<ID3D11ShaderResourceView>, kRingSize> lr_srv_;
    int lr_idx_ = 0;

    // 3-slot Input Pack Ring:
    //   - Preferred (Snapdragon X UMA): pack_uma_ring_[3] (DEFAULT + UAV + CPU_ACCESS_READ -> ZERO CopyResource!)
    //   - Fallback (non-UMA): pack_gpu_buf_ + CopyResource -> staging_ring_[3]
    std::array<Microsoft::WRL::ComPtr<ID3D11Buffer>, kRingSize> pack_uma_ring_;
    std::array<Microsoft::WRL::ComPtr<ID3D11UnorderedAccessView>, kRingSize> pack_uma_uav_;
    Microsoft::WRL::ComPtr<ID3D11Buffer> pack_gpu_buf_;
    Microsoft::WRL::ComPtr<ID3D11UnorderedAccessView> pack_uav_;
    std::array<Microsoft::WRL::ComPtr<ID3D11Buffer>, kRingSize> staging_ring_;
    int staging_idx_ = 0;
    size_t pack_buf_bytes_ = 0;

    // 3-slot NPU Output Ring:
    //   - Preferred (Snapdragon X UMA): unpack_uma_ring_[3] (DEFAULT + SRV + CPU_ACCESS_WRITE -> stable ptrs!)
    //   - Fallback: unpack_dyn_ring_[3] (DYNAMIC + WRITE_DISCARD)
    std::array<std::vector<uint8_t>, kRingSize> aligned_npu_out_;
    std::array<Microsoft::WRL::ComPtr<ID3D11Buffer>, kRingSize> unpack_uma_ring_;
    std::array<Microsoft::WRL::ComPtr<ID3D11ShaderResourceView>, kRingSize> unpack_uma_srv_;
    std::array<Microsoft::WRL::ComPtr<ID3D11Buffer>, kRingSize> unpack_dyn_ring_;
    std::array<Microsoft::WRL::ComPtr<ID3D11ShaderResourceView>, kRingSize> unpack_dyn_srv_;
    size_t unpack_buf_bytes_ = 0;

    // Per-slot GPU event queries (zero-stall pack readiness & present retirement checks!)
    std::array<Microsoft::WRL::ComPtr<ID3D11Query>, kRingSize> pack_done_evt_;
    std::array<Microsoft::WRL::ComPtr<ID3D11Query>, kRingSize> present_done_evt_;
    std::array<AsyncSlot, kRingSize> slots_{};
    std::array<int, kRingSize> ready_present_fifo_{{-1, -1, -1}};
    int ready_present_count_ = 0;
    int next_slot_hint_ = 0;
    int prev_presented_slot_ = -1;

    // Dedicated Hexagon NPU Worker Thread (pure CPU/FastRPC, zero D3D11 contention!)
    std::thread npu_worker_;
    std::mutex npu_mtx_;
    std::condition_variable npu_cv_;
    HANDLE npu_done_event_ = nullptr;
    bool npu_worker_stop_ = false;
    bool npu_has_job_ = false;
    bool npu_worker_busy_ = false;
    bool npu_job_done_ = false;
    std::atomic<bool> npu_job_done_fast_{false};
    int npu_job_slot_ = -1;
    INpuUpscaler* npu_job_runner_ = nullptr;
    const uint8_t* npu_job_in_ = nullptr;
    size_t npu_job_in_bytes_ = 0;
    uint8_t* npu_job_out_ = nullptr;
    size_t npu_job_out_bytes_ = 0;
    double npu_job_ms_ = 0.0;
    std::exception_ptr npu_job_err_;

    // Viewport-sized spatial intermediate RT (used ONLY for pure GPU SGSR/Bicubic modes)
    Microsoft::WRL::ComPtr<ID3D11Texture2D> spatial_tex_;
    Microsoft::WRL::ComPtr<ID3D11RenderTargetView> spatial_rtv_;
    Microsoft::WRL::ComPtr<ID3D11ShaderResourceView> spatial_srv_;
    UINT spatial_w_ = 0;
    UINT spatial_h_ = 0;

    // Ping-pong HR temporal history textures (display size)
    std::array<Microsoft::WRL::ComPtr<ID3D11Texture2D>, 2> hr_hist_tex_;
    std::array<Microsoft::WRL::ComPtr<ID3D11RenderTargetView>, 2> hr_hist_rtv_;
    std::array<Microsoft::WRL::ComPtr<ID3D11ShaderResourceView>, 2> hr_hist_srv_;
    int hr_hist_idx_ = 0;
    bool temporal_history_valid_ = false;
    uint32_t frame_index_ = 0;

    // Decoupled hardware D3D11 GPU timestamp rings for Pack CS and Present PS
    std::array<Microsoft::WRL::ComPtr<ID3D11Query>, kGpuQuerySlots> pack_disjoint_;
    std::array<Microsoft::WRL::ComPtr<ID3D11Query>, kGpuQuerySlots> pack_ts_start_;
    std::array<Microsoft::WRL::ComPtr<ID3D11Query>, kGpuQuerySlots> pack_ts_end_;
    int pack_q_idx_ = 0;
    int pack_q_issued_ = 0;

    std::array<Microsoft::WRL::ComPtr<ID3D11Query>, kGpuQuerySlots> pres_disjoint_;
    std::array<Microsoft::WRL::ComPtr<ID3D11Query>, kGpuQuerySlots> pres_ts_start_;
    std::array<Microsoft::WRL::ComPtr<ID3D11Query>, kGpuQuerySlots> pres_ts_end_;
    int pres_q_idx_ = 0;
    int pres_q_issued_ = 0;

    double last_pack_gpu_ms_ = 0.0;
    double last_present_gpu_ms_ = 0.0;
    double last_adreno_gpu_ms_ = 0.0;

    HudOverlay hud_;
};

}  // namespace npu_play
