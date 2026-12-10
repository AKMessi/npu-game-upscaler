#pragma once

#include <onnxruntime_c_api.h>

#include <cstdint>
#include <filesystem>
#include <map>
#include <string>
#include <vector>

namespace npu_play {

// Future-ready input contract: carries curr_rgb today and an optional prev_rgb + interp_t
// seam so Hexagon NPU Frame Generation (30->60 FPS via quantized INT8 optical-flow/RIFE-lite)
// can plug into INpuUpscaler in v2 without modifying capture or D3D11 presentation.
struct NpuFrameInput {
    const uint8_t* curr_rgb = nullptr;  // NHWC [1, H, W, 3] tightly packed uint8
    size_t curr_bytes = 0;
    const uint8_t* prev_rgb = nullptr;  // Optional v2 FrameGen seam
    size_t prev_bytes = 0;
    float interp_t = 1.0f;              // 1.0 = SR current frame; (0..1) = interpolated
};

struct NpuSessionEvidence {
    std::string model_path;
    std::string ort_version;
    std::string qnn_package_version;
    std::string htp_performance_mode;
    std::string qnn_profile_tier;
    bool quantized = false;
    bool context_cache_hit = false;
    bool cpu_fallback_disabled = true;
    int input_width = 0;
    int input_height = 0;
    int output_width = 0;
    int output_height = 0;
    int scale = 2;
    double startup_total_ms = 0.0;
    double session_create_ms = 0.0;
    double proof_inference_ms = 0.0;
    std::map<std::string, int> executed_kernels;
};

class INpuUpscaler {
public:
    virtual ~INpuUpscaler() = default;

    // Zero-allocation hot-path inference: writes NHWC [1, outH, outW, 3] uint8 RGB directly
    // into caller-owned output_rgb buffer via pre-bound ORT IoBinding.
    virtual void run_into(const NpuFrameInput& input, uint8_t* output_rgb, size_t output_bytes) = 0;

    virtual int input_width() const noexcept = 0;
    virtual int input_height() const noexcept = 0;
    virtual int output_width() const noexcept = 0;
    virtual int output_height() const noexcept = 0;
    virtual int scale() const noexcept = 0;
    virtual const NpuSessionEvidence& evidence() const noexcept = 0;
};

// Production ONNX Runtime + QNNExecutionProvider (Hexagon HTP v73) upscaler.
// Enforces session.disable_cpu_ep_fallback=1, OrtHardwareDeviceType_NPU, persistent
// embedded context binary caching, strict single-provider profile proof, and zero-alloc IoBinding.
class OrtQnnUpscaler final : public INpuUpscaler {
public:
    struct Options {
        std::filesystem::path source_onnx;
        std::filesystem::path cache_dir;
        int input_width = 960;
        int input_height = 540;
        std::string htp_performance_mode = "burst";
        bool verbose = false;
    };

    explicit OrtQnnUpscaler(const Options& opts);
    ~OrtQnnUpscaler() override;

    OrtQnnUpscaler(const OrtQnnUpscaler&) = delete;
    OrtQnnUpscaler& operator=(const OrtQnnUpscaler&) = delete;

    void run_into(const NpuFrameInput& input, uint8_t* output_rgb, size_t output_bytes) override;

    int input_width() const noexcept override { return evidence_.input_width; }
    int input_height() const noexcept override { return evidence_.input_height; }
    int output_width() const noexcept override { return evidence_.output_width; }
    int output_height() const noexcept override { return evidence_.output_height; }
    int scale() const noexcept override { return evidence_.scale; }
    const NpuSessionEvidence& evidence() const noexcept override { return evidence_; }

private:
    void create_verified_session(const std::filesystem::path& derived_onnx,
                                 const std::string& context_key,
                                 const std::filesystem::path& cache_dir,
                                 bool allow_cache,
                                 int qnn_tier);
    void release_ort_resources() noexcept;

    const OrtApi* api_ = nullptr;
    OrtSession* session_ = nullptr;
    OrtMemoryInfo* cpu_mem_info_ = nullptr;
    OrtRunOptions* run_opts_ = nullptr;

    // 3-slot pre-bound IoBinding cache matching D3DPipeline's 3-slot async overlapped UMA ring:
    // After the first 3 frames, steady-state run_into() does ZERO OrtValue allocs & ZERO Bind calls!
    static constexpr int kBindingSlots = 3;
    struct BindingSlot {
        const uint8_t* in_ptr = nullptr;
        uint8_t* out_ptr = nullptr;
        OrtValue* in_val = nullptr;
        OrtValue* out_val = nullptr;
        OrtIoBinding* binding = nullptr;
    };
    BindingSlot binding_slots_[kBindingSlots]{};
    int next_evict_slot_ = 0;

    std::string input_name_;
    std::string output_name_;
    int64_t in_shape_[4]{1, 0, 0, 3};
    int64_t out_shape_[4]{1, 0, 0, 3};
    size_t expected_in_bytes_ = 0;
    size_t expected_out_bytes_ = 0;

    NpuSessionEvidence evidence_;
    std::string perf_mode_;
    bool verbose_ = false;
};

}  // namespace npu_play
