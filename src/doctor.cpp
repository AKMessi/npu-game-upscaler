#include "doctor.hpp"

#include "d3d_pipeline.hpp"
#include "graph_cache.hpp"
#include "npu_runner.hpp"
#include "telemetry_pdh.hpp"
#include "winml_qnn.hpp"

#include <windows.h>

#include <iomanip>
#include <iostream>

namespace npu_play {

namespace {

const char* hw_type_name(OrtHardwareDeviceType t) {
    switch (t) {
        case OrtHardwareDeviceType_CPU: return "CPU";
        case OrtHardwareDeviceType_GPU: return "GPU";
        case OrtHardwareDeviceType_NPU: return "NPU";
        default: return "UNKNOWN";
    }
}

}  // namespace

int run_doctor(const AppConfig& cfg, bool verbose) {
    std::cout << "=== npu-play Doctor (Hexagon NPU Game Upscaler Diagnostics) ===\n\n";
    int failures = 0;

    // 1. Hardware & OS
    auto hw = query_hardware_info();
    int disp_w = GetSystemMetrics(SM_CXSCREEN);
    int disp_h = GetSystemMetrics(SM_CYSCREEN);
    std::cout << "[System]\n"
              << "  Processor      : " << hw.processor << "\n"
              << "  NPU Driver     : " << hw.npu_driver << "\n"
              << "  Power State    : " << hw.ac_line << " (" << hw.power_scheme << ")"
              << (hw.battery_percent >= 0 ? ", " + std::to_string(hw.battery_percent) + "%" : "")
              << "\n"
              << "  Display        : " << disp_w << "x" << disp_h << " (per-monitor DPI aware)\n";

    // 2. D3D11 + DXGI + HLSL shaders
    std::cout << "\n[Graphics & Shaders]\n";
    try {
        D3DPipeline pipe;
        pipe.initialize_device();
        std::cout << "  D3D11 Adapter  : " << pipe.adapter_description() << "\n"
                  << "  DXGI Tearing   : " << (pipe.tearing_supported() ? "SUPPORTED" : "no") << "\n"
                  << "  UMA Zero-Copy  : "
                  << (pipe.map_on_default_buffers() ? "SUPPORTED (MapOnDefaultBuffers=1)" : "staging fallback")
                  << "\n"
                  << "  GPU Scheduling : " << pipe.gpu_priority_label() << "\n"
                  << "  HLSL Shaders   : OK (pack_2d/1d, PSNpuSsaaFast, PSNpu1To1Fast, PSNpuTemporal, PSHudQuad, PSCursorQuad)\n";
    } catch (const std::exception& ex) {
        std::cout << "  D3D11/Shaders  : FAIL (" << ex.what() << ")\n";
        ++failures;
    }

    // 3. PDH Hardware Telemetry
    std::cout << "\n[Telemetry]\n";
    PdhTelemetry pdh;
    auto sample = pdh.sample();
    std::cout << "  pdh.dll NPU/GPU: " << (pdh.available() ? "OK" : "UNAVAILABLE")
              << " (NPU=" << std::fixed << std::setprecision(1) << sample.npu_percent
              << "%, GPU_total=" << sample.gpu_total_percent << "%)\n";

    // 4. Windows ML / ONNX Runtime + QNN NPU registration
    std::cout << "\n[Windows ML & QNN Execution Provider]\n";
    bool qnn_ok = false;
    try {
        auto& rt = WinMlQnnRuntime::instance();
        rt.initialize(verbose);
        std::cout << "  ORT DLL        : " << rt.discovery().ort_dll_path.string() << "\n"
                  << "  ORT Version    : " << rt.ort_version()
                  << " (WinAppRuntime " << rt.discovery().ort_package_version << ")\n"
                  << "  QNN EP DLL     : " << rt.discovery().qnn_ep_dll_path.string() << "\n"
                  << "  QNN Package    : " << rt.discovery().qnn_package_version << "\n";
        auto devs = rt.list_ep_devices();
        std::cout << "  EP Devices     :\n";
        for (const auto& d : devs) {
            std::cout << "    - " << d.ep_name << " [" << hw_type_name(d.device_type) << "] ("
                      << d.ep_vendor << ")\n";
        }
        qnn_ok = true;
    } catch (const std::exception& ex) {
        std::cout << "  QNN Init       : FAIL (" << ex.what() << ")\n";
        ++failures;
    }

    // 5. Model Inventory
    std::cout << "\n[Model Presets]\n"
              << "  Model Dir      : " << cfg.resolve_model_dir().string() << "\n"
              << "  Cache Dir      : " << cfg.resolve_cache_dir().string() << "\n";
    UpscalePreset npu_presets[] = {UpscalePreset::NpuSharp, UpscalePreset::NpuQuality,
                                   UpscalePreset::NpuAnime};
    std::filesystem::path proof_model;
    for (auto p : npu_presets) {
        auto mp = cfg.resolve_model_path(p);
        std::error_code ec;
        bool exists = std::filesystem::is_regular_file(mp, ec);
        std::cout << "  " << std::left << std::setw(14) << preset_name(p) << " : "
                  << (exists ? "READY" : "MISSING") << " (" << mp.string() << ")";
        if (exists) {
            try {
                auto c = inspect_onnx_contract(mp);
                std::cout << " [" << c.scale << "x " << (c.quantized ? "INT8 QAT" : "FP16") << "]";
                if (proof_model.empty()) proof_model = mp;
            } catch (const std::exception& ex) {
                std::cout << " [INVALID: " << ex.what() << "]";
            }
        }
        std::cout << "\n";
    }

    // 6. Strict Single-Kernel NPU Proof Inference (540p -> 1080p)
    std::cout << "\n[Strict Hexagon NPU Execution Proof (540p -> 1080p)]\n";
    if (qnn_ok && !proof_model.empty()) {
        try {
            OrtQnnUpscaler::Options opts;
            opts.source_onnx = proof_model;
            opts.cache_dir = cfg.resolve_cache_dir();
            opts.input_width = 960;
            opts.input_height = 540;
            opts.htp_performance_mode = cfg.htp_performance_mode;
            opts.verbose = verbose;
            OrtQnnUpscaler runner(opts);
            const auto& ev = runner.evidence();
            std::cout << "  Status         : PASS (100% Hexagon NPU, CPU fallback DISABLED)\n"
                      << "  QNN Profile    : " << ev.qnn_profile_tier << "\n"
                      << "  Context Cache  : " << (ev.context_cache_hit ? "HIT" : "MISS (compiled & cached)")
                      << "\n"
                      << "  Startup Time   : " << std::fixed << std::setprecision(1)
                      << ev.startup_total_ms << " ms (session " << ev.session_create_ms
                      << " ms, proof " << ev.proof_inference_ms << " ms)\n"
                      << "  Executed Nodes : ";
            for (const auto& [k, v] : ev.executed_kernels) {
                std::cout << k << "=" << v << " ";
            }
            std::cout << "\n";
        } catch (const std::exception& ex) {
            std::cout << "  Status         : FAIL (" << ex.what() << ")\n";
            ++failures;
        }
    } else {
        std::cout << "  Status         : SKIPPED (missing QNN or model)\n";
        ++failures;
    }

    std::cout << "\nOverall Doctor Verdict: " << (failures == 0 ? "READY" : "ISSUES FOUND") << std::endl;
    return failures == 0 ? 0 : 1;
}

}  // namespace npu_play
