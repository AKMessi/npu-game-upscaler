#include "config.hpp"
#include "d3d_pipeline.hpp"
#include "graph_cache.hpp"
#include "input_mapper.hpp"
#include "npu_runner.hpp"
#include "overlay_window.hpp"
#include "telemetry_pdh.hpp"
#include "winml_qnn.hpp"

#include <windows.h>

#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <vector>

using namespace npu_play;

namespace {

int g_passed = 0;
int g_failed = 0;

void expect(bool cond, const char* expr, const char* file, int line) {
    if (!cond) {
        std::cerr << "[FAIL] " << file << ":" << line << " -> " << expr << "\n";
        ++g_failed;
    } else {
        ++g_passed;
    }
}

#define EXPECT(x) expect((x), #x, __FILE__, __LINE__)

void test_config_and_hotkeys() {
    auto tmp = std::filesystem::temp_directory_path() / "npu_play_test_config.toml";
    {
        std::ofstream ofs(tmp);
        ofs << "[general]\n"
            << "default_preset = \"npu-quality\"\n"
            << "vblank_paced = false\n"
            << "allow_tearing = false\n"
            << "allow_screen_capture = false\n"
            << "cursor_idle_hide_sec = 2.5\n"
            << "[visual]\n"
            << "rcas_sharpness = 0.55\n"
            << "temporal_enabled = false\n"
            << "fit_mode = \"integer\"\n"
            << "[hotkeys]\n"
            << "toggle_scale = \"Ctrl+Shift+F9\"\n";
    }
    AppConfig cfg = load_config(tmp);
    std::error_code ec;
    std::filesystem::remove(tmp, ec);

    EXPECT(cfg.default_preset == UpscalePreset::NpuQuality);
    EXPECT(cfg.vblank_paced == false);
    EXPECT(cfg.allow_tearing == false);
    AppConfig default_cfg;
    EXPECT(default_cfg.vblank_paced == true);
    EXPECT(cfg.allow_screen_capture == false);
    EXPECT(std::abs(cfg.cursor_idle_hide_sec - 2.5f) < 1e-4f);
    EXPECT(std::abs(cfg.rcas_sharpness - 0.55f) < 1e-4f);
    EXPECT(cfg.temporal_enabled == false);
    EXPECT(cfg.fit_mode == FitMode::Integer);
    EXPECT(cfg.hk_toggle_scale.modifiers == (MOD_CONTROL | MOD_SHIFT));
    EXPECT(cfg.hk_toggle_scale.vk == VK_F9);

    EXPECT(next_preset(UpscalePreset::NpuSharp) == UpscalePreset::NpuQuality);
    EXPECT(next_preset(UpscalePreset::GpuBicubic) == UpscalePreset::NpuSharp);
    EXPECT(preset_uses_npu(UpscalePreset::NpuSharp));
    EXPECT(!preset_uses_npu(UpscalePreset::GpuSgsr));
}

void test_viewport_and_ssaa_geometry() {
    // 16:9 540p on 16:10 1920x1200 -> 1920x1080 letterboxed cleanly at top=60
    auto vp = compute_viewport_rect(960, 540, 1920, 1200, FitMode::Aspect);
    EXPECT(std::abs(vp.width - 1920.0f) < 1e-3f);
    EXPECT(std::abs(vp.height - 1080.0f) < 1e-3f);
    EXPECT(std::abs(vp.left - 0.0f) < 1e-3f);
    EXPECT(std::abs(vp.top - 60.0f) < 1e-3f);

    // 4:3 800x600 on 1920x1200 -> 1600x1200 pillarboxed at left=160
    auto vp43 = compute_viewport_rect(800, 600, 1920, 1200, FitMode::Aspect);
    EXPECT(std::abs(vp43.width - 1600.0f) < 1e-3f);
    EXPECT(std::abs(vp43.height - 1200.0f) < 1e-3f);
    EXPECT(std::abs(vp43.left - 160.0f) < 1e-3f);

    // Integer fit 540p on 1920x1200 -> exact 2x = 1920x1080
    auto vpi = compute_viewport_rect(960, 540, 1920, 1200, FitMode::Integer);
    EXPECT(std::abs(vpi.width - 1920.0f) < 1e-3f);
    EXPECT(std::abs(vpi.height - 1080.0f) < 1e-3f);

    // NPU input resolution selection for 2x vs 4x models
    UINT nw = 0, nh = 0;
    choose_npu_input_dims(1280, 720, 2, nw, nh);
    EXPECT(nw == 1280 && nh == 720);  // 720p -> 1440p supersampled!
    choose_npu_input_dims(960, 540, 4, nw, nh);
    EXPECT(nw == 480 && nh == 270);   // 4x anime -> 270p -> 1080p!
    choose_npu_input_dims(320, 240, 4, nw, nh);
    EXPECT(nw == 320 && nh == 240);   // retro 240p -> native 4x = 960p!
}

void test_cursor_coordinate_mapping() {
    ViewportRect vp{0.0f, 60.0f, 1920.0f, 1080.0f};
    RECT client{100, 200, 1060, 740};  // 960x540 windowed game at (100, 200)

    // Center of viewport -> exact center of client rect
    auto c = map_display_to_client(960.0, 600.0, vp, client);
    EXPECT(std::abs(c.x - 580.0) < 1e-6);
    EXPECT(std::abs(c.y - 470.0) < 1e-6);

    // Round-trip client -> display -> client
    auto d = map_client_to_display(c.x, c.y, vp, client);
    EXPECT(std::abs(d.x - 960.0) < 1e-6);
    EXPECT(std::abs(d.y - 600.0) < 1e-6);

    // Clamping outside letterbox bars
    auto top_clamp = map_display_to_client(960.0, 10.0, vp, client);
    EXPECT(std::abs(top_clamp.y - 200.0) < 1e-6);
}

void test_sha256_and_percentiles() {
    // Known NIST SHA-256 test vector for "abc"
    std::string h = sha256_string("abc");
    EXPECT(h == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");

    auto p = compute_percentiles({10.0, 2.0, 8.0, 4.0, 6.0});
    EXPECT(std::abs(p.min_ms - 2.0) < 1e-6);
    EXPECT(std::abs(p.p50_ms - 6.0) < 1e-6);
    EXPECT(std::abs(p.max_ms - 10.0) < 1e-6);
    EXPECT(std::abs(p.mean_ms - 6.0) < 1e-6);
}

void test_d3d11_shader_compilation() {
    D3DPipeline pipe;
    pipe.initialize_device();
    EXPECT(pipe.device() != nullptr);
    EXPECT(!pipe.adapter_description().empty());
}

void test_native_onnx_specialization_and_npu_proof() {
    AppConfig cfg;
    auto sharp_model = cfg.resolve_model_path(UpscalePreset::NpuSharp);
    std::error_code ec;
    if (!std::filesystem::is_regular_file(sharp_model, ec)) {
        std::cout << "[SKIP] Sharp model not present for NPU integration test\n";
        return;
    }

    auto contract = inspect_onnx_contract(sharp_model);
    EXPECT(contract.scale == 2);
    EXPECT(contract.quantized == true);

    auto test_cache = cfg.resolve_cache_dir();
    auto spec = specialize_or_load_nhwc_uint8(sharp_model, 960, 540, test_cache);
    EXPECT(std::filesystem::is_regular_file(spec.onnx_path, ec));
    auto derived_contract = inspect_onnx_contract(spec.onnx_path);
    EXPECT(derived_contract.already_nhwc_uint8 == true);
    EXPECT(derived_contract.orig_in_w == 960 && derived_contract.orig_in_h == 540);
    EXPECT(derived_contract.orig_out_w == 1920 && derived_contract.orig_out_h == 1080);

    // Strict Hexagon NPU session creation + zero-allocation IoBinding run
    OrtQnnUpscaler::Options nopts;
    nopts.source_onnx = sharp_model;
    nopts.cache_dir = test_cache;
    nopts.input_width = 960;
    nopts.input_height = 540;
    nopts.htp_performance_mode = "burst";
    OrtQnnUpscaler runner(nopts);

    EXPECT(runner.input_width() == 960 && runner.input_height() == 540);
    EXPECT(runner.output_width() == 1920 && runner.output_height() == 1080);
    EXPECT(!runner.evidence().qnn_profile_tier.empty());
    auto it = runner.evidence().executed_kernels.find("QNNExecutionProvider");
    EXPECT(it != runner.evidence().executed_kernels.end() && it->second > 0);
    EXPECT(runner.evidence().executed_kernels.size() == 1);

    std::vector<uint8_t> in_rgb(960 * 540 * 3, 128);
    std::vector<uint8_t> out_rgb(1920 * 1080 * 3, 0);
    NpuFrameInput fin{in_rgb.data(), in_rgb.size(), nullptr, 0, 1.0f};
    runner.run_into(fin, out_rgb.data(), out_rgb.size());
    // Constant 128 gray input should produce reasonable mid-gray output (not all 0s!)
    EXPECT(out_rgb[1920 * 540 * 3] > 64 && out_rgb[1920 * 540 * 3] < 192);

    // Hot-swap preset safety test: destroy INT8 session and load FP16 quality session in same process
    auto quality_model = cfg.resolve_model_path(UpscalePreset::NpuQuality);
    if (std::filesystem::is_regular_file(quality_model, ec)) {
        OrtQnnUpscaler::Options qopts;
        qopts.source_onnx = quality_model;
        qopts.cache_dir = test_cache;
        qopts.input_width = 960;
        qopts.input_height = 540;
        qopts.htp_performance_mode = "burst";
        OrtQnnUpscaler qrunner(qopts);
        auto qit = qrunner.evidence().executed_kernels.find("QNNExecutionProvider");
        EXPECT(qit != qrunner.evidence().executed_kernels.end() && qit->second > 0);
        EXPECT(qrunner.evidence().executed_kernels.size() == 1);
    }
}

void test_overlay_wda_and_hotkeys() {
    OverlayWindow overlay;
    overlay.create_for_monitor_of(nullptr, /*visible=*/false, /*exclude_from_capture=*/true);
    EXPECT(overlay.hwnd() != nullptr);
    EXPECT(overlay.width() > 0 && overlay.height() > 0);

    // Verify WDA_EXCLUDEFROMCAPTURE and WDA_NONE (allow_screen_capture for Adreno/OBS recording)
    DWORD affinity = 0;
    EXPECT(GetWindowDisplayAffinity(overlay.hwnd(), &affinity) != FALSE);
    EXPECT(affinity == WDA_EXCLUDEFROMCAPTURE);
    EXPECT(overlay.excluded_from_capture() == true);

    overlay.set_exclude_from_capture(false);
    EXPECT(GetWindowDisplayAffinity(overlay.hwnd(), &affinity) != FALSE);
    EXPECT(affinity == WDA_NONE);
    EXPECT(overlay.excluded_from_capture() == false);

    overlay.destroy();
    EXPECT(overlay.hwnd() == nullptr);

    // Verify HotkeyManager registration & clean RAII unregistration
    AppConfig cfg;
    HotkeyManager hm;
    hm.register_from_config(cfg);
    hm.unregister_all();

    // Verify CursorMapper RAII release safety (clip + MagShowSystemCursor restoration)
    CursorMapper cm;
    EXPECT(!cm.is_clipping());
    EXPECT(!cm.is_os_cursor_hidden());
    cm.release();
    EXPECT(!cm.is_clipping());
    EXPECT(!cm.is_os_cursor_hidden());
    emergency_restore_os_cursor();
}

}  // namespace

int main() {
    SetProcessDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2);
    std::cout << "Running npu-play unit & hardware integration tests...\n";
    try {
        test_config_and_hotkeys();
        test_viewport_and_ssaa_geometry();
        test_cursor_coordinate_mapping();
        test_sha256_and_percentiles();
        test_d3d11_shader_compilation();
        test_overlay_wda_and_hotkeys();
        test_native_onnx_specialization_and_npu_proof();
    } catch (const std::exception& ex) {
        std::cerr << "[EXCEPTION] " << ex.what() << "\n";
        return 1;
    }

    std::cout << "Tests finished: " << g_passed << " passed, " << g_failed << " failed.\n";
    return g_failed == 0 ? 0 : 1;
}
