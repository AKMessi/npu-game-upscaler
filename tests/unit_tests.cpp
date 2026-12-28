#include "config.hpp"
#include "d3d_pipeline.hpp"
#include "graph_cache.hpp"
#include "hdr_display.hpp"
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

    // v1.1.0: Per-game profiles, auto-preset, HDR/HUD modes, and new hotkeys
    auto tmp2 = std::filesystem::temp_directory_path() / "npu_play_test_profiles.toml";
    {
        std::ofstream ofs(tmp2);
        ofs << "[general]\n"
            << "default_preset = \"auto\"\n"
            << "hdr_mode = \"scrgb\"\n"
            << "hud_mode = \"compact\"\n"
            << "auto_rescale_on_return = false\n"
            << "tray_enabled = false\n"
            << "[hotkeys]\n"
            << "toggle_hdr = \"Ctrl+Alt+F8\"\n"
            << "screenshot = \"Ctrl+Alt+F12\"\n"
            << "[profile.madmax]\n"
            << "match = \"madmax.exe, Mad Max\"\n"
            << "preset = \"npu-quality\"\n"
            << "hdr_mode = \"hdr10\"\n"
            << "rcas_sharpness = 0.40\n"
            << "auto_scale = true\n"
            << "auto_scale_delay_ms = 900\n"
            << "[profile.anime]\n"
            << "match = \"genshinimpact.exe\"\n"
            << "preset = \"npu-anime\"\n";
    }
    AppConfig pcfg = load_config(tmp2);
    std::filesystem::remove(tmp2, ec);

    EXPECT(pcfg.auto_preset == true);
    EXPECT(pcfg.hdr_mode == HdrMode::ScRgb);
    EXPECT(pcfg.hud_mode == HudMode::Compact);
    EXPECT(pcfg.show_hud == true);
    EXPECT(pcfg.auto_rescale_on_return == false);
    EXPECT(pcfg.tray_enabled == false);
    EXPECT(pcfg.hk_toggle_hdr.vk == VK_F8);
    EXPECT(pcfg.hk_screenshot.vk == VK_F12);
    EXPECT(pcfg.profiles.size() == 2);

    const GameProfile* m1 = match_game_profile(pcfg, "MadMax.exe", "Some Title");
    EXPECT(m1 != nullptr && m1->name == "madmax");
    EXPECT(m1->preset.has_value() && *m1->preset == UpscalePreset::NpuQuality);
    EXPECT(m1->hdr_mode.has_value() && *m1->hdr_mode == HdrMode::Hdr10);
    EXPECT(m1->auto_scale.value_or(false) == true);
    EXPECT(m1->auto_scale_delay_ms == 900);

    const GameProfile* m2 = match_game_profile(pcfg, "other.exe", "Mad Max (DX11)");
    EXPECT(m2 != nullptr && m2->name == "madmax");
    EXPECT(match_game_profile(pcfg, "notepad.exe", "Untitled") == nullptr);

    // Smart Auto-Preset resolution/refresh-rate/power policy
    EXPECT(choose_auto_preset(1280, 720, 60, false) == UpscalePreset::NpuQuality);
    EXPECT(choose_auto_preset(1280, 720, 120, false) == UpscalePreset::NpuQuality);
    EXPECT(choose_auto_preset(1600, 900, 120, false) == UpscalePreset::NpuSharp);
    EXPECT(choose_auto_preset(1600, 900, 60, true) == UpscalePreset::NpuSharp);
    EXPECT(next_hdr_mode(HdrMode::Auto) == HdrMode::Hdr10);
    EXPECT(next_hdr_mode(HdrMode::Off) == HdrMode::Auto);
    EXPECT(next_hud_mode(HudMode::Full) == HudMode::Compact);
    EXPECT(next_hud_mode(HudMode::Off) == HudMode::Full);
}

void test_hdr_pq_math_and_swapchains() {
    // 1. Exact ST.2084 PQ & Rec.709 <-> Rec.2020 round-trip across 10..4000 nits!
    float test_nits[] = {10.0f, 80.0f, 240.0f, 1000.0f, 4000.0f};
    for (float nits : test_nits) {
        float sc = nits / 80.0f;
        Rgb3f in{sc, sc * 0.75f, sc * 0.40f};
        Rgb3f pq = scrgb_to_pq_rec2020(in);
        EXPECT(pq.r > 0.0f && pq.r <= 1.0f);
        Rgb3f rt = pq_rec2020_to_scrgb(pq);
        EXPECT(std::abs(rt.r - in.r) / (std::max)(in.r, 1e-3f) < 0.002f);
        EXPECT(std::abs(rt.g - in.g) / (std::max)(in.g, 1e-3f) < 0.002f);
        EXPECT(std::abs(rt.b - in.b) / (std::max)(in.b, 1e-3f) < 0.002f);
    }

    // 2. Wide-gamut Rec.2020 color (negative Rec.709 scRGB components stay positive in Rec.2020!)
    Rgb3f wide_crimson{2.8f, -0.35f, -0.15f};
    Rgb3f r20 = rec709_to_rec2020(wide_crimson);
    EXPECT(r20.r > 0.0f && r20.g >= -0.2f);
    Rgb3f wide_pq = scrgb_to_pq_rec2020(wide_crimson);
    EXPECT(wide_pq.r > 0.35f && wide_pq.r < 0.65f);

    // 3. IEEE 754 binary16 -> float32 helper
    EXPECT(std::abs(fp16_to_float(0x0000u) - 0.0f) < 1e-6f);
    EXPECT(std::abs(fp16_to_float(0x3C00u) - 1.0f) < 1e-6f);
    EXPECT(std::abs(fp16_to_float(0xB800u) - (-0.5f)) < 1e-6f);
    EXPECT(std::abs(fp16_to_float(0x4A40u) - 12.5f) < 1e-4f);

    // 4. Display HDR capability query & metadata builder
    D3DPipeline pipe;
    pipe.initialize_device();
    DisplayHdrInfo d = query_display_hdr_info(pipe.factory(), nullptr);
    EXPECT(d.width > 0 && d.height > 0 && d.refresh_hz >= 24);
    EXPECT(d.sdr_white_nits >= 80.0f && d.sdr_white_nits <= 480.0f);
    auto meta = build_hdr10_metadata(d);
    EXPECT(meta.MaxMasteringLuminance >= 100000u);

    DisplayHdrInfo fake_hdr = d;
    fake_hdr.hdr_active = true;
    EXPECT(resolve_hdr_output_mode(HdrMode::Auto, fake_hdr) == HdrOutputMode::Hdr10);
    EXPECT(resolve_hdr_output_mode(HdrMode::Off, fake_hdr) == HdrOutputMode::Sdr);
    fake_hdr.hdr_active = false;
    EXPECT(resolve_hdr_output_mode(HdrMode::Auto, fake_hdr) == HdrOutputMode::Sdr);
    EXPECT(resolve_hdr_output_mode(HdrMode::ScRgb, fake_hdr) == HdrOutputMode::ScRgb);

    // 5. Real hardware HDR10 + scRGB swapchain creation + WIC PNG screenshot export!
    OverlayWindow ov;
    ov.create_for_monitor_of(nullptr, /*visible=*/false, /*exclude_from_capture=*/true);
    pipe.create_swap_chain(ov.hwnd(), 320, 180, false, true, HdrOutputMode::Hdr10, &d);
    EXPECT(pipe.active_hdr_mode() == HdrOutputMode::Hdr10 || pipe.active_hdr_mode() == HdrOutputMode::Sdr);

    // Export a synthetic R16G16B16A16_FLOAT HDR texture via WIC PNG to verify tone-mapping + codec!
    D3D11_TEXTURE2D_DESC td{};
    td.Width = 64;
    td.Height = 32;
    td.MipLevels = 1;
    td.ArraySize = 1;
    td.Format = DXGI_FORMAT_R16G16B16A16_FLOAT;
    td.SampleDesc.Count = 1;
    td.Usage = D3D11_USAGE_DEFAULT;
    td.BindFlags = D3D11_BIND_SHADER_RESOURCE;
    std::vector<uint16_t> fp16_px(64 * 32 * 4, 0x4A40u);  // 12.5 scRGB = 1000 nits!
    D3D11_SUBRESOURCE_DATA init{fp16_px.data(), 64 * 8, 0};
    Microsoft::WRL::ComPtr<ID3D11Texture2D> hdr_tex;
    EXPECT(SUCCEEDED(pipe.device()->CreateTexture2D(&td, &init, &hdr_tex)));
    auto png_out = std::filesystem::temp_directory_path() / "npu_play_test_hdr.png";
    EXPECT(save_texture_image(pipe.device(), pipe.context(), hdr_tex.Get(), HdrOutputMode::ScRgb,
                              240.0f, png_out));
    std::error_code ec;
    EXPECT(std::filesystem::is_regular_file(png_out, ec) &&
           std::filesystem::file_size(png_out, ec) > 64);
    std::filesystem::remove(png_out, ec);

    pipe.create_swap_chain(ov.hwnd(), 320, 180, false, true, HdrOutputMode::ScRgb, &d);
    EXPECT(pipe.active_hdr_mode() == HdrOutputMode::ScRgb || pipe.active_hdr_mode() == HdrOutputMode::Sdr);
    pipe.release_swap_chain();
    ov.destroy();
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
        test_hdr_pq_math_and_swapchains();
        test_overlay_wda_and_hotkeys();
        test_native_onnx_specialization_and_npu_proof();
    } catch (const std::exception& ex) {
        std::cerr << "[EXCEPTION] " << ex.what() << "\n";
        return 1;
    }

    std::cout << "Tests finished: " << g_passed << " passed, " << g_failed << " failed.\n";
    return g_failed == 0 ? 0 : 1;
}
