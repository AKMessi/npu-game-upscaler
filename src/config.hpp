#pragma once

#include <windows.h>

#include <cstdint>
#include <filesystem>
#include <string>

namespace npu_play {

enum class UpscalePreset : uint32_t {
    NpuSharp = 0,    // AIMET QAT INT8 RGB 2x (QuickSRNet-Small/Medium INT8) + RCAS
    NpuQuality = 1,  // FP16 RGB 2x (QuickSRNet-Medium FP16) + RCAS
    NpuAnime = 2,    // Compact Anime SR (realesr-animevideov3-x4) + RCAS
    GpuSgsr = 3,     // Pure HLSL Qualcomm SGSR v1 12-tap edge-directed + RCAS
    GpuBicubic = 4,  // Pure HLSL 16-tap Catmull-Rom Bicubic baseline
    Count = 5
};

enum class FitMode : uint32_t {
    Aspect = 0,   // Preserve aspect ratio with clean black pillarbox/letterbox
    Integer = 1,  // Nearest integer scale centered
    Fill = 2      // Stretch to fill display
};

struct HotkeyBinding {
    UINT modifiers = MOD_CONTROL | MOD_ALT;
    UINT vk = 0;
    std::string spec;
};

struct AppConfig {
    UpscalePreset default_preset = UpscalePreset::NpuSharp;
    std::string htp_performance_mode = "burst";
    bool vblank_paced = true;
    bool allow_tearing = true;
    bool allow_screen_capture = true;
    float cursor_idle_hide_sec = 1.5f;
    bool show_hud = true;
    std::filesystem::path model_dir;
    std::filesystem::path cache_dir;

    // Visual quality defaults
    float rcas_sharpness = 0.35f;
    bool temporal_enabled = false;
    float temporal_strength = 0.70f;
    float temporal_motion_threshold = 0.035f;
    bool split_compare = false;
    float split_position = 0.50f;
    UpscalePreset split_reference = UpscalePreset::GpuBicubic;
    bool dither_enabled = true;
    FitMode fit_mode = FitMode::Aspect;

    // Model filenames
    std::string model_npu_sharp = "quicksrnet-small-rgb-x2-int8.onnx";
    std::string model_npu_sharp_balanced = "quicksrnet-medium-rgb-x2-int8.onnx";
    std::string model_npu_quality = "quicksrnet-medium-rgb-x2-int8.onnx";
    std::string model_npu_anime = "realesr-animevideov3-x4.onnx";

    // Global hotkeys
    HotkeyBinding hk_toggle_scale{MOD_CONTROL | MOD_ALT, 'S', "Ctrl+Alt+S"};
    HotkeyBinding hk_cycle_preset{MOD_CONTROL | MOD_ALT, 'M', "Ctrl+Alt+M"};
    HotkeyBinding hk_toggle_temporal{MOD_CONTROL | MOD_ALT, 'T', "Ctrl+Alt+T"};
    HotkeyBinding hk_toggle_compare{MOD_CONTROL | MOD_ALT, 'C', "Ctrl+Alt+C"};
    HotkeyBinding hk_rcas_up{MOD_CONTROL | MOD_ALT, VK_UP, "Ctrl+Alt+Up"};
    HotkeyBinding hk_rcas_down{MOD_CONTROL | MOD_ALT, VK_DOWN, "Ctrl+Alt+Down"};
    HotkeyBinding hk_toggle_hud{MOD_CONTROL | MOD_ALT, 'H', "Ctrl+Alt+H"};
    HotkeyBinding hk_split_left{MOD_CONTROL | MOD_ALT, VK_LEFT, "Ctrl+Alt+Left"};
    HotkeyBinding hk_split_right{MOD_CONTROL | MOD_ALT, VK_RIGHT, "Ctrl+Alt+Right"};

    std::filesystem::path resolve_model_path(UpscalePreset preset) const;
    std::filesystem::path resolve_cache_dir() const;
    std::filesystem::path resolve_model_dir() const;
};

const char* preset_name(UpscalePreset preset) noexcept;
const char* preset_display_label(UpscalePreset preset) noexcept;
bool preset_uses_npu(UpscalePreset preset) noexcept;
UpscalePreset parse_preset(const std::string& name, UpscalePreset fallback = UpscalePreset::NpuSharp);
UpscalePreset next_preset(UpscalePreset current) noexcept;

FitMode parse_fit_mode(const std::string& name, FitMode fallback = FitMode::Aspect);
bool parse_hotkey(const std::string& spec, HotkeyBinding& out);

AppConfig load_config(const std::filesystem::path& path);
std::filesystem::path find_default_config_path();
std::filesystem::path get_executable_dir();

}  // namespace npu_play
