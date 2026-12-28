#pragma once

#include <windows.h>

#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <vector>

namespace npu_play {

enum class UpscalePreset : uint32_t {
    NpuSharp = 0,    // AIMET QAT INT8 RGB 2x (QuickSRNet-Small INT8) + RCAS
    NpuQuality = 1,  // Deep 6-layer AIMET QAT INT8 RGB 2x (QuickSRNet-Medium INT8) + RCAS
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

enum class HdrMode : uint32_t {
    Auto = 0,   // Auto-enable HDR10 pipeline when monitor has Windows HDR active; SDR otherwise
    Hdr10 = 1,  // Force FP16 WGC -> PQ ST.2084 NPU -> R10G10B10A2_UNORM HDR10 (G2084_NONE_P2020)
    ScRgb = 2,  // Force FP16 WGC -> PQ ST.2084 NPU -> R16G16B16A16_FLOAT scRGB (G10_NONE_P709)
    Off = 3,    // Force SDR B8G8R8A8_UNORM pipeline even on HDR displays
    Count = 4
};

enum class HudMode : uint32_t {
    Full = 0,
    Compact = 1,
    Off = 2,
    Count = 3
};

struct HotkeyBinding {
    UINT modifiers = MOD_CONTROL | MOD_ALT;
    UINT vk = 0;
    std::string spec;
};

struct GameProfile {
    std::string name;
    std::string match;  // Comma-separated exe names (e.g. "madmax.exe") or window title substrings
    bool preset_auto = false;
    std::optional<UpscalePreset> preset;
    std::optional<HdrMode> hdr_mode;
    std::optional<FitMode> fit_mode;
    std::optional<float> rcas_sharpness;
    std::optional<bool> temporal_enabled;
    std::optional<bool> auto_scale;
    int auto_scale_delay_ms = 1200;
};

struct AppConfig {
    UpscalePreset default_preset = UpscalePreset::NpuSharp;
    bool auto_preset = false;  // True when default_preset = "auto" (resolution + refresh-rate smart pick)
    std::string htp_performance_mode = "burst";
    HdrMode hdr_mode = HdrMode::Auto;
    bool vblank_paced = true;
    bool allow_tearing = true;
    bool allow_screen_capture = true;
    bool auto_rescale_on_return = true;  // Auto-reattach when returning from Alt-Tab to a scaled game
    bool tray_enabled = true;            // Lightweight Win32 System Tray icon in live daemon mode
    float cursor_idle_hide_sec = 1.5f;
    bool show_hud = true;
    HudMode hud_mode = HudMode::Full;
    std::filesystem::path model_dir;
    std::filesystem::path cache_dir;
    std::filesystem::path screenshot_dir;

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
    HotkeyBinding hk_toggle_hdr{MOD_CONTROL | MOD_ALT, 'D', "Ctrl+Alt+D"};
    HotkeyBinding hk_screenshot{MOD_CONTROL | MOD_ALT, 'P', "Ctrl+Alt+P"};

    // Per-game profiles parsed from [profile.<name>] sections in config.toml
    std::vector<GameProfile> profiles;

    std::filesystem::path resolve_model_path(UpscalePreset preset) const;
    std::filesystem::path resolve_cache_dir() const;
    std::filesystem::path resolve_model_dir() const;
    std::filesystem::path resolve_screenshot_dir() const;
};

const char* preset_name(UpscalePreset preset) noexcept;
const char* preset_display_label(UpscalePreset preset) noexcept;
bool preset_uses_npu(UpscalePreset preset) noexcept;
UpscalePreset parse_preset(const std::string& name, UpscalePreset fallback = UpscalePreset::NpuSharp);
bool is_auto_preset_token(const std::string& name);
UpscalePreset next_preset(UpscalePreset current) noexcept;

// Smart resolution + refresh-rate + power-aware preset picker for `preset = "auto"`:
//   - <=720p (or <=800p @ <=65 Hz on AC): NpuQuality (Deep 6-layer INT8, ~3.5-4.1ms NPU!)
//   - >720p on high-refresh (>=90 Hz) or Battery: NpuSharp (Fast 3-layer INT8, <=4.2ms NPU!)
UpscalePreset choose_auto_preset(UINT client_w,
                                 UINT client_h,
                                 UINT refresh_hz,
                                 bool on_battery) noexcept;

const char* hdr_mode_name(HdrMode mode) noexcept;
HdrMode parse_hdr_mode(const std::string& name, HdrMode fallback = HdrMode::Auto);
HdrMode next_hdr_mode(HdrMode current) noexcept;

const char* hud_mode_name(HudMode mode) noexcept;
HudMode parse_hud_mode(const std::string& name, HudMode fallback = HudMode::Full);
HudMode next_hud_mode(HudMode current) noexcept;

FitMode parse_fit_mode(const std::string& name, FitMode fallback = FitMode::Aspect);
bool parse_hotkey(const std::string& spec, HotkeyBinding& out);

// Finds the first matching [profile.<name>] for a target window's exe filename and title.
const GameProfile* match_game_profile(const AppConfig& cfg,
                                      const std::string& exe_name,
                                      const std::string& window_title);

AppConfig load_config(const std::filesystem::path& path);
std::filesystem::path find_default_config_path();
std::filesystem::path get_executable_dir();

}  // namespace npu_play
