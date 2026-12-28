#include "config.hpp"

#include <shlobj.h>

#include <algorithm>
#include <cctype>
#include <fstream>
#include <sstream>

namespace npu_play {

namespace {

std::string trim(const std::string& s) {
    auto b = s.find_first_not_of(" \t\r\n");
    if (b == std::string::npos) return {};
    auto e = s.find_last_not_of(" \t\r\n");
    return s.substr(b, e - b + 1);
}

std::string to_lower_ascii(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return s;
}

std::string strip_toml_comment(const std::string& line) {
    bool in_quotes = false;
    for (size_t i = 0; i < line.size(); ++i) {
        if (line[i] == '"' && (i == 0 || line[i - 1] != '\\')) {
            in_quotes = !in_quotes;
        } else if (line[i] == '#' && !in_quotes) {
            return line.substr(0, i);
        }
    }
    return line;
}

std::string unquote(const std::string& v) {
    std::string t = trim(v);
    if (t.size() >= 2 && t.front() == '"' && t.back() == '"') {
        return t.substr(1, t.size() - 2);
    }
    return t;
}

bool parse_bool(const std::string& v, bool fallback) {
    auto l = to_lower_ascii(unquote(v));
    if (l == "true" || l == "1" || l == "yes") return true;
    if (l == "false" || l == "0" || l == "no") return false;
    return fallback;
}

float parse_float(const std::string& v, float fallback) {
    try {
        return std::stof(unquote(v));
    } catch (...) {
        return fallback;
    }
}

int parse_int(const std::string& v, int fallback) {
    try {
        return std::stoi(unquote(v));
    } catch (...) {
        return fallback;
    }
}

std::filesystem::path get_local_appdata() {
    wchar_t* path = nullptr;
    if (SUCCEEDED(SHGetKnownFolderPath(FOLDERID_LocalAppData, 0, nullptr, &path)) && path) {
        std::filesystem::path p(path);
        CoTaskMemFree(path);
        return p;
    }
    wchar_t env[MAX_PATH * 2]{};
    DWORD n = GetEnvironmentVariableW(L"LOCALAPPDATA", env, static_cast<DWORD>(std::size(env)));
    if (n > 0 && n < std::size(env)) return std::filesystem::path(env);
    return std::filesystem::current_path();
}

std::filesystem::path get_pictures_dir() {
    wchar_t* path = nullptr;
    if (SUCCEEDED(SHGetKnownFolderPath(FOLDERID_Pictures, 0, nullptr, &path)) && path) {
        std::filesystem::path p(path);
        CoTaskMemFree(path);
        return p;
    }
    return std::filesystem::current_path();
}

GameProfile& find_or_add_profile(AppConfig& cfg, const std::string& name) {
    for (auto& p : cfg.profiles) {
        if (p.name == name) return p;
    }
    GameProfile gp{};
    gp.name = name;
    cfg.profiles.push_back(std::move(gp));
    return cfg.profiles.back();
}

}  // namespace

std::filesystem::path get_executable_dir() {
    wchar_t buf[MAX_PATH * 4]{};
    DWORD n = GetModuleFileNameW(nullptr, buf, static_cast<DWORD>(std::size(buf)));
    if (n > 0 && n < std::size(buf)) {
        return std::filesystem::path(buf).parent_path();
    }
    return std::filesystem::current_path();
}

const char* preset_name(UpscalePreset preset) noexcept {
    switch (preset) {
        case UpscalePreset::NpuSharp: return "npu-sharp";
        case UpscalePreset::NpuQuality: return "npu-quality";
        case UpscalePreset::NpuAnime: return "npu-anime";
        case UpscalePreset::GpuSgsr: return "gpu-sgsr";
        case UpscalePreset::GpuBicubic: return "gpu-bicubic";
        default: return "npu-sharp";
    }
}

const char* preset_display_label(UpscalePreset preset) noexcept {
    switch (preset) {
        case UpscalePreset::NpuSharp: return "NPU-Sharp (Fast INT8)";
        case UpscalePreset::NpuQuality: return "NPU-Quality (Deep INT8)";
        case UpscalePreset::NpuAnime: return "NPU-Anime (ESRGAN)";
        case UpscalePreset::GpuSgsr: return "GPU-SGSR v1";
        case UpscalePreset::GpuBicubic: return "GPU-Bicubic";
        default: return "NPU-Sharp (INT8)";
    }
}

bool preset_uses_npu(UpscalePreset preset) noexcept {
    return preset == UpscalePreset::NpuSharp || preset == UpscalePreset::NpuQuality ||
           preset == UpscalePreset::NpuAnime;
}

bool is_auto_preset_token(const std::string& name) {
    auto l = to_lower_ascii(trim(name));
    return l == "auto" || l == "npu-auto";
}

UpscalePreset parse_preset(const std::string& name, UpscalePreset fallback) {
    auto l = to_lower_ascii(trim(name));
    if (l == "npu-sharp" || l == "sharp" || l == "int8") return UpscalePreset::NpuSharp;
    if (l == "npu-quality" || l == "quality" || l == "fp16") return UpscalePreset::NpuQuality;
    if (l == "npu-anime" || l == "anime") return UpscalePreset::NpuAnime;
    if (l == "gpu-sgsr" || l == "sgsr") return UpscalePreset::GpuSgsr;
    if (l == "gpu-bicubic" || l == "bicubic") return UpscalePreset::GpuBicubic;
    return fallback;
}

UpscalePreset next_preset(UpscalePreset current) noexcept {
    uint32_t next = (static_cast<uint32_t>(current) + 1) %
                    static_cast<uint32_t>(UpscalePreset::Count);
    return static_cast<UpscalePreset>(next);
}

UpscalePreset choose_auto_preset(UINT client_w,
                                 UINT client_h,
                                 UINT refresh_hz,
                                 bool on_battery) noexcept {
    const uint64_t pixels = static_cast<uint64_t>(client_w) * static_cast<uint64_t>(client_h);
    // <= 720p (921,600 px): Deep 6-layer INT8 takes only 3.5-4.1 ms on Hexagon HTP -> >240 FPS ceiling!
    if (pixels <= 1280ull * 720ull) {
        return UpscalePreset::NpuQuality;
    }
    // 800p (1,024,000 px) on AC @ <=75 Hz: NPU-Quality (~4.6 ms) easily clears 60/75 Hz VBlank.
    if (pixels <= 1280ull * 800ull && !on_battery && refresh_hz <= 75) {
        return UpscalePreset::NpuQuality;
    }
    // >= 900p, high-refresh (>=90 Hz), or battery: Fast 3-layer INT8 (~4.2 ms at 900p!) maximizes smoothness & efficiency.
    return UpscalePreset::NpuSharp;
}

const char* hdr_mode_name(HdrMode mode) noexcept {
    switch (mode) {
        case HdrMode::Auto: return "auto";
        case HdrMode::Hdr10: return "hdr10";
        case HdrMode::ScRgb: return "scrgb";
        case HdrMode::Off: return "off";
        default: return "auto";
    }
}

HdrMode parse_hdr_mode(const std::string& name, HdrMode fallback) {
    auto l = to_lower_ascii(trim(name));
    if (l == "auto") return HdrMode::Auto;
    if (l == "hdr10" || l == "pq" || l == "pq10" || l == "hdr" || l == "on" || l == "true") {
        return HdrMode::Hdr10;
    }
    if (l == "scrgb" || l == "fp16") return HdrMode::ScRgb;
    if (l == "off" || l == "sdr" || l == "false" || l == "none") return HdrMode::Off;
    return fallback;
}

HdrMode next_hdr_mode(HdrMode current) noexcept {
    uint32_t next = (static_cast<uint32_t>(current) + 1) %
                    static_cast<uint32_t>(HdrMode::Count);
    return static_cast<HdrMode>(next);
}

const char* hud_mode_name(HudMode mode) noexcept {
    switch (mode) {
        case HudMode::Full: return "full";
        case HudMode::Compact: return "compact";
        case HudMode::Off: return "off";
        default: return "full";
    }
}

HudMode parse_hud_mode(const std::string& name, HudMode fallback) {
    auto l = to_lower_ascii(trim(name));
    if (l == "full" || l == "on" || l == "true") return HudMode::Full;
    if (l == "compact" || l == "mini" || l == "minimal") return HudMode::Compact;
    if (l == "off" || l == "false" || l == "none") return HudMode::Off;
    return fallback;
}

HudMode next_hud_mode(HudMode current) noexcept {
    uint32_t next = (static_cast<uint32_t>(current) + 1) %
                    static_cast<uint32_t>(HudMode::Count);
    return static_cast<HudMode>(next);
}

FitMode parse_fit_mode(const std::string& name, FitMode fallback) {
    auto l = to_lower_ascii(trim(name));
    if (l == "aspect") return FitMode::Aspect;
    if (l == "integer" || l == "int") return FitMode::Integer;
    if (l == "fill" || l == "stretch") return FitMode::Fill;
    return fallback;
}

bool parse_hotkey(const std::string& spec, HotkeyBinding& out) {
    std::string cleaned = trim(spec);
    if (cleaned.empty()) return false;

    UINT mods = 0;
    UINT vk = 0;
    std::stringstream ss(cleaned);
    std::string token;
    while (std::getline(ss, token, '+')) {
        std::string t = to_lower_ascii(trim(token));
        if (t == "ctrl" || t == "control") mods |= MOD_CONTROL;
        else if (t == "alt") mods |= MOD_ALT;
        else if (t == "shift") mods |= MOD_SHIFT;
        else if (t == "win" || t == "super") mods |= MOD_WIN;
        else if (t.size() == 1 && std::isalnum(static_cast<unsigned char>(t[0]))) {
            vk = static_cast<UINT>(std::toupper(static_cast<unsigned char>(t[0])));
        } else if (t == "up") vk = VK_UP;
        else if (t == "down") vk = VK_DOWN;
        else if (t == "left") vk = VK_LEFT;
        else if (t == "right") vk = VK_RIGHT;
        else if (t == "esc" || t == "escape") vk = VK_ESCAPE;
        else if (t == "space") vk = VK_SPACE;
        else if (t == "prtsc" || t == "printscreen") vk = VK_SNAPSHOT;
        else if (t.size() >= 2 && t[0] == 'f') {
            try {
                int fn = std::stoi(t.substr(1));
                if (fn >= 1 && fn <= 24) vk = static_cast<UINT>(VK_F1 + (fn - 1));
            } catch (...) {
                return false;
            }
        } else {
            return false;
        }
    }
    if (vk == 0) return false;
    out.modifiers = mods;
    out.vk = vk;
    out.spec = cleaned;
    return true;
}

const GameProfile* match_game_profile(const AppConfig& cfg,
                                      const std::string& exe_name,
                                      const std::string& window_title) {
    std::string low_exe = to_lower_ascii(trim(exe_name));
    std::string low_title = to_lower_ascii(trim(window_title));
    if (low_exe.empty() && low_title.empty()) return nullptr;

    for (const auto& p : cfg.profiles) {
        if (p.match.empty()) continue;
        std::stringstream ss(p.match);
        std::string pat;
        while (std::getline(ss, pat, ',')) {
            std::string lp = to_lower_ascii(trim(pat));
            if (lp.empty()) continue;
            if (!low_exe.empty() && (low_exe == lp || low_exe.find(lp) != std::string::npos)) {
                return &p;
            }
            if (!low_title.empty() && low_title.find(lp) != std::string::npos) {
                return &p;
            }
        }
    }
    return nullptr;
}

std::filesystem::path AppConfig::resolve_model_dir() const {
    std::error_code ec;
    if (!model_dir.empty() && std::filesystem::is_directory(model_dir, ec)) {
        return model_dir;
    }
    wchar_t env[MAX_PATH * 4]{};
    DWORD n = GetEnvironmentVariableW(L"NPU_PLAY_MODEL_DIR", env, static_cast<DWORD>(std::size(env)));
    if (n > 0 && n < std::size(env)) {
        std::filesystem::path p(env);
        if (std::filesystem::is_directory(p, ec)) return p;
    }
    std::filesystem::path candidates[] = {
        std::filesystem::current_path() / "models",
        get_executable_dir() / "models",
        get_local_appdata() / "npu-sr" / "models",
        get_local_appdata() / "npu-play" / "models",
    };
    for (const auto& c : candidates) {
        if (std::filesystem::is_directory(c, ec)) return c;
    }
    return get_local_appdata() / "npu-sr" / "models";
}

std::filesystem::path AppConfig::resolve_cache_dir() const {
    if (!cache_dir.empty()) return cache_dir;
    wchar_t env[MAX_PATH * 4]{};
    DWORD n = GetEnvironmentVariableW(L"NPU_PLAY_CACHE_DIR", env, static_cast<DWORD>(std::size(env)));
    if (n > 0 && n < std::size(env)) {
        return std::filesystem::path(env);
    }
    return get_local_appdata() / "npu-play" / "cache";
}

std::filesystem::path AppConfig::resolve_screenshot_dir() const {
    if (!screenshot_dir.empty()) return screenshot_dir;
    return get_pictures_dir() / "npu-play";
}

std::filesystem::path AppConfig::resolve_model_path(UpscalePreset preset) const {
    std::string fname;
    switch (preset) {
        case UpscalePreset::NpuSharp: fname = model_npu_sharp; break;
        case UpscalePreset::NpuQuality: fname = model_npu_quality; break;
        case UpscalePreset::NpuAnime: fname = model_npu_anime; break;
        default: return {};
    }
    std::filesystem::path p(fname);
    std::error_code ec;
    if (p.is_absolute() && std::filesystem::is_regular_file(p, ec)) return p;

    std::filesystem::path dirs[] = {
        resolve_model_dir(),
        get_local_appdata() / "npu-sr" / "models",
        std::filesystem::current_path() / "models",
        get_executable_dir() / "models",
    };
    for (const auto& d : dirs) {
        if (d.empty()) continue;
        auto candidate = d / p;
        if (std::filesystem::is_regular_file(candidate, ec)) return candidate;
    }
    return resolve_model_dir() / p;
}

AppConfig load_config(const std::filesystem::path& path) {
    AppConfig cfg;
    std::ifstream ifs(path);
    if (!ifs.is_open()) return cfg;

    std::string section;
    std::string line;
    while (std::getline(ifs, line)) {
        std::string clean = trim(strip_toml_comment(line));
        if (clean.empty()) continue;
        if (clean.front() == '[' && clean.back() == ']') {
            section = to_lower_ascii(trim(clean.substr(1, clean.size() - 2)));
            continue;
        }
        auto eq = clean.find('=');
        if (eq == std::string::npos) continue;
        std::string key = to_lower_ascii(trim(clean.substr(0, eq)));
        std::string val = trim(clean.substr(eq + 1));

        if (section == "general" || section.empty()) {
            if (key == "default_preset") {
                std::string uq = unquote(val);
                if (is_auto_preset_token(uq)) {
                    cfg.auto_preset = true;
                } else {
                    cfg.auto_preset = false;
                    cfg.default_preset = parse_preset(uq, cfg.default_preset);
                }
            } else if (key == "htp_performance_mode") {
                cfg.htp_performance_mode = unquote(val);
            } else if (key == "hdr_mode") {
                cfg.hdr_mode = parse_hdr_mode(unquote(val), cfg.hdr_mode);
            } else if (key == "vblank_paced") {
                cfg.vblank_paced = parse_bool(val, cfg.vblank_paced);
            } else if (key == "allow_tearing") {
                cfg.allow_tearing = parse_bool(val, cfg.allow_tearing);
            } else if (key == "allow_screen_capture") {
                cfg.allow_screen_capture = parse_bool(val, cfg.allow_screen_capture);
            } else if (key == "auto_rescale_on_return") {
                cfg.auto_rescale_on_return = parse_bool(val, cfg.auto_rescale_on_return);
            } else if (key == "tray_enabled") {
                cfg.tray_enabled = parse_bool(val, cfg.tray_enabled);
            } else if (key == "cursor_idle_hide_sec") {
                cfg.cursor_idle_hide_sec =
                    std::clamp(parse_float(val, cfg.cursor_idle_hide_sec), 0.0f, 30.0f);
            } else if (key == "show_hud") {
                cfg.show_hud = parse_bool(val, cfg.show_hud);
                if (!cfg.show_hud) cfg.hud_mode = HudMode::Off;
            } else if (key == "hud_mode") {
                cfg.hud_mode = parse_hud_mode(unquote(val), cfg.hud_mode);
                cfg.show_hud = (cfg.hud_mode != HudMode::Off);
            } else if (key == "model_dir" && !unquote(val).empty()) {
                cfg.model_dir = unquote(val);
            } else if (key == "cache_dir" && !unquote(val).empty()) {
                cfg.cache_dir = unquote(val);
            } else if (key == "screenshot_dir" && !unquote(val).empty()) {
                cfg.screenshot_dir = unquote(val);
            }
        } else if (section == "visual") {
            if (key == "rcas_sharpness") {
                cfg.rcas_sharpness = std::clamp(parse_float(val, cfg.rcas_sharpness), 0.0f, 1.0f);
            } else if (key == "temporal_enabled") {
                cfg.temporal_enabled = parse_bool(val, cfg.temporal_enabled);
            } else if (key == "temporal_strength") {
                cfg.temporal_strength = std::clamp(parse_float(val, cfg.temporal_strength), 0.0f, 0.90f);
            } else if (key == "temporal_motion_threshold") {
                cfg.temporal_motion_threshold =
                    std::clamp(parse_float(val, cfg.temporal_motion_threshold), 0.005f, 0.25f);
            } else if (key == "split_compare") {
                cfg.split_compare = parse_bool(val, cfg.split_compare);
            } else if (key == "split_position") {
                cfg.split_position = std::clamp(parse_float(val, cfg.split_position), 0.05f, 0.95f);
            } else if (key == "split_reference") {
                cfg.split_reference = parse_preset(unquote(val), UpscalePreset::GpuBicubic);
            } else if (key == "dither_enabled") {
                cfg.dither_enabled = parse_bool(val, cfg.dither_enabled);
            } else if (key == "fit_mode") {
                cfg.fit_mode = parse_fit_mode(unquote(val), cfg.fit_mode);
            }
        } else if (section == "models") {
            if (key == "npu_sharp") cfg.model_npu_sharp = unquote(val);
            else if (key == "npu_sharp_balanced") cfg.model_npu_sharp_balanced = unquote(val);
            else if (key == "npu_quality") cfg.model_npu_quality = unquote(val);
            else if (key == "npu_anime") cfg.model_npu_anime = unquote(val);
        } else if (section == "hotkeys") {
            if (key == "toggle_scale") parse_hotkey(unquote(val), cfg.hk_toggle_scale);
            else if (key == "cycle_preset") parse_hotkey(unquote(val), cfg.hk_cycle_preset);
            else if (key == "toggle_temporal") parse_hotkey(unquote(val), cfg.hk_toggle_temporal);
            else if (key == "toggle_compare") parse_hotkey(unquote(val), cfg.hk_toggle_compare);
            else if (key == "rcas_up") parse_hotkey(unquote(val), cfg.hk_rcas_up);
            else if (key == "rcas_down") parse_hotkey(unquote(val), cfg.hk_rcas_down);
            else if (key == "toggle_hud") parse_hotkey(unquote(val), cfg.hk_toggle_hud);
            else if (key == "split_left") parse_hotkey(unquote(val), cfg.hk_split_left);
            else if (key == "split_right") parse_hotkey(unquote(val), cfg.hk_split_right);
            else if (key == "toggle_hdr") parse_hotkey(unquote(val), cfg.hk_toggle_hdr);
            else if (key == "screenshot") parse_hotkey(unquote(val), cfg.hk_screenshot);
        } else if (section.rfind("profile.", 0) == 0 && section.size() > 8) {
            std::string pname = trim(section.substr(8));
            if (pname.empty()) continue;
            auto& gp = find_or_add_profile(cfg, pname);
            if (key == "match") {
                gp.match = unquote(val);
            } else if (key == "preset") {
                std::string uq = unquote(val);
                if (is_auto_preset_token(uq)) {
                    gp.preset_auto = true;
                    gp.preset.reset();
                } else {
                    gp.preset_auto = false;
                    gp.preset = parse_preset(uq, UpscalePreset::NpuSharp);
                }
            } else if (key == "hdr_mode") {
                gp.hdr_mode = parse_hdr_mode(unquote(val), HdrMode::Auto);
            } else if (key == "fit_mode") {
                gp.fit_mode = parse_fit_mode(unquote(val), FitMode::Aspect);
            } else if (key == "rcas_sharpness") {
                gp.rcas_sharpness = std::clamp(parse_float(val, 0.35f), 0.0f, 1.0f);
            } else if (key == "temporal_enabled") {
                gp.temporal_enabled = parse_bool(val, false);
            } else if (key == "auto_scale") {
                gp.auto_scale = parse_bool(val, false);
            } else if (key == "auto_scale_delay_ms") {
                gp.auto_scale_delay_ms = std::clamp(parse_int(val, 1200), 100, 10000);
            }
        }
    }
    return cfg;
}

std::filesystem::path find_default_config_path() {
    std::error_code ec;
    auto cwd_cfg = std::filesystem::current_path() / "config.toml";
    if (std::filesystem::is_regular_file(cwd_cfg, ec)) return cwd_cfg;
    auto exe_cfg = get_executable_dir() / "config.toml";
    if (std::filesystem::is_regular_file(exe_cfg, ec)) return exe_cfg;
    return cwd_cfg;
}

}  // namespace npu_play
