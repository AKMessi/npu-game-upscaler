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
    // Check ./models, <exe>/models, and proven %LOCALAPPDATA%\npu-sr\models catalog.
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
            if (key == "default_preset") cfg.default_preset = parse_preset(unquote(val), cfg.default_preset);
            else if (key == "htp_performance_mode") cfg.htp_performance_mode = unquote(val);
            else if (key == "vblank_paced") cfg.vblank_paced = parse_bool(val, cfg.vblank_paced);
            else if (key == "allow_tearing") cfg.allow_tearing = parse_bool(val, cfg.allow_tearing);
            else if (key == "allow_screen_capture") {
                cfg.allow_screen_capture = parse_bool(val, cfg.allow_screen_capture);
            } else if (key == "cursor_idle_hide_sec") {
                cfg.cursor_idle_hide_sec =
                    std::clamp(parse_float(val, cfg.cursor_idle_hide_sec), 0.0f, 30.0f);
            } else if (key == "show_hud") cfg.show_hud = parse_bool(val, cfg.show_hud);
            else if (key == "model_dir" && !unquote(val).empty()) cfg.model_dir = unquote(val);
            else if (key == "cache_dir" && !unquote(val).empty()) cfg.cache_dir = unquote(val);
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
