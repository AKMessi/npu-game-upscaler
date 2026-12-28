#pragma once

#include "config.hpp"

#include <windows.h>

#include <filesystem>
#include <functional>
#include <string>

namespace npu_play {

struct TrayStateSnapshot {
    UpscalePreset preset = UpscalePreset::NpuSharp;
    HdrMode hdr_mode = HdrMode::Auto;
    HudMode hud_mode = HudMode::Full;
    bool temporal_enabled = false;
    bool auto_rescale_on_return = true;
    bool scaling_active = false;
    std::string active_status_line;
};

struct TrayCallbacks {
    std::function<TrayStateSnapshot()> get_state;
    std::function<void(UpscalePreset)> set_preset;
    std::function<void(HdrMode)> set_hdr_mode;
    std::function<void(HudMode)> set_hud_mode;
    std::function<void()> toggle_temporal;
    std::function<void()> toggle_auto_rescale;
    std::function<void()> open_config;
    std::function<void()> open_screenshots;
    std::function<void()> exit_app;
};

// Lightweight zero-overhead Win32 System Tray icon + right-click quick-control menu.
// Runs on the existing main thread message loop (zero extra threads, zero GPU/CPU cost during gaming!).
class TrayIcon {
public:
    TrayIcon() = default;
    ~TrayIcon();

    TrayIcon(const TrayIcon&) = delete;
    TrayIcon& operator=(const TrayIcon&) = delete;

    bool create(TrayCallbacks callbacks);
    void update_tooltip(const std::string& status_text);
    void destroy() noexcept;

private:
    static LRESULT CALLBACK wnd_proc(HWND hwnd, UINT msg, WPARAM wp, LPARAM lp);
    void show_context_menu();

    HWND hwnd_ = nullptr;
    HICON icon_ = nullptr;
    bool added_ = false;
    TrayCallbacks cb_{};
};

}  // namespace npu_play
