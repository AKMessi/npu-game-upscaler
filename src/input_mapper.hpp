#pragma once

#include "config.hpp"
#include "d3d_pipeline.hpp"

#include <windows.h>

#include <chrono>
#include <cstdint>
#include <functional>

namespace npu_play {

enum class HotkeyAction : int {
    ToggleScale = 1,
    CyclePreset = 2,
    ToggleTemporal = 3,
    ToggleCompare = 4,
    RcasUp = 5,
    RcasDown = 6,
    ToggleHud = 7,
    SplitLeft = 8,
    SplitRight = 9,
    EmergencyStop = 10,
    ToggleHdr = 11,
    Screenshot = 12,
};

struct CursorPoint {
    double x = 0.0;
    double y = 0.0;
};

// Pure affine cursor coordinate mapping between scaled overlay viewport rect and game client rect.
CursorPoint map_display_to_client(double disp_x,
                                  double disp_y,
                                  const ViewportRect& vp,
                                  const RECT& client_screen_rect);

CursorPoint map_client_to_display(double client_x,
                                  double client_y,
                                  const ViewportRect& vp,
                                  const RECT& client_screen_rect);

// Signal/SEH-safe restoration of Windows OS system cursor visibility (MagShowSystemCursor(TRUE)).
void emergency_restore_os_cursor() noexcept;

// Safe, RAII-guarded single-cursor mapper for windowed-to-fullscreen gaming:
//   - Respects 3D FPS Raw Input / hidden cursor / game-owned ClipCursor (never fights camera look!)
//   - When game shows an OS cursor inside a smaller client rect, confines pointer to client rect,
//     hides the duplicate Windows hardware cursor via crash-safe Magnification.dll MagShowSystemCursor,
//     auto-hides after idle_hide_sec of no movement (for games like Mad Max that leave CURSOR_SHOWING
//     enabled during 3D gameplay!), and returns exact display-space coordinates for the 0-cost HLSL cursor.
//   - Unconditionally restores ClipCursor(nullptr) & OS cursor on stop, Alt-Tab, focus loss, or crash.
class CursorMapper {
public:
    CursorMapper() = default;
    ~CursorMapper();

    CursorMapper(const CursorMapper&) = delete;
    CursorMapper& operator=(const CursorMapper&) = delete;

    // Updates cursor mapping state for the current frame; returns true if single shader cursor should draw.
    bool update(HWND game_hwnd,
                const ViewportRect& vp_rect,
                const RECT& monitor_rect,
                float idle_hide_sec,
                float& out_display_cursor_x,
                float& out_display_cursor_y);

    // Immediately releases cursor clipping & restores OS hardware cursor (safe to call redundantly).
    void release() noexcept;

    bool is_clipping() const noexcept { return we_clipped_; }
    bool is_os_cursor_hidden() const noexcept { return os_cursor_hidden_; }

private:
    bool set_os_cursor_hidden(bool hide) noexcept;

    bool we_clipped_ = false;
    bool os_cursor_hidden_ = false;
    bool has_last_pos_ = false;
    POINT last_cursor_pos_{0, 0};
    std::chrono::steady_clock::time_point last_move_time_{};
    RECT last_client_rect_{};
};

// Global Win32 Hotkey manager (RegisterHotKey / UnregisterHotKey with RAII cleanup).
class HotkeyManager {
public:
    HotkeyManager() = default;
    ~HotkeyManager();

    HotkeyManager(const HotkeyManager&) = delete;
    HotkeyManager& operator=(const HotkeyManager&) = delete;

    void register_from_config(const AppConfig& cfg);
    void unregister_all() noexcept;

    // Polls pending WM_HOTKEY messages and invokes callback for each triggered action.
    void poll(const std::function<void(HotkeyAction)>& on_action);

private:
    bool register_one(HotkeyAction action, const HotkeyBinding& binding);
    bool registered_[16]{};
};

}  // namespace npu_play
