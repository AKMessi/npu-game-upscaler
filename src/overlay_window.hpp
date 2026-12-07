#pragma once

#include <windows.h>

#include <atomic>
#include <functional>

namespace npu_play {

// Crash-proof borderless fullscreen overlay window:
//   - WS_POPUP | WS_EX_TOPMOST | WS_EX_NOACTIVATE | WS_EX_TRANSPARENT | WS_EX_TOOLWINDOW
//   - SetWindowDisplayAffinity(WDA_EXCLUDEFROMCAPTURE) prevents WGC feedback loops
//   - WM_NCHITTEST -> HTTRANSPARENT keeps full Independent Flip + ALLOW_TEARING
//   - RAII + global Ctrl-C / SEH safety hooks guarantee cleanup on crash/exit
class OverlayWindow {
public:
    OverlayWindow() = default;
    ~OverlayWindow();

    OverlayWindow(const OverlayWindow&) = delete;
    OverlayWindow& operator=(const OverlayWindow&) = delete;

    // Creates overlay covering the exact monitor containing target_hwnd (or primary monitor if null).
    // Set exclude_from_capture = false (WDA_NONE) so screen recorders (Adreno Recorder, OBS, Game Bar)
    // record the fullscreen upscaled output; safe with per-window WGC CreateForWindow().
    void create_for_monitor_of(HWND target_hwnd,
                               bool visible = true,
                               bool exclude_from_capture = true);
    void show() noexcept;
    void hide() noexcept;
    void set_exclude_from_capture(bool exclude);
    void destroy() noexcept;

    HWND hwnd() const noexcept { return hwnd_; }
    bool excluded_from_capture() const noexcept { return excluded_from_capture_; }
    RECT monitor_rect() const noexcept { return monitor_rect_; }
    UINT width() const noexcept { return static_cast<UINT>(monitor_rect_.right - monitor_rect_.left); }
    UINT height() const noexcept { return static_cast<UINT>(monitor_rect_.bottom - monitor_rect_.top); }
    UINT native_width() const noexcept { return native_w_; }
    UINT native_height() const noexcept { return native_h_; }
    bool display_mode_downscaled() const noexcept {
        return native_w_ > width() || native_h_ > height();
    }

    void pump_messages() noexcept;

    // Installs global Ctrl-C / console-close / unhandled-exception safety handlers
    // that unconditionally restore ClipCursor(nullptr) and destroy any active overlay.
    static void install_crash_safety_handlers();
    static bool emergency_exit_requested() noexcept;
    static void request_emergency_exit() noexcept;

private:
    static LRESULT CALLBACK wnd_proc(HWND hwnd, UINT msg, WPARAM wp, LPARAM lp);

    HWND hwnd_ = nullptr;
    bool excluded_from_capture_ = true;
    RECT monitor_rect_{0, 0, 1920, 1080};
    UINT native_w_ = 0;
    UINT native_h_ = 0;
};

}  // namespace npu_play
