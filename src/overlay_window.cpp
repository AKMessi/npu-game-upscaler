#include "overlay_window.hpp"

#include "input_mapper.hpp"

#include <atomic>
#include <stdexcept>
#include <string>

namespace npu_play {

namespace {

std::atomic<HWND> g_active_overlay{nullptr};
std::atomic<bool> g_emergency_exit{false};
std::atomic<bool> g_handlers_installed{false};

void emergency_cleanup_now() noexcept {
    g_emergency_exit.store(true, std::memory_order_release);
    ClipCursor(nullptr);
    emergency_restore_os_cursor();
    HWND h = g_active_overlay.exchange(nullptr, std::memory_order_acq_rel);
    if (h && IsWindow(h)) {
        ShowWindow(h, SW_HIDE);
        PostMessageW(h, WM_CLOSE, 0, 0);
    }
}

BOOL WINAPI console_ctrl_handler(DWORD ctrl_type) {
    switch (ctrl_type) {
        case CTRL_C_EVENT:
        case CTRL_BREAK_EVENT:
        case CTRL_CLOSE_EVENT:
        case CTRL_LOGOFF_EVENT:
        case CTRL_SHUTDOWN_EVENT:
            emergency_cleanup_now();
            return TRUE;
        default:
            return FALSE;
    }
}

LONG WINAPI seh_unhandled_filter(EXCEPTION_POINTERS*) {
    emergency_cleanup_now();
    return EXCEPTION_CONTINUE_SEARCH;
}

constexpr const wchar_t* kOverlayClassName = L"NpuPlayOverlayWindowClass";

}  // namespace

void OverlayWindow::install_crash_safety_handlers() {
    bool expected = false;
    if (g_handlers_installed.compare_exchange_strong(expected, true)) {
        SetConsoleCtrlHandler(console_ctrl_handler, TRUE);
        SetUnhandledExceptionFilter(seh_unhandled_filter);
    }
}

bool OverlayWindow::emergency_exit_requested() noexcept {
    return g_emergency_exit.load(std::memory_order_acquire);
}

void OverlayWindow::request_emergency_exit() noexcept {
    g_emergency_exit.store(true, std::memory_order_release);
}

LRESULT CALLBACK OverlayWindow::wnd_proc(HWND hwnd, UINT msg, WPARAM wp, LPARAM lp) {
    switch (msg) {
        case WM_NCHITTEST:
            // Pure click-through without WS_EX_LAYERED so DXGI Flip-Discard + ALLOW_TEARING stays active.
            return HTTRANSPARENT;
        case WM_MOUSEACTIVATE:
            return MA_NOACTIVATE;
        case WM_ERASEBKGND:
            return 1;
        case WM_DESTROY:
            if (g_active_overlay.load(std::memory_order_acquire) == hwnd) {
                g_active_overlay.store(nullptr, std::memory_order_release);
            }
            return 0;
        default:
            return DefWindowProcW(hwnd, msg, wp, lp);
    }
}

void OverlayWindow::create_for_monitor_of(HWND target_hwnd,
                                          bool visible,
                                          bool exclude_from_capture) {
    destroy();
    install_crash_safety_handlers();

    HMONITOR mon = target_hwnd ? MonitorFromWindow(target_hwnd, MONITOR_DEFAULTTONEAREST)
                               : MonitorFromPoint(POINT{0, 0}, MONITOR_DEFAULTTOPRIMARY);
    MONITORINFOEXW mi{};
    mi.cbSize = sizeof(mi);
    if (!GetMonitorInfoW(mon, &mi)) {
        monitor_rect_ = {0, 0, GetSystemMetrics(SM_CXSCREEN), GetSystemMetrics(SM_CYSCREEN)};
        native_w_ = width();
        native_h_ = height();
    } else {
        monitor_rect_ = mi.rcMonitor;
        native_w_ = width();
        native_h_ = height();
        DEVMODEW reg_dm{};
        reg_dm.dmSize = sizeof(reg_dm);
        if (EnumDisplaySettingsW(mi.szDevice, ENUM_REGISTRY_SETTINGS, &reg_dm) &&
            reg_dm.dmPelsWidth > 0 && reg_dm.dmPelsHeight > 0) {
            native_w_ = reg_dm.dmPelsWidth;
            native_h_ = reg_dm.dmPelsHeight;
        }
    }

    WNDCLASSEXW wc{};
    wc.cbSize = sizeof(wc);
    wc.style = CS_HREDRAW | CS_VREDRAW;
    wc.lpfnWndProc = &OverlayWindow::wnd_proc;
    wc.hInstance = GetModuleHandleW(nullptr);
    wc.hCursor = LoadCursorW(nullptr, IDC_ARROW);
    wc.lpszClassName = kOverlayClassName;
    RegisterClassExW(&wc);

    // WS_EX_LAYERED | WS_EX_TRANSPARENT guarantees 100% kernel-level cross-process click-through
    // so mouse hovers/clicks NEVER hit the overlay window (preventing "not responding" ghosting!).
    DWORD ex_style = WS_EX_TOPMOST | WS_EX_NOACTIVATE | WS_EX_LAYERED | WS_EX_TRANSPARENT |
                     WS_EX_TOOLWINDOW;
    DWORD style = WS_POPUP;

    int w = monitor_rect_.right - monitor_rect_.left;
    int h = monitor_rect_.bottom - monitor_rect_.top;

    hwnd_ = CreateWindowExW(ex_style, kOverlayClassName, L"npu-play overlay", style,
                            monitor_rect_.left, monitor_rect_.top, w, h, nullptr, nullptr,
                            GetModuleHandleW(nullptr), nullptr);
    if (!hwnd_) {
        throw std::runtime_error("CreateWindowExW failed for overlay window (Win32 error " +
                                 std::to_string(GetLastError()) + ")");
    }
    SetLayeredWindowAttributes(hwnd_, 0, 255, LWA_ALPHA);

    set_exclude_from_capture(exclude_from_capture);

    g_active_overlay.store(hwnd_, std::memory_order_release);

    if (visible) {
        show();
    }
}

void OverlayWindow::show() noexcept {
    if (!hwnd_) return;
    int w = monitor_rect_.right - monitor_rect_.left;
    int h = monitor_rect_.bottom - monitor_rect_.top;
    ShowWindow(hwnd_, SW_SHOWNOACTIVATE);
    SetWindowPos(hwnd_, HWND_TOPMOST, monitor_rect_.left, monitor_rect_.top, w, h,
                 SWP_NOACTIVATE | SWP_SHOWWINDOW);
}

void OverlayWindow::hide() noexcept {
    if (!hwnd_) return;
    ShowWindow(hwnd_, SW_HIDE);
}

void OverlayWindow::set_exclude_from_capture(bool exclude) {
    if (!hwnd_) return;
    DWORD affinity = exclude ? WDA_EXCLUDEFROMCAPTURE : WDA_NONE;
    if (!SetWindowDisplayAffinity(hwnd_, affinity)) {
        DWORD err = GetLastError();
        if (exclude) {
            destroy();
            throw std::runtime_error(
                "SetWindowDisplayAffinity(WDA_EXCLUDEFROMCAPTURE) failed (Win32 error " +
                std::to_string(err) + ")");
        }
        return;
    }
    excluded_from_capture_ = exclude;
}

void OverlayWindow::destroy() noexcept {
    if (hwnd_) {
        if (g_active_overlay.load(std::memory_order_acquire) == hwnd_) {
            g_active_overlay.store(nullptr, std::memory_order_release);
        }
        DestroyWindow(hwnd_);
        hwnd_ = nullptr;
    }
}

void OverlayWindow::pump_messages() noexcept {
    MSG msg{};
    while (PeekMessageW(&msg, nullptr, 0, 0, PM_REMOVE)) {
        TranslateMessage(&msg);
        DispatchMessageW(&msg);
    }
}

OverlayWindow::~OverlayWindow() { destroy(); }

}  // namespace npu_play
