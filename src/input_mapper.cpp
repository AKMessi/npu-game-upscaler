#include "input_mapper.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>

namespace npu_play {

namespace {

using ShowSysCursorFn = BOOL(WINAPI*)(BOOL);

std::atomic<ShowSysCursorFn> g_show_sys_cursor{nullptr};
std::atomic<bool> g_os_cursor_hidden_global{false};

bool ensure_show_sys_cursor_loaded() noexcept {
    if (g_show_sys_cursor.load(std::memory_order_acquire) != nullptr) return true;
    HMODULE u32 = GetModuleHandleW(L"user32.dll");
    if (!u32) return false;
    auto fn = reinterpret_cast<ShowSysCursorFn>(GetProcAddress(u32, "ShowSystemCursor"));
    if (!fn) return false;
    g_show_sys_cursor.store(fn, std::memory_order_release);
    return true;
}

}  // namespace

void emergency_restore_os_cursor() noexcept {
    if (g_os_cursor_hidden_global.exchange(false, std::memory_order_acq_rel)) {
        if (auto fn = g_show_sys_cursor.load(std::memory_order_acquire)) {
            fn(TRUE);
        }
    }
}

CursorPoint map_display_to_client(double disp_x,
                                  double disp_y,
                                  const ViewportRect& vp,
                                  const RECT& client_screen_rect) {
    double vp_w = (std::max)(1.0, static_cast<double>(vp.width));
    double vp_h = (std::max)(1.0, static_cast<double>(vp.height));
    double cl_w = (std::max)(1.0, static_cast<double>(client_screen_rect.right - client_screen_rect.left));
    double cl_h = (std::max)(1.0, static_cast<double>(client_screen_rect.bottom - client_screen_rect.top));

    double u = std::clamp((disp_x - vp.left) / vp_w, 0.0, 1.0);
    double v = std::clamp((disp_y - vp.top) / vp_h, 0.0, 1.0);

    CursorPoint pt;
    pt.x = static_cast<double>(client_screen_rect.left) + u * cl_w;
    pt.y = static_cast<double>(client_screen_rect.top) + v * cl_h;
    return pt;
}

CursorPoint map_client_to_display(double client_x,
                                  double client_y,
                                  const ViewportRect& vp,
                                  const RECT& client_screen_rect) {
    double cl_w = (std::max)(1.0, static_cast<double>(client_screen_rect.right - client_screen_rect.left));
    double cl_h = (std::max)(1.0, static_cast<double>(client_screen_rect.bottom - client_screen_rect.top));

    double u = std::clamp((client_x - client_screen_rect.left) / cl_w, 0.0, 1.0);
    double v = std::clamp((client_y - client_screen_rect.top) / cl_h, 0.0, 1.0);

    CursorPoint pt;
    pt.x = static_cast<double>(vp.left) + u * static_cast<double>(vp.width);
    pt.y = static_cast<double>(vp.top) + v * static_cast<double>(vp.height);
    return pt;
}

bool CursorMapper::set_os_cursor_hidden(bool hide) noexcept {
    if (hide == os_cursor_hidden_) return true;
    // Direct user32!ShowSystemCursor (same kernel syscall Magpie uses):
    // zero Magnification.dll COM/STA overhead, auto-restored by win32k even on crash/kill!
    if (!ensure_show_sys_cursor_loaded()) return false;
    auto fn = g_show_sys_cursor.load(std::memory_order_acquire);
    if (!fn) return false;
    if (!fn(hide ? FALSE : TRUE)) return false;
    os_cursor_hidden_ = hide;
    g_os_cursor_hidden_global.store(hide, std::memory_order_release);
    return true;
}

bool CursorMapper::update(HWND game_hwnd,
                          const ViewportRect& vp_rect,
                          const RECT& monitor_rect,
                          float idle_hide_sec,
                          float& out_display_cursor_x,
                          float& out_display_cursor_y) {
    if (!game_hwnd || !IsWindow(game_hwnd) || GetForegroundWindow() != game_hwnd) {
        release();
        return false;
    }

    RECT client_rc{};
    if (!GetClientRect(game_hwnd, &client_rc)) {
        release();
        return false;
    }
    POINT tl{client_rc.left, client_rc.top};
    POINT br{client_rc.right, client_rc.bottom};
    ClientToScreen(game_hwnd, &tl);
    ClientToScreen(game_hwnd, &br);
    RECT screen_client{tl.x, tl.y, br.x, br.y};

    LONG cl_w = screen_client.right - screen_client.left;
    LONG cl_h = screen_client.bottom - screen_client.top;
    if (cl_w <= 0 || cl_h <= 0) {
        release();
        return false;
    }

    // Check if the game is already 1:1 with the scaled viewport (e.g. borderless fullscreen).
    double vp_screen_left = static_cast<double>(monitor_rect.left) + vp_rect.left;
    double vp_screen_top = static_cast<double>(monitor_rect.top) + vp_rect.top;
    bool is_identity =
        std::abs(static_cast<double>(screen_client.left) - vp_screen_left) <= 2.0 &&
        std::abs(static_cast<double>(screen_client.top) - vp_screen_top) <= 2.0 &&
        std::abs(static_cast<double>(cl_w) - vp_rect.width) <= 2.0 &&
        std::abs(static_cast<double>(cl_h) - vp_rect.height) <= 2.0;
    if (is_identity) {
        release();
        return false;
    }

    // Respect 3D FPS camera look & Raw Input:
    // If the game explicitly hid the OS cursor (CURSOR_SHOWING == 0) or tightly locked it (<16px clip box),
    // step completely aside and NEVER fight the game's ClipCursor or raw mouse deltas!
    CURSORINFO ci{};
    ci.cbSize = sizeof(ci);
    if (!GetCursorInfo(&ci) || (ci.flags & CURSOR_SHOWING) == 0) {
        if (we_clipped_ || os_cursor_hidden_) release();
        return false;
    }

    RECT current_clip{};
    if (!we_clipped_ && GetClipCursor(&current_clip)) {
        LONG clip_w = current_clip.right - current_clip.left;
        LONG clip_h = current_clip.bottom - current_clip.top;
        if (clip_w <= 16 && clip_h <= 16) {
            if (os_cursor_hidden_) set_os_cursor_hidden(false);
            return false;
        }
    }

    // 2D menu / windowed visible-cursor mode:
    // 1. Confine OS pointer to the game's real client rect so hover/click never escapes to desktop.
    if (!we_clipped_ || std::memcmp(&last_client_rect_, &screen_client, sizeof(RECT)) != 0) {
        POINT cur{};
        if (GetCursorPos(&cur)) {
            if (cur.x < screen_client.left || cur.x >= screen_client.right ||
                cur.y < screen_client.top || cur.y >= screen_client.bottom) {
                ViewportRect screen_vp{static_cast<float>(vp_screen_left),
                                       static_cast<float>(vp_screen_top), vp_rect.width,
                                       vp_rect.height};
                auto mapped = map_display_to_client(cur.x, cur.y, screen_vp, screen_client);
                SetCursorPos(static_cast<int>(std::round(mapped.x)),
                             static_cast<int>(std::round(mapped.y)));
            }
        }
        if (ClipCursor(&screen_client)) {
            we_clipped_ = true;
            last_client_rect_ = screen_client;
        }
    }

    // 2. Hide duplicate OS hardware cursor via crash-safe Windows Magnification API.
    //    CRITICAL: If hiding fails for any reason, NEVER draw a second virtual cursor!
    if (!set_os_cursor_hidden(true)) {
        return false;
    }

    POINT cur{};
    if (!GetCursorPos(&cur)) return false;

    auto now = std::chrono::steady_clock::now();
    if (!has_last_pos_ || std::abs(cur.x - last_cursor_pos_.x) >= 2 ||
        std::abs(cur.y - last_cursor_pos_.y) >= 2) {
        last_cursor_pos_ = cur;
        last_move_time_ = now;
        has_last_pos_ = true;
    }

    // 3. Auto-hide when idle (handles games like Mad Max that leave CURSOR_SHOWING=1 during 3D gameplay!)
    if (idle_hide_sec > 0.0f) {
        double idle_s = std::chrono::duration<double>(now - last_move_time_).count();
        if (idle_s >= static_cast<double>(idle_hide_sec)) {
            return false;
        }
    }

    auto disp = map_client_to_display(cur.x, cur.y, vp_rect, screen_client);
    out_display_cursor_x = static_cast<float>(disp.x);
    out_display_cursor_y = static_cast<float>(disp.y);
    return true;
}

void CursorMapper::release() noexcept {
    if (we_clipped_) {
        ClipCursor(nullptr);
        we_clipped_ = false;
    }
    if (os_cursor_hidden_) {
        set_os_cursor_hidden(false);
    }
    has_last_pos_ = false;
}

CursorMapper::~CursorMapper() { release(); }

bool HotkeyManager::register_one(HotkeyAction action, const HotkeyBinding& binding) {
    int id = static_cast<int>(action);
    if (binding.vk == 0 || id <= 0 || id >= 16) return false;
    // MOD_NOREPEAT prevents key-repeat spam on toggle hotkeys (except RCAS / Split slide!).
    UINT flags = binding.modifiers;
    if (action != HotkeyAction::RcasUp && action != HotkeyAction::RcasDown &&
        action != HotkeyAction::SplitLeft && action != HotkeyAction::SplitRight) {
        flags |= MOD_NOREPEAT;
    }
    if (RegisterHotKey(nullptr, id, flags, binding.vk)) {
        registered_[id] = true;
        return true;
    }
    return false;
}

void HotkeyManager::register_from_config(const AppConfig& cfg) {
    unregister_all();
    register_one(HotkeyAction::ToggleScale, cfg.hk_toggle_scale);
    register_one(HotkeyAction::CyclePreset, cfg.hk_cycle_preset);
    register_one(HotkeyAction::ToggleTemporal, cfg.hk_toggle_temporal);
    register_one(HotkeyAction::ToggleCompare, cfg.hk_toggle_compare);
    register_one(HotkeyAction::RcasUp, cfg.hk_rcas_up);
    register_one(HotkeyAction::RcasDown, cfg.hk_rcas_down);
    register_one(HotkeyAction::ToggleHud, cfg.hk_toggle_hud);
    register_one(HotkeyAction::SplitLeft, cfg.hk_split_left);
    register_one(HotkeyAction::SplitRight, cfg.hk_split_right);
    register_one(HotkeyAction::ToggleHdr, cfg.hk_toggle_hdr);
    register_one(HotkeyAction::Screenshot, cfg.hk_screenshot);
    HotkeyBinding esc_emergency{MOD_CONTROL | MOD_ALT, VK_ESCAPE, "Ctrl+Alt+Esc"};
    register_one(HotkeyAction::EmergencyStop, esc_emergency);
}

void HotkeyManager::unregister_all() noexcept {
    for (int id = 1; id < 16; ++id) {
        if (registered_[id]) {
            UnregisterHotKey(nullptr, id);
            registered_[id] = false;
        }
    }
}

void HotkeyManager::poll(const std::function<void(HotkeyAction)>& on_action) {
    // Unified thread message pump: drains ALL thread messages (including overlay & DWM messages)
    // AND handles WM_HOTKEY in one pass so hotkeys are never swallowed and the UI queue never stalls!
    MSG msg{};
    while (PeekMessageW(&msg, nullptr, 0, 0, PM_REMOVE)) {
        if (msg.message == WM_HOTKEY) {
            int id = static_cast<int>(msg.wParam);
            if (id >= 1 && id <= 12 && on_action) {
                on_action(static_cast<HotkeyAction>(id));
            }
            continue;
        }
        TranslateMessage(&msg);
        DispatchMessageW(&msg);
    }
}

HotkeyManager::~HotkeyManager() { unregister_all(); }

}  // namespace npu_play
