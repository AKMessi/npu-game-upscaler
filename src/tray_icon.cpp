#include "tray_icon.hpp"

#include <shellapi.h>

#include <algorithm>
#include <cstdio>

namespace npu_play {

namespace {

constexpr UINT kWmTrayCallback = WM_APP + 42;
constexpr UINT kTrayIconId = 1001;
constexpr const wchar_t* kTrayClassName = L"NpuPlayTrayMessageWindow";

enum MenuCmd : UINT {
    kCmdPresetBase = 2000,   // + UpscalePreset
    kCmdHdrBase = 2100,      // + HdrMode
    kCmdHudBase = 2200,      // + HudMode
    kCmdToggleTemporal = 2300,
    kCmdToggleAutoRescale = 2301,
    kCmdOpenConfig = 2400,
    kCmdOpenScreenshots = 2401,
    kCmdExit = 2999,
};

std::wstring utf8_to_wide(const std::string& s) {
    if (s.empty()) return {};
    int needed = MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), nullptr, 0);
    if (needed <= 0) return {};
    std::wstring out(static_cast<size_t>(needed), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), out.data(), needed);
    return out;
}

// Synthesizes a clean 16x16 teal Hexagon-inspired icon directly in memory (zero .ico/.rc file needed!).
HICON create_programmatic_icon() {
    constexpr int kW = 16;
    constexpr int kH = 16;
    BITMAPV5HEADER bi{};
    bi.bV5Size = sizeof(bi);
    bi.bV5Width = kW;
    bi.bV5Height = -kH;
    bi.bV5Planes = 1;
    bi.bV5BitCount = 32;
    bi.bV5Compression = BI_BITFIELDS;
    bi.bV5RedMask = 0x00FF0000;
    bi.bV5GreenMask = 0x0000FF00;
    bi.bV5BlueMask = 0x000000FF;
    bi.bV5AlphaMask = 0xFF000000;

    void* bits = nullptr;
    HDC hdc = GetDC(nullptr);
    HBITMAP color_bmp = CreateDIBSection(hdc, reinterpret_cast<BITMAPINFO*>(&bi), DIB_RGB_COLORS,
                                         &bits, nullptr, 0);
    ReleaseDC(nullptr, hdc);
    if (!color_bmp || !bits) {
        if (color_bmp) DeleteObject(color_bmp);
        return LoadIconW(nullptr, IDI_APPLICATION);
    }

    auto* px = static_cast<uint32_t*>(bits);
    for (int y = 0; y < kH; ++y) {
        for (int x = 0; x < kW; ++x) {
            float fx = (static_cast<float>(x) - 7.5f) / 7.5f;
            float fy = (static_cast<float>(y) - 7.5f) / 7.5f;
            float ax = std::abs(fx);
            float ay = std::abs(fy);
            // Hexagon SDF
            float hex = (std::max)(ay, ax * 0.866025f + ay * 0.5f);
            uint32_t col = 0x00000000u;
            if (hex <= 0.94f) {
                if (hex >= 0.72f) {
                    col = 0xFF14E8C0u;  // Bright teal Hexagon border
                } else {
                    col = 0xFF0C1824u;  // Deep dark core
                }
            }
            // Crisp center "N" spark
            if (x >= 5 && x <= 10 && y >= 5 && y <= 10) {
                if (x == 5 || x == 10 || (x - 5 == y - 5)) {
                    col = 0xFF18F2CCu;
                }
            }
            px[y * kW + x] = col;
        }
    }

    HBITMAP mask_bmp = CreateBitmap(kW, kH, 1, 1, nullptr);
    ICONINFO ii{};
    ii.fIcon = TRUE;
    ii.hbmMask = mask_bmp;
    ii.hbmColor = color_bmp;
    HICON icon = CreateIconIndirect(&ii);
    DeleteObject(color_bmp);
    if (mask_bmp) DeleteObject(mask_bmp);
    return icon ? icon : LoadIconW(nullptr, IDI_APPLICATION);
}

}  // namespace

LRESULT CALLBACK TrayIcon::wnd_proc(HWND hwnd, UINT msg, WPARAM wp, LPARAM lp) {
    auto* self = reinterpret_cast<TrayIcon*>(GetWindowLongPtrW(hwnd, GWLP_USERDATA));
    if (msg == WM_NCCREATE) {
        auto* cs = reinterpret_cast<CREATESTRUCTW*>(lp);
        SetWindowLongPtrW(hwnd, GWLP_USERDATA, reinterpret_cast<LONG_PTR>(cs->lpCreateParams));
        return TRUE;
    }
    if (self && msg == kWmTrayCallback) {
        if (lp == WM_RBUTTONUP || lp == WM_CONTEXTMENU || lp == WM_LBUTTONUP) {
            self->show_context_menu();
            return 0;
        }
    }
    return DefWindowProcW(hwnd, msg, wp, lp);
}

bool TrayIcon::create(TrayCallbacks callbacks) {
    destroy();
    cb_ = std::move(callbacks);

    WNDCLASSEXW wc{};
    wc.cbSize = sizeof(wc);
    wc.lpfnWndProc = &TrayIcon::wnd_proc;
    wc.hInstance = GetModuleHandleW(nullptr);
    wc.lpszClassName = kTrayClassName;
    RegisterClassExW(&wc);

    hwnd_ = CreateWindowExW(0, kTrayClassName, L"npu-play tray", 0, 0, 0, 0, 0, HWND_MESSAGE,
                            nullptr, GetModuleHandleW(nullptr), this);
    if (!hwnd_) return false;

    icon_ = create_programmatic_icon();

    NOTIFYICONDATAW nid{};
    nid.cbSize = sizeof(nid);
    nid.hWnd = hwnd_;
    nid.uID = kTrayIconId;
    nid.uFlags = NIF_MESSAGE | NIF_ICON | NIF_TIP;
    nid.uCallbackMessage = kWmTrayCallback;
    nid.hIcon = icon_;
    wcsncpy_s(nid.szTip, L"npu-play — Hexagon NPU Game Upscaler (Ctrl+Alt+S)", _TRUNCATE);

    if (!Shell_NotifyIconW(NIM_ADD, &nid)) {
        destroy();
        return false;
    }
    added_ = true;
    return true;
}

void TrayIcon::update_tooltip(const std::string& status_text) {
    if (!added_ || !hwnd_) return;
    NOTIFYICONDATAW nid{};
    nid.cbSize = sizeof(nid);
    nid.hWnd = hwnd_;
    nid.uID = kTrayIconId;
    nid.uFlags = NIF_TIP;
    std::wstring tip = utf8_to_wide(status_text);
    wcsncpy_s(nid.szTip, tip.c_str(), _TRUNCATE);
    Shell_NotifyIconW(NIM_MODIFY, &nid);
}

void TrayIcon::show_context_menu() {
    if (!hwnd_) return;
    TrayStateSnapshot st = cb_.get_state ? cb_.get_state() : TrayStateSnapshot{};

    HMENU menu = CreatePopupMenu();
    if (!menu) return;

    std::wstring header = utf8_to_wide(
        st.active_status_line.empty() ? "npu-play — Ready (Ctrl+Alt+S)" : st.active_status_line);
    AppendMenuW(menu, MF_STRING | MF_DISABLED | MF_GRAYED, 0, header.c_str());
    AppendMenuW(menu, MF_SEPARATOR, 0, nullptr);

    HMENU preset_menu = CreatePopupMenu();
    for (uint32_t i = 0; i < static_cast<uint32_t>(UpscalePreset::Count); ++i) {
        auto p = static_cast<UpscalePreset>(i);
        UINT flags = MF_STRING | (st.preset == p ? MF_CHECKED : 0u);
        AppendMenuW(preset_menu, flags, kCmdPresetBase + i,
                    utf8_to_wide(preset_display_label(p)).c_str());
    }
    AppendMenuW(menu, MF_POPUP, reinterpret_cast<UINT_PTR>(preset_menu), L"Upscaler Preset");

    HMENU hdr_menu = CreatePopupMenu();
    const wchar_t* hdr_labels[4] = {
        L"Auto (Follow Windows HDR)",
        L"HDR10 (10-bit PQ Rec.2020)",
        L"HDR scRGB (FP16 Linear)",
        L"SDR Off (BGRA8)",
    };
    for (uint32_t i = 0; i < static_cast<uint32_t>(HdrMode::Count); ++i) {
        auto hm = static_cast<HdrMode>(i);
        UINT flags = MF_STRING | (st.hdr_mode == hm ? MF_CHECKED : 0u);
        AppendMenuW(hdr_menu, flags, kCmdHdrBase + i, hdr_labels[i]);
    }
    AppendMenuW(menu, MF_POPUP, reinterpret_cast<UINT_PTR>(hdr_menu), L"HDR Pipeline");

    HMENU hud_menu = CreatePopupMenu();
    const wchar_t* hud_labels[3] = {L"Full Telemetry", L"Compact Pill", L"Hidden"};
    for (uint32_t i = 0; i < static_cast<uint32_t>(HudMode::Count); ++i) {
        auto hm = static_cast<HudMode>(i);
        UINT flags = MF_STRING | (st.hud_mode == hm ? MF_CHECKED : 0u);
        AppendMenuW(hud_menu, flags, kCmdHudBase + i, hud_labels[i]);
    }
    AppendMenuW(menu, MF_POPUP, reinterpret_cast<UINT_PTR>(hud_menu), L"Telemetry HUD");

    AppendMenuW(menu, MF_STRING | (st.temporal_enabled ? MF_CHECKED : 0u), kCmdToggleTemporal,
                L"Anti-Shimmer Temporal (Ctrl+Alt+T)");
    AppendMenuW(menu, MF_STRING | (st.auto_rescale_on_return ? MF_CHECKED : 0u),
                kCmdToggleAutoRescale, L"Auto-Rescale on Alt-Tab Return");

    AppendMenuW(menu, MF_SEPARATOR, 0, nullptr);
    AppendMenuW(menu, MF_STRING, kCmdOpenConfig, L"Edit config.toml...");
    AppendMenuW(menu, MF_STRING, kCmdOpenScreenshots, L"Open Screenshots Folder");
    AppendMenuW(menu, MF_SEPARATOR, 0, nullptr);
    AppendMenuW(menu, MF_STRING, kCmdExit, L"Exit npu-play");

    POINT pt{};
    GetCursorPos(&pt);
    SetForegroundWindow(hwnd_);
    UINT cmd = static_cast<UINT>(
        TrackPopupMenu(menu, TPM_RIGHTBUTTON | TPM_RETURNCMD | TPM_NONOTIFY, pt.x, pt.y, 0, hwnd_,
                       nullptr));
    PostMessageW(hwnd_, WM_NULL, 0, 0);
    DestroyMenu(menu);

    if (cmd >= kCmdPresetBase && cmd < kCmdPresetBase + static_cast<UINT>(UpscalePreset::Count)) {
        if (cb_.set_preset) cb_.set_preset(static_cast<UpscalePreset>(cmd - kCmdPresetBase));
    } else if (cmd >= kCmdHdrBase && cmd < kCmdHdrBase + static_cast<UINT>(HdrMode::Count)) {
        if (cb_.set_hdr_mode) cb_.set_hdr_mode(static_cast<HdrMode>(cmd - kCmdHdrBase));
    } else if (cmd >= kCmdHudBase && cmd < kCmdHudBase + static_cast<UINT>(HudMode::Count)) {
        if (cb_.set_hud_mode) cb_.set_hud_mode(static_cast<HudMode>(cmd - kCmdHudBase));
    } else if (cmd == kCmdToggleTemporal) {
        if (cb_.toggle_temporal) cb_.toggle_temporal();
    } else if (cmd == kCmdToggleAutoRescale) {
        if (cb_.toggle_auto_rescale) cb_.toggle_auto_rescale();
    } else if (cmd == kCmdOpenConfig) {
        if (cb_.open_config) cb_.open_config();
    } else if (cmd == kCmdOpenScreenshots) {
        if (cb_.open_screenshots) cb_.open_screenshots();
    } else if (cmd == kCmdExit) {
        if (cb_.exit_app) cb_.exit_app();
    }
}

void TrayIcon::destroy() noexcept {
    if (added_ && hwnd_) {
        NOTIFYICONDATAW nid{};
        nid.cbSize = sizeof(nid);
        nid.hWnd = hwnd_;
        nid.uID = kTrayIconId;
        Shell_NotifyIconW(NIM_DELETE, &nid);
        added_ = false;
    }
    if (hwnd_) {
        DestroyWindow(hwnd_);
        hwnd_ = nullptr;
    }
    if (icon_) {
        DestroyIcon(icon_);
        icon_ = nullptr;
    }
}

TrayIcon::~TrayIcon() { destroy(); }

}  // namespace npu_play
