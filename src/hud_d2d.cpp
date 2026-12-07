#include "hud_d2d.hpp"

#include <algorithm>
#include <cstdio>

namespace npu_play {

namespace {

std::wstring utf8_to_wide(const std::string& s) {
    if (s.empty()) return {};
    int needed = MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), nullptr, 0);
    if (needed <= 0) return {};
    std::wstring out(static_cast<size_t>(needed), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), out.data(), needed);
    return out;
}

}  // namespace

void HudOverlay::initialize(ID3D11Device* d3d_device) {
    if (!d3d_device) return;

    D2D1_FACTORY_OPTIONS fopts{};
    if (FAILED(D2D1CreateFactory(D2D1_FACTORY_TYPE_SINGLE_THREADED, __uuidof(ID2D1Factory1), &fopts,
                                 reinterpret_cast<void**>(d2d_factory_.ReleaseAndGetAddressOf())))) {
        return;
    }

    Microsoft::WRL::ComPtr<IDXGIDevice> dxgi_dev;
    if (FAILED(d3d_device->QueryInterface(IID_PPV_ARGS(&dxgi_dev)))) return;
    if (FAILED(d2d_factory_->CreateDevice(dxgi_dev.Get(), d2d_device_.ReleaseAndGetAddressOf()))) {
        return;
    }
    if (FAILED(d2d_device_->CreateDeviceContext(D2D1_DEVICE_CONTEXT_OPTIONS_NONE,
                                                d2d_ctx_.ReleaseAndGetAddressOf()))) {
        return;
    }

    if (FAILED(DWriteCreateFactory(DWRITE_FACTORY_TYPE_SHARED, __uuidof(IDWriteFactory),
                                   reinterpret_cast<IUnknown**>(
                                       dwrite_factory_.ReleaseAndGetAddressOf())))) {
        return;
    }

    dwrite_factory_->CreateTextFormat(L"Cascadia Mono", nullptr, DWRITE_FONT_WEIGHT_SEMI_BOLD,
                                      DWRITE_FONT_STYLE_NORMAL, DWRITE_FONT_STRETCH_NORMAL, 13.0f,
                                      L"en-us", text_format_.ReleaseAndGetAddressOf());
    if (!text_format_) {
        dwrite_factory_->CreateTextFormat(L"Consolas", nullptr, DWRITE_FONT_WEIGHT_SEMI_BOLD,
                                          DWRITE_FONT_STYLE_NORMAL, DWRITE_FONT_STRETCH_NORMAL,
                                          13.0f, L"en-us", text_format_.ReleaseAndGetAddressOf());
    }
    if (text_format_) {
        text_format_->SetParagraphAlignment(DWRITE_PARAGRAPH_ALIGNMENT_CENTER);
        text_format_->SetTextAlignment(DWRITE_TEXT_ALIGNMENT_LEADING);
        text_format_->SetWordWrapping(DWRITE_WORD_WRAPPING_NO_WRAP);
    }

    dwrite_factory_->CreateTextFormat(L"Segoe UI", nullptr, DWRITE_FONT_WEIGHT_BOLD,
                                      DWRITE_FONT_STYLE_NORMAL, DWRITE_FONT_STRETCH_NORMAL, 13.0f,
                                      L"en-us", badge_format_.ReleaseAndGetAddressOf());
    if (badge_format_) {
        badge_format_->SetParagraphAlignment(DWRITE_PARAGRAPH_ALIGNMENT_CENTER);
        badge_format_->SetTextAlignment(DWRITE_TEXT_ALIGNMENT_CENTER);
    }

    d2d_ctx_->CreateSolidColorBrush(D2D1::ColorF(0.05f, 0.07f, 0.10f, 0.84f),
                                    bg_brush_.ReleaseAndGetAddressOf());
    d2d_ctx_->CreateSolidColorBrush(D2D1::ColorF(0.08f, 0.88f, 0.72f, 0.88f),
                                    border_brush_.ReleaseAndGetAddressOf());
    d2d_ctx_->CreateSolidColorBrush(D2D1::ColorF(0.95f, 0.97f, 0.99f, 1.0f),
                                    text_brush_.ReleaseAndGetAddressOf());
    d2d_ctx_->CreateSolidColorBrush(D2D1::ColorF(0.10f, 0.95f, 0.78f, 1.0f),
                                    accent_brush_.ReleaseAndGetAddressOf());
    d2d_ctx_->CreateSolidColorBrush(D2D1::ColorF(1.0f, 1.0f, 1.0f, 0.96f),
                                    cursor_fill_brush_.ReleaseAndGetAddressOf());
    d2d_ctx_->CreateSolidColorBrush(D2D1::ColorF(0.04f, 0.05f, 0.08f, 0.96f),
                                    cursor_stroke_brush_.ReleaseAndGetAddressOf());

    // Create tiny offscreen BGRA8 texture for cached 4 Hz HUD rendering (0 per-frame D2D flushes!).
    D3D11_TEXTURE2D_DESC td{};
    td.Width = kBarTexW;
    td.Height = kBarTexH;
    td.MipLevels = 1;
    td.ArraySize = 1;
    td.Format = DXGI_FORMAT_B8G8R8A8_UNORM;
    td.SampleDesc.Count = 1;
    td.Usage = D3D11_USAGE_DEFAULT;
    td.BindFlags = D3D11_BIND_RENDER_TARGET | D3D11_BIND_SHADER_RESOURCE;
    if (SUCCEEDED(d3d_device->CreateTexture2D(&td, nullptr, &bar_tex_)) &&
        SUCCEEDED(d3d_device->CreateShaderResourceView(bar_tex_.Get(), nullptr, &bar_srv_))) {
        Microsoft::WRL::ComPtr<IDXGISurface> surf;
        if (SUCCEEDED(bar_tex_.As(&surf))) {
            D2D1_BITMAP_PROPERTIES1 props = D2D1::BitmapProperties1(
                D2D1_BITMAP_OPTIONS_TARGET | D2D1_BITMAP_OPTIONS_CANNOT_DRAW,
                D2D1::PixelFormat(DXGI_FORMAT_B8G8R8A8_UNORM, D2D1_ALPHA_MODE_PREMULTIPLIED));
            d2d_ctx_->CreateBitmapFromDxgiSurface(surf.Get(), &props, &bar_d2d_bmp_);
        }
    }

    initialized_ = (text_format_ != nullptr && bar_srv_ != nullptr && bar_d2d_bmp_ != nullptr);
}

void HudOverlay::release_target() noexcept {
    if (d2d_ctx_) d2d_ctx_->SetTarget(nullptr);
}

void HudOverlay::shutdown() noexcept {
    release_target();
    bar_d2d_bmp_.Reset();
    bar_srv_.Reset();
    bar_tex_.Reset();
    cursor_stroke_brush_.Reset();
    cursor_fill_brush_.Reset();
    accent_brush_.Reset();
    text_brush_.Reset();
    border_brush_.Reset();
    bg_brush_.Reset();
    badge_format_.Reset();
    text_format_.Reset();
    dwrite_factory_.Reset();
    d2d_ctx_.Reset();
    d2d_device_.Reset();
    d2d_factory_.Reset();
    has_drawn_once_ = false;
    last_state_sig_ = {};
    initialized_ = false;
}

ID3D11ShaderResourceView* HudOverlay::update_cached_bar(const HudMetrics& m,
                                                        bool show_bar,
                                                        float out_hud_rect[4]) {
    out_hud_rect[0] = 0.0f;
    out_hud_rect[1] = 0.0f;
    out_hud_rect[2] = 0.0f;
    out_hud_rect[3] = 0.0f;
    if (!initialized_ || !show_bar) return bar_srv_.Get();

    auto now = std::chrono::steady_clock::now();
    double dt_ms = has_drawn_once_
                       ? std::chrono::duration<double, std::milli>(now - last_redraw_).count()
                       : 1e9;
    // Zero-allocation POD state check (eliminates per-frame heap string construction!).
    StateSig state_sig{};
    std::snprintf(state_sig.preset, sizeof(state_sig.preset), "%s", m.preset_label.c_str());
    state_sig.rcas_pct = static_cast<int>(m.rcas_sharpness * 100.0f + 0.5f);
    state_sig.temporal = m.temporal_enabled;
    state_sig.ssaa = m.ssaa_active;

    // Only invoke Direct2D every 500ms (2 Hz) or immediately when user toggles preset/RCAS/temporal!
    // (Cuts Direct2D GPU flush spikes in half during heavy 3D gameplay!)
    if (!has_drawn_once_ || dt_ms >= 500.0 || state_sig != last_state_sig_) {
        char buf[512]{};
        std::snprintf(
            buf, sizeof(buf),
            "Pack %.1fms | NPU %.1fms | GPU %.2fms | Game %.0f | Disp %.0f FPS | "
            "NPU %.0f%% | %s%s | RCAS %.2f | Temp %s",
            m.pack_copy_ms, m.npu_ms, m.adreno_gpu_ms, m.game_fps, m.display_fps,
            m.npu_util_pct, m.preset_label.c_str(), m.ssaa_active ? " [SSAA]" : "",
            m.rcas_sharpness, m.temporal_enabled ? "ON" : "OFF");
        std::wstring line = utf8_to_wide(buf);

        d2d_ctx_->SetTarget(bar_d2d_bmp_.Get());
        d2d_ctx_->BeginDraw();
        d2d_ctx_->Clear(D2D1::ColorF(0.0f, 0.0f, 0.0f, 0.0f));
        D2D1_ROUNDED_RECT rr = D2D1::RoundedRect(
            D2D1::RectF(1.0f, 1.0f, static_cast<float>(kBarTexW - 1),
                        static_cast<float>(kBarTexH - 1)),
            5.0f, 5.0f);
        d2d_ctx_->FillRoundedRectangle(rr, bg_brush_.Get());
        d2d_ctx_->DrawRoundedRectangle(rr, border_brush_.Get(), 1.25f);
        D2D1_RECT_F text_rc = D2D1::RectF(10.0f, 0.0f, static_cast<float>(kBarTexW - 8),
                                          static_cast<float>(kBarTexH));
        d2d_ctx_->DrawTextW(line.c_str(), static_cast<UINT32>(line.size()), text_format_.Get(),
                            text_rc, text_brush_.Get());
        d2d_ctx_->EndDraw();
        d2d_ctx_->SetTarget(nullptr);

        last_redraw_ = now;
        last_state_sig_ = state_sig;
        has_drawn_once_ = true;
    }

    const float margin = 10.0f;
    out_hud_rect[0] = margin;
    out_hud_rect[1] = margin;
    out_hud_rect[2] = (std::min)(static_cast<float>(m.disp_w) - margin * 2.0f,
                                 static_cast<float>(kBarTexW));
    out_hud_rect[3] = static_cast<float>(kBarTexH);
    return bar_srv_.Get();
}

void HudOverlay::render_dynamic_overlays(IDXGISwapChain* swap_chain,
                                         const HudMetrics& m,
                                         bool show_bar) {
    // Fast exit on 100% of normal gameplay & menu frames: ZERO Direct2D backbuffer flush!
    // (Single scaled cursor is rendered directly in PSMain; D2D only draws split-compare badges.)
    if (!initialized_ || !swap_chain || !m.split_compare) {
        return;
    }

    Microsoft::WRL::ComPtr<IDXGISurface> back_surf;
    if (FAILED(swap_chain->GetBuffer(0, IID_PPV_ARGS(&back_surf)))) return;

    D2D1_BITMAP_PROPERTIES1 props = D2D1::BitmapProperties1(
        D2D1_BITMAP_OPTIONS_TARGET | D2D1_BITMAP_OPTIONS_CANNOT_DRAW,
        D2D1::PixelFormat(DXGI_FORMAT_B8G8R8A8_UNORM, D2D1_ALPHA_MODE_PREMULTIPLIED));

    Microsoft::WRL::ComPtr<ID2D1Bitmap1> target_bmp;
    if (FAILED(d2d_ctx_->CreateBitmapFromDxgiSurface(back_surf.Get(), &props, &target_bmp))) {
        return;
    }

    d2d_ctx_->SetTarget(target_bmp.Get());
    d2d_ctx_->BeginDraw();

    if (m.split_compare && badge_format_) {
        float div_x = m.split_position * static_cast<float>(m.disp_w);
        float y_top = show_bar ? 46.0f : 14.0f;
        std::wstring left_lbl = utf8_to_wide("REF: " + m.split_ref_label);
        std::wstring right_lbl = utf8_to_wide("ACTIVE: " + m.preset_label);

        D2D1_ROUNDED_RECT lrc = D2D1::RoundedRect(
            D2D1::RectF((std::max)(12.0f, div_x - 190.0f), y_top,
                        (std::max)(182.0f, div_x - 12.0f), y_top + 24.0f),
            4.0f, 4.0f);
        D2D1_ROUNDED_RECT rrc = D2D1::RoundedRect(
            D2D1::RectF((std::min)(static_cast<float>(m.disp_w) - 210.0f, div_x + 12.0f), y_top,
                        (std::min)(static_cast<float>(m.disp_w) - 12.0f, div_x + 210.0f),
                        y_top + 24.0f),
            4.0f, 4.0f);

        d2d_ctx_->FillRoundedRectangle(lrc, bg_brush_.Get());
        d2d_ctx_->DrawTextW(left_lbl.c_str(), static_cast<UINT32>(left_lbl.size()),
                            badge_format_.Get(), lrc.rect, text_brush_.Get());

        d2d_ctx_->FillRoundedRectangle(rrc, bg_brush_.Get());
        d2d_ctx_->DrawRoundedRectangle(rrc, accent_brush_.Get(), 1.25f);
        d2d_ctx_->DrawTextW(right_lbl.c_str(), static_cast<UINT32>(right_lbl.size()),
                            badge_format_.Get(), rrc.rect, accent_brush_.Get());
    }

    d2d_ctx_->EndDraw();
    d2d_ctx_->SetTarget(nullptr);
}

}  // namespace npu_play
