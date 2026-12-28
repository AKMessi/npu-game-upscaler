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

bool create_d2d_offscreen(ID3D11Device* dev,
                          ID2D1DeviceContext* ctx,
                          UINT w,
                          UINT h,
                          Microsoft::WRL::ComPtr<ID3D11Texture2D>& tex,
                          Microsoft::WRL::ComPtr<ID3D11ShaderResourceView>& srv,
                          Microsoft::WRL::ComPtr<ID2D1Bitmap1>& bmp) {
    D3D11_TEXTURE2D_DESC td{};
    td.Width = w;
    td.Height = h;
    td.MipLevels = 1;
    td.ArraySize = 1;
    td.Format = DXGI_FORMAT_B8G8R8A8_UNORM;
    td.SampleDesc.Count = 1;
    td.Usage = D3D11_USAGE_DEFAULT;
    td.BindFlags = D3D11_BIND_RENDER_TARGET | D3D11_BIND_SHADER_RESOURCE;
    if (FAILED(dev->CreateTexture2D(&td, nullptr, &tex))) return false;
    if (FAILED(dev->CreateShaderResourceView(tex.Get(), nullptr, &srv))) return false;
    Microsoft::WRL::ComPtr<IDXGISurface> surf;
    if (FAILED(tex.As(&surf))) return false;
    D2D1_BITMAP_PROPERTIES1 props = D2D1::BitmapProperties1(
        D2D1_BITMAP_OPTIONS_TARGET | D2D1_BITMAP_OPTIONS_CANNOT_DRAW,
        D2D1::PixelFormat(DXGI_FORMAT_B8G8R8A8_UNORM, D2D1_ALPHA_MODE_PREMULTIPLIED));
    return SUCCEEDED(ctx->CreateBitmapFromDxgiSurface(surf.Get(), &props, &bmp));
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
        badge_format_->SetWordWrapping(DWRITE_WORD_WRAPPING_NO_WRAP);
    }

    d2d_ctx_->CreateSolidColorBrush(D2D1::ColorF(0.05f, 0.07f, 0.10f, 0.84f),
                                    bg_brush_.ReleaseAndGetAddressOf());
    d2d_ctx_->CreateSolidColorBrush(D2D1::ColorF(0.04f, 0.14f, 0.14f, 0.92f),
                                    toast_bg_brush_.ReleaseAndGetAddressOf());
    d2d_ctx_->CreateSolidColorBrush(D2D1::ColorF(0.08f, 0.88f, 0.72f, 0.90f),
                                    border_brush_.ReleaseAndGetAddressOf());
    d2d_ctx_->CreateSolidColorBrush(D2D1::ColorF(0.95f, 0.97f, 0.99f, 1.0f),
                                    text_brush_.ReleaseAndGetAddressOf());
    d2d_ctx_->CreateSolidColorBrush(D2D1::ColorF(0.10f, 0.95f, 0.78f, 1.0f),
                                    accent_brush_.ReleaseAndGetAddressOf());

    bool ok_bar = create_d2d_offscreen(d3d_device, d2d_ctx_.Get(), kBarTexW, kBarTexH,
                                       bar_tex_, bar_srv_, bar_d2d_bmp_);
    create_d2d_offscreen(d3d_device, d2d_ctx_.Get(), kBadgeTexW, kBadgeTexH,
                         badge_l_tex_, badge_l_srv_, badge_l_bmp_);
    create_d2d_offscreen(d3d_device, d2d_ctx_.Get(), kBadgeTexW, kBadgeTexH,
                         badge_r_tex_, badge_r_srv_, badge_r_bmp_);

    initialized_ = (text_format_ != nullptr && ok_bar);
}

void HudOverlay::release_target() noexcept {
    if (d2d_ctx_) d2d_ctx_->SetTarget(nullptr);
}

void HudOverlay::shutdown() noexcept {
    release_target();
    badge_r_bmp_.Reset();
    badge_r_srv_.Reset();
    badge_r_tex_.Reset();
    badge_l_bmp_.Reset();
    badge_l_srv_.Reset();
    badge_l_tex_.Reset();
    bar_d2d_bmp_.Reset();
    bar_srv_.Reset();
    bar_tex_.Reset();
    accent_brush_.Reset();
    text_brush_.Reset();
    border_brush_.Reset();
    toast_bg_brush_.Reset();
    bg_brush_.Reset();
    badge_format_.Reset();
    text_format_.Reset();
    dwrite_factory_.Reset();
    d2d_ctx_.Reset();
    d2d_device_.Reset();
    d2d_factory_.Reset();
    has_drawn_once_ = false;
    last_state_sig_ = {};
    last_badge_left_.clear();
    last_badge_right_.clear();
    initialized_ = false;
}

ID3D11ShaderResourceView* HudOverlay::update_cached_bar(const HudMetrics& m,
                                                        bool show_bar,
                                                        float out_hud_rect[4]) {
    out_hud_rect[0] = 0.0f;
    out_hud_rect[1] = 0.0f;
    out_hud_rect[2] = 0.0f;
    out_hud_rect[3] = 0.0f;
    if (!initialized_) return nullptr;

    const bool has_toast = !m.toast_text.empty();
    const HudMode eff_mode = show_bar ? m.hud_mode : HudMode::Off;
    if (!has_toast && eff_mode == HudMode::Off) {
        return bar_srv_.Get();
    }

    auto now = std::chrono::steady_clock::now();
    double dt_ms = has_drawn_once_
                       ? std::chrono::duration<double, std::milli>(now - last_redraw_).count()
                       : 1e9;

    StateSig state_sig{};
    std::snprintf(state_sig.preset, sizeof(state_sig.preset), "%s", m.preset_label.c_str());
    std::snprintf(state_sig.toast, sizeof(state_sig.toast), "%s", m.toast_text.c_str());
    std::snprintf(state_sig.profile, sizeof(state_sig.profile), "%s", m.active_profile_name.c_str());
    state_sig.rcas_pct = static_cast<int>(m.rcas_sharpness * 100.0f + 0.5f);
    state_sig.hud_mode = static_cast<int>(eff_mode);
    state_sig.hdr_mode = static_cast<int>(m.hdr_output_mode);
    state_sig.temporal = m.temporal_enabled;
    state_sig.ssaa = m.ssaa_active;

    const bool compact_only = (!has_toast && eff_mode == HudMode::Compact);
    const float draw_w = compact_only ? static_cast<float>(kCompactBarW) : static_cast<float>(kBarTexW);

    // Only invoke Direct2D every 500ms (2 Hz) or immediately when user toggles preset/RCAS/HDR/toast!
    if (!has_drawn_once_ || dt_ms >= 500.0 || state_sig != last_state_sig_) {
        char buf[512]{};
        const char* hdr_tag = hdr_output_short_tag(m.hdr_output_mode);
        if (has_toast) {
            std::snprintf(buf, sizeof(buf), "npu-play  |  %s", m.toast_text.c_str());
        } else if (compact_only) {
            std::snprintf(buf, sizeof(buf),
                          "NPU %.1fms (%.0f%%) | GPU %.2fms | %.0f FPS | %s | %s",
                          m.npu_ms, m.npu_util_pct, m.adreno_gpu_ms, m.display_fps,
                          hdr_tag, m.preset_label.c_str());
        } else {
            char prof_tag[48]{};
            if (!m.active_profile_name.empty()) {
                std::snprintf(prof_tag, sizeof(prof_tag), " [%s]", m.active_profile_name.c_str());
            }
            std::snprintf(
                buf, sizeof(buf),
                "Pack %.1fms | NPU %.1fms | GPU %.2fms | Game %.0f | Disp %.0f FPS | "
                "NPU %.0f%% | %s | %s%s%s | RCAS %.2f | Temp %s",
                m.pack_copy_ms, m.npu_ms, m.adreno_gpu_ms, m.game_fps, m.display_fps,
                m.npu_util_pct, hdr_tag, m.preset_label.c_str(),
                m.ssaa_active ? " [SSAA]" : "", prof_tag,
                m.rcas_sharpness, m.temporal_enabled ? "ON" : "OFF");
        }
        std::wstring line = utf8_to_wide(buf);

        d2d_ctx_->SetTarget(bar_d2d_bmp_.Get());
        d2d_ctx_->BeginDraw();
        d2d_ctx_->Clear(D2D1::ColorF(0.0f, 0.0f, 0.0f, 0.0f));
        D2D1_ROUNDED_RECT rr = D2D1::RoundedRect(
            D2D1::RectF(1.0f, 1.0f, static_cast<float>(kBarTexW - 1),
                        static_cast<float>(kBarTexH - 1)),
            5.0f, 5.0f);
        if (compact_only) {
            rr.rect.right = static_cast<float>(kCompactBarW - 1);
        }
        d2d_ctx_->FillRoundedRectangle(rr, has_toast ? toast_bg_brush_.Get() : bg_brush_.Get());
        d2d_ctx_->DrawRoundedRectangle(rr, border_brush_.Get(), has_toast ? 1.6f : 1.25f);
        D2D1_RECT_F text_rc = D2D1::RectF(10.0f, 0.0f, rr.rect.right - 8.0f,
                                          static_cast<float>(kBarTexH));
        d2d_ctx_->DrawTextW(line.c_str(), static_cast<UINT32>(line.size()), text_format_.Get(),
                            text_rc, has_toast ? accent_brush_.Get() : text_brush_.Get());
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
    // Notice the compact bar is drawn into [0..kCompactBarW] of bar_tex_ with transparent right half,
    // so sampling the full texture preserves exact 1:1 pixel texel sharpness with zero horizontal stretch!
    (void)draw_w;
    return bar_srv_.Get();
}

SplitBadgeQuads HudOverlay::update_split_badges(const HudMetrics& m, bool bar_visible) {
    SplitBadgeQuads q{};
    if (!initialized_ || !m.split_compare || !badge_format_ || !badge_l_srv_ || !badge_r_srv_) {
        return q;
    }

    std::string left_text = "REF: " + m.split_ref_label;
    std::string right_text = "ACTIVE: " + m.preset_label;

    if (left_text != last_badge_left_) {
        std::wstring wl = utf8_to_wide(left_text);
        d2d_ctx_->SetTarget(badge_l_bmp_.Get());
        d2d_ctx_->BeginDraw();
        d2d_ctx_->Clear(D2D1::ColorF(0.0f, 0.0f, 0.0f, 0.0f));
        D2D1_ROUNDED_RECT rr = D2D1::RoundedRect(
            D2D1::RectF(1.0f, 1.0f, static_cast<float>(kBadgeTexW - 1),
                        static_cast<float>(kBadgeTexH - 1)),
            4.0f, 4.0f);
        d2d_ctx_->FillRoundedRectangle(rr, bg_brush_.Get());
        d2d_ctx_->DrawTextW(wl.c_str(), static_cast<UINT32>(wl.size()), badge_format_.Get(),
                            rr.rect, text_brush_.Get());
        d2d_ctx_->EndDraw();
        d2d_ctx_->SetTarget(nullptr);
        last_badge_left_ = left_text;
    }

    if (right_text != last_badge_right_) {
        std::wstring wr = utf8_to_wide(right_text);
        d2d_ctx_->SetTarget(badge_r_bmp_.Get());
        d2d_ctx_->BeginDraw();
        d2d_ctx_->Clear(D2D1::ColorF(0.0f, 0.0f, 0.0f, 0.0f));
        D2D1_ROUNDED_RECT rr = D2D1::RoundedRect(
            D2D1::RectF(1.0f, 1.0f, static_cast<float>(kBadgeTexW - 1),
                        static_cast<float>(kBadgeTexH - 1)),
            4.0f, 4.0f);
        d2d_ctx_->FillRoundedRectangle(rr, bg_brush_.Get());
        d2d_ctx_->DrawRoundedRectangle(rr, accent_brush_.Get(), 1.25f);
        d2d_ctx_->DrawTextW(wr.c_str(), static_cast<UINT32>(wr.size()), badge_format_.Get(),
                            rr.rect, accent_brush_.Get());
        d2d_ctx_->EndDraw();
        d2d_ctx_->SetTarget(nullptr);
        last_badge_right_ = right_text;
    }

    float div_x = m.split_position * static_cast<float>(m.disp_w);
    float y_top = bar_visible ? 46.0f : 14.0f;
    float bw = static_cast<float>(kBadgeTexW);
    float bh = static_cast<float>(kBadgeTexH);

    q.left_srv = badge_l_srv_.Get();
    q.left_rect[0] = (std::max)(12.0f, div_x - bw - 12.0f);
    q.left_rect[1] = y_top;
    q.left_rect[2] = bw;
    q.left_rect[3] = bh;

    q.right_srv = badge_r_srv_.Get();
    q.right_rect[0] = (std::min)(static_cast<float>(m.disp_w) - bw - 12.0f, div_x + 12.0f);
    q.right_rect[1] = y_top;
    q.right_rect[2] = bw;
    q.right_rect[3] = bh;
    return q;
}

}  // namespace npu_play
