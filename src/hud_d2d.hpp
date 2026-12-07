#pragma once

#include "config.hpp"

#include <d2d1_1.h>
#include <d3d11.h>
#include <dwrite.h>
#include <dxgi.h>
#include <wrl/client.h>

#include <chrono>
#include <cstring>
#include <string>

namespace npu_play {

struct HudMetrics {
    double capture_ms = 0.0;
    double pack_copy_ms = 0.0;
    double npu_ms = 0.0;
    double shader_present_ms = 0.0;
    double adreno_gpu_ms = 0.0;
    double total_ms = 0.0;
    double game_fps = 0.0;
    double display_fps = 0.0;
    double npu_util_pct = 0.0;
    double gpu_proc_pct = 0.0;
    std::string preset_label;
    float rcas_sharpness = 0.35f;
    bool temporal_enabled = true;
    bool split_compare = false;
    float split_position = 0.5f;
    std::string split_ref_label;
    UINT src_w = 0;
    UINT src_h = 0;
    UINT npu_w = 0;
    UINT npu_h = 0;
    UINT disp_w = 0;
    UINT disp_h = 0;
    bool ssaa_active = false;
    bool draw_virtual_cursor = false;
    float cursor_x = 0.0f;
    float cursor_y = 0.0f;
};

// Cached Direct2D + DirectWrite minimal live Telemetry HUD:
//   - Renders the telemetry bar into a tiny 1220x32 offscreen BGRA8 texture at 4 Hz (every 250 ms)
//     so PSMain composites it in 0 extra GPU passes with ZERO per-frame D2D backbuffer flush!
//   - Draws dynamic split badges / virtual cursor onto the backbuffer ONLY when those are active.
class HudOverlay {
public:
    HudOverlay() = default;
    ~HudOverlay() = default;

    void initialize(ID3D11Device* d3d_device);
    void shutdown() noexcept;

    // Refreshes cached offscreen HUD bar texture if >=250ms elapsed or state changed.
    // Returns SRV for PSMain zero-pass compositing (and writes screen-space rect [x,y,w,h]).
    ID3D11ShaderResourceView* update_cached_bar(const HudMetrics& m,
                                                bool show_bar,
                                                float out_hud_rect[4]);

    // Renders ONLY dynamic full-screen overlays (Split A/B badges or virtual cursor) when active.
    void render_dynamic_overlays(IDXGISwapChain* swap_chain, const HudMetrics& m, bool show_bar);

    void release_target() noexcept;

private:
    static constexpr UINT kBarTexW = 1040;
    static constexpr UINT kBarTexH = 30;

    Microsoft::WRL::ComPtr<ID2D1Factory1> d2d_factory_;
    Microsoft::WRL::ComPtr<ID2D1Device> d2d_device_;
    Microsoft::WRL::ComPtr<ID2D1DeviceContext> d2d_ctx_;
    Microsoft::WRL::ComPtr<IDWriteFactory> dwrite_factory_;
    Microsoft::WRL::ComPtr<IDWriteTextFormat> text_format_;
    Microsoft::WRL::ComPtr<IDWriteTextFormat> badge_format_;
    Microsoft::WRL::ComPtr<ID2D1SolidColorBrush> bg_brush_;
    Microsoft::WRL::ComPtr<ID2D1SolidColorBrush> border_brush_;
    Microsoft::WRL::ComPtr<ID2D1SolidColorBrush> text_brush_;
    Microsoft::WRL::ComPtr<ID2D1SolidColorBrush> accent_brush_;
    Microsoft::WRL::ComPtr<ID2D1SolidColorBrush> cursor_fill_brush_;
    Microsoft::WRL::ComPtr<ID2D1SolidColorBrush> cursor_stroke_brush_;

    Microsoft::WRL::ComPtr<ID3D11Texture2D> bar_tex_;
    Microsoft::WRL::ComPtr<ID3D11ShaderResourceView> bar_srv_;
    Microsoft::WRL::ComPtr<ID2D1Bitmap1> bar_d2d_bmp_;

    std::chrono::steady_clock::time_point last_redraw_{};
    bool has_drawn_once_ = false;
    struct StateSig {
        char preset[32]{};
        int rcas_pct = -1;
        bool temporal = false;
        bool ssaa = false;
        bool operator==(const StateSig& o) const noexcept {
            return rcas_pct == o.rcas_pct && temporal == o.temporal && ssaa == o.ssaa &&
                   std::strncmp(preset, o.preset, sizeof(preset)) == 0;
        }
        bool operator!=(const StateSig& o) const noexcept { return !(*this == o); }
    };
    StateSig last_state_sig_{};
    bool initialized_ = false;
};

}  // namespace npu_play
