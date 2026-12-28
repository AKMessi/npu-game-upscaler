#pragma once

#include "config.hpp"
#include "hdr_display.hpp"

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
    bool temporal_enabled = false;
    bool split_compare = false;
    float split_position = 0.5f;
    std::string split_ref_label;
    HudMode hud_mode = HudMode::Full;
    HdrOutputMode hdr_output_mode = HdrOutputMode::Sdr;
    std::string active_profile_name;
    std::string toast_text;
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

struct SplitBadgeQuads {
    ID3D11ShaderResourceView* left_srv = nullptr;
    ID3D11ShaderResourceView* right_srv = nullptr;
    float left_rect[4]{0.0f, 0.0f, 0.0f, 0.0f};
    float right_rect[4]{0.0f, 0.0f, 0.0f, 0.0f};
};

// Cached Direct2D + DirectWrite minimal live Telemetry HUD + OSD Toast + HDR-Safe Split Badges:
//   - Renders into tiny offscreen BGRA8 textures ONLY at 2 Hz or on hotkey/toast changes.
//   - ZERO direct-to-backbuffer Direct2D calls -> works identically in SDR, HDR10, and scRGB
//     with exact Windows SDR paper-white tone scaling via PSHudQuad!
class HudOverlay {
public:
    HudOverlay() = default;
    ~HudOverlay() = default;

    void initialize(ID3D11Device* d3d_device);
    void shutdown() noexcept;

    // Refreshes cached offscreen HUD / Toast bar texture if >=500ms elapsed or state changed.
    // Returns SRV for PSHudQuad compositing (and writes screen-space rect [x,y,w,h]).
    ID3D11ShaderResourceView* update_cached_bar(const HudMetrics& m,
                                                bool show_bar,
                                                float out_hud_rect[4]);

    // Refreshes cached Split-Screen A/B Compare badge quads (HDR10 & scRGB safe!).
    SplitBadgeQuads update_split_badges(const HudMetrics& m, bool bar_visible);

    void release_target() noexcept;

private:
    static constexpr UINT kBarTexW = 1120;
    static constexpr UINT kBarTexH = 30;
    static constexpr UINT kCompactBarW = 560;
    static constexpr UINT kBadgeTexW = 240;
    static constexpr UINT kBadgeTexH = 26;

    Microsoft::WRL::ComPtr<ID2D1Factory1> d2d_factory_;
    Microsoft::WRL::ComPtr<ID2D1Device> d2d_device_;
    Microsoft::WRL::ComPtr<ID2D1DeviceContext> d2d_ctx_;
    Microsoft::WRL::ComPtr<IDWriteFactory> dwrite_factory_;
    Microsoft::WRL::ComPtr<IDWriteTextFormat> text_format_;
    Microsoft::WRL::ComPtr<IDWriteTextFormat> badge_format_;
    Microsoft::WRL::ComPtr<ID2D1SolidColorBrush> bg_brush_;
    Microsoft::WRL::ComPtr<ID2D1SolidColorBrush> toast_bg_brush_;
    Microsoft::WRL::ComPtr<ID2D1SolidColorBrush> border_brush_;
    Microsoft::WRL::ComPtr<ID2D1SolidColorBrush> text_brush_;
    Microsoft::WRL::ComPtr<ID2D1SolidColorBrush> accent_brush_;

    Microsoft::WRL::ComPtr<ID3D11Texture2D> bar_tex_;
    Microsoft::WRL::ComPtr<ID3D11ShaderResourceView> bar_srv_;
    Microsoft::WRL::ComPtr<ID2D1Bitmap1> bar_d2d_bmp_;

    Microsoft::WRL::ComPtr<ID3D11Texture2D> badge_l_tex_;
    Microsoft::WRL::ComPtr<ID3D11ShaderResourceView> badge_l_srv_;
    Microsoft::WRL::ComPtr<ID2D1Bitmap1> badge_l_bmp_;

    Microsoft::WRL::ComPtr<ID3D11Texture2D> badge_r_tex_;
    Microsoft::WRL::ComPtr<ID3D11ShaderResourceView> badge_r_srv_;
    Microsoft::WRL::ComPtr<ID2D1Bitmap1> badge_r_bmp_;

    std::chrono::steady_clock::time_point last_redraw_{};
    bool has_drawn_once_ = false;
    struct StateSig {
        char preset[32]{};
        char toast[96]{};
        char profile[32]{};
        int rcas_pct = -1;
        int hud_mode = 0;
        int hdr_mode = 0;
        bool temporal = false;
        bool ssaa = false;
        bool operator==(const StateSig& o) const noexcept {
            return rcas_pct == o.rcas_pct && hud_mode == o.hud_mode && hdr_mode == o.hdr_mode &&
                   temporal == o.temporal && ssaa == o.ssaa &&
                   std::strncmp(preset, o.preset, sizeof(preset)) == 0 &&
                   std::strncmp(toast, o.toast, sizeof(toast)) == 0 &&
                   std::strncmp(profile, o.profile, sizeof(profile)) == 0;
        }
        bool operator!=(const StateSig& o) const noexcept { return !(*this == o); }
    };
    StateSig last_state_sig_{};
    std::string last_badge_left_;
    std::string last_badge_right_;
    bool initialized_ = false;
};

}  // namespace npu_play
