#pragma once

#include "config.hpp"

#include <d3d11.h>
#include <dxgi1_6.h>
#include <windows.h>

#include <array>
#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

namespace npu_play {

// Resolved active hardware output pipeline mode (never "Auto" — always concrete!).
enum class HdrOutputMode : uint32_t {
    Sdr = 0,    // WGC BGRA8 -> SDR NPU -> B8G8R8A8_UNORM (G22_NONE_P709)
    Hdr10 = 1,  // WGC FP16 scRGB -> PQ Rec.2020 NPU -> R10G10B10A2_UNORM (G2084_NONE_P2020)
    ScRgb = 2,  // WGC FP16 scRGB -> PQ Rec.2020 NPU -> R16G16B16A16_FLOAT (G10_NONE_P709)
};

const char* hdr_output_label(HdrOutputMode mode) noexcept;
const char* hdr_output_short_tag(HdrOutputMode mode) noexcept;
DXGI_FORMAT hdr_swapchain_format(HdrOutputMode mode) noexcept;
DXGI_COLOR_SPACE_TYPE hdr_swapchain_colorspace(HdrOutputMode mode) noexcept;

struct DisplayHdrInfo {
    std::string device_name;
    HMONITOR monitor = nullptr;
    RECT bounds{0, 0, 1920, 1080};
    UINT width = 1920;
    UINT height = 1080;
    UINT refresh_hz = 60;
    UINT bits_per_color = 8;
    bool hdr_active = false;  // True when Windows HDR (G2084_NONE_P2020) is enabled on this display
    float min_luminance_nits = 0.05f;
    float max_luminance_nits = 400.0f;
    float max_full_frame_nits = 250.0f;
    float sdr_white_nits = 240.0f;  // Windows "SDR content brightness" slider (80..480 nits)
    float red_primary[2]{0.708f, 0.292f};
    float green_primary[2]{0.170f, 0.797f};
    float blue_primary[2]{0.131f, 0.046f};
    float white_point[2]{0.3127f, 0.3290f};
};

// Queries DXGI 1.6 IDXGIOutput6 + Windows DisplayConfig SDR White Level + refresh rate
// for the monitor containing target_hwnd (or primary monitor if target_hwnd is null).
DisplayHdrInfo query_display_hdr_info(IDXGIFactory6* factory, HWND target_hwnd);

// Enumerates all active DXGI outputs for `npu-play doctor`.
std::vector<DisplayHdrInfo> enumerate_display_hdr_info(IDXGIFactory6* factory);

// Resolves user's HdrMode (Auto/Hdr10/ScRgb/Off) + monitor HDR state -> concrete HdrOutputMode.
HdrOutputMode resolve_hdr_output_mode(HdrMode requested, const DisplayHdrInfo& disp) noexcept;

// Builds DXGI_HDR_METADATA_HDR10 from monitor primaries & luminance envelope.
DXGI_HDR_METADATA_HDR10 build_hdr10_metadata(const DisplayHdrInfo& disp) noexcept;

// Pure mathematical color-space reference functions (mirror shaders/pack_rgb8.hlsl & upscaler_present.hlsl;
// unit-tested for bit-accurate round-trip across 0.05..4000 nits & wide-gamut Rec.2020!).
struct Rgb3f {
    float r = 0.0f;
    float g = 0.0f;
    float b = 0.0f;
};

Rgb3f rec709_to_rec2020(Rgb3f c) noexcept;
Rgb3f rec2020_to_rec709(Rgb3f c) noexcept;
float linear_to_pq(float y_norm) noexcept;
float pq_to_linear(float pq) noexcept;
Rgb3f scrgb_to_pq_rec2020(Rgb3f scrgb) noexcept;
Rgb3f pq_rec2020_to_scrgb(Rgb3f pq) noexcept;
float fp16_to_float(uint16_t h) noexcept;

// Saves a D3D11 backbuffer (B8G8R8A8_UNORM, R10G10B10A2_UNORM HDR10, or R16G16B16A16_FLOAT scRGB)
// as a crisp .png (via Windows WIC) or .bmp, automatically applying smooth shoulder-preserving
// HDR->sRGB tone mapping when capturing an HDR10 or scRGB backbuffer!
bool save_texture_image(ID3D11Device* device,
                        ID3D11DeviceContext* context,
                        ID3D11Texture2D* texture,
                        HdrOutputMode hdr_mode,
                        float sdr_white_nits,
                        const std::filesystem::path& output_path);

// Generates a timestamped screenshot path in screenshot_dir (default: %USERPROFILE%\Pictures\npu-play).
std::filesystem::path make_screenshot_path(const std::filesystem::path& dir,
                                           const std::string& tag);

}  // namespace npu_play
