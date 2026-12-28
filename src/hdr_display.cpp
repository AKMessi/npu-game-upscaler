#include "hdr_display.hpp"

#include <shlobj.h>
#include <wincodec.h>
#include <wrl/client.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <fstream>

namespace npu_play {

namespace {

constexpr float kPqM1 = 2610.0f / 16384.0f;
constexpr float kPqM2 = (2523.0f / 4096.0f) * 128.0f;
constexpr float kPqC1 = 3424.0f / 4096.0f;
constexpr float kPqC2 = (2413.0f / 4096.0f) * 32.0f;
constexpr float kPqC3 = (2392.0f / 4096.0f) * 32.0f;

std::string wide_to_utf8(const wchar_t* s) {
    if (!s || !*s) return {};
    int len = static_cast<int>(wcslen(s));
    int needed = WideCharToMultiByte(CP_UTF8, 0, s, len, nullptr, 0, nullptr, nullptr);
    if (needed <= 0) return {};
    std::string out(static_cast<size_t>(needed), '\0');
    WideCharToMultiByte(CP_UTF8, 0, s, len, out.data(), needed, nullptr, nullptr);
    return out;
}

std::string to_lower_ascii(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return s;
}

// Queries Windows "SDR content brightness" slider for a GDI display device name (e.g. \\.\DISPLAY1).
float query_sdr_white_level_nits(const wchar_t* gdi_device_name) noexcept {
    if (!gdi_device_name || !*gdi_device_name) return 240.0f;
    UINT32 num_paths = 0, num_modes = 0;
    if (GetDisplayConfigBufferSizes(QDC_ONLY_ACTIVE_PATHS, &num_paths, &num_modes) != ERROR_SUCCESS ||
        num_paths == 0) {
        return 240.0f;
    }
    std::vector<DISPLAYCONFIG_PATH_INFO> paths(num_paths);
    std::vector<DISPLAYCONFIG_MODE_INFO> modes(num_modes);
    if (QueryDisplayConfig(QDC_ONLY_ACTIVE_PATHS, &num_paths, paths.data(), &num_modes,
                           modes.data(), nullptr) != ERROR_SUCCESS) {
        return 240.0f;
    }

    for (UINT32 i = 0; i < num_paths; ++i) {
        DISPLAYCONFIG_SOURCE_DEVICE_NAME src_name{};
        src_name.header.type = DISPLAYCONFIG_DEVICE_INFO_GET_SOURCE_NAME;
        src_name.header.size = sizeof(src_name);
        src_name.header.adapterId = paths[i].sourceInfo.adapterId;
        src_name.header.id = paths[i].sourceInfo.id;
        if (DisplayConfigGetDeviceInfo(&src_name.header) != ERROR_SUCCESS) continue;
        if (_wcsicmp(src_name.viewGdiDeviceName, gdi_device_name) != 0) continue;

        DISPLAYCONFIG_SDR_WHITE_LEVEL sdr_white{};
        sdr_white.header.type = DISPLAYCONFIG_DEVICE_INFO_GET_SDR_WHITE_LEVEL;
        sdr_white.header.size = sizeof(sdr_white);
        sdr_white.header.adapterId = paths[i].targetInfo.adapterId;
        sdr_white.header.id = paths[i].targetInfo.id;
        if (DisplayConfigGetDeviceInfo(&sdr_white.header) == ERROR_SUCCESS &&
            sdr_white.SDRWhiteLevel >= 1000) {
            float nits = (static_cast<float>(sdr_white.SDRWhiteLevel) / 1000.0f) * 80.0f;
            return std::clamp(nits, 80.0f, 480.0f);
        }
    }
    return 240.0f;
}

UINT query_refresh_hz(const wchar_t* gdi_device_name) noexcept {
    if (!gdi_device_name || !*gdi_device_name) return 60;
    DEVMODEW dm{};
    dm.dmSize = sizeof(dm);
    if (EnumDisplaySettingsW(gdi_device_name, ENUM_CURRENT_SETTINGS, &dm) &&
        dm.dmDisplayFrequency >= 24 && dm.dmDisplayFrequency <= 1000) {
        return dm.dmDisplayFrequency;
    }
    return 60;
}

DisplayHdrInfo info_from_output6(IDXGIOutput6* out6) {
    DisplayHdrInfo info{};
    DXGI_OUTPUT_DESC1 d1{};
    if (!out6 || FAILED(out6->GetDesc1(&d1))) return info;

    info.device_name = wide_to_utf8(d1.DeviceName);
    info.monitor = d1.Monitor;
    info.bounds = d1.DesktopCoordinates;
    info.width = static_cast<UINT>((std::max<LONG>)(1, d1.DesktopCoordinates.right - d1.DesktopCoordinates.left));
    info.height = static_cast<UINT>((std::max<LONG>)(1, d1.DesktopCoordinates.bottom - d1.DesktopCoordinates.top));
    info.refresh_hz = query_refresh_hz(d1.DeviceName);
    info.bits_per_color = d1.BitsPerColor > 0 ? d1.BitsPerColor : 8;
    info.hdr_active = (d1.ColorSpace == DXGI_COLOR_SPACE_RGB_FULL_G2084_NONE_P2020);
    info.min_luminance_nits = (d1.MinLuminance > 0.0f) ? d1.MinLuminance : 0.05f;
    info.max_luminance_nits = (d1.MaxLuminance >= 80.0f) ? d1.MaxLuminance : 400.0f;
    info.max_full_frame_nits =
        (d1.MaxFullFrameLuminance >= 80.0f) ? d1.MaxFullFrameLuminance : info.max_luminance_nits;
    info.sdr_white_nits = info.hdr_active ? query_sdr_white_level_nits(d1.DeviceName) : 240.0f;
    if (d1.RedPrimary[0] > 0.01f && d1.WhitePoint[0] > 0.01f) {
        info.red_primary[0] = d1.RedPrimary[0];
        info.red_primary[1] = d1.RedPrimary[1];
        info.green_primary[0] = d1.GreenPrimary[0];
        info.green_primary[1] = d1.GreenPrimary[1];
        info.blue_primary[0] = d1.BluePrimary[0];
        info.blue_primary[1] = d1.BluePrimary[1];
        info.white_point[0] = d1.WhitePoint[0];
        info.white_point[1] = d1.WhitePoint[1];
    }
    return info;
}

float linear_to_srgb_chan(float x) noexcept {
    x = std::clamp(x, 0.0f, 1.0f);
    if (x <= 0.0031308f) return 12.92f * x;
    return 1.055f * std::pow(x, 1.0f / 2.4f) - 0.055f;
}

// Smooth C1 shoulder roll-off: preserves SDR midtones [0..0.85] bit-accurately while compressing
// bright HDR highlights (up to 1000-10000 nits) into [0.85..1.0] without hard white clipping!
float tonemap_hdr_shoulder(float x) noexcept {
    if (x <= 0.0f) return 0.0f;
    constexpr float kShoulder = 0.85f;
    if (x <= kShoulder) return x;
    float over = x - kShoulder;
    return kShoulder + (1.0f - kShoulder) * (over / ((1.0f - kShoulder) + over));
}

bool write_bgr24_bmp(const std::filesystem::path& path,
                     UINT width,
                     UINT height,
                     const std::vector<uint8_t>& bgr24) {
    uint32_t row_bytes = width * 3u;
    uint32_t row_pad = (4u - (row_bytes & 3u)) & 3u;
    uint32_t stride_out = row_bytes + row_pad;
    uint32_t img_size = stride_out * height;

    BITMAPFILEHEADER bfh{};
    bfh.bfType = 0x4D42;
    bfh.bfOffBits = sizeof(BITMAPFILEHEADER) + sizeof(BITMAPINFOHEADER);
    bfh.bfSize = bfh.bfOffBits + img_size;
    BITMAPINFOHEADER bih{};
    bih.biSize = sizeof(BITMAPINFOHEADER);
    bih.biWidth = static_cast<LONG>(width);
    bih.biHeight = -static_cast<LONG>(height);
    bih.biPlanes = 1;
    bih.biBitCount = 24;
    bih.biCompression = BI_RGB;
    bih.biSizeImage = img_size;

    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    if (!ofs.is_open()) return false;
    ofs.write(reinterpret_cast<const char*>(&bfh), sizeof(bfh));
    ofs.write(reinterpret_cast<const char*>(&bih), sizeof(bih));
    uint8_t pad_zeros[4]{};
    for (UINT y = 0; y < height; ++y) {
        const uint8_t* row = bgr24.data() + static_cast<size_t>(y) * row_bytes;
        ofs.write(reinterpret_cast<const char*>(row), static_cast<std::streamsize>(row_bytes));
        if (row_pad > 0) {
            ofs.write(reinterpret_cast<const char*>(pad_zeros),
                      static_cast<std::streamsize>(row_pad));
        }
    }
    return ofs.good();
}

bool write_bgr24_png_wic(const std::filesystem::path& path,
                         UINT width,
                         UINT height,
                         const std::vector<uint8_t>& bgr24) {
    HRESULT com_hr = CoInitializeEx(nullptr, COINIT_MULTITHREADED);
    bool should_uninit = SUCCEEDED(com_hr);
    bool ok = false;
    {
        Microsoft::WRL::ComPtr<IWICImagingFactory> wic;
        HRESULT hr = CoCreateInstance(CLSID_WICImagingFactory, nullptr, CLSCTX_INPROC_SERVER,
                                      IID_PPV_ARGS(&wic));
        if (SUCCEEDED(hr) && wic) {
            Microsoft::WRL::ComPtr<IWICStream> stream;
            Microsoft::WRL::ComPtr<IWICBitmapEncoder> encoder;
            Microsoft::WRL::ComPtr<IWICBitmapFrameEncode> frame;
            if (SUCCEEDED(wic->CreateStream(&stream)) &&
                SUCCEEDED(stream->InitializeFromFilename(path.c_str(), GENERIC_WRITE)) &&
                SUCCEEDED(wic->CreateEncoder(GUID_ContainerFormatPng, nullptr, &encoder)) &&
                SUCCEEDED(encoder->Initialize(stream.Get(), WICBitmapEncoderNoCache)) &&
                SUCCEEDED(encoder->CreateNewFrame(&frame, nullptr)) &&
                SUCCEEDED(frame->Initialize(nullptr)) &&
                SUCCEEDED(frame->SetSize(width, height))) {
                WICPixelFormatGUID pf = GUID_WICPixelFormat24bppBGR;
                if (SUCCEEDED(frame->SetPixelFormat(&pf)) &&
                    SUCCEEDED(frame->WritePixels(height, width * 3u,
                                                 static_cast<UINT>(bgr24.size()),
                                                 const_cast<BYTE*>(bgr24.data()))) &&
                    SUCCEEDED(frame->Commit()) && SUCCEEDED(encoder->Commit())) {
                    ok = true;
                }
            }
        }
    }  // Release all WIC COM pointers BEFORE CoUninitialize()!
    if (should_uninit) CoUninitialize();
    return ok;
}

}  // namespace

const char* hdr_output_label(HdrOutputMode mode) noexcept {
    switch (mode) {
        case HdrOutputMode::Sdr: return "SDR (BGRA8 Rec.709)";
        case HdrOutputMode::Hdr10: return "HDR10 (10-bit PQ Rec.2020)";
        case HdrOutputMode::ScRgb: return "HDR scRGB (FP16 Linear)";
        default: return "SDR";
    }
}

const char* hdr_output_short_tag(HdrOutputMode mode) noexcept {
    switch (mode) {
        case HdrOutputMode::Sdr: return "SDR";
        case HdrOutputMode::Hdr10: return "HDR10";
        case HdrOutputMode::ScRgb: return "scRGB";
        default: return "SDR";
    }
}

DXGI_FORMAT hdr_swapchain_format(HdrOutputMode mode) noexcept {
    switch (mode) {
        case HdrOutputMode::Hdr10: return DXGI_FORMAT_R10G10B10A2_UNORM;
        case HdrOutputMode::ScRgb: return DXGI_FORMAT_R16G16B16A16_FLOAT;
        case HdrOutputMode::Sdr:
        default: return DXGI_FORMAT_B8G8R8A8_UNORM;
    }
}

DXGI_COLOR_SPACE_TYPE hdr_swapchain_colorspace(HdrOutputMode mode) noexcept {
    switch (mode) {
        case HdrOutputMode::Hdr10: return DXGI_COLOR_SPACE_RGB_FULL_G2084_NONE_P2020;
        case HdrOutputMode::ScRgb: return DXGI_COLOR_SPACE_RGB_FULL_G10_NONE_P709;
        case HdrOutputMode::Sdr:
        default: return DXGI_COLOR_SPACE_RGB_FULL_G22_NONE_P709;
    }
}

std::vector<DisplayHdrInfo> enumerate_display_hdr_info(IDXGIFactory6* factory) {
    std::vector<DisplayHdrInfo> out;
    Microsoft::WRL::ComPtr<IDXGIFactory6> local_fac;
    if (!factory) {
        if (FAILED(CreateDXGIFactory2(0, IID_PPV_ARGS(&local_fac))) || !local_fac) return out;
        factory = local_fac.Get();
    }

    for (UINT ai = 0;; ++ai) {
        Microsoft::WRL::ComPtr<IDXGIAdapter1> adapter;
        if (factory->EnumAdapters1(ai, &adapter) == DXGI_ERROR_NOT_FOUND) break;
        if (!adapter) continue;
        for (UINT oi = 0;; ++oi) {
            Microsoft::WRL::ComPtr<IDXGIOutput> output;
            if (adapter->EnumOutputs(oi, &output) == DXGI_ERROR_NOT_FOUND) break;
            Microsoft::WRL::ComPtr<IDXGIOutput6> out6;
            if (output && SUCCEEDED(output.As(&out6)) && out6) {
                out.push_back(info_from_output6(out6.Get()));
            }
        }
    }
    return out;
}

DisplayHdrInfo query_display_hdr_info(IDXGIFactory6* factory, HWND target_hwnd) {
    HMONITOR target_mon = target_hwnd
                              ? MonitorFromWindow(target_hwnd, MONITOR_DEFAULTTONEAREST)
                              : MonitorFromPoint(POINT{0, 0}, MONITOR_DEFAULTTOPRIMARY);
    auto all = enumerate_display_hdr_info(factory);
    for (const auto& d : all) {
        if (d.monitor == target_mon) return d;
    }
    if (!all.empty()) return all.front();

    DisplayHdrInfo fallback{};
    MONITORINFOEXW mi{};
    mi.cbSize = sizeof(mi);
    if (GetMonitorInfoW(target_mon, &mi)) {
        fallback.device_name = wide_to_utf8(mi.szDevice);
        fallback.monitor = target_mon;
        fallback.bounds = mi.rcMonitor;
        fallback.width = static_cast<UINT>(mi.rcMonitor.right - mi.rcMonitor.left);
        fallback.height = static_cast<UINT>(mi.rcMonitor.bottom - mi.rcMonitor.top);
        fallback.refresh_hz = query_refresh_hz(mi.szDevice);
        fallback.sdr_white_nits = 240.0f;
    }
    return fallback;
}

HdrOutputMode resolve_hdr_output_mode(HdrMode requested, const DisplayHdrInfo& disp) noexcept {
    switch (requested) {
        case HdrMode::Hdr10: return HdrOutputMode::Hdr10;
        case HdrMode::ScRgb: return HdrOutputMode::ScRgb;
        case HdrMode::Off: return HdrOutputMode::Sdr;
        case HdrMode::Auto:
        default:
            return disp.hdr_active ? HdrOutputMode::Hdr10 : HdrOutputMode::Sdr;
    }
}

DXGI_HDR_METADATA_HDR10 build_hdr10_metadata(const DisplayHdrInfo& disp) noexcept {
    DXGI_HDR_METADATA_HDR10 meta{};
    auto to_u16_chrom = [](float v) -> UINT16 {
        return static_cast<UINT16>(std::clamp(std::lround(v * 50000.0f), 0l, 50000l));
    };
    meta.RedPrimary[0] = to_u16_chrom(disp.red_primary[0]);
    meta.RedPrimary[1] = to_u16_chrom(disp.red_primary[1]);
    meta.GreenPrimary[0] = to_u16_chrom(disp.green_primary[0]);
    meta.GreenPrimary[1] = to_u16_chrom(disp.green_primary[1]);
    meta.BluePrimary[0] = to_u16_chrom(disp.blue_primary[0]);
    meta.BluePrimary[1] = to_u16_chrom(disp.blue_primary[1]);
    meta.WhitePoint[0] = to_u16_chrom(disp.white_point[0]);
    meta.WhitePoint[1] = to_u16_chrom(disp.white_point[1]);
    meta.MaxMasteringLuminance =
        static_cast<UINT>(std::clamp(std::lround(disp.max_luminance_nits * 10000.0f), 100000l, 100000000l));
    meta.MinMasteringLuminance =
        static_cast<UINT>(std::clamp(std::lround(disp.min_luminance_nits * 10000.0f), 0l, 50000l));
    meta.MaxContentLightLevel =
        static_cast<UINT16>(std::clamp(std::lround(disp.max_luminance_nits), 80l, 10000l));
    meta.MaxFrameAverageLightLevel =
        static_cast<UINT16>(std::clamp(std::lround(disp.max_full_frame_nits), 80l, 10000l));
    return meta;
}

Rgb3f rec709_to_rec2020(Rgb3f c) noexcept {
    return {
        0.6274040f * c.r + 0.3292820f * c.g + 0.0433136f * c.b,
        0.0690970f * c.r + 0.9195400f * c.g + 0.0113612f * c.b,
        0.0163916f * c.r + 0.0880132f * c.g + 0.8955950f * c.b,
    };
}

Rgb3f rec2020_to_rec709(Rgb3f c) noexcept {
    return {
        1.6604910f * c.r - 0.5876411f * c.g - 0.0728499f * c.b,
        -0.1245505f * c.r + 1.1328999f * c.g - 0.0083494f * c.b,
        -0.0181508f * c.r - 0.1005789f * c.g + 1.1187297f * c.b,
    };
}

float linear_to_pq(float y_norm) noexcept {
    float y = std::clamp(y_norm, 0.0f, 1.0f);
    if (y <= 0.0f) return 0.0f;
    float ym1 = std::pow(y, kPqM1);
    return std::pow(std::clamp((kPqC1 + kPqC2 * ym1) / (1.0f + kPqC3 * ym1), 0.0f, 1.0f), kPqM2);
}

float pq_to_linear(float pq) noexcept {
    float v = std::clamp(pq, 0.0f, 1.0f);
    if (v <= 0.0f) return 0.0f;
    float p = std::pow(v, 1.0f / kPqM2);
    float num = (std::max)(p - kPqC1, 0.0f);
    float den = (std::max)(kPqC2 - kPqC3 * p, 1e-6f);
    return std::pow(num / den, 1.0f / kPqM1);
}

Rgb3f scrgb_to_pq_rec2020(Rgb3f scrgb) noexcept {
    Rgb3f r20 = rec709_to_rec2020(scrgb);
    constexpr float kScRgbToPqNorm = 80.0f / 10000.0f;
    return {
        linear_to_pq(r20.r * kScRgbToPqNorm),
        linear_to_pq(r20.g * kScRgbToPqNorm),
        linear_to_pq(r20.b * kScRgbToPqNorm),
    };
}

Rgb3f pq_rec2020_to_scrgb(Rgb3f pq) noexcept {
    Rgb3f lin20{pq_to_linear(pq.r), pq_to_linear(pq.g), pq_to_linear(pq.b)};
    Rgb3f lin709 = rec2020_to_rec709(lin20);
    constexpr float kPqNormToScRgb = 10000.0f / 80.0f;
    return {
        lin709.r * kPqNormToScRgb,
        lin709.g * kPqNormToScRgb,
        lin709.b * kPqNormToScRgb,
    };
}

float fp16_to_float(uint16_t h) noexcept {
    uint32_t sign = (static_cast<uint32_t>(h & 0x8000u)) << 16u;
    uint32_t exp = (h >> 10u) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t bits = 0;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            // Normalize subnormal
            int e = -14;
            while ((mant & 0x0400u) == 0) {
                mant <<= 1u;
                --e;
            }
            mant &= 0x03FFu;
            bits = sign | (static_cast<uint32_t>(e + 127) << 23u) | (mant << 13u);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13u);
    } else {
        bits = sign | ((exp + 112u) << 23u) | (mant << 13u);
    }
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

bool save_texture_image(ID3D11Device* device,
                        ID3D11DeviceContext* context,
                        ID3D11Texture2D* texture,
                        HdrOutputMode hdr_mode,
                        float sdr_white_nits,
                        const std::filesystem::path& output_path) {
    if (!device || !context || !texture || output_path.empty()) return false;

    D3D11_TEXTURE2D_DESC bd{};
    texture->GetDesc(&bd);
    if (bd.Width == 0 || bd.Height == 0) return false;

    D3D11_TEXTURE2D_DESC sd = bd;
    sd.Usage = D3D11_USAGE_STAGING;
    sd.BindFlags = 0;
    sd.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
    sd.MiscFlags = 0;

    Microsoft::WRL::ComPtr<ID3D11Texture2D> stg;
    if (FAILED(device->CreateTexture2D(&sd, nullptr, &stg))) return false;
    context->CopyResource(stg.Get(), texture);

    D3D11_MAPPED_SUBRESOURCE mb{};
    if (FAILED(context->Map(stg.Get(), 0, D3D11_MAP_READ, 0, &mb))) return false;

    const float white_nits = std::clamp(sdr_white_nits, 80.0f, 480.0f);
    const float scrgb_white = white_nits / 80.0f;
    const float pq_to_sdr_scale = 10000.0f / white_nits;

    std::vector<uint8_t> bgr24(static_cast<size_t>(bd.Width) * bd.Height * 3u, 0);

    auto write_rgb_tonemapped = [&](size_t dst_off, Rgb3f lin709_sdr_norm) {
        // Hue-preserving luminance shoulder tone-mapping: preserves exact SDR midtones AND rich
        // colored HDR highlights (e.g. 1000-nit gold/neon stays vibrant instead of bleaching white!).
        float r0 = (std::max)(lin709_sdr_norm.r, 0.0f);
        float g0 = (std::max)(lin709_sdr_norm.g, 0.0f);
        float b0 = (std::max)(lin709_sdr_norm.b, 0.0f);
        float lum = 0.2126f * r0 + 0.7152f * g0 + 0.0722f * b0;
        float tm_r = r0, tm_g = g0, tm_b = b0;
        if (lum > 1e-5f) {
            float lum_tm = tonemap_hdr_shoulder(lum);
            float scale = lum_tm / lum;
            // Blend 75% hue-preserving luminance scale + 25% per-channel shoulder for natural highlight roll-off
            tm_r = 0.75f * (r0 * scale) + 0.25f * tonemap_hdr_shoulder(r0);
            tm_g = 0.75f * (g0 * scale) + 0.25f * tonemap_hdr_shoulder(g0);
            tm_b = 0.75f * (b0 * scale) + 0.25f * tonemap_hdr_shoulder(b0);
        }
        float r = linear_to_srgb_chan(tm_r);
        float g = linear_to_srgb_chan(tm_g);
        float b = linear_to_srgb_chan(tm_b);
        bgr24[dst_off + 0] = static_cast<uint8_t>(std::clamp(std::lround(b * 255.0f), 0l, 255l));
        bgr24[dst_off + 1] = static_cast<uint8_t>(std::clamp(std::lround(g * 255.0f), 0l, 255l));
        bgr24[dst_off + 2] = static_cast<uint8_t>(std::clamp(std::lround(r * 255.0f), 0l, 255l));
    };

    for (UINT y = 0; y < bd.Height; ++y) {
        const uint8_t* src_row = static_cast<const uint8_t*>(mb.pData) + static_cast<size_t>(y) * mb.RowPitch;
        size_t dst_row = static_cast<size_t>(y) * bd.Width * 3u;
        if (bd.Format == DXGI_FORMAT_B8G8R8A8_UNORM || bd.Format == DXGI_FORMAT_B8G8R8A8_UNORM_SRGB) {
            for (UINT x = 0; x < bd.Width; ++x) {
                bgr24[dst_row + x * 3 + 0] = src_row[x * 4 + 0];
                bgr24[dst_row + x * 3 + 1] = src_row[x * 4 + 1];
                bgr24[dst_row + x * 3 + 2] = src_row[x * 4 + 2];
            }
        } else if (bd.Format == DXGI_FORMAT_R8G8B8A8_UNORM || bd.Format == DXGI_FORMAT_R8G8B8A8_UNORM_SRGB) {
            for (UINT x = 0; x < bd.Width; ++x) {
                bgr24[dst_row + x * 3 + 0] = src_row[x * 4 + 2];
                bgr24[dst_row + x * 3 + 1] = src_row[x * 4 + 1];
                bgr24[dst_row + x * 3 + 2] = src_row[x * 4 + 0];
            }
        } else if (bd.Format == DXGI_FORMAT_R10G10B10A2_UNORM) {
            const uint32_t* p32 = reinterpret_cast<const uint32_t*>(src_row);
            for (UINT x = 0; x < bd.Width; ++x) {
                uint32_t v = p32[x];
                float r = static_cast<float>(v & 0x3FFu) / 1023.0f;
                float g = static_cast<float>((v >> 10u) & 0x3FFu) / 1023.0f;
                float b = static_cast<float>((v >> 20u) & 0x3FFu) / 1023.0f;
                if (hdr_mode == HdrOutputMode::Hdr10) {
                    Rgb3f lin20{pq_to_linear(r), pq_to_linear(g), pq_to_linear(b)};
                    Rgb3f lin709 = rec2020_to_rec709(lin20);
                    write_rgb_tonemapped(dst_row + x * 3, {lin709.r * pq_to_sdr_scale,
                                                           lin709.g * pq_to_sdr_scale,
                                                           lin709.b * pq_to_sdr_scale});
                } else {
                    bgr24[dst_row + x * 3 + 0] = static_cast<uint8_t>(std::clamp(std::lround(b * 255.0f), 0l, 255l));
                    bgr24[dst_row + x * 3 + 1] = static_cast<uint8_t>(std::clamp(std::lround(g * 255.0f), 0l, 255l));
                    bgr24[dst_row + x * 3 + 2] = static_cast<uint8_t>(std::clamp(std::lround(r * 255.0f), 0l, 255l));
                }
            }
        } else if (bd.Format == DXGI_FORMAT_R16G16B16A16_FLOAT) {
            const uint16_t* p16 = reinterpret_cast<const uint16_t*>(src_row);
            for (UINT x = 0; x < bd.Width; ++x) {
                float r = fp16_to_float(p16[x * 4 + 0]);
                float g = fp16_to_float(p16[x * 4 + 1]);
                float b = fp16_to_float(p16[x * 4 + 2]);
                if (!std::isfinite(r)) r = 0.0f;
                if (!std::isfinite(g)) g = 0.0f;
                if (!std::isfinite(b)) b = 0.0f;
                write_rgb_tonemapped(dst_row + x * 3,
                                     {r / scrgb_white, g / scrgb_white, b / scrgb_white});
            }
        }
    }
    context->Unmap(stg.Get(), 0);

    std::error_code ec;
    if (output_path.has_parent_path()) {
        std::filesystem::create_directories(output_path.parent_path(), ec);
    }
    std::string ext = to_lower_ascii(output_path.extension().string());
    if (ext == ".bmp") {
        return write_bgr24_bmp(output_path, bd.Width, bd.Height, bgr24);
    }
    if (write_bgr24_png_wic(output_path, bd.Width, bd.Height, bgr24)) {
        return true;
    }
    // Safe fallback if WIC codec unavailable
    auto bmp_path = output_path;
    bmp_path.replace_extension(".bmp");
    return write_bgr24_bmp(bmp_path, bd.Width, bd.Height, bgr24);
}

std::filesystem::path make_screenshot_path(const std::filesystem::path& dir,
                                           const std::string& tag) {
    std::filesystem::path base = dir;
    if (base.empty()) {
        wchar_t* pics = nullptr;
        if (SUCCEEDED(SHGetKnownFolderPath(FOLDERID_Pictures, 0, nullptr, &pics)) && pics) {
            base = std::filesystem::path(pics) / "npu-play";
            CoTaskMemFree(pics);
        } else {
            base = std::filesystem::current_path() / "screenshots";
        }
    }
    std::time_t now = std::time(nullptr);
    std::tm tm_now{};
    localtime_s(&tm_now, &now);
    char ts[32]{};
    std::strftime(ts, sizeof(ts), "%Y%m%d_%H%M%S", &tm_now);

    std::string clean_tag;
    for (char c : tag) {
        if (std::isalnum(static_cast<unsigned char>(c)) || c == '-' || c == '_') {
            clean_tag.push_back(c);
        } else if (c == ' ') {
            clean_tag.push_back('_');
        }
    }
    if (clean_tag.empty()) clean_tag = "capture";
    return base / ("npu-play_" + std::string(ts) + "_" + clean_tag + ".png");
}

}  // namespace npu_play
