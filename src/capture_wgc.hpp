#pragma once

#include <d3d11.h>
#include <windows.h>
#include <wrl/client.h>

#include <atomic>
#include <cstdint>
#include <memory>
#include <mutex>

namespace npu_play {

struct CapturedFrame {
    Microsoft::WRL::ComPtr<ID3D11Texture2D> texture;
    std::shared_ptr<void> frame_guard;  // Keeps Direct3D11CaptureFrame alive until GPU Pack finishes!
    UINT width = 0;
    UINT height = 0;
    DXGI_FORMAT format = DXGI_FORMAT_B8G8R8A8_UNORM;
    int64_t timestamp_qpc = 0;
    uint64_t sequence = 0;
    uint64_t dropped_since_last = 0;
};

// Windows Graphics Capture (WGC) wrapper using Direct3D11CaptureFramePool::CreateFreeThreaded.
// Supports BOTH SDR (B8G8R8A8UIntNormalized) and Native HDR (R16G16B16A16Float linear scRGB)!
// Enforces:
//   - IsBorderRequired = false (no yellow Windows capture border)
//   - IsCursorCaptureEnabled = false (native hardware cursor = zero cursor lag)
//   - Drop-to-Latest frame policy (never queues stale frames)
class WgcCapture {
public:
    WgcCapture();
    ~WgcCapture();

    WgcCapture(const WgcCapture&) = delete;
    WgcCapture& operator=(const WgcCapture&) = delete;

    // Starts capturing the specified HWND on the given D3D11 device.
    // When hdr_fp16 is true, creates an R16G16B16A16Float frame pool to preserve full-range scRGB HDR
    // highlights & wide-gamut colors (falling back cleanly to BGRA8 if unsupported by OS/driver).
    void start(HWND target_hwnd, ID3D11Device* d3d_device, bool hdr_fp16 = false);
    void stop() noexcept;

    bool is_running() const noexcept { return running_.load(std::memory_order_acquire); }
    bool target_closed() const noexcept { return target_closed_.load(std::memory_order_acquire); }
    bool is_hdr_fp16() const noexcept { return hdr_fp16_.load(std::memory_order_acquire); }
    HANDLE frame_event() const noexcept;

    // Waits up to timeout_ms for a newly arrived frame, always returning ONLY the latest frame.
    // Returns false on timeout or if capture stopped/closed.
    bool acquire_latest_frame(CapturedFrame& out_frame, DWORD timeout_ms = 16);

    // Non-blocking poll for the latest arrived frame.
    bool try_acquire_latest_frame(CapturedFrame& out_frame);

    // Computes pixel-exact D3D11_BOX to crop titlebar/DWM shadow from a captured window frame.
    static bool compute_client_crop_box(HWND target_hwnd,
                                        UINT tex_width,
                                        UINT tex_height,
                                        D3D11_BOX& out_box,
                                        UINT& out_client_w,
                                        UINT& out_client_h);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
    std::atomic<bool> running_{false};
    std::atomic<bool> target_closed_{false};
    std::atomic<bool> hdr_fp16_{false};
};

}  // namespace npu_play
