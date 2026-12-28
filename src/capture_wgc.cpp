#include "capture_wgc.hpp"

#include <dwmapi.h>
#include <dxgi.h>
#include <inspectable.h>
#include <windows.graphics.capture.interop.h>
#include <windows.graphics.directx.direct3d11.interop.h>
#include <winrt/Windows.Foundation.h>
#include <winrt/Windows.Graphics.Capture.h>
#include <winrt/Windows.Graphics.DirectX.Direct3D11.h>
#include <winrt/Windows.Graphics.DirectX.h>
#include <winrt/base.h>

#include <algorithm>
#include <cstdio>
#include <stdexcept>

namespace npu_play {

namespace {

namespace wgc = winrt::Windows::Graphics::Capture;
namespace wgd = winrt::Windows::Graphics::DirectX;
namespace wgd11 = winrt::Windows::Graphics::DirectX::Direct3D11;

wgd11::IDirect3DDevice create_winrt_d3d_device(ID3D11Device* d3d_device) {
    Microsoft::WRL::ComPtr<IDXGIDevice> dxgi_dev;
    HRESULT hr = d3d_device->QueryInterface(IID_PPV_ARGS(&dxgi_dev));
    if (FAILED(hr)) {
        throw std::runtime_error("QueryInterface(IDXGIDevice) failed for WGC interop");
    }
    winrt::com_ptr<::IInspectable> inspectable;
    hr = CreateDirect3D11DeviceFromDXGIDevice(dxgi_dev.Get(), inspectable.put());
    if (FAILED(hr)) {
        throw std::runtime_error("CreateDirect3D11DeviceFromDXGIDevice failed");
    }
    return inspectable.as<wgd11::IDirect3DDevice>();
}

wgc::GraphicsCaptureItem create_capture_item_for_hwnd(HWND hwnd) {
    auto factory = winrt::get_activation_factory<wgc::GraphicsCaptureItem,
                                                 ::IGraphicsCaptureItemInterop>();
    wgc::GraphicsCaptureItem item{nullptr};
    HRESULT hr = factory->CreateForWindow(
        hwnd, winrt::guid_of<ABI::Windows::Graphics::Capture::IGraphicsCaptureItem>(),
        winrt::put_abi(item));
    if (FAILED(hr) || !item) {
        throw std::runtime_error("IGraphicsCaptureItemInterop::CreateForWindow failed (HRESULT " +
                                 std::to_string(hr) + ")");
    }
    return item;
}

Microsoft::WRL::ComPtr<ID3D11Texture2D> texture_from_surface(const wgd11::IDirect3DSurface& surface) {
    auto access = surface.as<::Windows::Graphics::DirectX::Direct3D11::IDirect3DDxgiInterfaceAccess>();
    Microsoft::WRL::ComPtr<ID3D11Texture2D> tex;
    HRESULT hr = access->GetInterface(IID_PPV_ARGS(&tex));
    if (FAILED(hr)) return nullptr;
    return tex;
}

}  // namespace

struct WgcCapture::Impl {
    wgd11::IDirect3DDevice winrt_device{nullptr};
    wgc::GraphicsCaptureItem item{nullptr};
    wgc::Direct3D11CaptureFramePool frame_pool{nullptr};
    wgc::GraphicsCaptureSession session{nullptr};
    winrt::Windows::Graphics::SizeInt32 pool_size{0, 0};
    wgd::DirectXPixelFormat pixel_format = wgd::DirectXPixelFormat::B8G8R8A8UIntNormalized;

    winrt::event_token frame_arrived_token{};
    winrt::event_token closed_token{};

    HANDLE frame_event = nullptr;
    std::mutex mutex;
    wgc::Direct3D11CaptureFrame latest_frame{nullptr};
    uint64_t sequence = 0;
    uint64_t dropped_accumulator = 0;
    int64_t latest_qpc = 0;
};

WgcCapture::WgcCapture() : impl_(std::make_unique<Impl>()) {
    impl_->frame_event = CreateEventW(nullptr, FALSE, FALSE, nullptr);
}

WgcCapture::~WgcCapture() {
    stop();
    if (impl_ && impl_->frame_event) {
        CloseHandle(impl_->frame_event);
        impl_->frame_event = nullptr;
    }
}

void WgcCapture::start(HWND target_hwnd, ID3D11Device* d3d_device, bool hdr_fp16) {
    stop();
    if (!target_hwnd || !IsWindow(target_hwnd)) {
        throw std::runtime_error("WgcCapture::start called with invalid HWND");
    }
    if (!d3d_device) {
        throw std::runtime_error("WgcCapture::start called with null D3D11Device");
    }

    target_closed_.store(false, std::memory_order_release);
    hdr_fp16_.store(false, std::memory_order_release);
    const char* stage = "create_winrt_d3d_device";
    try {
        impl_->winrt_device = create_winrt_d3d_device(d3d_device);
        stage = "create_capture_item_for_hwnd";
        impl_->item = create_capture_item_for_hwnd(target_hwnd);
        stage = "item.Size";
        impl_->pool_size = impl_->item.Size();
        if (impl_->pool_size.Width <= 0 || impl_->pool_size.Height <= 0) {
            for (int attempt = 0; attempt < 10 && (impl_->pool_size.Width <= 0 || impl_->pool_size.Height <= 0); ++attempt) {
                DwmFlush();
                impl_->item = create_capture_item_for_hwnd(target_hwnd);
                impl_->pool_size = impl_->item.Size();
            }
            if (impl_->pool_size.Width <= 0 || impl_->pool_size.Height <= 0) {
                RECT wr{};
                if (GetWindowRect(target_hwnd, &wr) && (wr.right - wr.left) > 0 && (wr.bottom - wr.top) > 0) {
                    impl_->pool_size.Width = wr.right - wr.left;
                    impl_->pool_size.Height = wr.bottom - wr.top;
                } else {
                    throw std::runtime_error("Target window has zero capture size (minimized?)");
                }
            }
        }

        stage = "CreateFreeThreaded";
        // 3-buffer WGC pool prevents DWM capture starvation under heavy 99.9% AAA 3D game load!
        if (hdr_fp16) {
            try {
                impl_->pixel_format = wgd::DirectXPixelFormat::R16G16B16A16Float;
                impl_->frame_pool = wgc::Direct3D11CaptureFramePool::CreateFreeThreaded(
                    impl_->winrt_device, impl_->pixel_format, 3, impl_->pool_size);
                hdr_fp16_.store(true, std::memory_order_release);
            } catch (...) {
                // Safe fallback if driver/OS rejects FP16 WGC capture
                impl_->pixel_format = wgd::DirectXPixelFormat::B8G8R8A8UIntNormalized;
                impl_->frame_pool = wgc::Direct3D11CaptureFramePool::CreateFreeThreaded(
                    impl_->winrt_device, impl_->pixel_format, 3, impl_->pool_size);
                hdr_fp16_.store(false, std::memory_order_release);
            }
        } else {
            impl_->pixel_format = wgd::DirectXPixelFormat::B8G8R8A8UIntNormalized;
            impl_->frame_pool = wgc::Direct3D11CaptureFramePool::CreateFreeThreaded(
                impl_->winrt_device, impl_->pixel_format, 3, impl_->pool_size);
        }

        stage = "CreateCaptureSession";
        impl_->session = impl_->frame_pool.CreateCaptureSession(impl_->item);

        try {
            impl_->session.IsBorderRequired(false);
        } catch (...) {
        }
        try {
            impl_->session.IsCursorCaptureEnabled(false);
        } catch (...) {
        }
    } catch (const winrt::hresult_error& ex) {
        char buf[64]{};
        std::snprintf(buf, sizeof(buf), "0x%08X", static_cast<uint32_t>(ex.code().value));
        throw std::runtime_error(std::string("WGC WinRT error at ") + stage + " (" + buf + "): " +
                                 winrt::to_string(ex.message()));
    }

    impl_->closed_token = impl_->item.Closed([this](auto&&, auto&&) {
        target_closed_.store(true, std::memory_order_release);
        if (impl_ && impl_->frame_event) SetEvent(impl_->frame_event);
    });

    impl_->frame_arrived_token = impl_->frame_pool.FrameArrived(
        [this](const wgc::Direct3D11CaptureFramePool& sender, auto&&) {
            try {
                // Strict Drop-to-Latest policy: drain all ready frames and keep ONLY the newest one!
                wgc::Direct3D11CaptureFrame newest{nullptr};
                uint64_t drained = 0;
                while (auto f = sender.TryGetNextFrame()) {
                    if (newest) {
                        newest.Close();
                        ++drained;
                    }
                    newest = std::move(f);
                }
                if (!newest) return;

                LARGE_INTEGER qpc{};
                QueryPerformanceCounter(&qpc);

                {
                    std::lock_guard<std::mutex> lock(impl_->mutex);
                    if (impl_->latest_frame) {
                        impl_->latest_frame.Close();
                        ++drained;
                    }
                    impl_->latest_frame = std::move(newest);
                    impl_->latest_qpc = qpc.QuadPart;
                    impl_->sequence += 1;
                    impl_->dropped_accumulator += drained;
                }
                SetEvent(impl_->frame_event);
            } catch (...) {
            }
        });

    running_.store(true, std::memory_order_release);
    impl_->session.StartCapture();
}

void WgcCapture::stop() noexcept {
    running_.store(false, std::memory_order_release);
    hdr_fp16_.store(false, std::memory_order_release);
    if (!impl_) return;

    try {
        if (impl_->frame_pool && impl_->frame_arrived_token.value != 0) {
            impl_->frame_pool.FrameArrived(impl_->frame_arrived_token);
            impl_->frame_arrived_token = {};
        }
        if (impl_->item && impl_->closed_token.value != 0) {
            impl_->item.Closed(impl_->closed_token);
            impl_->closed_token = {};
        }
        if (impl_->session) {
            impl_->session.Close();
            impl_->session = nullptr;
        }
        if (impl_->frame_pool) {
            impl_->frame_pool.Close();
            impl_->frame_pool = nullptr;
        }
        impl_->item = nullptr;
        impl_->winrt_device = nullptr;
    } catch (...) {
    }

    {
        std::lock_guard<std::mutex> lock(impl_->mutex);
        if (impl_->latest_frame) {
            try {
                impl_->latest_frame.Close();
            } catch (...) {
            }
            impl_->latest_frame = nullptr;
        }
        impl_->sequence = 0;
        impl_->dropped_accumulator = 0;
    }
    if (impl_->frame_event) ResetEvent(impl_->frame_event);
}

bool WgcCapture::try_acquire_latest_frame(CapturedFrame& out_frame) {
    if (!running_.load(std::memory_order_acquire)) return false;

    wgc::Direct3D11CaptureFrame frame{nullptr};
    uint64_t seq = 0;
    uint64_t dropped = 0;
    int64_t qpc = 0;
    {
        std::lock_guard<std::mutex> lock(impl_->mutex);
        if (!impl_->latest_frame) return false;
        frame = std::move(impl_->latest_frame);
        seq = impl_->sequence;
        dropped = impl_->dropped_accumulator;
        impl_->dropped_accumulator = 0;
        qpc = impl_->latest_qpc;
    }

    winrt::Windows::Graphics::SizeInt32 content_size{0, 0};
    Microsoft::WRL::ComPtr<ID3D11Texture2D> tex;
    bool resized = false;
    try {
        content_size = frame.ContentSize();
        tex = texture_from_surface(frame.Surface());
        resized = (content_size.Width != impl_->pool_size.Width ||
                   content_size.Height != impl_->pool_size.Height);
    } catch (...) {
        try {
            frame.Close();
        } catch (...) {
        }
        return false;
    }

    // Keep Direct3D11CaptureFrame alive until the caller finishes GPU Pack (prevents WGC buffer recycle race!).
    struct FrameHolder {
        wgc::Direct3D11CaptureFrame f{nullptr};
        ~FrameHolder() {
            if (f) {
                try {
                    f.Close();
                } catch (...) {
                }
            }
        }
    };
    auto frame_holder = std::make_shared<FrameHolder>();
    frame_holder->f = std::move(frame);

    if (resized && content_size.Width > 0 && content_size.Height > 0 && impl_->frame_pool) {
        try {
            impl_->pool_size = content_size;
            impl_->frame_pool.Recreate(impl_->winrt_device, impl_->pixel_format, 3, impl_->pool_size);
        } catch (...) {
        }
    }

    if (!tex) return false;
    D3D11_TEXTURE2D_DESC desc{};
    tex->GetDesc(&desc);

    out_frame.texture = std::move(tex);
    out_frame.frame_guard = std::move(frame_holder);
    out_frame.width = (content_size.Width > 0)
                          ? (std::min)(static_cast<UINT>(content_size.Width), desc.Width)
                          : desc.Width;
    out_frame.height = (content_size.Height > 0)
                           ? (std::min)(static_cast<UINT>(content_size.Height), desc.Height)
                           : desc.Height;
    out_frame.format = desc.Format;
    out_frame.timestamp_qpc = qpc;
    out_frame.sequence = seq;
    out_frame.dropped_since_last = dropped;
    return true;
}

HANDLE WgcCapture::frame_event() const noexcept {
    return impl_ ? impl_->frame_event : nullptr;
}

bool WgcCapture::acquire_latest_frame(CapturedFrame& out_frame, DWORD timeout_ms) {
    if (try_acquire_latest_frame(out_frame)) return true;
    if (!running_.load(std::memory_order_acquire) || target_closed_.load(std::memory_order_acquire)) {
        return false;
    }
    DWORD wait_rc = WaitForSingleObject(impl_->frame_event, timeout_ms);
    if (wait_rc == WAIT_OBJECT_0) {
        return try_acquire_latest_frame(out_frame);
    }
    return false;
}

bool WgcCapture::compute_client_crop_box(HWND target_hwnd,
                                         UINT tex_width,
                                         UINT tex_height,
                                         D3D11_BOX& out_box,
                                         UINT& out_client_w,
                                         UINT& out_client_h) {
    if (tex_width == 0 || tex_height == 0) return false;

    RECT client_rc{};
    if (!GetClientRect(target_hwnd, &client_rc)) return false;
    POINT tl{client_rc.left, client_rc.top};
    POINT br{client_rc.right, client_rc.bottom};
    if (!ClientToScreen(target_hwnd, &tl) || !ClientToScreen(target_hwnd, &br)) return false;

    RECT win_rc{};
    if (FAILED(DwmGetWindowAttribute(target_hwnd, DWMWA_EXTENDED_FRAME_BOUNDS, &win_rc,
                                     sizeof(win_rc)))) {
        if (!GetWindowRect(target_hwnd, &win_rc)) return false;
    }

    LONG left = (std::max<LONG>)(0, tl.x - win_rc.left);
    LONG top = (std::max<LONG>)(0, tl.y - win_rc.top);
    LONG right = (std::min<LONG>)(static_cast<LONG>(tex_width), br.x - win_rc.left);
    LONG bottom = (std::min<LONG>)(static_cast<LONG>(tex_height), br.y - win_rc.top);

    if (right <= left || bottom <= top) {
        left = 0;
        top = 0;
        right = static_cast<LONG>(tex_width);
        bottom = static_cast<LONG>(tex_height);
    }

    out_box.left = static_cast<UINT>(left);
    out_box.top = static_cast<UINT>(top);
    out_box.front = 0;
    out_box.right = static_cast<UINT>(right);
    out_box.bottom = static_cast<UINT>(bottom);
    out_box.back = 1;
    out_client_w = out_box.right - out_box.left;
    out_client_h = out_box.bottom - out_box.top;
    return out_client_w > 0 && out_client_h > 0;
}

}  // namespace npu_play
