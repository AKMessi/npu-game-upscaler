#include "bench_harness.hpp"

#include "capture_wgc.hpp"
#include "d3d_pipeline.hpp"
#include "graph_cache.hpp"
#include "npu_runner.hpp"
#include "overlay_window.hpp"

#include <d3d11.h>
#include <d3dcompiler.h>
#include <dxgi1_6.h>
#include <wrl/client.h>

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <vector>

namespace npu_play {

namespace {

using Clock = std::chrono::steady_clock;

double ms_since(Clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

// Synthetic animated 3D-like game test pattern shader:
//   - Moving high-contrast diagonal checker/foliage lines (exercises SR edge sharpness)
//   - Smooth sky/horizon gradient (exercises triangular dithering anti-banding)
//   - Rock-solid static HUD bar + crosshair (exercises Anti-Shimmer Temporal Stabilizer!)
constexpr const char* kSynthGameHlsl = R"(
cbuffer AnimCB : register(b0) {
    float2 res;
    float timeSec;
    float hdrMode;
};
struct VSOut { float4 pos : SV_Position; float2 uv : TEXCOORD0; };
VSOut VSMain(uint vid : SV_VertexID) {
    VSOut o;
    float2 uv = float2((vid << 1) & 2, vid & 2);
    o.uv = uv;
    o.pos = float4(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, 0.0, 1.0);
    return o;
}
float4 PSMain(VSOut i) : SV_Target {
    float2 p = i.uv * res;
    float2 uv = i.uv;

    float3 col = lerp(float3(0.04, 0.07, 0.14), float3(0.18, 0.28, 0.36), uv.y);

    float t = timeSec * 1.35;
    float2 q = uv - float2(0.5 + 0.18 * sin(t), 0.5 + 0.12 * cos(t * 0.7));
    float ang = t * 0.6;
    float ca = cos(ang), sa = sin(ang);
    float2 rq = float2(ca * q.x - sa * q.y, sa * q.x + ca * q.y);
    float grid = step(0.86, frac(rq.x * 22.0)) + step(0.86, frac(rq.y * 22.0));
    float ring = smoothstep(0.32, 0.315, length(q)) - smoothstep(0.14, 0.135, length(q));

    if (hdrMode > 0.5) {
        // True linear scRGB HDR scene (1.0 = 80 nits):
        //   - Deep 2-32 nit OLED sky gradient
        //   - 1000-nit (12.5 scRGB) golden specular ring + 500-nit (6.25) neon core
        //   - Wide-gamut Rec.2020 crimson badge (negative scRGB green/blue!)
        col = lerp(float3(0.02, 0.04, 0.10), float3(0.15, 0.28, 0.42), uv.y);
        col = lerp(col, float3(12.5, 9.2, 2.2), saturate(grid) * ring);
        float diag = sin((rq.x + rq.y) * 140.0);
        if (length(q) < 0.13) {
            col = (diag > 0.0) ? float3(0.5, 6.25, 5.4) : float3(0.02, 0.04, 0.07);
        }
        if (p.x >= 24.0 && p.x <= 120.0 && p.y >= 64.0 && p.y <= 116.0) {
            col = float3(2.8, -0.35, -0.15);
        }
        float2 dc = abs(p - res * 0.5);
        if ((dc.x < 1.0 && dc.y < 14.0 && dc.y > 3.0) || (dc.y < 1.0 && dc.x < 14.0 && dc.x > 3.0)) {
            col = float3(3.0, 3.0, 3.0);
        }
        if (p.x >= 20.0 && p.x <= 220.0 && p.y >= res.y - 42.0 && p.y <= res.y - 18.0) {
            bool border = (p.x < 22.0 || p.x > 218.0 || p.y < res.y - 40.0 || p.y > res.y - 20.0);
            col = border ? float3(2.6, 2.8, 3.0) : ((p.x < 165.0) ? float3(0.25, 2.2, 0.85) : float3(0.08, 0.10, 0.14));
        }
        return float4(col, 1.0);
    }

    col = lerp(col, float3(0.92, 0.74, 0.25), saturate(grid) * ring);
    float diag = sin((rq.x + rq.y) * 140.0);
    if (length(q) < 0.13) {
        col = (diag > 0.0) ? float3(0.10, 0.90, 0.78) : float3(0.06, 0.10, 0.15);
    }

    float2 dc = abs(p - res * 0.5);
    if ((dc.x < 1.0 && dc.y < 14.0 && dc.y > 3.0) || (dc.y < 1.0 && dc.x < 14.0 && dc.x > 3.0)) {
        col = float3(0.95, 0.98, 1.0);
    }
    if (p.x >= 20.0 && p.x <= 220.0 && p.y >= res.y - 42.0 && p.y <= res.y - 18.0) {
        bool border = (p.x < 22.0 || p.x > 218.0 || p.y < res.y - 40.0 || p.y > res.y - 20.0);
        col = border ? float3(0.85, 0.92, 1.0) : ((p.x < 165.0) ? float3(0.15, 0.80, 0.42) : float3(0.12, 0.15, 0.20));
    }
    return float4(col, 1.0);
}
)";

struct alignas(16) SynthCB {
    float res[2];
    float time_sec;
    float hdr_mode;
};

class SyntheticGameWindow {
public:
    SyntheticGameWindow(UINT w, UINT h, bool hdr_fp16 = false)
        : width_(w), height_(h), hdr_fp16_(hdr_fp16) {}
    ~SyntheticGameWindow() { stop(); }

    void start() {
        ready_event_ = CreateEventW(nullptr, TRUE, FALSE, nullptr);
        frame_event_ = CreateEventW(nullptr, FALSE, FALSE, nullptr);
        req_event_ = CreateEventW(nullptr, FALSE, FALSE, nullptr);
        stop_flag_.store(false, std::memory_order_release);
        thread_ = std::thread([this]() { run_thread(); });
        DWORD wrc = WaitForSingleObject(ready_event_, 5000);
        CloseHandle(ready_event_);
        ready_event_ = nullptr;
        if (wrc == WAIT_TIMEOUT) {
            stop();
            throw std::runtime_error("SyntheticGameWindow timed out waiting for first 3 frames");
        }
        if (!error_.empty()) {
            stop();
            throw std::runtime_error("Synthetic test game window failed: " + error_);
        }
    }

    void stop() noexcept {
        stop_flag_.store(true, std::memory_order_release);
        if (req_event_) SetEvent(req_event_);
        if (thread_.joinable()) thread_.join();
        if (frame_event_) {
            CloseHandle(frame_event_);
            frame_event_ = nullptr;
        }
        if (req_event_) {
            CloseHandle(req_event_);
            req_event_ = nullptr;
        }
    }

    void enable_lockstep_pacing() noexcept { lockstep_.store(true, std::memory_order_release); }
    bool produce_next_frame(DWORD timeout_ms) const noexcept {
        if (!req_event_ || !frame_event_) return false;
        SetEvent(req_event_);
        return WaitForSingleObject(frame_event_, timeout_ms) == WAIT_OBJECT_0;
    }

    HWND hwnd() const noexcept { return hwnd_.load(std::memory_order_acquire); }
    HANDLE shared_texture_handle() const noexcept {
        return shared_handle_.load(std::memory_order_acquire);
    }
    bool wait_for_frame(DWORD timeout_ms) const noexcept {
        return frame_event_ && (WaitForSingleObject(frame_event_, timeout_ms) == WAIT_OBJECT_0);
    }
    uint64_t rendered_frames() const noexcept { return frames_.load(std::memory_order_acquire); }

private:
    static LRESULT CALLBACK proc(HWND h, UINT m, WPARAM w, LPARAM l) {
        if (m == WM_CLOSE) {
            DestroyWindow(h);
            return 0;
        }
        return DefWindowProcW(h, m, w, l);
    }

    void run_thread() {
        try {
            WNDCLASSEXW wc{};
            wc.cbSize = sizeof(wc);
            wc.lpfnWndProc = &SyntheticGameWindow::proc;
            wc.hInstance = GetModuleHandleW(nullptr);
            wc.lpszClassName = L"NpuPlaySynthGameClass";
            RegisterClassExW(&wc);

            RECT rc{0, 0, static_cast<LONG>(width_), static_cast<LONG>(height_)};
            DWORD style = WS_OVERLAPPED | WS_CAPTION | WS_SYSMENU | WS_VISIBLE;
            AdjustWindowRectEx(&rc, style, FALSE, 0);
            HWND h = CreateWindowExW(0, wc.lpszClassName, L"npu-play synthetic test game", style,
                                     40, 40, rc.right - rc.left, rc.bottom - rc.top, nullptr,
                                     nullptr, GetModuleHandleW(nullptr), nullptr);
            if (!h) throw std::runtime_error("CreateWindowExW failed");
            ShowWindow(h, SW_SHOWNOACTIVATE);
            UpdateWindow(h);

            Microsoft::WRL::ComPtr<IDXGIFactory6> fac;
            CreateDXGIFactory2(0, IID_PPV_ARGS(&fac));
            BOOL tearing = FALSE;
            if (fac) {
                fac->CheckFeatureSupport(DXGI_FEATURE_PRESENT_ALLOW_TEARING, &tearing,
                                         sizeof(tearing));
            }

            Microsoft::WRL::ComPtr<ID3D11Device> dev;
            Microsoft::WRL::ComPtr<ID3D11DeviceContext> ctx;
            D3D_FEATURE_LEVEL fl{};
            if (FAILED(D3D11CreateDevice(nullptr, D3D_DRIVER_TYPE_HARDWARE, nullptr, 0, nullptr, 0,
                                         D3D11_SDK_VERSION, &dev, &fl, &ctx))) {
                throw std::runtime_error("D3D11CreateDevice failed for synthetic game");
            }

            DXGI_FORMAT game_fmt =
                hdr_fp16_ ? DXGI_FORMAT_R16G16B16A16_FLOAT : DXGI_FORMAT_B8G8R8A8_UNORM;
            DXGI_SWAP_CHAIN_DESC1 scd{};
            scd.Width = width_;
            scd.Height = height_;
            scd.Format = game_fmt;
            scd.SampleDesc.Count = 1;
            scd.BufferUsage = DXGI_USAGE_RENDER_TARGET_OUTPUT;
            scd.BufferCount = 2;
            scd.SwapEffect = DXGI_SWAP_EFFECT_FLIP_DISCARD;
            scd.Flags = tearing ? DXGI_SWAP_CHAIN_FLAG_ALLOW_TEARING : 0u;

            Microsoft::WRL::ComPtr<IDXGISwapChain1> sc;
            if (FAILED(fac->CreateSwapChainForHwnd(dev.Get(), h, &scd, nullptr, nullptr, &sc))) {
                throw std::runtime_error("CreateSwapChainForHwnd failed for synthetic game");
            }
            if (hdr_fp16_) {
                Microsoft::WRL::ComPtr<IDXGISwapChain3> sc3;
                if (SUCCEEDED(sc.As(&sc3)) && sc3) {
                    UINT sup = 0;
                    if (SUCCEEDED(sc3->CheckColorSpaceSupport(DXGI_COLOR_SPACE_RGB_FULL_G10_NONE_P709,
                                                              &sup)) &&
                        (sup & DXGI_SWAP_CHAIN_COLOR_SPACE_SUPPORT_FLAG_PRESENT) != 0) {
                        sc3->SetColorSpace1(DXGI_COLOR_SPACE_RGB_FULL_G10_NONE_P709);
                    }
                }
            }

            Microsoft::WRL::ComPtr<ID3D11Texture2D> bb;
            sc->GetBuffer(0, IID_PPV_ARGS(&bb));
            Microsoft::WRL::ComPtr<ID3D11RenderTargetView> rtv;
            dev->CreateRenderTargetView(bb.Get(), nullptr, &rtv);

            // Also mirror each frame to a shared GPU texture for cross-device
            // capture fallback when benchmarking on a non-active/headless Windows desktop.
            D3D11_TEXTURE2D_DESC shd{};
            shd.Width = width_;
            shd.Height = height_;
            shd.MipLevels = 1;
            shd.ArraySize = 1;
            shd.Format = game_fmt;
            shd.SampleDesc.Count = 1;
            shd.Usage = D3D11_USAGE_DEFAULT;
            shd.BindFlags = D3D11_BIND_RENDER_TARGET | D3D11_BIND_SHADER_RESOURCE;
            shd.MiscFlags = D3D11_RESOURCE_MISC_SHARED;
            Microsoft::WRL::ComPtr<ID3D11Texture2D> shared_tex;
            if (SUCCEEDED(dev->CreateTexture2D(&shd, nullptr, &shared_tex)) && shared_tex) {
                Microsoft::WRL::ComPtr<IDXGIResource> dxgi_res;
                HANDLE sh = nullptr;
                if (SUCCEEDED(shared_tex.As(&dxgi_res)) &&
                    SUCCEEDED(dxgi_res->GetSharedHandle(&sh))) {
                    shared_handle_.store(sh, std::memory_order_release);
                }
            }

            Microsoft::WRL::ComPtr<ID3DBlob> vsb, psb, err;
            D3DCompile(kSynthGameHlsl, std::strlen(kSynthGameHlsl), "synth", nullptr, nullptr,
                       "VSMain", "vs_5_0", D3DCOMPILE_OPTIMIZATION_LEVEL3, 0, &vsb, &err);
            D3DCompile(kSynthGameHlsl, std::strlen(kSynthGameHlsl), "synth", nullptr, nullptr,
                       "PSMain", "ps_5_0", D3DCOMPILE_OPTIMIZATION_LEVEL3, 0, &psb, &err);
            Microsoft::WRL::ComPtr<ID3D11VertexShader> vs;
            Microsoft::WRL::ComPtr<ID3D11PixelShader> ps;
            dev->CreateVertexShader(vsb->GetBufferPointer(), vsb->GetBufferSize(), nullptr, &vs);
            dev->CreatePixelShader(psb->GetBufferPointer(), psb->GetBufferSize(), nullptr, &ps);

            D3D11_BUFFER_DESC cbd{};
            cbd.ByteWidth = sizeof(SynthCB);
            cbd.Usage = D3D11_USAGE_DYNAMIC;
            cbd.BindFlags = D3D11_BIND_CONSTANT_BUFFER;
            cbd.CPUAccessFlags = D3D11_CPU_ACCESS_WRITE;
            Microsoft::WRL::ComPtr<ID3D11Buffer> cb;
            dev->CreateBuffer(&cbd, nullptr, &cb);

            hwnd_.store(h, std::memory_order_release);

            auto t0 = Clock::now();
            bool signaled = false;
            while (!stop_flag_.load(std::memory_order_acquire) && IsWindow(h)) {
                MSG msg{};
                while (PeekMessageW(&msg, nullptr, 0, 0, PM_REMOVE)) {
                    TranslateMessage(&msg);
                    DispatchMessageW(&msg);
                }

                D3D11_MAPPED_SUBRESOURCE m{};
                if (SUCCEEDED(ctx->Map(cb.Get(), 0, D3D11_MAP_WRITE_DISCARD, 0, &m))) {
                    SynthCB data{};
                    data.res[0] = static_cast<float>(width_);
                    data.res[1] = static_cast<float>(height_);
                    data.time_sec = static_cast<float>(
                        std::chrono::duration<double>(Clock::now() - t0).count());
                    data.hdr_mode = hdr_fp16_ ? 1.0f : 0.0f;
                    std::memcpy(m.pData, &data, sizeof(data));
                    ctx->Unmap(cb.Get(), 0);
                }

                D3D11_VIEWPORT vp{0.0f, 0.0f, static_cast<float>(width_),
                                  static_cast<float>(height_), 0.0f, 1.0f};
                ctx->RSSetViewports(1, &vp);
                ID3D11RenderTargetView* rtvs[] = {rtv.Get()};
                ctx->OMSetRenderTargets(1, rtvs, nullptr);
                ctx->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
                ctx->VSSetShader(vs.Get(), nullptr, 0);
                ctx->PSSetShader(ps.Get(), nullptr, 0);
                ID3D11Buffer* cbs[] = {cb.Get()};
                ctx->PSSetConstantBuffers(0, 1, cbs);
                ctx->Draw(3, 0);

                if (shared_tex) {
                    ctx->CopyResource(shared_tex.Get(), bb.Get());
                }
                sc->Present(0, tearing ? DXGI_PRESENT_ALLOW_TEARING : 0u);
                ctx->Flush();
                SetEvent(frame_event_);

                uint64_t f = frames_.fetch_add(1, std::memory_order_relaxed) + 1;
                if (!signaled && f >= 3) {
                    signaled = true;
                    SetEvent(ready_event_);
                }
                // Yield without triggering Windows' 15.6 ms Sleep(1) timer quantization stall.
                if (lockstep_.load(std::memory_order_acquire)) {
                    WaitForSingleObject(req_event_, 50);
                } else {
                    SwitchToThread();
                }
            }
            if (!signaled && ready_event_) SetEvent(ready_event_);

            DestroyWindow(h);
        } catch (const std::exception& ex) {
            error_ = ex.what();
            if (ready_event_) SetEvent(ready_event_);
        }
    }

    UINT width_ = 960;
    UINT height_ = 540;
    bool hdr_fp16_ = false;
    HANDLE ready_event_ = nullptr;
    HANDLE frame_event_ = nullptr;
    HANDLE req_event_ = nullptr;
    std::atomic<bool> lockstep_{false};
    std::atomic<HWND> hwnd_{nullptr};
    std::atomic<HANDLE> shared_handle_{nullptr};
    std::atomic<bool> stop_flag_{false};
    std::atomic<uint64_t> frames_{0};
    std::string error_;
    std::thread thread_;
};

// Realistic AAA 3D game GPU load simulator for --gpu-stress:
// Runs a ~12-16 ms/frame 1600x900 fragment shader with 2 frames in flight (matching Mad Max ~60 FPS!)
// on a separate D3D11 device, AND measures its OWN FPS & frame pacing BEFORE vs DURING npu-play!
constexpr const char* kGpuStressHlsl = R"(
cbuffer StressCB : register(b0) { float timeSec; float3 pad; };
struct VSOut { float4 pos : SV_Position; float2 uv : TEXCOORD0; };
VSOut VSMain(uint vid : SV_VertexID) {
    VSOut o;
    float2 uv = float2((vid << 1) & 2, vid & 2);
    o.uv = uv;
    o.pos = float4(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, 0.0, 1.0);
    return o;
}
float4 PSMain(VSOut i) : SV_Target {
    float2 p = i.uv * 4.0 - 2.0;
    float3 acc = 0.0;
    [loop]
    for (int k = 0; k < 220; ++k) {
        float fk = float(k) * 0.13 + timeSec;
        p = float2(p.x * 0.9523 - p.y * 0.3050, p.x * 0.3050 + p.y * 0.9523);
        acc += float3(sin(p.x * 5.0 + fk), cos(p.y * 5.0 - fk), sin((p.x + p.y) * 3.0 + fk));
    }
    return float4(frac(acc * 0.02), 1.0);
}
)";

class HeavyGpuStressLoader {
public:
    ~HeavyGpuStressLoader() { stop(); }

    void start() {
        stop_flag_.store(false, std::memory_order_release);
        frames_.store(0, std::memory_order_release);
        recording_.store(false, std::memory_order_release);
        {
            std::lock_guard<std::mutex> lk(mtx_);
            recorded_ms_.clear();
        }
        thread_ = std::thread([this]() { run(); });
    }

    void stop() noexcept {
        stop_flag_.store(true, std::memory_order_release);
        if (thread_.joinable()) thread_.join();
    }

    uint64_t frame_count() const noexcept { return frames_.load(std::memory_order_acquire); }

    void begin_recording() {
        std::lock_guard<std::mutex> lk(mtx_);
        recorded_ms_.clear();
        recording_.store(true, std::memory_order_release);
    }

    std::vector<double> end_recording() {
        recording_.store(false, std::memory_order_release);
        std::lock_guard<std::mutex> lk(mtx_);
        return recorded_ms_;
    }

private:
    void run() {
        Microsoft::WRL::ComPtr<ID3D11Device> dev;
        Microsoft::WRL::ComPtr<ID3D11DeviceContext> ctx;
        D3D_FEATURE_LEVEL fl{};
        if (FAILED(D3D11CreateDevice(nullptr, D3D_DRIVER_TYPE_HARDWARE, nullptr, 0, nullptr, 0,
                                     D3D11_SDK_VERSION, &dev, &fl, &ctx))) {
            return;
        }
        // Simulate normal game GPU thread priority below npu-play's +2 thread priority.
        Microsoft::WRL::ComPtr<IDXGIDevice> dxgi_dev;
        if (SUCCEEDED(dev.As(&dxgi_dev)) && dxgi_dev) {
            dxgi_dev->SetGPUThreadPriority(-4);
        }
        D3D11_TEXTURE2D_DESC td{};
        td.Width = 1600;
        td.Height = 900;
        td.MipLevels = 1;
        td.ArraySize = 1;
        td.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
        td.SampleDesc.Count = 1;
        td.Usage = D3D11_USAGE_DEFAULT;
        td.BindFlags = D3D11_BIND_RENDER_TARGET;
        Microsoft::WRL::ComPtr<ID3D11Texture2D> rt;
        Microsoft::WRL::ComPtr<ID3D11RenderTargetView> rtv;
        if (FAILED(dev->CreateTexture2D(&td, nullptr, &rt)) ||
            FAILED(dev->CreateRenderTargetView(rt.Get(), nullptr, &rtv))) {
            return;
        }
        Microsoft::WRL::ComPtr<ID3DBlob> vsb, psb, err;
        if (FAILED(D3DCompile(kGpuStressHlsl, std::strlen(kGpuStressHlsl), "stress", nullptr,
                              nullptr, "VSMain", "vs_5_0", D3DCOMPILE_OPTIMIZATION_LEVEL3, 0, &vsb,
                              &err)) ||
            FAILED(D3DCompile(kGpuStressHlsl, std::strlen(kGpuStressHlsl), "stress", nullptr,
                              nullptr, "PSMain", "ps_5_0", D3DCOMPILE_OPTIMIZATION_LEVEL3, 0, &psb,
                              &err))) {
            return;
        }
        Microsoft::WRL::ComPtr<ID3D11VertexShader> vs;
        Microsoft::WRL::ComPtr<ID3D11PixelShader> ps;
        dev->CreateVertexShader(vsb->GetBufferPointer(), vsb->GetBufferSize(), nullptr, &vs);
        dev->CreatePixelShader(psb->GetBufferPointer(), psb->GetBufferSize(), nullptr, &ps);

        D3D11_BUFFER_DESC cbd{};
        cbd.ByteWidth = 16;
        cbd.Usage = D3D11_USAGE_DYNAMIC;
        cbd.BindFlags = D3D11_BIND_CONSTANT_BUFFER;
        cbd.CPUAccessFlags = D3D11_CPU_ACCESS_WRITE;
        Microsoft::WRL::ComPtr<ID3D11Buffer> cb;
        dev->CreateBuffer(&cbd, nullptr, &cb);

        D3D11_QUERY_DESC qd{D3D11_QUERY_EVENT, 0};
        Microsoft::WRL::ComPtr<ID3D11Query> q[2];
        dev->CreateQuery(&qd, &q[0]);
        dev->CreateQuery(&qd, &q[1]);
        HANDLE wait_timer = CreateWaitableTimerExW(
            nullptr, nullptr, CREATE_WAITABLE_TIMER_HIGH_RESOLUTION, TIMER_ALL_ACCESS);

        int qi = 0;
        int issued = 0;
        auto t0 = Clock::now();
        auto last_done = Clock::now();
        while (!stop_flag_.load(std::memory_order_acquire)) {
            D3D11_MAPPED_SUBRESOURCE m{};
            if (SUCCEEDED(ctx->Map(cb.Get(), 0, D3D11_MAP_WRITE_DISCARD, 0, &m))) {
                float v[4] = {static_cast<float>(std::chrono::duration<double>(Clock::now() - t0).count()),
                              0.0f, 0.0f, 0.0f};
                std::memcpy(m.pData, v, sizeof(v));
                ctx->Unmap(cb.Get(), 0);
            }
            D3D11_VIEWPORT vp{0.0f, 0.0f, 1600.0f, 900.0f, 0.0f, 1.0f};
            ctx->RSSetViewports(1, &vp);
            ID3D11RenderTargetView* rtvs[] = {rtv.Get()};
            ctx->OMSetRenderTargets(1, rtvs, nullptr);
            ctx->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
            ctx->VSSetShader(vs.Get(), nullptr, 0);
            ctx->PSSetShader(ps.Get(), nullptr, 0);
            ID3D11Buffer* cbs[] = {cb.Get()};
            ctx->PSSetConstantBuffers(0, 1, cbs);
            ctx->Draw(3, 0);
            ctx->End(q[qi].Get());
            ctx->Flush();
            qi ^= 1;
            ++issued;
            if (issued >= 2) {
                BOOL done = FALSE;
                while (!stop_flag_.load(std::memory_order_acquire) &&
                       ctx->GetData(q[qi].Get(), &done, sizeof(done), 0) == S_FALSE) {
                    if (wait_timer) {
                        LARGE_INTEGER due{};
                        due.QuadPart = -5000;  // 0.5 ms wait
                        SetWaitableTimer(wait_timer, &due, 0, nullptr, nullptr, FALSE);
                        WaitForSingleObject(wait_timer, 2);
                    } else {
                        Sleep(1);
                    }
                }
                auto now = Clock::now();
                double dt = ms_since(last_done);
                last_done = now;
                frames_.fetch_add(1, std::memory_order_release);
                if (recording_.load(std::memory_order_acquire)) {
                    std::lock_guard<std::mutex> lk(mtx_);
                    recorded_ms_.push_back(dt);
                }
            }
        }
        if (wait_timer) CloseHandle(wait_timer);
    }

    std::atomic<bool> stop_flag_{false};
    std::atomic<uint64_t> frames_{0};
    std::atomic<bool> recording_{false};
    std::mutex mtx_;
    std::vector<double> recorded_ms_;
    std::thread thread_;
};

}  // namespace

BenchReport run_end_to_end_benchmark(const AppConfig& cfg, const BenchOptions& opts) {
    BenchReport report{};
    report.src_w = opts.width;
    report.src_h = opts.height;
    report.preset_name = preset_name(opts.preset);

    HeavyGpuStressLoader stress_loader;
    if (opts.gpu_stress) {
        stress_loader.start();
        Sleep(250);
        uint64_t bf0 = stress_loader.frame_count();
        auto bt0 = Clock::now();
        Sleep(650);
        uint64_t bf1 = stress_loader.frame_count();
        double bdur = ms_since(bt0) / 1000.0;
        if (bdur > 0.0) {
            report.stress_game_baseline_fps = static_cast<double>(bf1 - bf0) / bdur;
        }
    }

    // 1. Initialize D3D11 pipeline first so we can query DXGI 1.6 HDR display capabilities
    D3DPipeline pipe;
    pipe.initialize_device();
    DisplayHdrInfo disp_hdr = query_display_hdr_info(pipe.factory(), nullptr);
    HdrOutputMode requested_hdr = resolve_hdr_output_mode(opts.hdr_mode, disp_hdr);
    bool want_hdr_fp16 = (requested_hdr != HdrOutputMode::Sdr);

    // 2. Launch live animated D3D11 synthetic game window (BGRA8 SDR or R16G16B16A16_FLOAT HDR scRGB!)
    SyntheticGameWindow game(opts.width, opts.height, want_hdr_fp16);
    game.start();
    HWND game_hwnd = game.hwnd();

    // 3. Create real borderless topmost click-through overlay + FLIP_DISCARD waitable swapchain
    OverlayWindow overlay;
    overlay.create_for_monitor_of(game_hwnd, /*visible=*/true,
                                  /*exclude_from_capture=*/!cfg.allow_screen_capture);
    report.disp_w = overlay.width();
    report.disp_h = overlay.height();

    pipe.create_swap_chain(overlay.hwnd(), overlay.width(), overlay.height(), cfg.allow_tearing,
                           opts.vblank_paced, requested_hdr, &disp_hdr);
    report.vblank_paced = pipe.vblank_paced();
    report.hdr_output_mode = pipe.active_hdr_mode();

    // 4. Initialize Hexagon NPU runner (if NPU preset) with strict zero CPU fallback proof
    std::unique_ptr<OrtQnnUpscaler> npu_runner;
    UINT npu_in_w = opts.width;
    UINT npu_in_h = opts.height;
    UINT npu_out_w = opts.width * 2;
    UINT npu_out_h = opts.height * 2;

    if (preset_uses_npu(opts.preset)) {
        auto model_path =
            opts.model_override.empty() ? cfg.resolve_model_path(opts.preset) : opts.model_override;
        auto contract = inspect_onnx_contract(model_path);
        choose_npu_input_dims(opts.width, opts.height, contract.scale, npu_in_w, npu_in_h);

        OrtQnnUpscaler::Options nopts;
        nopts.source_onnx = model_path;
        nopts.cache_dir = cfg.resolve_cache_dir();
        nopts.input_width = static_cast<int>(npu_in_w);
        nopts.input_height = static_cast<int>(npu_in_h);
        nopts.htp_performance_mode = cfg.htp_performance_mode;
        nopts.verbose = opts.verbose;
        npu_runner = std::make_unique<OrtQnnUpscaler>(nopts);

        npu_out_w = static_cast<UINT>(npu_runner->output_width());
        npu_out_h = static_cast<UINT>(npu_runner->output_height());
        report.model_name = model_path.filename().string();
        report.context_cache_hit = npu_runner->evidence().context_cache_hit;
        report.startup_ms = npu_runner->evidence().startup_total_ms;
        auto it = npu_runner->evidence().executed_kernels.find("QNNExecutionProvider");
        report.qnn_kernels = (it != npu_runner->evidence().executed_kernels.end()) ? it->second : 0;
    } else {
        report.model_name = "none (pure HLSL GPU)";
        npu_in_w = 0;
        npu_in_h = 0;
        npu_out_w = 0;
        npu_out_h = 0;
    }

    report.npu_in_w = npu_in_w;
    report.npu_in_h = npu_in_h;
    report.npu_out_w = npu_out_w;
    report.npu_out_h = npu_out_h;

    // 5. Start real WGC capture (BGRA8 or R16G16B16A16_FLOAT HDR); fall back cleanly to Shared Surface if headless
    WgcCapture capture;
    bool using_wgc = false;
    Microsoft::WRL::ComPtr<ID3D11Texture2D> shared_game_tex;
    bool capture_fp16 = false;
    try {
        capture.start(game_hwnd, pipe.device(), want_hdr_fp16 && pipe.active_hdr_mode() != HdrOutputMode::Sdr);
        using_wgc = true;
        capture_fp16 = capture.is_hdr_fp16();
        report.capture_backend = capture_fp16
                                     ? "WGC (CreateFreeThreaded, R16G16B16A16_FLOAT HDR scRGB)"
                                     : "WGC (CreateFreeThreaded, B8G8R8A8_UNORM SDR)";
    } catch (const std::exception& ex) {
        std::string msg = ex.what();
        if (msg.find("0x8007139F") != std::string::npos && game.shared_texture_handle()) {
            HRESULT hr = pipe.device()->OpenSharedResource(game.shared_texture_handle(),
                                                           IID_PPV_ARGS(&shared_game_tex));
            if (FAILED(hr) || !shared_game_tex) {
                throw;
            }
            capture_fp16 = want_hdr_fp16 && (pipe.active_hdr_mode() != HdrOutputMode::Sdr);
            report.capture_backend =
                capture_fp16
                    ? "Cross-Device Shared D3D11 R16G16B16A16_FLOAT HDR (non-active desktop)"
                    : "Cross-Device Shared D3D11 BGRA8 (non-active desktop; WGC requires Default desktop)";
        } else {
            throw;
        }
    }

    pipe.set_hdr_capture_active(capture_fp16);
    report.hdr_capture_fp16 = capture_fp16;
    pipe.ensure_frame_resources(opts.width, opts.height, npu_in_w, npu_in_h, npu_out_w, npu_out_h,
                                cfg.fit_mode);
    report.uma_input = pipe.uma_input_active();
    report.uma_output = pipe.uma_output_active();

    VisualState vstate{};
    vstate.preset = opts.preset;
    vstate.split_reference = cfg.split_reference;
    vstate.fit_mode = cfg.fit_mode;
    vstate.rcas_sharpness = opts.rcas_sharpness;
    vstate.temporal_enabled = opts.temporal_enabled;
    vstate.temporal_strength = cfg.temporal_strength;
    vstate.temporal_motion_threshold = cfg.temporal_motion_threshold;
    vstate.split_compare = opts.split_compare;
    vstate.split_position = cfg.split_position;
    vstate.dither_enabled = cfg.dither_enabled;
    vstate.show_hud = opts.show_hud;
    vstate.direct_output_map = opts.direct_output_map;

    PdhTelemetry pdh;
    std::vector<double> cap_ms_vec, pack_ms_vec, npu_ms_vec, shdr_ms_vec, tot_ms_vec;
    std::vector<double> gpu_ms_vec, pack_gpu_vec, pres_gpu_vec, pres_interval_vec;
    cap_ms_vec.reserve(static_cast<size_t>(opts.measured_frames));
    pack_ms_vec.reserve(static_cast<size_t>(opts.measured_frames));
    npu_ms_vec.reserve(static_cast<size_t>(opts.measured_frames));
    shdr_ms_vec.reserve(static_cast<size_t>(opts.measured_frames));
    tot_ms_vec.reserve(static_cast<size_t>(opts.measured_frames));
    gpu_ms_vec.reserve(static_cast<size_t>(opts.measured_frames));
    pack_gpu_vec.reserve(static_cast<size_t>(opts.measured_frames));
    pres_gpu_vec.reserve(static_cast<size_t>(opts.measured_frames));
    pres_interval_vec.reserve(static_cast<size_t>(opts.measured_frames));

    std::vector<double> npu_util_samples, gpu_proc_samples;

    int total_target = opts.warmup_frames + opts.measured_frames;
    int completed = 0;
    auto t_measure_start = Clock::now();
    auto t_last_present = Clock::now();
    bool has_last_present = false;
    auto t_last_pdh = Clock::now();
    double latest_npu_pct = 0.0;
    double latest_gpu_pct = 0.0;

    HudMetrics hud{};
    hud.preset_label = preset_display_label(opts.preset);
    hud.split_ref_label = preset_display_label(cfg.split_reference);
    hud.rcas_sharpness = vstate.rcas_sharpness;
    hud.temporal_enabled = vstate.temporal_enabled;
    hud.split_compare = vstate.split_compare;
    hud.split_position = vstate.split_position;
    hud.hud_mode = opts.show_hud ? HudMode::Full : HudMode::Off;
    hud.hdr_output_mode = pipe.active_hdr_mode();
    hud.src_w = opts.width;
    hud.src_h = opts.height;
    hud.npu_w = npu_out_w;
    hud.npu_h = npu_out_h;
    hud.disp_w = overlay.width();
    hud.disp_h = overlay.height();
    hud.ssaa_active = pipe.ssaa_active();
    if (opts.test_cursor) {
        hud.draw_virtual_cursor = true;
        hud.cursor_x = static_cast<float>(overlay.width()) * 0.54f;
        hud.cursor_y = static_cast<float>(overlay.height()) * 0.48f;
    }

    const bool use_async_npu = preset_uses_npu(opts.preset) && (npu_runner != nullptr);
    report.async_overlapped = use_async_npu;
    HANDLE bench_timer = CreateWaitableTimerExW(
        nullptr, nullptr, CREATE_WAITABLE_TIMER_HIGH_RESOLUTION, TIMER_ALL_ACCESS);
    uint64_t stress_f_start = 0;

    auto pull_bench_frame = [&](PiggybackFrame& pf) -> bool {
        auto t_cap0 = Clock::now();
        if (using_wgc) {
            CapturedFrame cf{};
            if (!capture.try_acquire_latest_frame(cf)) return false;
            D3D11_BOX crop{0, 0, 0, opts.width, opts.height, 1};
            UINT cw = 0, ch = 0;
            if (!WgcCapture::compute_client_crop_box(game_hwnd, cf.width, cf.height, crop, cw, ch)) {
                return false;
            }
            crop.right = (std::min)(crop.left + opts.width, cf.width);
            crop.bottom = (std::min)(crop.top + opts.height, cf.height);
            if (crop.right - crop.left != opts.width || crop.bottom - crop.top != opts.height) {
                crop.left = 0;
                crop.top = 0;
                crop.right = (std::min)(opts.width, cf.width);
                crop.bottom = (std::min)(opts.height, cf.height);
            }
            pf.texture = cf.texture.Get();
            pf.crop = crop;
            pf.frame_guard = std::move(cf.frame_guard);
            pf.capture_ms = ms_since(t_cap0);
            pf.game_frames_covered = 1 + cf.dropped_since_last;
            return true;
        } else {
            pf.texture = shared_game_tex.Get();
            pf.crop = D3D11_BOX{0, 0, 0, opts.width, opts.height, 1};
            pf.frame_guard.reset();
            pf.capture_ms = 0.0;
            pf.game_frames_covered = 1;
            return pf.texture != nullptr;
        }
    };

    auto on_bench_frame_done = [&](const FrameTimingsMs& timings, double cap_ms) {
        if (completed == opts.warmup_frames) {
            t_measure_start = Clock::now();
            report.rss_start_bytes = query_process_memory().working_set_bytes;
            if (opts.gpu_stress) {
                stress_f_start = stress_loader.frame_count();
                stress_loader.begin_recording();
            }
            pdh.sample();
            t_last_pdh = Clock::now();
        }

        double total_ms = cap_ms + timings.pack_copy_ms + timings.npu_ms + timings.shader_present_ms;
        hud.capture_ms = cap_ms;
        hud.pack_copy_ms = timings.pack_copy_ms;
        hud.npu_ms = timings.npu_ms;
        hud.shader_present_ms = timings.shader_present_ms;
        hud.adreno_gpu_ms = timings.adreno_gpu_ms;
        hud.total_ms = total_ms;
        hud.display_fps = (total_ms > 0.01) ? (1000.0 / total_ms) : 0.0;
        hud.game_fps = hud.display_fps;
        hud.npu_util_pct = latest_npu_pct;
        hud.gpu_proc_pct = latest_gpu_pct;

        auto now_pres = Clock::now();
        if (completed >= opts.warmup_frames) {
            if (has_last_present) {
                pres_interval_vec.push_back(
                    std::chrono::duration<double, std::milli>(now_pres - t_last_present).count());
            }
            t_last_present = now_pres;
            has_last_present = true;
            cap_ms_vec.push_back(cap_ms);
            pack_ms_vec.push_back(timings.pack_copy_ms);
            npu_ms_vec.push_back(timings.npu_ms);
            shdr_ms_vec.push_back(timings.shader_present_ms);
            tot_ms_vec.push_back(total_ms);
            if (timings.adreno_gpu_ms > 0.0) {
                gpu_ms_vec.push_back(timings.adreno_gpu_ms);
                pack_gpu_vec.push_back(timings.pack_gpu_ms);
                pres_gpu_vec.push_back(timings.present_gpu_ms);
            }

            if (ms_since(t_last_pdh) >= 400.0) {
                auto s = pdh.sample();
                if (s.valid) {
                    latest_npu_pct = s.npu_percent;
                    latest_gpu_pct = s.gpu_process_percent;
                    npu_util_samples.push_back(s.npu_percent);
                    gpu_proc_samples.push_back(s.gpu_process_percent);
                }
                t_last_pdh = Clock::now();
            }
        }
        ++completed;
    };

    while (completed < total_target && !OverlayWindow::emergency_exit_requested()) {
        overlay.pump_messages();

        if (!use_async_npu) {
            ID3D11Texture2D* frame_tex = nullptr;
            CapturedFrame cf{};
            D3D11_BOX crop{0, 0, 0, opts.width, opts.height, 1};
            auto t_cap0 = Clock::now();
            if (using_wgc) {
                if (!capture.acquire_latest_frame(cf, 200)) continue;
                frame_tex = cf.texture.Get();
                UINT cw = 0, ch = 0;
                if (!WgcCapture::compute_client_crop_box(game_hwnd, cf.width, cf.height, crop, cw, ch)) {
                    continue;
                }
                crop.right = (std::min)(crop.left + opts.width, cf.width);
                crop.bottom = (std::min)(crop.top + opts.height, cf.height);
            } else {
                game.wait_for_frame(50);
                frame_tex = shared_game_tex.Get();
            }
            double cap_ms = ms_since(t_cap0);
            std::filesystem::path snap_path =
                (!opts.save_frame_bmp.empty() && completed == total_target - 1) ? opts.save_frame_bmp
                                                                                : std::filesystem::path{};
            auto timings = pipe.process_and_present(frame_tex, crop, nullptr, vstate, hud, snap_path);
            if (timings.skipped) {
                if (completed >= opts.warmup_frames) ++report.skipped_frames;
                continue;
            }
            on_bench_frame_done(timings, cap_ms);
            continue;
        }

        // True 3-Slot Async Overlapped + Isolated Present Pipeline Bench (identical to live gameplay!)
        bool did_work = false;
        std::filesystem::path snap_path =
            (!opts.save_frame_bmp.empty() && completed == total_target - 1) ? opts.save_frame_bmp
                                                                            : std::filesystem::path{};
        FrameTimingsMs timings{};
        uint64_t cov = 0;
        if (pipe.try_present_completed_async(vstate, hud, timings, cov, pull_bench_frame,
                                             snap_path)) {
            on_bench_frame_done(timings, timings.capture_ms);
            did_work = true;
            if (completed >= total_target) break;
        }

        if (pipe.pump_packed_to_npu(npu_runner.get(), vstate)) {
            did_work = true;
        }

        if (pipe.can_accept_pack(vstate.temporal_enabled)) {
            PiggybackFrame pf{};
            if (pull_bench_frame(pf) && pf.texture) {
                if (pipe.submit_pack_async(pf.texture, pf.crop, std::move(pf.frame_guard), vstate,
                                           pf.capture_ms, pf.game_frames_covered,
                                           /*flush_now=*/true)) {
                    did_work = true;
                    pipe.pump_packed_to_npu(npu_runner.get(), vstate);
                }
            }
        }

        if (!did_work) {
            HANDLE waits[4]{};
            DWORD nw = 0;
            DWORD pres_idx = static_cast<DWORD>(-1);
            if (HANDLE ev = pipe.npu_done_event()) waits[nw++] = ev;
            if (pipe.has_ready_present() && !pipe.present_slot_acquired()) {
                if (HANDLE pev = pipe.present_waitable()) {
                    pres_idx = nw;
                    waits[nw++] = pev;
                }
            }
            if (using_wgc && pipe.can_accept_pack(vstate.temporal_enabled)) {
                if (HANDLE wev = capture.frame_event()) waits[nw++] = wev;
            }
            DWORD tout = 4;
            if (pipe.has_packing_slot() && bench_timer) {
                LARGE_INTEGER due{};
                due.QuadPart = -4000;
                SetWaitableTimer(bench_timer, &due, 0, nullptr, nullptr, FALSE);
                waits[nw++] = bench_timer;
                tout = 2;
            }
            DWORD wr = WaitForMultipleObjects(nw, waits, FALSE, tout);
            if (pres_idx != static_cast<DWORD>(-1) && wr == WAIT_OBJECT_0 + pres_idx) {
                pipe.mark_present_slot_acquired();
            }
        }
    }

    if (bench_timer) CloseHandle(bench_timer);
    if (opts.gpu_stress) {
        auto rec = stress_loader.end_recording();
        uint64_t stress_f_end = stress_loader.frame_count();
        double dur = std::chrono::duration<double>(Clock::now() - t_measure_start).count();
        if (dur > 0.0) {
            report.stress_game_during_fps = static_cast<double>(stress_f_end - stress_f_start) / dur;
        }
        report.stress_game_frame_ms = compute_percentiles(rec);
    }
    pipe.drain_async_pipeline();

    {
        auto s = pdh.sample();
        if (s.valid) {
            npu_util_samples.push_back(s.npu_percent);
            gpu_proc_samples.push_back(s.gpu_process_percent);
        }
    }

    report.elapsed_sec = std::chrono::duration<double>(Clock::now() - t_measure_start).count();
    report.measured_frames = static_cast<int>(tot_ms_vec.size());
    report.effective_fps = (report.elapsed_sec > 0.0)
                               ? (static_cast<double>(report.measured_frames) / report.elapsed_sec)
                               : 0.0;
    report.rss_end_bytes = query_process_memory().working_set_bytes;
    report.rss_delta_bytes =
        static_cast<int64_t>(report.rss_end_bytes) - static_cast<int64_t>(report.rss_start_bytes);

    report.capture_ms = compute_percentiles(cap_ms_vec);
    report.pack_copy_ms = compute_percentiles(pack_ms_vec);
    report.npu_ms = compute_percentiles(npu_ms_vec);
    report.shader_present_ms = compute_percentiles(shdr_ms_vec);
    report.total_e2e_ms = compute_percentiles(tot_ms_vec);
    report.adreno_gpu_ms = compute_percentiles(gpu_ms_vec);
    report.pack_gpu_ms = compute_percentiles(pack_gpu_vec);
    report.present_gpu_ms = compute_percentiles(pres_gpu_vec);
    report.present_interval_ms = compute_percentiles(pres_interval_vec);

    if (!npu_util_samples.empty()) {
        double sum = 0.0, peak = 0.0;
        for (double v : npu_util_samples) {
            sum += v;
            peak = (std::max)(peak, v);
        }
        report.mean_npu_util_pct = sum / static_cast<double>(npu_util_samples.size());
        report.peak_npu_util_pct = peak;
    }
    if (!gpu_proc_samples.empty()) {
        double sum = 0.0;
        for (double v : gpu_proc_samples) sum += v;
        report.mean_gpu_proc_pct = sum / static_cast<double>(gpu_proc_samples.size());
    }

    capture.stop();
    shared_game_tex.Reset();
    pipe.release_swap_chain();
    overlay.destroy();
    game.stop();
    stress_loader.stop();

    report.passed = (report.measured_frames >= opts.measured_frames) &&
                    (!preset_uses_npu(opts.preset) || report.qnn_kernels > 0);
    return report;
}

void print_bench_report(const BenchReport& r) {
    std::cout << "\n======================================================================\n"
              << " npu-play Real End-to-End Hardware Benchmark Report\n"
              << "======================================================================\n"
              << " Preset          : " << r.preset_name << " (" << r.model_name << ")\n"
              << " Capture Source  : " << r.capture_backend << "\n"
              << " Pipeline Path   : " << r.src_w << "x" << r.src_h;
    if (r.npu_out_w > 0) {
        std::cout << " -> NPU(" << r.npu_in_w << "x" << r.npu_in_h << " -> " << r.npu_out_w << "x"
                  << r.npu_out_h << ")";
    }
    std::cout << " -> Display(" << r.disp_w << "x" << r.disp_h << ")\n"
              << " Color Pipeline  : " << hdr_output_label(r.hdr_output_mode)
              << (r.hdr_capture_fp16 ? " [FP16 scRGB -> PQ ST.2084 NPU]" : " [BGRA8 SDR]") << "\n";
    if (r.qnn_kernels > 0) {
        std::cout << " Strict NPU Proof: PASS (QNNExecutionProvider=" << r.qnn_kernels
                  << ", CPU fallback DISABLED, cache=" << (r.context_cache_hit ? "HIT" : "MISS")
                  << ", startup=" << std::fixed << std::setprecision(1) << r.startup_ms << " ms)\n";
        std::cout << " UMA Zero-Copy   : IN=" << (r.uma_input ? "ON (zero CopyResource)" : "staging")
                  << " | OUT=" << (r.uma_output ? "ON (3-slot async ring)" : "dynamic 3-slot")
                  << (r.async_overlapped ? " | Async GPU||NPU=ON" : "")
                  << (r.skipped_frames > 0 ? " | Skipped=" + std::to_string(r.skipped_frames) : "")
                  << "\n";
    }
    std::cout << " Measured Frames : " << r.measured_frames << " in " << std::fixed
              << std::setprecision(2) << r.elapsed_sec << " s (" << std::setprecision(1)
              << r.effective_fps << " FPS effective)\n"
              << "----------------------------------------------------------------------\n"
              << " Stage                 |   P50 (ms) |   P95 (ms) |   P99 (ms) | Mean (ms)\n"
              << "----------------------------------------------------------------------\n";
    auto row = [](const char* name, const LatencyPercentiles& p) {
        std::cout << " " << std::left << std::setw(21) << name << " | " << std::right << std::fixed
                  << std::setprecision(2) << std::setw(10) << p.p50_ms << " | " << std::setw(10)
                  << p.p95_ms << " | " << std::setw(10) << p.p99_ms << " | " << std::setw(9)
                  << p.mean_ms << "\n";
    };
    row("1. Capture Acquire", r.capture_ms);
    row("2. GPU Pack + Stage", r.pack_copy_ms);
    row("3. Hexagon NPU HTP", r.npu_ms);
    row("4. Shader + Present", r.shader_present_ms);
    std::cout << "----------------------------------------------------------------------\n";
    row("TOTAL END-TO-END", r.total_e2e_ms);
    if (r.adreno_gpu_ms.mean_ms > 0.0) {
        row("Adreno GPU (D3D TS)", r.adreno_gpu_ms);
        row("  - Pack GPU", r.pack_gpu_ms);
        row("  - Present GPU", r.present_gpu_ms);
    }
    if (r.present_interval_ms.mean_ms > 0.0) {
        row(r.vblank_paced ? "Present Cadence(VSync)" : "Present Interval", r.present_interval_ms);
    }
    double gpu_budget_60fps_pct = (r.adreno_gpu_ms.mean_ms / 16.6667) * 100.0;
    std::cout << "----------------------------------------------------------------------\n"
              << " PDH NPU Util    : mean " << std::fixed << std::setprecision(1)
              << r.mean_npu_util_pct << "% | peak " << r.peak_npu_util_pct << "%\n"
              << " Upscaler GPU @60: " << std::setprecision(2) << r.adreno_gpu_ms.mean_ms
              << " ms/frame (" << std::setprecision(1) << gpu_budget_60fps_pct
              << "% of 60 FPS frame budget -> ~" << (std::max)(0.0, 100.0 - gpu_budget_60fps_pct)
              << "% Adreno free for game)\n";
    if (r.stress_game_baseline_fps > 0.0) {
        double pct_retained = (r.stress_game_during_fps / r.stress_game_baseline_fps) * 100.0;
        std::cout << " 3D Game Impact  : baseline " << std::setprecision(1)
                  << r.stress_game_baseline_fps << " FPS -> with npu-play "
                  << r.stress_game_during_fps << " FPS (" << pct_retained
                  << "% retained | P50=" << std::setprecision(1) << r.stress_game_frame_ms.p50_ms
                  << "ms P95=" << r.stress_game_frame_ms.p95_ms << "ms)\n";
    }
    std::cout << " Working Set RSS : start " << (r.rss_start_bytes / (1024.0 * 1024.0))
              << " MiB -> end " << (r.rss_end_bytes / (1024.0 * 1024.0)) << " MiB (delta "
              << std::showpos << (static_cast<double>(r.rss_delta_bytes) / (1024.0 * 1024.0))
              << std::noshowpos << " MiB)\n"
              << "======================================================================\n"
              << std::flush;
}

}  // namespace npu_play
