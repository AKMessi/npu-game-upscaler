#include "d3d_pipeline.hpp"

#include "overlay_window.hpp"

#include <d3dcompiler.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <sstream>
#include <stdexcept>

namespace npu_play {

namespace {

using Clock = std::chrono::steady_clock;

double ms_since(Clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

void throw_if_failed(HRESULT hr, const char* what) {
    if (FAILED(hr)) {
        std::ostringstream oss;
        oss << what << " failed (HRESULT 0x" << std::hex << static_cast<uint32_t>(hr) << ")";
        if (hr == DXGI_ERROR_DEVICE_REMOVED || hr == DXGI_ERROR_DEVICE_RESET ||
            hr == DXGI_ERROR_DRIVER_INTERNAL_ERROR) {
            throw DeviceLostError(oss.str());
        }
        throw std::runtime_error(oss.str());
    }
}

struct alignas(16) PackCB {
    uint32_t cropLeft;
    uint32_t cropTop;
    uint32_t srcWidth;
    uint32_t srcHeight;
    uint32_t dstWidth;
    uint32_t dstHeight;
    uint32_t totalQuads;
    uint32_t exactCopy;
};

struct alignas(16) PresentCB {
    float viewportRect[4];
    float hudRect[4];
    float cursorState[4];
    float displaySize[2];
    float lrSize[2];
    float hrSize[2];
    float rcasSharpness;
    float temporalStrength;
    float temporalThreshold;
    float splitPos;
    uint32_t mode;
    uint32_t splitEnable;
    uint32_t splitRefMode;
    uint32_t temporalEnable;
    uint32_t ditherEnable;
    uint32_t frameIndex;
    uint32_t exact1To1Npu;
    float ssaaBlend;
    uint32_t hdrCapture;
    uint32_t hdrOutputMode;
    float sdrWhiteNits;
    float ditherScale;
    uint32_t pad0;
    uint32_t pad1;
};

Microsoft::WRL::ComPtr<ID3DBlob> compile_hlsl(const std::filesystem::path& file,
                                              const char* entry,
                                              const char* target) {
    Microsoft::WRL::ComPtr<ID3DBlob> code;
    Microsoft::WRL::ComPtr<ID3DBlob> err;
    UINT flags = D3DCOMPILE_ENABLE_STRICTNESS | D3DCOMPILE_OPTIMIZATION_LEVEL3;
    HRESULT hr = D3DCompileFromFile(file.c_str(), nullptr, D3D_COMPILE_STANDARD_FILE_INCLUDE, entry,
                                    target, flags, 0, &code, &err);
    if (FAILED(hr)) {
        std::string msg = err ? std::string(static_cast<const char*>(err->GetBufferPointer()),
                                            err->GetBufferSize())
                              : "unknown compiler error";
        throw std::runtime_error("HLSL compile failed for " + file.string() + " (" + entry + "): " +
                                 msg);
    }
    return code;
}

std::string wide_to_utf8(const wchar_t* s) {
    if (!s || !*s) return {};
    int len = static_cast<int>(wcslen(s));
    int needed = WideCharToMultiByte(CP_UTF8, 0, s, len, nullptr, 0, nullptr, nullptr);
    if (needed <= 0) return {};
    std::string out(static_cast<size_t>(needed), '\0');
    WideCharToMultiByte(CP_UTF8, 0, s, len, out.data(), needed, nullptr, nullptr);
    return out;
}

}  // namespace

ViewportRect compute_viewport_rect(UINT src_w, UINT src_h, UINT disp_w, UINT disp_h, FitMode fit) {
    ViewportRect r{};
    if (src_w == 0 || src_h == 0 || disp_w == 0 || disp_h == 0) {
        r.width = static_cast<float>(disp_w);
        r.height = static_cast<float>(disp_h);
        return r;
    }

    if (fit == FitMode::Fill) {
        r.left = 0.0f;
        r.top = 0.0f;
        r.width = static_cast<float>(disp_w);
        r.height = static_cast<float>(disp_h);
        return r;
    }

    if (fit == FitMode::Integer) {
        UINT sx = disp_w / src_w;
        UINT sy = disp_h / src_h;
        UINT k = (std::max<UINT>)(1, (std::min)(sx, sy));
        float w = (std::min)(static_cast<float>(src_w * k), static_cast<float>(disp_w));
        float h = (std::min)(static_cast<float>(src_h * k), static_cast<float>(disp_h));
        r.width = w;
        r.height = h;
        r.left = std::floor((static_cast<float>(disp_w) - w) * 0.5f);
        r.top = std::floor((static_cast<float>(disp_h) - h) * 0.5f);
        return r;
    }

    // Aspect-preserving fit (clean letterbox/pillarbox)
    double src_aspect = static_cast<double>(src_w) / static_cast<double>(src_h);
    double disp_aspect = static_cast<double>(disp_w) / static_cast<double>(disp_h);
    if (src_aspect >= disp_aspect) {
        r.width = static_cast<float>(disp_w);
        r.height = static_cast<float>(std::round(static_cast<double>(disp_w) / src_aspect));
    } else {
        r.height = static_cast<float>(disp_h);
        r.width = static_cast<float>(std::round(static_cast<double>(disp_h) * src_aspect));
    }
    r.width = (std::clamp)(r.width, 1.0f, static_cast<float>(disp_w));
    r.height = (std::clamp)(r.height, 1.0f, static_cast<float>(disp_h));
    r.left = std::floor((static_cast<float>(disp_w) - r.width) * 0.5f);
    r.top = std::floor((static_cast<float>(disp_h) - r.height) * 0.5f);
    return r;
}

void choose_npu_input_dims(UINT client_w,
                           UINT client_h,
                           int model_scale,
                           UINT& out_npu_in_w,
                           UINT& out_npu_in_h) {
    // Ensure even dimensions for clean QNN HTP conv/DepthToSpace execution.
    UINT w = (std::max<UINT>)(64, client_w & ~1u);
    UINT h = (std::max<UINT>)(64, client_h & ~1u);
    if (model_scale == 4 && static_cast<uint64_t>(w) * h > 480ull * 270ull) {
        w = (std::max<UINT>)(64, (w / 2) & ~1u);
        h = (std::max<UINT>)(64, (h / 2) & ~1u);
    }
    out_npu_in_w = w;
    out_npu_in_h = h;
}

std::filesystem::path D3DPipeline::find_shader_dir() {
    std::error_code ec;
    std::filesystem::path candidates[] = {
        get_executable_dir() / "shaders",
        std::filesystem::current_path() / "shaders",
        get_executable_dir().parent_path() / "shaders",
        get_executable_dir().parent_path().parent_path() / "shaders",
    };
    for (const auto& c : candidates) {
        if (std::filesystem::is_regular_file(c / "pack_rgb8.hlsl", ec)) return c;
    }
    throw std::runtime_error("Cannot find shaders/ directory containing pack_rgb8.hlsl");
}

void D3DPipeline::initialize_device(const std::filesystem::path& shader_dir) {
    if (device_) return;

    throw_if_failed(CreateDXGIFactory2(0, IID_PPV_ARGS(&factory_)), "CreateDXGIFactory2");

    BOOL tearing = FALSE;
    if (SUCCEEDED(factory_->CheckFeatureSupport(DXGI_FEATURE_PRESENT_ALLOW_TEARING, &tearing,
                                                sizeof(tearing)))) {
        tearing_supported_ = (tearing == TRUE);
    }

    Microsoft::WRL::ComPtr<IDXGIAdapter1> adapter;
    if (SUCCEEDED(factory_->EnumAdapterByGpuPreference(0, DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE,
                                                       IID_PPV_ARGS(&adapter))) &&
        adapter) {
        DXGI_ADAPTER_DESC1 ad{};
        if (SUCCEEDED(adapter->GetDesc1(&ad))) {
            adapter_desc_ = wide_to_utf8(ad.Description);
        }
    }

    UINT flags = D3D11_CREATE_DEVICE_BGRA_SUPPORT;
    const D3D_FEATURE_LEVEL levels[] = {D3D_FEATURE_LEVEL_11_1, D3D_FEATURE_LEVEL_11_0};
    D3D_FEATURE_LEVEL created_level{};
    throw_if_failed(D3D11CreateDevice(adapter.Get(),
                                      adapter ? D3D_DRIVER_TYPE_UNKNOWN : D3D_DRIVER_TYPE_HARDWARE,
                                      nullptr, flags, levels, static_cast<UINT>(std::size(levels)),
                                      D3D11_SDK_VERSION, &device_, &created_level, &context_),
                    "D3D11CreateDevice");
    // Query ID3D11DeviceContext1 for Qualcomm Adreno TBDR DiscardView() (skips 9.2 MB GMEM loads!).
    context_.As(&context1_);

    // Enable multithread protection because WGC CreateFreeThreaded shares this D3D11 device.
    Microsoft::WRL::ComPtr<ID3D10Multithread> mt;
    if (SUCCEEDED(device_.As(&mt)) && mt) {
        mt->SetMultithreadProtected(TRUE);
    }

    // Raise process WDDM GPU scheduling class to HIGH (with GPU thread priority=2) —
    // testing against REALTIME(7) on Qualcomm Adreno X1-45 WDDM scheduler!
    if (HMODULE gdi32 = GetModuleHandleW(L"gdi32.dll")) {
        using D3DKMTSetProcPrioFn = LONG(WINAPI*)(HANDLE, int);
        if (auto fn = reinterpret_cast<D3DKMTSetProcPrioFn>(
                GetProcAddress(gdi32, "D3DKMTSetProcessSchedulingPriorityClass"))) {
            if (fn(GetCurrentProcess(), 4) == 0) {
                gpu_priority_label_ = "HIGH";
            } else if (fn(GetCurrentProcess(), 3) == 0) {
                gpu_priority_label_ = "ABOVE_NORMAL";
            }
        }
    }
    Microsoft::WRL::ComPtr<IDXGIDevice> dxgi_dev;
    if (SUCCEEDED(device_.As(&dxgi_dev)) && dxgi_dev) {
        int granted_prio = 0;
        for (int p : {4, 2, 1}) {
            if (SUCCEEDED(dxgi_dev->SetGPUThreadPriority(p))) {
                granted_prio = p;
                break;
            }
        }
        gpu_priority_label_ += " (prio=" + std::to_string(granted_prio) + ")";
    }

    auto sdir = shader_dir.empty() ? find_shader_dir() : shader_dir;
    shader_dir_cached_ = sdir;

    // Detect Snapdragon X UMA MapOnDefaultBuffers support (eliminates 4.3 MB/frame CopyResource
    // and 17.3 MB/frame dynamic buffer renaming churn on Adreno X1-45!).
    D3D11_FEATURE_DATA_D3D11_OPTIONS1 opt1{};
    if (SUCCEEDED(device_->CheckFeatureSupport(D3D11_FEATURE_D3D11_OPTIONS1, &opt1, sizeof(opt1)))) {
        map_on_default_buffers_ = (opt1.MapOnDefaultBuffers == TRUE);
    }

    compile_shaders(sdir);
    hud_.initialize(device_.Get());

    if (!map_poll_timer_) {
        map_poll_timer_ = CreateWaitableTimerExW(
            nullptr, nullptr, CREATE_WAITABLE_TIMER_HIGH_RESOLUTION, TIMER_ALL_ACCESS);
    }
    if (!npu_done_event_) {
        npu_done_event_ = CreateEventW(nullptr, FALSE, FALSE, nullptr);
    }

    D3D11_QUERY_DESC qd_evt{D3D11_QUERY_EVENT, 0};
    for (int i = 0; i < kRingSize; ++i) {
        device_->CreateQuery(&qd_evt, &pack_done_evt_[i]);
        device_->CreateQuery(&qd_evt, &present_done_evt_[i]);
    }

    D3D11_QUERY_DESC qd_disjoint{D3D11_QUERY_TIMESTAMP_DISJOINT, 0};
    D3D11_QUERY_DESC qd_ts{D3D11_QUERY_TIMESTAMP, 0};
    for (int i = 0; i < kGpuQuerySlots; ++i) {
        device_->CreateQuery(&qd_disjoint, &pack_disjoint_[i]);
        device_->CreateQuery(&qd_ts, &pack_ts_start_[i]);
        device_->CreateQuery(&qd_ts, &pack_ts_end_[i]);

        device_->CreateQuery(&qd_disjoint, &pres_disjoint_[i]);
        device_->CreateQuery(&qd_ts, &pres_ts_start_[i]);
        device_->CreateQuery(&qd_ts, &pres_ts_end_[i]);
    }
    pack_q_idx_ = 0;
    pack_q_issued_ = 0;
    pres_q_idx_ = 0;
    pres_q_issued_ = 0;
}

bool D3DPipeline::is_device_removed() const noexcept {
    if (!device_) return true;
    return FAILED(device_->GetDeviceRemovedReason());
}

void D3DPipeline::ensure_npu_worker_started() {
    if (npu_worker_.joinable()) return;
    if (!npu_done_event_) {
        npu_done_event_ = CreateEventW(nullptr, FALSE, FALSE, nullptr);
    }
    {
        std::lock_guard<std::mutex> lk(npu_mtx_);
        npu_worker_stop_ = false;
        npu_has_job_ = false;
        npu_worker_busy_ = false;
        npu_job_done_ = false;
        npu_job_done_fast_.store(false, std::memory_order_release);
        npu_job_slot_ = -1;
        npu_job_err_ = nullptr;
    }
    npu_worker_ = std::thread([this]() {
        SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_ABOVE_NORMAL);
        while (true) {
            INpuUpscaler* runner = nullptr;
            NpuFrameInput in{};
            uint8_t* out_ptr = nullptr;
            size_t out_bytes = 0;
            int slot = -1;

            {
                std::unique_lock<std::mutex> lk(npu_mtx_);
                npu_cv_.wait(lk, [this]() { return npu_worker_stop_ || npu_has_job_; });
                if (npu_worker_stop_) break;
                runner = npu_job_runner_;
                in.curr_rgb = npu_job_in_;
                in.curr_bytes = npu_job_in_bytes_;
                out_ptr = npu_job_out_;
                out_bytes = npu_job_out_bytes_;
                slot = npu_job_slot_;
                npu_has_job_ = false;
            }

            std::exception_ptr err;
            auto t0 = Clock::now();
            try {
                if (runner) {
                    runner->run_into(in, out_ptr, out_bytes);
                }
            } catch (...) {
                err = std::current_exception();
            }
            double elapsed = ms_since(t0);

            {
                std::lock_guard<std::mutex> lk(npu_mtx_);
                npu_job_slot_ = slot;
                npu_job_ms_ = elapsed;
                npu_job_err_ = err;
                npu_worker_busy_ = false;
                npu_job_done_ = true;
                npu_job_done_fast_.store(true, std::memory_order_release);
            }
            if (npu_done_event_) SetEvent(npu_done_event_);
            npu_cv_.notify_all();
        }
    });
}

void D3DPipeline::stop_npu_worker() noexcept {
    drain_async_pipeline();
    if (npu_worker_.joinable()) {
        {
            std::lock_guard<std::mutex> lk(npu_mtx_);
            npu_worker_stop_ = true;
        }
        npu_cv_.notify_all();
        npu_worker_.join();
    }
}

void D3DPipeline::drain_async_pipeline() noexcept {
    // 1. Wait for any in-flight Hexagon NPU inference to finish (<7 ms).
    if (npu_worker_.joinable()) {
        std::unique_lock<std::mutex> lk(npu_mtx_);
        npu_cv_.wait(lk, [this]() { return !npu_worker_busy_ && !npu_has_job_; });
        npu_job_done_ = false;
        npu_job_done_fast_.store(false, std::memory_order_release);
        npu_job_slot_ = -1;
        npu_job_err_ = nullptr;
    } else {
        std::lock_guard<std::mutex> lk(npu_mtx_);
        npu_has_job_ = false;
        npu_worker_busy_ = false;
        npu_job_done_ = false;
        npu_job_done_fast_.store(false, std::memory_order_release);
        npu_job_slot_ = -1;
        npu_job_err_ = nullptr;
    }
    if (npu_done_event_) ResetEvent(npu_done_event_);

    // 2. Cleanly unmap any mapped ring buffers and release all WGC capture frame guards.
    for (int s = 0; s < kRingSize; ++s) {
        if (context_) {
            if (slots_[s].out_mapped) {
                ID3D11Buffer* out_buf =
                    uma_output_active_ ? unpack_uma_ring_[s].Get() : unpack_dyn_ring_[s].Get();
                if (out_buf) context_->Unmap(out_buf, 0);
                slots_[s].out_mapped = false;
            }
            if (slots_[s].in_mapped) {
                ID3D11Buffer* in_buf =
                    uma_input_active_ ? pack_uma_ring_[s].Get() : staging_ring_[s].Get();
                if (in_buf) context_->Unmap(in_buf, 0);
                slots_[s].in_mapped = false;
            }
        } else {
            slots_[s].out_mapped = false;
            slots_[s].in_mapped = false;
        }
        slots_[s].wgc_guard.reset();
        slots_[s].state = SlotState::Free;
        slots_[s].present_pending = false;
        slots_[s].pack_ready = false;
        slots_[s].has_lr_copy = false;
    }
    ready_present_fifo_ = {-1, -1, -1};
    ready_present_count_ = 0;
    prev_presented_slot_ = -1;
    temporal_history_valid_ = false;
}

void D3DPipeline::reinitialize_device(const std::filesystem::path& shader_dir) {
    auto sdir = !shader_dir.empty() ? shader_dir : shader_dir_cached_;
    drain_async_pipeline();
    release_swap_chain();
    hud_.shutdown();

    for (int i = 0; i < kRingSize; ++i) {
        pack_done_evt_[i].Reset();
        present_done_evt_[i].Reset();
        lr_srv_[i].Reset();
        lr_tex_[i].Reset();
        pack_uma_uav_[i].Reset();
        pack_uma_ring_[i].Reset();
        staging_ring_[i].Reset();
        unpack_uma_srv_[i].Reset();
        unpack_uma_ring_[i].Reset();
        unpack_dyn_srv_[i].Reset();
        unpack_dyn_ring_[i].Reset();
    }
    for (int i = 0; i < kGpuQuerySlots; ++i) {
        pack_disjoint_[i].Reset();
        pack_ts_start_[i].Reset();
        pack_ts_end_[i].Reset();
        pres_disjoint_[i].Reset();
        pres_ts_start_[i].Reset();
        pres_ts_end_[i].Reset();
    }
    pack_q_idx_ = 0;
    pack_q_issued_ = 0;
    pres_q_idx_ = 0;
    pres_q_issued_ = 0;

    pack_uav_.Reset();
    pack_gpu_buf_.Reset();
    spatial_srv_.Reset();
    spatial_rtv_.Reset();
    spatial_tex_.Reset();

    cs_pack_2d_.Reset();
    cs_pack_1d_.Reset();
    cs_pack_2d_hdr_pq_.Reset();
    cs_pack_1d_hdr_pq_.Reset();
    vs_fullscreen_.Reset();
    ps_spatial_.Reset();
    ps_npu_ssaa_fast_.Reset();
    ps_npu_1to1_fast_.Reset();
    ps_npu_ssaa_fast_scrgb_.Reset();
    ps_npu_1to1_fast_scrgb_.Reset();
    ps_npu_fast_.Reset();
    ps_npu_temporal_.Reset();
    ps_present_.Reset();
    ps_hud_quad_.Reset();
    ps_cursor_quad_.Reset();
    blend_premul_.Reset();
    cb_pack_.Reset();
    cb_present_.Reset();
    samp_linear_.Reset();
    samp_point_.Reset();

    context1_.Reset();
    context_.Reset();
    device_.Reset();
    factory_.Reset();

    client_w_ = client_h_ = 0;
    npu_in_w_ = npu_in_h_ = 0;
    npu_out_w_ = npu_out_h_ = 0;
    spatial_w_ = spatial_h_ = 0;
    lr_tex_format_ = DXGI_FORMAT_UNKNOWN;
    spatial_tex_format_ = DXGI_FORMAT_UNKNOWN;
    uma_input_active_ = false;
    uma_output_active_ = false;
    temporal_history_valid_ = false;
    prev_presented_slot_ = -1;

    initialize_device(sdir);
}

void D3DPipeline::compile_shaders(const std::filesystem::path& shader_dir) {
    auto b_pack2d = compile_hlsl(shader_dir / "pack_rgb8.hlsl", "main_2d", "cs_5_0");
    throw_if_failed(device_->CreateComputeShader(b_pack2d->GetBufferPointer(),
                                                 b_pack2d->GetBufferSize(), nullptr, &cs_pack_2d_),
                    "CreateComputeShader(pack_rgb8:main_2d)");

    auto b_pack1d = compile_hlsl(shader_dir / "pack_rgb8.hlsl", "main", "cs_5_0");
    throw_if_failed(device_->CreateComputeShader(b_pack1d->GetBufferPointer(),
                                                 b_pack1d->GetBufferSize(), nullptr, &cs_pack_1d_),
                    "CreateComputeShader(pack_rgb8:main)");

    auto b_pack2d_hdr = compile_hlsl(shader_dir / "pack_rgb8.hlsl", "main_2d_hdr_pq", "cs_5_0");
    throw_if_failed(device_->CreateComputeShader(b_pack2d_hdr->GetBufferPointer(),
                                                 b_pack2d_hdr->GetBufferSize(), nullptr,
                                                 &cs_pack_2d_hdr_pq_),
                    "CreateComputeShader(pack_rgb8:main_2d_hdr_pq)");

    auto b_pack1d_hdr = compile_hlsl(shader_dir / "pack_rgb8.hlsl", "main_1d_hdr_pq", "cs_5_0");
    throw_if_failed(device_->CreateComputeShader(b_pack1d_hdr->GetBufferPointer(),
                                                 b_pack1d_hdr->GetBufferSize(), nullptr,
                                                 &cs_pack_1d_hdr_pq_),
                    "CreateComputeShader(pack_rgb8:main_1d_hdr_pq)");

    auto b_vs = compile_hlsl(shader_dir / "upscaler_present.hlsl", "VSMain", "vs_5_0");
    throw_if_failed(device_->CreateVertexShader(b_vs->GetBufferPointer(), b_vs->GetBufferSize(),
                                                nullptr, &vs_fullscreen_),
                    "CreateVertexShader(VSMain)");

    auto b_ps_sp = compile_hlsl(shader_dir / "upscaler_present.hlsl", "PSSpatial", "ps_5_0");
    throw_if_failed(device_->CreatePixelShader(b_ps_sp->GetBufferPointer(),
                                               b_ps_sp->GetBufferSize(), nullptr, &ps_spatial_),
                    "CreatePixelShader(PSSpatial)");

    auto b_ps_ssaa = compile_hlsl(shader_dir / "upscaler_present.hlsl", "PSNpuSsaaFast", "ps_5_0");
    throw_if_failed(device_->CreatePixelShader(b_ps_ssaa->GetBufferPointer(),
                                               b_ps_ssaa->GetBufferSize(), nullptr,
                                               &ps_npu_ssaa_fast_),
                    "CreatePixelShader(PSNpuSsaaFast)");

    auto b_ps_1to1 = compile_hlsl(shader_dir / "upscaler_present.hlsl", "PSNpu1To1Fast", "ps_5_0");
    throw_if_failed(device_->CreatePixelShader(b_ps_1to1->GetBufferPointer(),
                                               b_ps_1to1->GetBufferSize(), nullptr,
                                               &ps_npu_1to1_fast_),
                    "CreatePixelShader(PSNpu1To1Fast)");

    auto b_ps_ssaa_scrgb =
        compile_hlsl(shader_dir / "upscaler_present.hlsl", "PSNpuSsaaFastScrgb", "ps_5_0");
    throw_if_failed(device_->CreatePixelShader(b_ps_ssaa_scrgb->GetBufferPointer(),
                                               b_ps_ssaa_scrgb->GetBufferSize(), nullptr,
                                               &ps_npu_ssaa_fast_scrgb_),
                    "CreatePixelShader(PSNpuSsaaFastScrgb)");

    auto b_ps_1to1_scrgb =
        compile_hlsl(shader_dir / "upscaler_present.hlsl", "PSNpu1To1FastScrgb", "ps_5_0");
    throw_if_failed(device_->CreatePixelShader(b_ps_1to1_scrgb->GetBufferPointer(),
                                               b_ps_1to1_scrgb->GetBufferSize(), nullptr,
                                               &ps_npu_1to1_fast_scrgb_),
                    "CreatePixelShader(PSNpu1To1FastScrgb)");

    auto b_ps_fast = compile_hlsl(shader_dir / "upscaler_present.hlsl", "PSNpuFast", "ps_5_0");
    throw_if_failed(device_->CreatePixelShader(b_ps_fast->GetBufferPointer(),
                                               b_ps_fast->GetBufferSize(), nullptr, &ps_npu_fast_),
                    "CreatePixelShader(PSNpuFast)");

    auto b_ps_temp = compile_hlsl(shader_dir / "upscaler_present.hlsl", "PSNpuTemporal", "ps_5_0");
    throw_if_failed(device_->CreatePixelShader(b_ps_temp->GetBufferPointer(),
                                               b_ps_temp->GetBufferSize(), nullptr,
                                               &ps_npu_temporal_),
                    "CreatePixelShader(PSNpuTemporal)");

    auto b_ps = compile_hlsl(shader_dir / "upscaler_present.hlsl", "PSMain", "ps_5_0");
    throw_if_failed(device_->CreatePixelShader(b_ps->GetBufferPointer(), b_ps->GetBufferSize(),
                                               nullptr, &ps_present_),
                    "CreatePixelShader(PSMain)");

    auto b_ps_hud = compile_hlsl(shader_dir / "upscaler_present.hlsl", "PSHudQuad", "ps_5_0");
    throw_if_failed(device_->CreatePixelShader(b_ps_hud->GetBufferPointer(),
                                               b_ps_hud->GetBufferSize(), nullptr, &ps_hud_quad_),
                    "CreatePixelShader(PSHudQuad)");

    auto b_ps_cur = compile_hlsl(shader_dir / "upscaler_present.hlsl", "PSCursorQuad", "ps_5_0");
    throw_if_failed(device_->CreatePixelShader(b_ps_cur->GetBufferPointer(),
                                               b_ps_cur->GetBufferSize(), nullptr, &ps_cursor_quad_),
                    "CreatePixelShader(PSCursorQuad)");

    D3D11_BLEND_DESC bld{};
    bld.RenderTarget[0].BlendEnable = TRUE;
    bld.RenderTarget[0].SrcBlend = D3D11_BLEND_ONE;
    bld.RenderTarget[0].DestBlend = D3D11_BLEND_INV_SRC_ALPHA;
    bld.RenderTarget[0].BlendOp = D3D11_BLEND_OP_ADD;
    bld.RenderTarget[0].SrcBlendAlpha = D3D11_BLEND_ONE;
    bld.RenderTarget[0].DestBlendAlpha = D3D11_BLEND_INV_SRC_ALPHA;
    bld.RenderTarget[0].BlendOpAlpha = D3D11_BLEND_OP_ADD;
    bld.RenderTarget[0].RenderTargetWriteMask = D3D11_COLOR_WRITE_ENABLE_ALL;
    throw_if_failed(device_->CreateBlendState(&bld, &blend_premul_), "CreateBlendState(premul)");

    auto make_cb = [&](UINT bytes, Microsoft::WRL::ComPtr<ID3D11Buffer>& out) {
        D3D11_BUFFER_DESC bd{};
        bd.ByteWidth = (bytes + 15u) & ~15u;
        bd.Usage = D3D11_USAGE_DYNAMIC;
        bd.BindFlags = D3D11_BIND_CONSTANT_BUFFER;
        bd.CPUAccessFlags = D3D11_CPU_ACCESS_WRITE;
        throw_if_failed(device_->CreateBuffer(&bd, nullptr, &out), "CreateBuffer(CB)");
    };
    make_cb(sizeof(PackCB), cb_pack_);
    make_cb(sizeof(PresentCB), cb_present_);

    D3D11_SAMPLER_DESC sd{};
    sd.AddressU = sd.AddressV = sd.AddressW = D3D11_TEXTURE_ADDRESS_CLAMP;
    sd.MaxLOD = D3D11_FLOAT32_MAX;
    sd.Filter = D3D11_FILTER_MIN_MAG_MIP_LINEAR;
    throw_if_failed(device_->CreateSamplerState(&sd, &samp_linear_), "CreateSampler(linear)");
    sd.Filter = D3D11_FILTER_MIN_MAG_MIP_POINT;
    throw_if_failed(device_->CreateSamplerState(&sd, &samp_point_), "CreateSampler(point)");
}

void D3DPipeline::create_swap_chain(HWND overlay_hwnd,
                                    UINT disp_w,
                                    UINT disp_h,
                                    bool allow_tearing,
                                    bool vblank_paced,
                                    HdrOutputMode hdr_mode,
                                    const DisplayHdrInfo* disp_hdr) {
    release_swap_chain();
    if (!device_) initialize_device();

    disp_w_ = disp_w;
    disp_h_ = disp_h;
    vblank_paced_ = vblank_paced;
    allow_tearing_ = (!vblank_paced_) && allow_tearing && tearing_supported_;
    present_slot_acquired_ = false;
    active_hdr_mode_ = hdr_mode;
    hdr_colorspace_set_ = false;
    sdr_white_nits_ = (disp_hdr && disp_hdr->sdr_white_nits >= 80.0f) ? disp_hdr->sdr_white_nits : 240.0f;

    auto make_sc_desc = [&](HdrOutputMode m) {
        DXGI_SWAP_CHAIN_DESC1 scd{};
        scd.Width = disp_w;
        scd.Height = disp_h;
        scd.Format = hdr_swapchain_format(m);
        scd.SampleDesc.Count = 1;
        scd.BufferUsage = DXGI_USAGE_RENDER_TARGET_OUTPUT;
        // BufferCount=3 with MaxFrameLatency=2 + VBlank-paced Present(1,0) gives a clean 1-VBlank
        // FIFO jitter absorber on DWM-composited overlays (zero mailbox frame drops!).
        scd.BufferCount = 3;
        scd.Scaling = DXGI_SCALING_STRETCH;
        scd.SwapEffect = DXGI_SWAP_EFFECT_FLIP_DISCARD;
        scd.AlphaMode = DXGI_ALPHA_MODE_IGNORE;
        scd.Flags = DXGI_SWAP_CHAIN_FLAG_FRAME_LATENCY_WAITABLE_OBJECT |
                    (allow_tearing_ ? DXGI_SWAP_CHAIN_FLAG_ALLOW_TEARING : 0u);
        return scd;
    };

    Microsoft::WRL::ComPtr<IDXGISwapChain1> sc1;
    DXGI_SWAP_CHAIN_DESC1 scd = make_sc_desc(active_hdr_mode_);
    HRESULT hr = factory_->CreateSwapChainForHwnd(device_.Get(), overlay_hwnd, &scd, nullptr,
                                                  nullptr, &sc1);
    if (FAILED(hr) && active_hdr_mode_ != HdrOutputMode::Sdr) {
        // Safe fallback to SDR if display driver rejects HDR10/FP16 swapchain creation.
        active_hdr_mode_ = HdrOutputMode::Sdr;
        scd = make_sc_desc(active_hdr_mode_);
        hr = factory_->CreateSwapChainForHwnd(device_.Get(), overlay_hwnd, &scd, nullptr, nullptr,
                                              &sc1);
    }
    throw_if_failed(hr, "CreateSwapChainForHwnd");
    factory_->MakeWindowAssociation(overlay_hwnd, DXGI_MWA_NO_ALT_ENTER);
    throw_if_failed(sc1.As(&swap_chain_), "QueryInterface(IDXGISwapChain3)");

    if (active_hdr_mode_ != HdrOutputMode::Sdr) {
        DXGI_COLOR_SPACE_TYPE target_cs = hdr_swapchain_colorspace(active_hdr_mode_);
        UINT cs_support = 0;
        if (SUCCEEDED(swap_chain_->CheckColorSpaceSupport(target_cs, &cs_support)) &&
            (cs_support & DXGI_SWAP_CHAIN_COLOR_SPACE_SUPPORT_FLAG_PRESENT) != 0 &&
            SUCCEEDED(swap_chain_->SetColorSpace1(target_cs))) {
            hdr_colorspace_set_ = true;
            if (active_hdr_mode_ == HdrOutputMode::Hdr10 && disp_hdr) {
                Microsoft::WRL::ComPtr<IDXGISwapChain4> sc4;
                if (SUCCEEDED(swap_chain_.As(&sc4)) && sc4) {
                    auto meta = build_hdr10_metadata(*disp_hdr);
                    sc4->SetHDRMetaData(DXGI_HDR_METADATA_TYPE_HDR10, sizeof(meta), &meta);
                }
            }
        } else {
            // Driver rejected the HDR color space -> recreate clean SDR swapchain so output is never washed out!
            swap_chain_.Reset();
            sc1.Reset();
            active_hdr_mode_ = HdrOutputMode::Sdr;
            scd = make_sc_desc(active_hdr_mode_);
            throw_if_failed(factory_->CreateSwapChainForHwnd(device_.Get(), overlay_hwnd, &scd,
                                                             nullptr, nullptr, &sc1),
                            "CreateSwapChainForHwnd(SDR fallback)");
            throw_if_failed(sc1.As(&swap_chain_), "QueryInterface(IDXGISwapChain3)");
        }
    }

    throw_if_failed(swap_chain_->SetMaximumFrameLatency(2), "SetMaximumFrameLatency(2)");
    latency_waitable_ = swap_chain_->GetFrameLatencyWaitableObject();

    Microsoft::WRL::ComPtr<ID3D11Texture2D> bb;
    throw_if_failed(swap_chain_->GetBuffer(0, IID_PPV_ARGS(&bb)), "SwapChain::GetBuffer(0)");
    throw_if_failed(device_->CreateRenderTargetView(bb.Get(), nullptr, &backbuffer_rtv_),
                    "CreateRenderTargetView(backbuffer)");

    D3D11_TEXTURE2D_DESC hd{};
    hd.Width = disp_w;
    hd.Height = disp_h;
    hd.MipLevels = 1;
    hd.ArraySize = 1;
    // Perceptual temporal history: 10-bit PQ Rec.2020 in HDR modes eliminates 8-bit shadow banding!
    hd.Format = (active_hdr_mode_ != HdrOutputMode::Sdr) ? DXGI_FORMAT_R10G10B10A2_UNORM
                                                         : DXGI_FORMAT_R8G8B8A8_UNORM;
    hd.SampleDesc.Count = 1;
    hd.Usage = D3D11_USAGE_DEFAULT;
    hd.BindFlags = D3D11_BIND_RENDER_TARGET | D3D11_BIND_SHADER_RESOURCE;
    for (int i = 0; i < 2; ++i) {
        throw_if_failed(device_->CreateTexture2D(&hd, nullptr, &hr_hist_tex_[i]),
                        "CreateTexture2D(hr_hist)");
        throw_if_failed(device_->CreateRenderTargetView(hr_hist_tex_[i].Get(), nullptr,
                                                        &hr_hist_rtv_[i]),
                        "CreateRTV(hr_hist)");
        throw_if_failed(device_->CreateShaderResourceView(hr_hist_tex_[i].Get(), nullptr,
                                                          &hr_hist_srv_[i]),
                        "CreateSRV(hr_hist)");
    }
    hr_hist_idx_ = 0;
    temporal_history_valid_ = false;
}

void D3DPipeline::release_swap_chain() noexcept {
    drain_async_pipeline();
    hud_.release_target();
    if (context_) {
        context_->OMSetRenderTargets(0, nullptr, nullptr);
        context_->Flush();
    }
    backbuffer_rtv_.Reset();
    for (int i = 0; i < 2; ++i) {
        hr_hist_rtv_[i].Reset();
        hr_hist_srv_[i].Reset();
        hr_hist_tex_[i].Reset();
    }
    if (latency_waitable_) {
        CloseHandle(latency_waitable_);
        latency_waitable_ = nullptr;
    }
    present_slot_acquired_ = false;
    swap_chain_.Reset();
}

void D3DPipeline::ensure_frame_resources(UINT client_w,
                                         UINT client_h,
                                         UINT npu_in_w,
                                         UINT npu_in_h,
                                         UINT npu_out_w,
                                         UINT npu_out_h,
                                         FitMode fit_mode) {
    viewport_rect_ = compute_viewport_rect(client_w, client_h, disp_w_, disp_h_, fit_mode);
    UINT vp_w = (std::max<UINT>)(1, static_cast<UINT>(std::round(viewport_rect_.width)));
    UINT vp_h = (std::max<UINT>)(1, static_cast<UINT>(std::round(viewport_rect_.height)));

    DXGI_FORMAT want_lr_fmt = hdr_capture_active_ ? DXGI_FORMAT_R16G16B16A16_FLOAT
                                                  : DXGI_FORMAT_B8G8R8A8_UNORM;
    DXGI_FORMAT want_spatial_fmt = (active_hdr_mode_ != HdrOutputMode::Sdr)
                                       ? DXGI_FORMAT_R10G10B10A2_UNORM
                                       : DXGI_FORMAT_R8G8B8A8_UNORM;

    bool resizing_any =
        (client_w != client_w_ || client_h != client_h_ || want_lr_fmt != lr_tex_format_) ||
        (npu_in_w > 0 && npu_in_h > 0 && (npu_in_w != npu_in_w_ || npu_in_h != npu_in_h_)) ||
        (npu_out_w > 0 && npu_out_h > 0 && (npu_out_w != npu_out_w_ || npu_out_h != npu_out_h_)) ||
        (vp_w != spatial_w_ || vp_h != spatial_h_ || want_spatial_fmt != spatial_tex_format_);
    if (resizing_any) {
        drain_async_pipeline();
    }

    // 1. 3-slot cropped client LR textures (for Temporal / Split / GPU-only modes)
    if (client_w != client_w_ || client_h != client_h_ || want_lr_fmt != lr_tex_format_) {
        client_w_ = client_w;
        client_h_ = client_h;
        lr_tex_format_ = want_lr_fmt;
        D3D11_TEXTURE2D_DESC ld{};
        ld.Width = client_w;
        ld.Height = client_h;
        ld.MipLevels = 1;
        ld.ArraySize = 1;
        ld.Format = want_lr_fmt;
        ld.SampleDesc.Count = 1;
        ld.Usage = D3D11_USAGE_DEFAULT;
        ld.BindFlags = D3D11_BIND_SHADER_RESOURCE;
        for (int i = 0; i < kRingSize; ++i) {
            throw_if_failed(device_->CreateTexture2D(&ld, nullptr, &lr_tex_[i]),
                            "CreateTexture2D(lr)");
            throw_if_failed(device_->CreateShaderResourceView(lr_tex_[i].Get(), nullptr,
                                                              &lr_srv_[i]),
                            "CreateSRV(lr)");
        }
        lr_idx_ = 0;
        temporal_history_valid_ = false;
    }

    // 2. 3-slot Input Pack Ring (GPU Pack || Hexagon NPU || GPU Present simultaneously!):
    if (npu_in_w > 0 && npu_in_h > 0 && (npu_in_w != npu_in_w_ || npu_in_h != npu_in_h_)) {
        npu_in_w_ = npu_in_w;
        npu_in_h_ = npu_in_h;
        uint32_t total_quads = (npu_in_w * npu_in_h + 3u) / 4u;
        pack_buf_bytes_ = static_cast<size_t>(total_quads) * 12u;
        UINT gpu_bytes = static_cast<UINT>((pack_buf_bytes_ + 15u) & ~15u);

        D3D11_UNORDERED_ACCESS_VIEW_DESC uavd{};
        uavd.Format = DXGI_FORMAT_R32_TYPELESS;
        uavd.ViewDimension = D3D11_UAV_DIMENSION_BUFFER;
        uavd.Buffer.FirstElement = 0;
        uavd.Buffer.NumElements = gpu_bytes / 4u;
        uavd.Buffer.Flags = D3D11_BUFFER_UAV_FLAG_RAW;

        uma_input_active_ = false;
        if (map_on_default_buffers_) {
            D3D11_BUFFER_DESC ubd{};
            ubd.ByteWidth = gpu_bytes;
            ubd.Usage = D3D11_USAGE_DEFAULT;
            ubd.BindFlags = D3D11_BIND_UNORDERED_ACCESS;
            ubd.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
            ubd.MiscFlags = D3D11_RESOURCE_MISC_BUFFER_ALLOW_RAW_VIEWS;
            bool ok = true;
            for (int i = 0; i < kRingSize; ++i) {
                pack_uma_uav_[i].Reset();
                pack_uma_ring_[i].Reset();
                if (FAILED(device_->CreateBuffer(&ubd, nullptr, &pack_uma_ring_[i])) ||
                    FAILED(device_->CreateUnorderedAccessView(pack_uma_ring_[i].Get(), &uavd,
                                                              &pack_uma_uav_[i]))) {
                    ok = false;
                    break;
                }
            }
            if (ok) {
                uma_input_active_ = true;
                pack_uav_.Reset();
                pack_gpu_buf_.Reset();
                for (int i = 0; i < kRingSize; ++i) staging_ring_[i].Reset();
            } else {
                for (int i = 0; i < kRingSize; ++i) {
                    pack_uma_uav_[i].Reset();
                    pack_uma_ring_[i].Reset();
                }
            }
        }

        if (!uma_input_active_) {
            D3D11_BUFFER_DESC pbd{};
            pbd.ByteWidth = gpu_bytes;
            pbd.Usage = D3D11_USAGE_DEFAULT;
            pbd.BindFlags = D3D11_BIND_UNORDERED_ACCESS;
            pbd.MiscFlags = D3D11_RESOURCE_MISC_BUFFER_ALLOW_RAW_VIEWS;
            throw_if_failed(device_->CreateBuffer(&pbd, nullptr, &pack_gpu_buf_),
                            "CreateBuffer(pack_gpu)");
            throw_if_failed(device_->CreateUnorderedAccessView(pack_gpu_buf_.Get(), &uavd, &pack_uav_),
                            "CreateUAV(pack_gpu)");

            D3D11_BUFFER_DESC sbd{};
            sbd.ByteWidth = gpu_bytes;
            sbd.Usage = D3D11_USAGE_STAGING;
            sbd.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
            for (int i = 0; i < kRingSize; ++i) {
                throw_if_failed(device_->CreateBuffer(&sbd, nullptr, &staging_ring_[i]),
                                "CreateBuffer(staging_ring)");
            }
        }
        staging_idx_ = 0;
    }

    // 3. 3-slot NPU Output Raw ByteAddressBuffer SRV Ring:
    if (npu_out_w > 0 && npu_out_h > 0 && (npu_out_w != npu_out_w_ || npu_out_h != npu_out_h_)) {
        npu_out_w_ = npu_out_w;
        npu_out_h_ = npu_out_h;
        uint32_t total_quads = (npu_out_w * npu_out_h + 3u) / 4u;
        unpack_buf_bytes_ = static_cast<size_t>(total_quads) * 12u;
        UINT dyn_bytes = static_cast<UINT>((unpack_buf_bytes_ + 31u) & ~15u);

        for (int i = 0; i < kRingSize; ++i) {
            aligned_npu_out_[i].assign(dyn_bytes, 0);
        }

        D3D11_SHADER_RESOURCE_VIEW_DESC srvd{};
        srvd.Format = DXGI_FORMAT_R32_TYPELESS;
        srvd.ViewDimension = D3D11_SRV_DIMENSION_BUFFEREX;
        srvd.BufferEx.FirstElement = 0;
        srvd.BufferEx.NumElements = dyn_bytes / 4u;
        srvd.BufferEx.Flags = D3D11_BUFFEREX_SRV_FLAG_RAW;

        uma_output_active_ = false;
        if (map_on_default_buffers_) {
            D3D11_BUFFER_DESC ubd{};
            ubd.ByteWidth = dyn_bytes;
            ubd.Usage = D3D11_USAGE_DEFAULT;
            ubd.BindFlags = D3D11_BIND_SHADER_RESOURCE;
            ubd.CPUAccessFlags = D3D11_CPU_ACCESS_WRITE;
            ubd.MiscFlags = D3D11_RESOURCE_MISC_BUFFER_ALLOW_RAW_VIEWS;
            bool ok = true;
            for (int i = 0; i < kRingSize; ++i) {
                unpack_uma_srv_[i].Reset();
                unpack_uma_ring_[i].Reset();
                if (FAILED(device_->CreateBuffer(&ubd, nullptr, &unpack_uma_ring_[i])) ||
                    FAILED(device_->CreateShaderResourceView(unpack_uma_ring_[i].Get(), &srvd,
                                                             &unpack_uma_srv_[i]))) {
                    ok = false;
                    break;
                }
            }
            if (ok) {
                uma_output_active_ = true;
                for (int i = 0; i < kRingSize; ++i) {
                    unpack_dyn_srv_[i].Reset();
                    unpack_dyn_ring_[i].Reset();
                }
            } else {
                for (int i = 0; i < kRingSize; ++i) {
                    unpack_uma_srv_[i].Reset();
                    unpack_uma_ring_[i].Reset();
                }
            }
        }

        if (!uma_output_active_) {
            D3D11_BUFFER_DESC dbd{};
            dbd.ByteWidth = dyn_bytes;
            dbd.Usage = D3D11_USAGE_DYNAMIC;
            dbd.BindFlags = D3D11_BIND_SHADER_RESOURCE;
            dbd.CPUAccessFlags = D3D11_CPU_ACCESS_WRITE;
            dbd.MiscFlags = D3D11_RESOURCE_MISC_BUFFER_ALLOW_RAW_VIEWS;
            for (int i = 0; i < kRingSize; ++i) {
                throw_if_failed(device_->CreateBuffer(&dbd, nullptr, &unpack_dyn_ring_[i]),
                                "CreateBuffer(unpack_dyn)");
                throw_if_failed(device_->CreateShaderResourceView(unpack_dyn_ring_[i].Get(), &srvd,
                                                                  &unpack_dyn_srv_[i]),
                                "CreateSRV(unpack_dyn)");
            }
        }
    }

    // 4. Viewport-sized spatial reconstruction target (for GPU SGSR v1 / Bicubic)
    if (vp_w != spatial_w_ || vp_h != spatial_h_ || want_spatial_fmt != spatial_tex_format_) {
        spatial_w_ = vp_w;
        spatial_h_ = vp_h;
        spatial_tex_format_ = want_spatial_fmt;
        D3D11_TEXTURE2D_DESC sd{};
        sd.Width = vp_w;
        sd.Height = vp_h;
        sd.MipLevels = 1;
        sd.ArraySize = 1;
        sd.Format = want_spatial_fmt;
        sd.SampleDesc.Count = 1;
        sd.Usage = D3D11_USAGE_DEFAULT;
        sd.BindFlags = D3D11_BIND_RENDER_TARGET | D3D11_BIND_SHADER_RESOURCE;
        throw_if_failed(device_->CreateTexture2D(&sd, nullptr, &spatial_tex_),
                        "CreateTexture2D(spatial)");
        throw_if_failed(device_->CreateRenderTargetView(spatial_tex_.Get(), nullptr, &spatial_rtv_),
                        "CreateRTV(spatial)");
        throw_if_failed(device_->CreateShaderResourceView(spatial_tex_.Get(), nullptr,
                                                          &spatial_srv_),
                        "CreateSRV(spatial)");
        temporal_history_valid_ = false;
    }

    ssaa_active_ = (npu_out_w_ > spatial_w_ || npu_out_h_ > spatial_h_);
}

void D3DPipeline::harvest_pack_timestamps() noexcept {
    int q = pack_q_idx_;
    if (pack_q_issued_ >= kGpuQuerySlots && pack_disjoint_[q]) {
        D3D11_QUERY_DATA_TIMESTAMP_DISJOINT dj{};
        if (context_->GetData(pack_disjoint_[q].Get(), &dj, sizeof(dj),
                              D3D11_ASYNC_GETDATA_DONOTFLUSH) == S_OK &&
            !dj.Disjoint && dj.Frequency > 0) {
            UINT64 p0 = 0, p1 = 0;
            if (context_->GetData(pack_ts_start_[q].Get(), &p0, sizeof(p0),
                                  D3D11_ASYNC_GETDATA_DONOTFLUSH) == S_OK &&
                context_->GetData(pack_ts_end_[q].Get(), &p1, sizeof(p1),
                                  D3D11_ASYNC_GETDATA_DONOTFLUSH) == S_OK) {
                last_pack_gpu_ms_ = (p1 >= p0)
                                        ? (static_cast<double>(p1 - p0) * 1000.0 /
                                           static_cast<double>(dj.Frequency))
                                        : 0.0;
                last_adreno_gpu_ms_ = last_pack_gpu_ms_ + last_present_gpu_ms_;
            }
        }
    }
}

void D3DPipeline::harvest_present_timestamps() noexcept {
    int q = pres_q_idx_;
    if (pres_q_issued_ >= kGpuQuerySlots && pres_disjoint_[q]) {
        D3D11_QUERY_DATA_TIMESTAMP_DISJOINT dj{};
        if (context_->GetData(pres_disjoint_[q].Get(), &dj, sizeof(dj),
                              D3D11_ASYNC_GETDATA_DONOTFLUSH) == S_OK &&
            !dj.Disjoint && dj.Frequency > 0) {
            UINT64 s0 = 0, s1 = 0;
            if (context_->GetData(pres_ts_start_[q].Get(), &s0, sizeof(s0),
                                  D3D11_ASYNC_GETDATA_DONOTFLUSH) == S_OK &&
                context_->GetData(pres_ts_end_[q].Get(), &s1, sizeof(s1),
                                  D3D11_ASYNC_GETDATA_DONOTFLUSH) == S_OK) {
                last_present_gpu_ms_ = (s1 >= s0)
                                           ? (static_cast<double>(s1 - s0) * 1000.0 /
                                              static_cast<double>(dj.Frequency))
                                           : 0.0;
                last_adreno_gpu_ms_ = last_pack_gpu_ms_ + last_present_gpu_ms_;
            }
        }
    }
}

void D3DPipeline::refresh_present_retirements() noexcept {
    if (!context_) return;
    for (int s = 0; s < kRingSize; ++s) {
        if (slots_[s].state == SlotState::Free && slots_[s].present_pending) {
            if (!present_done_evt_[s]) {
                slots_[s].present_pending = false;
                continue;
            }
            BOOL done = FALSE;
            HRESULT hr = context_->GetData(present_done_evt_[s].Get(), &done, sizeof(done),
                                           D3D11_ASYNC_GETDATA_DONOTFLUSH);
            if (hr == S_OK && done) {
                slots_[s].present_pending = false;
            }
        }
    }
}

int D3DPipeline::find_free_slot(bool temporal_enabled) noexcept {
    refresh_present_retirements();
    // Enforce max 1 slot in Packing at a time so WGC Drop-to-Latest always feeds the freshest frame!
    for (int s = 0; s < kRingSize; ++s) {
        if (slots_[s].state == SlotState::Packing) return -1;
    }
    for (int offset = 0; offset < kRingSize; ++offset) {
        int s = (next_slot_hint_ + offset) % kRingSize;
        if (slots_[s].state != SlotState::Free) continue;
        if (slots_[s].present_pending) continue;
        if (temporal_enabled && s == prev_presented_slot_) continue;
        return s;
    }
    return -1;
}

bool D3DPipeline::has_packing_slot() const noexcept {
    // Request sub-ms timer polling while a Packing slot is waiting on GPU Pack completion
    // OR ready to enter an idle NPU worker; sleep silently once packed & waiting on busy NPU!
    bool npu_busy = false;
    for (int s = 0; s < kRingSize; ++s) {
        if (slots_[s].state == SlotState::NpuRunning) {
            npu_busy = true;
            break;
        }
    }
    for (int s = 0; s < kRingSize; ++s) {
        if (slots_[s].state == SlotState::Packing && (!slots_[s].pack_ready || !npu_busy)) {
            return true;
        }
    }
    return false;
}

bool D3DPipeline::has_in_flight_work() const noexcept {
    for (int s = 0; s < kRingSize; ++s) {
        if (slots_[s].state != SlotState::Free) return true;
    }
    return false;
}

bool D3DPipeline::can_accept_pack(bool temporal_enabled) noexcept {
    return find_free_slot(temporal_enabled) >= 0;
}

void D3DPipeline::dispatch_pack_into_slot(int slot,
                                          ID3D11Texture2D* wgc_tex,
                                          const D3D11_BOX& client_box,
                                          const VisualState& state) {
    harvest_pack_timestamps();
    int pq = pack_q_idx_;
    if (pack_disjoint_[pq]) {
        context_->Begin(pack_disjoint_[pq].Get());
        context_->End(pack_ts_start_[pq].Get());
    }

    bool need_lr_copy = state.temporal_enabled || state.split_compare;
    Microsoft::WRL::ComPtr<ID3D11ShaderResourceView> direct_wgc_srv;
    ID3D11ShaderResourceView* pack_src_srv = nullptr;
    uint32_t pack_crop_left = 0;
    uint32_t pack_crop_top = 0;

    if (need_lr_copy) {
        context_->CopySubresourceRegion(lr_tex_[slot].Get(), 0, 0, 0, 0, wgc_tex, 0, &client_box);
        pack_src_srv = lr_srv_[slot].Get();
        slots_[slot].has_lr_copy = true;
    } else {
        slots_[slot].has_lr_copy = false;
        if (SUCCEEDED(device_->CreateShaderResourceView(wgc_tex, nullptr, &direct_wgc_srv)) &&
            direct_wgc_srv) {
            pack_src_srv = direct_wgc_srv.Get();
            pack_crop_left = client_box.left;
            pack_crop_top = client_box.top;
        } else {
            context_->CopySubresourceRegion(lr_tex_[slot].Get(), 0, 0, 0, 0, wgc_tex, 0, &client_box);
            pack_src_srv = lr_srv_[slot].Get();
            slots_[slot].has_lr_copy = true;
        }
    }

    uint32_t total_quads = (npu_in_w_ * npu_in_h_ + 3u) / 4u;
    {
        D3D11_MAPPED_SUBRESOURCE m{};
        throw_if_failed(context_->Map(cb_pack_.Get(), 0, D3D11_MAP_WRITE_DISCARD, 0, &m),
                        "Map(cb_pack)");
        PackCB cb{};
        cb.cropLeft = pack_crop_left;
        cb.cropTop = pack_crop_top;
        cb.srcWidth = client_w_;
        cb.srcHeight = client_h_;
        cb.dstWidth = npu_in_w_;
        cb.dstHeight = npu_in_h_;
        cb.totalQuads = total_quads;
        cb.exactCopy = (client_w_ == npu_in_w_ && client_h_ == npu_in_h_) ? 1u : 0u;
        std::memcpy(m.pData, &cb, sizeof(cb));
        context_->Unmap(cb_pack_.Get(), 0);
    }

    ID3D11ShaderResourceView* pack_srvs[] = {pack_src_srv};
    ID3D11UnorderedAccessView* pack_uavs[] = {
        uma_input_active_ ? pack_uma_uav_[slot].Get() : pack_uav_.Get()};
    ID3D11Buffer* pack_cbs[] = {cb_pack_.Get()};
    ID3D11SamplerState* samps[] = {samp_linear_.Get()};
    bool use_2d = ((npu_in_w_ & 3u) == 0u);
    ID3D11ComputeShader* pack_cs = nullptr;
    if (hdr_capture_active_) {
        pack_cs = use_2d ? cs_pack_2d_hdr_pq_.Get() : cs_pack_1d_hdr_pq_.Get();
    } else {
        pack_cs = use_2d ? cs_pack_2d_.Get() : cs_pack_1d_.Get();
    }
    context_->CSSetShader(pack_cs, nullptr, 0);
    context_->CSSetConstantBuffers(0, 1, pack_cbs);
    context_->CSSetShaderResources(0, 1, pack_srvs);
    context_->CSSetSamplers(0, 1, samps);
    context_->CSSetUnorderedAccessViews(0, 1, pack_uavs, nullptr);
    if (use_2d) {
        uint32_t quads_per_row = npu_in_w_ >> 2u;
        context_->Dispatch((quads_per_row + 15u) / 16u, (npu_in_h_ + 15u) / 16u, 1);
    } else {
        context_->Dispatch((total_quads + 255u) / 256u, 1, 1);
    }

    ID3D11UnorderedAccessView* null_uav[] = {nullptr};
    ID3D11ShaderResourceView* null_srv[] = {nullptr};
    context_->CSSetUnorderedAccessViews(0, 1, null_uav, nullptr);
    context_->CSSetShaderResources(0, 1, null_srv);
    direct_wgc_srv.Reset();

    if (!uma_input_active_) {
        context_->CopyResource(staging_ring_[slot].Get(), pack_gpu_buf_.Get());
    }
    if (pack_done_evt_[slot]) {
        context_->End(pack_done_evt_[slot].Get());
    }
    if (pack_disjoint_[pq]) {
        context_->End(pack_ts_end_[pq].Get());
        context_->End(pack_disjoint_[pq].Get());
        pack_q_idx_ = (pack_q_idx_ + 1) % kGpuQuerySlots;
        ++pack_q_issued_;
    }
}

bool D3DPipeline::submit_pack_async(ID3D11Texture2D* wgc_tex,
                                    const D3D11_BOX& client_box,
                                    std::shared_ptr<void> wgc_guard,
                                    const VisualState& state,
                                    double capture_ms,
                                    uint64_t game_frames_covered,
                                    bool flush_now) {
    if (!wgc_tex || npu_in_w_ == 0 || npu_in_h_ == 0) return false;
    int slot = find_free_slot(state.temporal_enabled);
    if (slot < 0) return false;

    slots_[slot].t_pack_submit = Clock::now();
    slots_[slot].capture_ms = capture_ms;
    slots_[slot].game_frames_covered = game_frames_covered;
    slots_[slot].pack_wait_ms = 0.0;
    slots_[slot].npu_ms = 0.0;
    slots_[slot].pack_ready = false;
    slots_[slot].direct_output_map = state.direct_output_map;

    dispatch_pack_into_slot(slot, wgc_tex, client_box, state);
    slots_[slot].wgc_guard = std::move(wgc_guard);
    slots_[slot].state = SlotState::Packing;
    next_slot_hint_ = (slot + 1) % kRingSize;

    if (flush_now) {
        context_->Flush();
    }
    return true;
}

bool D3DPipeline::try_acquire_present_slot() noexcept {
    if (!latency_waitable_) return true;
    if (present_slot_acquired_) return true;
    if (WaitForSingleObject(latency_waitable_, 0) == WAIT_OBJECT_0) {
        present_slot_acquired_ = true;
        return true;
    }
    return false;
}

void D3DPipeline::harvest_completed_npu() {
    if (!npu_job_done_fast_.load(std::memory_order_acquire)) return;

    int slot = -1;
    double npu_ms = 0.0;
    std::exception_ptr err;
    {
        std::lock_guard<std::mutex> lk(npu_mtx_);
        if (!npu_job_done_) return;
        slot = npu_job_slot_;
        npu_ms = npu_job_ms_;
        err = npu_job_err_;
        npu_job_done_ = false;
        npu_job_done_fast_.store(false, std::memory_order_release);
        npu_job_slot_ = -1;
        npu_job_err_ = nullptr;
    }
    if (slot < 0 || slot >= kRingSize) return;

    auto& sl = slots_[slot];
    // Unmap both UMA buffers immediately so Hexagon NPU worker is free for the next slot
    // and GPU SRV reads are coherent before Present!
    if (sl.out_mapped) {
        ID3D11Buffer* out_buf =
            uma_output_active_ ? unpack_uma_ring_[slot].Get() : unpack_dyn_ring_[slot].Get();
        if (out_buf) context_->Unmap(out_buf, 0);
        sl.out_mapped = false;
    }
    if (sl.in_mapped) {
        ID3D11Buffer* in_buf =
            uma_input_active_ ? pack_uma_ring_[slot].Get() : staging_ring_[slot].Get();
        if (in_buf) context_->Unmap(in_buf, 0);
        sl.in_mapped = false;
    }

    if (err) {
        sl.state = SlotState::Free;
        sl.present_pending = false;
        std::rethrow_exception(err);
    }

    sl.state = SlotState::NpuDone;
    sl.npu_ms = npu_ms;

    // If DXGI's VBlank FIFO is already full (>60 FPS game on 60 Hz display) and an older
    // unpresented frame is sitting in ready_present_fifo_, drop the older frame so input
    // latency stays strictly bounded and Packing + NPU never starve!
    if (ready_present_count_ >= 1 && !try_acquire_present_slot()) {
        int dropped_slot = ready_present_fifo_[0];
        if (dropped_slot >= 0 && dropped_slot < kRingSize) {
            sl.game_frames_covered += slots_[dropped_slot].game_frames_covered;
            slots_[dropped_slot].state = SlotState::Free;
            slots_[dropped_slot].present_pending = false;
        }
        for (int i = 1; i < ready_present_count_; ++i) {
            ready_present_fifo_[i - 1] = ready_present_fifo_[i];
        }
        --ready_present_count_;
        ready_present_fifo_[ready_present_count_] = -1;
    }

    if (ready_present_count_ < kRingSize) {
        ready_present_fifo_[ready_present_count_++] = slot;
    } else {
        sl.state = SlotState::Free;
        sl.present_pending = false;
    }
}

bool D3DPipeline::pump_packed_to_npu(INpuUpscaler* npu_runner, const VisualState& state) {
    if (!npu_runner) return false;
    harvest_completed_npu();
    refresh_present_retirements();

    int pack_slot = -1;
    for (int s = 0; s < kRingSize; ++s) {
        if (slots_[s].state == SlotState::Packing) {
            pack_slot = s;
            break;
        }
    }
    if (pack_slot < 0) return false;

    auto& sl = slots_[pack_slot];

    // 1. Even if Hexagon NPU is currently busy on another slot, release wgc_guard the microsecond
    //    GPU Pack CS finishes so WGC's 3-buffer pool NEVER starves!
    if (!sl.pack_ready && pack_done_evt_[pack_slot]) {
        BOOL done = FALSE;
        if (context_->GetData(pack_done_evt_[pack_slot].Get(), &done, sizeof(done),
                              D3D11_ASYNC_GETDATA_DONOTFLUSH) == S_OK &&
            done) {
            sl.pack_ready = true;
            sl.pack_wait_ms = ms_since(sl.t_pack_submit);
            sl.wgc_guard.reset();
        }
    }

    // 2. Timeout safety guard: never hang forever if GPU stalled >250ms or user pressed Ctrl+Alt+Esc.
    if (!sl.pack_ready) {
        double waited = ms_since(sl.t_pack_submit);
        if (OverlayWindow::emergency_exit_requested() || waited >= 250.0) {
            sl.wgc_guard.reset();
            sl.state = SlotState::Free;
            sl.pack_ready = false;
            return false;
        }
    }

    // 3. Check if Dedicated Hexagon NPU Worker Thread is idle (not running and no unharvested frame).
    {
        std::lock_guard<std::mutex> lk(npu_mtx_);
        if (npu_worker_busy_ || npu_has_job_ || npu_job_done_) {
            return false;
        }
    }

    // 4. Non-blocking Map(READ): returns immediately in ~0.01ms if GPU Pack finished, or WAS_STILL_DRAWING!
    ID3D11Buffer* read_buf =
        uma_input_active_ ? pack_uma_ring_[pack_slot].Get() : staging_ring_[pack_slot].Get();
    HRESULT mhr = context_->Map(read_buf, 0, D3D11_MAP_READ, D3D11_MAP_FLAG_DO_NOT_WAIT,
                                &sl.mapped_in);
    if (mhr == DXGI_ERROR_WAS_STILL_DRAWING) {
        return false;
    }
    throw_if_failed(mhr, "Map(pack_in async)");
    sl.in_mapped = true;
    sl.wgc_guard.reset();
    if (!sl.pack_ready) {
        sl.pack_ready = true;
        sl.pack_wait_ms = ms_since(sl.t_pack_submit);
    }

    uint8_t* out_ptr = nullptr;
    size_t exact_in_bytes = static_cast<size_t>(npu_in_w_) * npu_in_h_ * 3u;
    size_t exact_out_bytes = static_cast<size_t>(npu_out_w_) * npu_out_h_ * 3u;
    sl.direct_output_map = state.direct_output_map;

    if (sl.direct_output_map) {
        ID3D11Buffer* out_buf = uma_output_active_ ? unpack_uma_ring_[pack_slot].Get()
                                                   : unpack_dyn_ring_[pack_slot].Get();
        D3D11_MAP out_map_type = uma_output_active_ ? D3D11_MAP_WRITE : D3D11_MAP_WRITE_DISCARD;
        HRESULT ohr = context_->Map(out_buf, 0, out_map_type, 0, &sl.mapped_out);
        if (FAILED(ohr)) {
            context_->Unmap(read_buf, 0);
            sl.in_mapped = false;
            sl.state = SlotState::Free;
            throw_if_failed(ohr, "Map(npu_out async)");
        }
        sl.out_mapped = true;
        out_ptr = static_cast<uint8_t*>(sl.mapped_out.pData);
    } else {
        out_ptr = aligned_npu_out_[pack_slot].data();
    }

    // 5. Launch Hexagon NPU HTP inference asynchronously on dedicated worker thread!
    ensure_npu_worker_started();
    sl.state = SlotState::NpuRunning;
    {
        std::lock_guard<std::mutex> lk(npu_mtx_);
        npu_job_slot_ = pack_slot;
        npu_job_runner_ = npu_runner;
        npu_job_in_ = static_cast<const uint8_t*>(sl.mapped_in.pData);
        npu_job_in_bytes_ = exact_in_bytes;
        npu_job_out_ = out_ptr;
        npu_job_out_bytes_ = exact_out_bytes;
        npu_worker_busy_ = true;
        npu_has_job_ = true;
        npu_job_done_ = false;
        npu_job_done_fast_.store(false, std::memory_order_release);
        npu_job_err_ = nullptr;
    }
    npu_cv_.notify_one();
    return true;
}

void D3DPipeline::capture_backbuffer_image(const std::filesystem::path& capture_path) {
    if (capture_path.empty() || !swap_chain_) return;
    Microsoft::WRL::ComPtr<ID3D11Texture2D> bb;
    if (FAILED(swap_chain_->GetBuffer(0, IID_PPV_ARGS(&bb)))) return;
    save_texture_image(device_.Get(), context_.Get(), bb.Get(), active_hdr_mode_, sdr_white_nits_,
                       capture_path);
}

void D3DPipeline::draw_and_present_slot(int slot,
                                        bool use_npu,
                                        const VisualState& state,
                                        const HudMetrics& hud_metrics,
                                        const PiggybackAcquireFn& try_piggyback,
                                        const std::filesystem::path& capture_bmp_path) {
    // Acquire DXGI waitable token ONLY if the caller did not already acquire it non-blockingly!
    if (latency_waitable_ && !present_slot_acquired_) {
        if (WaitForSingleObjectEx(latency_waitable_, vblank_paced_ ? 50 : 2, TRUE) ==
            WAIT_OBJECT_0) {
            present_slot_acquired_ = true;
        }
    }

    harvest_present_timestamps();
    int sq = pres_q_idx_;
    if (pres_disjoint_[sq]) {
        context_->Begin(pres_disjoint_[sq].Get());
        context_->End(pres_ts_start_[sq].Get());
    }

    ID3D11ShaderResourceView* active_npu_srv =
        uma_output_active_ ? unpack_uma_srv_[slot].Get() : unpack_dyn_srv_[slot].Get();

    if (use_npu && !slots_[slot].direct_output_map) {
        ID3D11Buffer* out_buf =
            uma_output_active_ ? unpack_uma_ring_[slot].Get() : unpack_dyn_ring_[slot].Get();
        D3D11_MAP out_map_type = uma_output_active_ ? D3D11_MAP_WRITE : D3D11_MAP_WRITE_DISCARD;
        D3D11_MAPPED_SUBRESOURCE mapped_out{};
        throw_if_failed(context_->Map(out_buf, 0, out_map_type, 0, &mapped_out), "Map(npu_out)");
        std::memcpy(mapped_out.pData, aligned_npu_out_[slot].data(), unpack_buf_bytes_);
        context_->Unmap(out_buf, 0);
    }

    // Update 2 Hz cached HUD texture (ZERO per-frame Direct2D backbuffer flush!)
    float hud_rect[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    ID3D11ShaderResourceView* hud_srv = hud_.update_cached_bar(hud_metrics, state.show_hud, hud_rect);

    uint32_t shader_mode = 0u;
    if (!use_npu) {
        shader_mode = (state.preset == UpscalePreset::GpuSgsr) ? 1u : 2u;
    }
    bool need_spatial_pass = (!use_npu);
    bool exact_1to1 = use_npu && (npu_out_w_ == spatial_w_) && (npu_out_h_ == spatial_h_);
    int prev_lr_slot = (prev_presented_slot_ >= 0 && prev_presented_slot_ < kRingSize)
                           ? prev_presented_slot_
                           : slot;

    // Compute ratio-adaptive anti-moire SSAA footprint factor once on CPU:
    //   1.33x (720p/800p) -> 0.12 (max crisp micro-detail) | 1.67x (900p) -> 0.20 (clean anti-moire!)
    float ssaa_ratio = (use_npu && viewport_rect_.width > 0.5f)
                           ? (static_cast<float>(npu_out_w_) / viewport_rect_.width)
                           : 1.0f;
    float ssaa_blend = std::clamp(0.10f + (ssaa_ratio - 1.25f) * 0.24f, 0.10f, 0.22f);

    {
        D3D11_MAPPED_SUBRESOURCE m{};
        throw_if_failed(context_->Map(cb_present_.Get(), 0, D3D11_MAP_WRITE_DISCARD, 0, &m),
                        "Map(cb_present)");
        PresentCB cb{};
        cb.viewportRect[0] = viewport_rect_.left;
        cb.viewportRect[1] = viewport_rect_.top;
        cb.viewportRect[2] = viewport_rect_.width;
        cb.viewportRect[3] = viewport_rect_.height;
        cb.hudRect[0] = hud_rect[0];
        cb.hudRect[1] = hud_rect[1];
        cb.hudRect[2] = hud_rect[2];
        cb.hudRect[3] = hud_rect[3];
        cb.cursorState[0] = hud_metrics.cursor_x;
        cb.cursorState[1] = hud_metrics.cursor_y;
        cb.cursorState[2] = hud_metrics.draw_virtual_cursor ? 1.0f : 0.0f;
        cb.cursorState[3] = 1.0f;
        cb.displaySize[0] = static_cast<float>(disp_w_);
        cb.displaySize[1] = static_cast<float>(disp_h_);
        cb.lrSize[0] = static_cast<float>(client_w_);
        cb.lrSize[1] = static_cast<float>(client_h_);
        cb.hrSize[0] = static_cast<float>(use_npu ? npu_out_w_ : client_w_);
        cb.hrSize[1] = static_cast<float>(use_npu ? npu_out_h_ : client_h_);
        cb.rcasSharpness = state.rcas_sharpness;
        cb.temporalStrength = state.temporal_strength;
        cb.temporalThreshold = state.temporal_motion_threshold;
        cb.splitPos = state.split_position;
        cb.mode = shader_mode;
        cb.splitEnable = state.split_compare ? 1u : 0u;
        cb.splitRefMode = (state.split_reference == UpscalePreset::GpuSgsr) ? 1u : 2u;
        cb.temporalEnable = (state.temporal_enabled && temporal_history_valid_) ? 1u : 0u;
        cb.ditherEnable = state.dither_enabled ? 1u : 0u;
        cb.frameIndex = frame_index_;
        cb.exact1To1Npu = exact_1to1 ? 1u : 0u;
        cb.ssaaBlend = ssaa_blend;
        cb.hdrCapture = hdr_capture_active_ ? 1u : 0u;
        cb.hdrOutputMode = static_cast<uint32_t>(active_hdr_mode_);
        cb.sdrWhiteNits = sdr_white_nits_;
        if (active_hdr_mode_ == HdrOutputMode::Hdr10) {
            cb.ditherScale = 0.5f / 1023.0f;
        } else if (active_hdr_mode_ == HdrOutputMode::ScRgb) {
            cb.ditherScale = 0.0f;
        } else {
            cb.ditherScale = 0.5f / 255.0f;
        }
        std::memcpy(m.pData, &cb, sizeof(cb));
        context_->Unmap(cb_present_.Get(), 0);
    }

    context_->OMSetBlendState(nullptr, nullptr, 0xFFFFFFFFu);
    context_->OMSetDepthStencilState(nullptr, 0);
    context_->RSSetState(nullptr);
    context_->RSSetScissorRects(0, nullptr);

    ID3D11Buffer* p_cbs[] = {cb_present_.Get()};
    ID3D11SamplerState* p_samps[] = {samp_linear_.Get(), samp_point_.Get()};
    context_->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
    context_->IASetInputLayout(nullptr);
    context_->VSSetShader(vs_fullscreen_.Get(), nullptr, 0);
    context_->PSSetConstantBuffers(0, 1, p_cbs);
    context_->PSSetSamplers(0, 2, p_samps);

    if (need_spatial_pass) {
        if (context1_) context1_->DiscardView(spatial_rtv_.Get());
        D3D11_VIEWPORT sp_vp{0.0f, 0.0f, static_cast<float>(spatial_w_),
                             static_cast<float>(spatial_h_), 0.0f, 1.0f};
        context_->RSSetViewports(1, &sp_vp);
        ID3D11RenderTargetView* sp_rtvs[] = {spatial_rtv_.Get()};
        context_->OMSetRenderTargets(1, sp_rtvs, nullptr);
        ID3D11ShaderResourceView* sp_srvs[] = {nullptr, lr_srv_[slot].Get()};
        context_->PSSetShaderResources(0, 2, sp_srvs);
        context_->PSSetShader(ps_spatial_.Get(), nullptr, 0);
        context_->Draw(3, 0);

        ID3D11RenderTargetView* clear_rtv[] = {nullptr};
        context_->OMSetRenderTargets(1, clear_rtv, nullptr);
    }

    int curr_hr_hist = hr_hist_idx_;
    int prev_hr_hist = 1 - hr_hist_idx_;

    // Adreno X1-45 TBDR optimization: DiscardView tells GMEM tile hardware to skip loading the old
    // 9.2 MB backbuffer (and 9.2 MB temporal history RT) from LPDDR5X before overwriting!
    if (context1_) {
        context1_->DiscardView(backbuffer_rtv_.Get());
        if (state.temporal_enabled) {
            context1_->DiscardView(hr_hist_rtv_[curr_hr_hist].Get());
        }
    }

    const bool fast_npu_viewport_path = use_npu && !state.split_compare && !state.temporal_enabled;
    if (fast_npu_viewport_path) {
        // Only issue hardware fast-clear for black letterbox/pillarbox bars when viewport < display!
        bool has_bars = (viewport_rect_.left > 0.5f || viewport_rect_.top > 0.5f ||
                         viewport_rect_.width < static_cast<float>(disp_w_) - 0.5f ||
                         viewport_rect_.height < static_cast<float>(disp_h_) - 0.5f);
        if (has_bars) {
            constexpr float kBlack[4] = {0.0f, 0.0f, 0.0f, 1.0f};
            context_->ClearRenderTargetView(backbuffer_rtv_.Get(), kBlack);
        }

        // Rasterize ONLY the active game viewport (skips 230,400 black letterbox pixels on 16:9!)
        // using zero-branch, minimum-VGPR specialist shaders (PSNpuSsaaFast / PSNpu1To1Fast)!
        D3D11_VIEWPORT game_vp{viewport_rect_.left, viewport_rect_.top, viewport_rect_.width,
                               viewport_rect_.height, 0.0f, 1.0f};
        context_->RSSetViewports(1, &game_vp);
        ID3D11RenderTargetView* rtvs[] = {backbuffer_rtv_.Get()};
        context_->OMSetRenderTargets(1, rtvs, nullptr);
        context_->PSSetShaderResources(4, 1, &active_npu_srv);
        ID3D11PixelShader* fast_ps = nullptr;
        if (active_hdr_mode_ == HdrOutputMode::ScRgb) {
            fast_ps = exact_1to1 ? ps_npu_1to1_fast_scrgb_.Get() : ps_npu_ssaa_fast_scrgb_.Get();
        } else {
            // Both SDR (BGRA8) and HDR10 (PQ Rec.2020 R10G10B10A2) run ZERO-EXTRA-COST fast path!
            fast_ps = exact_1to1 ? ps_npu_1to1_fast_.Get() : ps_npu_ssaa_fast_.Get();
        }
        context_->PSSetShader(fast_ps, nullptr, 0);
        context_->Draw(3, 0);
    } else {
        D3D11_VIEWPORT disp_vp{0.0f, 0.0f, static_cast<float>(disp_w_), static_cast<float>(disp_h_),
                               0.0f, 1.0f};
        context_->RSSetViewports(1, &disp_vp);
        if (state.temporal_enabled) {
            ID3D11RenderTargetView* rtvs[] = {backbuffer_rtv_.Get(),
                                              hr_hist_rtv_[curr_hr_hist].Get()};
            context_->OMSetRenderTargets(2, rtvs, nullptr);
        } else {
            ID3D11RenderTargetView* rtvs[] = {backbuffer_rtv_.Get(), nullptr};
            context_->OMSetRenderTargets(1, rtvs, nullptr);
        }

        ID3D11ShaderResourceView* main_srvs[5] = {
            need_spatial_pass ? spatial_srv_.Get() : nullptr,
            lr_srv_[slot].Get(),
            lr_srv_[prev_lr_slot].Get(),
            hr_hist_srv_[prev_hr_hist].Get(),
            use_npu ? active_npu_srv : nullptr,
        };
        context_->PSSetShaderResources(0, 5, main_srvs);
        ID3D11PixelShader* chosen_ps = ps_present_.Get();
        if (use_npu && !state.split_compare) {
            chosen_ps = ps_npu_temporal_.Get();
        }
        context_->PSSetShader(chosen_ps, nullptr, 0);
        context_->Draw(3, 0);
    }

    // Tiny hardware-blended overlay quads (HUD/Toast + Split Badges + Cursor -> ~0.005 ms,
    // ZERO direct D2D backbuffer flushes, exact Windows SDR paper-white mapping in HDR10 & scRGB!).
    bool draw_hud_quad = (hud_rect[2] > 0.5f && hud_rect[3] > 0.5f && hud_srv != nullptr);
    SplitBadgeQuads badges = hud_.update_split_badges(hud_metrics, draw_hud_quad);
    bool draw_badges = (badges.left_srv != nullptr && badges.right_srv != nullptr);
    bool draw_cur_quad = hud_metrics.draw_virtual_cursor;
    if (draw_hud_quad || draw_badges || draw_cur_quad) {
        ID3D11RenderTargetView* bb_only[] = {backbuffer_rtv_.Get(), nullptr};
        context_->OMSetRenderTargets(1, bb_only, nullptr);
        context_->OMSetBlendState(blend_premul_.Get(), nullptr, 0xFFFFFFFFu);

        if (draw_hud_quad) {
            D3D11_VIEWPORT hvp{hud_rect[0], hud_rect[1], hud_rect[2], hud_rect[3], 0.0f, 1.0f};
            context_->RSSetViewports(1, &hvp);
            context_->PSSetShaderResources(5, 1, &hud_srv);
            context_->PSSetShader(ps_hud_quad_.Get(), nullptr, 0);
            context_->Draw(3, 0);
        }
        if (draw_badges) {
            context_->PSSetShader(ps_hud_quad_.Get(), nullptr, 0);
            D3D11_VIEWPORT lvp{badges.left_rect[0], badges.left_rect[1], badges.left_rect[2],
                               badges.left_rect[3], 0.0f, 1.0f};
            context_->RSSetViewports(1, &lvp);
            context_->PSSetShaderResources(5, 1, &badges.left_srv);
            context_->Draw(3, 0);

            D3D11_VIEWPORT rvp{badges.right_rect[0], badges.right_rect[1], badges.right_rect[2],
                               badges.right_rect[3], 0.0f, 1.0f};
            context_->RSSetViewports(1, &rvp);
            context_->PSSetShaderResources(5, 1, &badges.right_srv);
            context_->Draw(3, 0);
        }
        if (draw_cur_quad) {
            float cx0 = std::floor(hud_metrics.cursor_x - 2.0f);
            float cy0 = std::floor(hud_metrics.cursor_y - 2.0f);
            float x0 = (std::max)(0.0f, cx0);
            float y0 = (std::max)(0.0f, cy0);
            float x1 = (std::min)(static_cast<float>(disp_w_), cx0 + 20.0f);
            float y1 = (std::min)(static_cast<float>(disp_h_), cy0 + 26.0f);
            if (x1 > x0 && y1 > y0) {
                D3D11_VIEWPORT cvp{x0, y0, x1 - x0, y1 - y0, 0.0f, 1.0f};
                context_->RSSetViewports(1, &cvp);
                context_->PSSetShader(ps_cursor_quad_.Get(), nullptr, 0);
                context_->Draw(3, 0);
            }
        }
        context_->OMSetBlendState(nullptr, nullptr, 0xFFFFFFFFu);
    }

    ID3D11ShaderResourceView* null_srvs[6] = {nullptr, nullptr, nullptr, nullptr, nullptr, nullptr};
    ID3D11RenderTargetView* null_rtvs[2] = {nullptr, nullptr};
    context_->PSSetShaderResources(0, 6, null_srvs);
    context_->OMSetRenderTargets(2, null_rtvs, nullptr);

    if (present_done_evt_[slot]) {
        context_->End(present_done_evt_[slot].Get());
    }
    if (pres_disjoint_[sq]) {
        context_->End(pres_ts_end_[sq].Get());
        context_->End(pres_disjoint_[sq].Get());
        pres_q_idx_ = (pres_q_idx_ + 1) % kGpuQuerySlots;
        ++pres_q_issued_;
    }

    // FUSED 1-BATCH PACK: Dispatch next WGC pack_rgb8 into another free slot RIGHT BEFORE Present()
    // so Present() flushes BOTH PSNpuSsaaFast (0.64ms) + pack_rgb8 (0.11ms) in ONE single WDDM DMA
    // batch (0.75ms total) BEFORE yielding the Adreno GPU back to the 3D game!
    // Proven on hardware: unfusing into 2 submits adds +10ms wait behind the game's 3D frame!
    if (use_npu && try_piggyback && can_accept_pack(state.temporal_enabled)) {
        PiggybackFrame pf{};
        if (try_piggyback(pf) && pf.texture) {
            submit_pack_async(pf.texture, pf.crop, std::move(pf.frame_guard), state, pf.capture_ms,
                              pf.game_frames_covered, /*flush_now=*/false);
        }
    }

    if (!capture_bmp_path.empty()) {
        capture_backbuffer_image(capture_bmp_path);
    }

    // VBlank-Paced Present(1, 0) on live DWM-composited overlays eliminates ~11 FPS mailbox drops!
    UINT sync_interval = vblank_paced_ ? 1u : 0u;
    UINT present_flags = (!vblank_paced_ && allow_tearing_) ? DXGI_PRESENT_ALLOW_TEARING : 0u;
    HRESULT hr = swap_chain_->Present(sync_interval, present_flags);
    present_slot_acquired_ = false;
    if (FAILED(hr) && hr != DXGI_ERROR_WAS_STILL_DRAWING) {
        throw_if_failed(hr, "SwapChain::Present");
    }

    if (state.temporal_enabled) {
        hr_hist_idx_ = prev_hr_hist;
        temporal_history_valid_ = true;
    } else {
        temporal_history_valid_ = false;
    }
    prev_presented_slot_ = slot;
    frame_index_ += 1;
}

bool D3DPipeline::try_present_completed_async(const VisualState& state,
                                              const HudMetrics& hud_metrics,
                                              FrameTimingsMs& out_timings,
                                              uint64_t& out_game_frames,
                                              const PiggybackAcquireFn& try_piggyback,
                                              const std::filesystem::path& capture_bmp_path) {
    harvest_completed_npu();
    if (ready_present_count_ <= 0) return false;

    // Non-blocking DXGI frame-latency check: if VBlank FIFO is full, return false immediately so
    // the main loop keeps pumping Pack & Hexagon NPU while waiting on latency_waitable_!
    if (!try_acquire_present_slot()) return false;

    int slot = ready_present_fifo_[0];
    for (int i = 1; i < ready_present_count_; ++i) {
        ready_present_fifo_[i - 1] = ready_present_fifo_[i];
    }
    --ready_present_count_;
    ready_present_fifo_[ready_present_count_] = -1;
    if (slot < 0 || slot >= kRingSize) return false;

    auto& sl = slots_[slot];

    auto t_shdr0 = Clock::now();
    draw_and_present_slot(slot, /*use_npu=*/true, state, hud_metrics, try_piggyback,
                          capture_bmp_path);
    double shdr_ms = ms_since(t_shdr0);

    sl.present_pending = true;
    sl.state = SlotState::Free;

    out_timings.capture_ms = sl.capture_ms;
    out_timings.pack_copy_ms = sl.pack_wait_ms;
    out_timings.npu_ms = sl.npu_ms;
    out_timings.shader_present_ms = shdr_ms;
    out_timings.pack_gpu_ms = last_pack_gpu_ms_;
    out_timings.present_gpu_ms = last_present_gpu_ms_;
    out_timings.adreno_gpu_ms = last_adreno_gpu_ms_;
    out_timings.skipped = false;
    out_game_frames = sl.game_frames_covered;
    return true;
}

FrameTimingsMs D3DPipeline::process_and_present(ID3D11Texture2D* wgc_tex,
                                                const D3D11_BOX& client_box,
                                                INpuUpscaler* npu_runner,
                                                const VisualState& state,
                                                const HudMetrics& hud_metrics,
                                                const std::filesystem::path& capture_bmp_path) {
    if (has_in_flight_work()) {
        drain_async_pipeline();
    }

    FrameTimingsMs timings{};
    bool use_npu = preset_uses_npu(state.preset) && (npu_runner != nullptr);
    int slot = staging_idx_;
    slots_[slot].direct_output_map = state.direct_output_map;

    auto t_pack0 = Clock::now();
    if (use_npu) {
        dispatch_pack_into_slot(slot, wgc_tex, client_box, state);
        context_->Flush();

        ID3D11Buffer* read_buf =
            uma_input_active_ ? pack_uma_ring_[slot].Get() : staging_ring_[slot].Get();
        D3D11_MAPPED_SUBRESOURCE mapped_in{};
        auto t_map_wait0 = Clock::now();
        while (true) {
            HRESULT mhr = context_->Map(read_buf, 0, D3D11_MAP_READ, D3D11_MAP_FLAG_DO_NOT_WAIT,
                                        &mapped_in);
            if (SUCCEEDED(mhr)) break;
            if (mhr == DXGI_ERROR_WAS_STILL_DRAWING) {
                double waited_ms = ms_since(t_map_wait0);
                if (OverlayWindow::emergency_exit_requested() || waited_ms >= 250.0) {
                    timings.skipped = true;
                    return timings;
                }
                if (map_poll_timer_) {
                    LARGE_INTEGER due{};
                    due.QuadPart = -4000;  // 0.4 ms sub-millisecond timer (zero CPU spin burn!)
                    SetWaitableTimer(map_poll_timer_, &due, 0, nullptr, nullptr, FALSE);
                    WaitForSingleObject(map_poll_timer_, 2);
                } else {
                    Sleep(1);
                }
                continue;
            }
            throw_if_failed(mhr, "Map(pack_in)");
        }
        timings.pack_copy_ms = ms_since(t_pack0);

        auto t_npu0 = Clock::now();
        size_t exact_in_bytes = static_cast<size_t>(npu_in_w_) * npu_in_h_ * 3u;
        size_t exact_out_bytes = static_cast<size_t>(npu_out_w_) * npu_out_h_ * 3u;
        NpuFrameInput npu_in{};
        npu_in.curr_rgb = static_cast<const uint8_t*>(mapped_in.pData);
        npu_in.curr_bytes = exact_in_bytes;

        if (state.direct_output_map) {
            ID3D11Buffer* out_buf =
                uma_output_active_ ? unpack_uma_ring_[slot].Get() : unpack_dyn_ring_[slot].Get();
            D3D11_MAP out_map_type = uma_output_active_ ? D3D11_MAP_WRITE : D3D11_MAP_WRITE_DISCARD;
            D3D11_MAPPED_SUBRESOURCE mapped_out{};
            HRESULT ohr = context_->Map(out_buf, 0, out_map_type, 0, &mapped_out);
            if (FAILED(ohr)) {
                context_->Unmap(read_buf, 0);
                throw_if_failed(ohr, "Map(npu_out direct)");
            }
            try {
                npu_runner->run_into(npu_in, static_cast<uint8_t*>(mapped_out.pData),
                                     exact_out_bytes);
            } catch (...) {
                context_->Unmap(out_buf, 0);
                context_->Unmap(read_buf, 0);
                throw;
            }
            context_->Unmap(out_buf, 0);
            context_->Unmap(read_buf, 0);
        } else {
            try {
                npu_runner->run_into(npu_in, aligned_npu_out_[slot].data(), exact_out_bytes);
            } catch (...) {
                context_->Unmap(read_buf, 0);
                throw;
            }
            context_->Unmap(read_buf, 0);
        }
        timings.npu_ms = ms_since(t_npu0);
    } else {
        context_->CopySubresourceRegion(lr_tex_[slot].Get(), 0, 0, 0, 0, wgc_tex, 0, &client_box);
        timings.pack_copy_ms = ms_since(t_pack0);
        timings.npu_ms = 0.0;
    }

    auto t_shdr0 = Clock::now();
    draw_and_present_slot(slot, use_npu, state, hud_metrics, nullptr, capture_bmp_path);
    timings.shader_present_ms = ms_since(t_shdr0);
    timings.pack_gpu_ms = last_pack_gpu_ms_;
    timings.present_gpu_ms = last_present_gpu_ms_;
    timings.adreno_gpu_ms = last_adreno_gpu_ms_;

    staging_idx_ = (staging_idx_ + 1) % kRingSize;
    return timings;
}

D3DPipeline::~D3DPipeline() {
    stop_npu_worker();
    release_swap_chain();
    if (npu_done_event_) {
        CloseHandle(npu_done_event_);
        npu_done_event_ = nullptr;
    }
    if (map_poll_timer_) {
        CloseHandle(map_poll_timer_);
        map_poll_timer_ = nullptr;
    }
}

}  // namespace npu_play
