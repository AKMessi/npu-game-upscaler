#include "bench_harness.hpp"
#include "capture_wgc.hpp"
#include "config.hpp"
#include "d3d_pipeline.hpp"
#include "doctor.hpp"
#include "graph_cache.hpp"
#include "hdr_display.hpp"
#include "input_mapper.hpp"
#include "npu_runner.hpp"
#include "overlay_window.hpp"
#include "telemetry_pdh.hpp"
#include "tray_icon.hpp"

#include <shellapi.h>
#include <timeapi.h>
#include <windows.h>
#include <winrt/base.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <ctime>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

namespace npu_play {

namespace {

using Clock = std::chrono::steady_clock;

double ms_since(Clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

// Append-only lifecycle/error log at %LOCALAPPDATA%\npu-play\npu-play.log (ZERO hot-path I/O!).
void log_event(const std::filesystem::path& cache_dir, const std::string& msg) noexcept {
    try {
        auto log_dir = cache_dir.parent_path();
        if (log_dir.empty()) log_dir = cache_dir;
        std::error_code ec;
        std::filesystem::create_directories(log_dir, ec);
        std::ofstream ofs(log_dir / "npu-play.log", std::ios::app);
        if (!ofs.is_open()) return;
        std::time_t now = std::time(nullptr);
        std::tm tm_now{};
        localtime_s(&tm_now, &now);
        char ts[32]{};
        std::strftime(ts, sizeof(ts), "%Y-%m-%d %H:%M:%S", &tm_now);
        ofs << "[" << ts << "] " << msg << "\n";
    } catch (...) {
    }
}

std::string wide_to_utf8(const std::wstring& w) {
    if (w.empty()) return {};
    int needed = WideCharToMultiByte(CP_UTF8, 0, w.data(), static_cast<int>(w.size()), nullptr, 0,
                                     nullptr, nullptr);
    if (needed <= 0) return {};
    std::string out(static_cast<size_t>(needed), '\0');
    WideCharToMultiByte(CP_UTF8, 0, w.data(), static_cast<int>(w.size()), out.data(), needed,
                        nullptr, nullptr);
    return out;
}

std::string to_lower_ascii(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return s;
}

std::string query_window_exe_basename(HWND hwnd) noexcept {
    if (!hwnd || !IsWindow(hwnd)) return {};
    DWORD pid = 0;
    GetWindowThreadProcessId(hwnd, &pid);
    if (pid == 0) return {};
    HANDLE proc = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, FALSE, pid);
    if (!proc) return {};
    wchar_t path_buf[MAX_PATH * 4]{};
    DWORD len = static_cast<DWORD>(std::size(path_buf));
    std::string result;
    if (QueryFullProcessImageNameW(proc, 0, path_buf, &len) && len > 0) {
        result = std::filesystem::path(path_buf).filename().string();
    }
    CloseHandle(proc);
    return result;
}

std::string query_window_title(HWND hwnd) noexcept {
    if (!hwnd || !IsWindow(hwnd)) return {};
    wchar_t title[512]{};
    int len = GetWindowTextW(hwnd, title, static_cast<int>(std::size(title)));
    if (len <= 0) return {};
    return wide_to_utf8(std::wstring(title, static_cast<size_t>(len)));
}

bool is_on_battery() noexcept {
    SYSTEM_POWER_STATUS sps{};
    return GetSystemPowerStatus(&sps) && sps.ACLineStatus == 0;
}

struct WindowEntry {
    HWND hwnd = nullptr;
    std::string title;
    std::string exe_name;
    UINT client_w = 0;
    UINT client_h = 0;
};

std::vector<WindowEntry> enumerate_capturable_windows() {
    std::vector<WindowEntry> list;
    EnumWindows(
        [](HWND h, LPARAM lp) -> BOOL {
            if (!IsWindowVisible(h) || IsIconic(h)) return TRUE;
            std::string title = query_window_title(h);
            if (title.empty()) return TRUE;
            RECT rc{};
            if (!GetClientRect(h, &rc)) return TRUE;
            LONG w = rc.right - rc.left;
            LONG hgt = rc.bottom - rc.top;
            if (w < 160 || hgt < 120) return TRUE;
            auto* out = reinterpret_cast<std::vector<WindowEntry>*>(lp);
            out->push_back({h, std::move(title), query_window_exe_basename(h),
                            static_cast<UINT>(w), static_cast<UINT>(hgt)});
            return TRUE;
        },
        reinterpret_cast<LPARAM>(&list));
    return list;
}

bool parse_resolution(const std::string& s, UINT& out_w, UINT& out_h) {
    std::string l = to_lower_ascii(s);
    if (l == "540p") { out_w = 960; out_h = 540; return true; }
    if (l == "720p") { out_w = 1280; out_h = 720; return true; }
    if (l == "900p") { out_w = 1600; out_h = 900; return true; }
    if (l == "800p") { out_w = 1280; out_h = 800; return true; }
    if (l == "600p") { out_w = 800; out_h = 600; return true; }
    if (l == "576p") { out_w = 1024; out_h = 576; return true; }
    if (l == "630p") { out_w = 1120; out_h = 630; return true; }
    if (l == "480p") { out_w = 854; out_h = 480; return true; }
    if (l == "270p") { out_w = 480; out_h = 270; return true; }
    auto x = l.find('x');
    if (x == std::string::npos) return false;
    try {
        out_w = static_cast<UINT>(std::stoul(l.substr(0, x)));
        out_h = static_cast<UINT>(std::stoul(l.substr(x + 1)));
        return out_w >= 64 && out_h >= 64;
    } catch (...) {
        return false;
    }
}

void print_usage() {
    std::cout
        << "npu-play — Production Hexagon NPU Real-Time Game Upscaler (Windows 11 ARM64, SDR + HDR10/scRGB)\n\n"
        << "Usage:\n"
        << "  npu-play [options]                     Start hotkey daemon + tray (Ctrl+Alt+S scales focused game)\n"
        << "  npu-play scale --window <title>        Immediately scale a running game window\n"
        << "  npu-play --bench [bench options]       Run real end-to-end hardware benchmark\n"
        << "  npu-play doctor [--verbose]            Verify WinML/QNN NPU, HDR displays, shaders, and models\n"
        << "  npu-play list-windows                  List visible capturable windows + exe names\n"
        << "  npu-play prepare-models [--res 720p,900p]  Pre-compile persistent QNN context caches\n\n"
        << "Options:\n"
        << "  --config <path>                        Path to config.toml\n"
        << "  --preset <name>                        auto | npu-sharp | npu-quality | npu-anime | gpu-sgsr | gpu-bicubic\n"
        << "  --hdr <mode>                           auto | hdr10 | scrgb | off (default: auto live, off bench)\n"
        << "  --model <path>                         Explicit ONNX model path override\n"
        << "  --res <540p|720p|800p|900p|WxH>        Resolution for --bench (default: 540p)\n"
        << "  --frames <N>                           Measured frames for --bench (default: 300)\n"
        << "  --warmup <N>                           Warmup frames for --bench (default: 30)\n"
        << "  --rcas <0.0..1.0>                      Initial AMD RCAS sharpness (default: 0.35)\n"
        << "  --fit <aspect|fill|integer>            Viewport fit mode (default: aspect)\n"
        << "  --hud <full|compact|off>               Telemetry HUD style (default: full)\n"
        << "  --no-hud                               Hide live Telemetry HUD bar\n"
        << "  --temporal / --no-temporal             Enable/disable Anti-Shimmer Temporal Stabilizer\n"
        << "  --allow-capture / --exclude-capture    Allow or block screen recorders (Adreno/OBS)\n"
        << "  --vsync / --mailbox                    VBlank-paced Present(1,0) vs raw Mailbox Present(0)\n"
        << "  --auto-rescale / --no-auto-rescale     Auto-resume scaling after Alt-Tab return (default: on)\n"
        << "  --no-tray                              Disable System Tray icon in daemon mode\n"
        << "  --screenshot-dir <dir>                 Output folder for Ctrl+Alt+P PNG screenshots\n"
        << "  --compare                              Start with Split-Screen A/B Compare active\n"
        << "  --save-frame <path.png|path.bmp>       Save final rendered benchmark frame (PNG or BMP)\n"
        << "  --gpu-stress                           Run synthetic 95-99% Adreno 3D stress load during --bench\n"
        << "  --staged-out-copy                      Copy NPU output via host buffer instead of direct Map\n"
        << "  --verbose                              Verbose ORT/QNN diagnostics\n\n"
        << "Global Hotkeys (configurable via config.toml):\n"
        << "  Ctrl+Alt+S        Scale / unscale focused game window\n"
        << "  Ctrl+Alt+M        Cycle preset (npu-sharp -> npu-quality -> npu-anime -> gpu-sgsr -> gpu-bicubic)\n"
        << "  Ctrl+Alt+D        Cycle HDR pipeline (Auto -> HDR10 PQ -> scRGB FP16 -> SDR Off)\n"
        << "  Ctrl+Alt+P        Save instant upscaled PNG screenshot (HDR tone-mapped automatically!)\n"
        << "  Ctrl+Alt+T        Toggle Anti-Shimmer Temporal Stabilizer\n"
        << "  Ctrl+Alt+C        Toggle Split-Screen A/B Compare (Ctrl+Alt+Left/Right to slide)\n"
        << "  Ctrl+Alt+Up/Down  Adjust AMD RCAS sharpness (+/- 0.05)\n"
        << "  Ctrl+Alt+H        Cycle Telemetry HUD (Full -> Compact -> Off)\n"
        << "  Ctrl+Alt+Esc      Emergency unscale & exit\n";
}

// Active scaling session managing WGC capture (SDR/FP16 HDR) -> NPU HTP -> D3D11 overlay -> CursorMapper.
class LiveScalingSession {
public:
    LiveScalingSession(const AppConfig& cfg, D3DPipeline& pipe, VisualState& vstate,
                       const std::filesystem::path& model_override, bool verbose)
        : cfg_(cfg), pipe_(pipe), vstate_(vstate), model_override_(model_override), verbose_(verbose) {
        poll_timer_ = CreateWaitableTimerExW(nullptr, nullptr,
                                             CREATE_WAITABLE_TIMER_HIGH_RESOLUTION, TIMER_ALL_ACCESS);
    }

    ~LiveScalingSession() {
        stop(/*manual=*/true);
        if (poll_timer_) {
            CloseHandle(poll_timer_);
            poll_timer_ = nullptr;
        }
    }

    void show_toast(const std::string& text, double duration_sec = 2.2) {
        toast_text_ = text;
        toast_expires_ =
            Clock::now() + std::chrono::milliseconds(static_cast<int>(duration_sec * 1000.0));
    }

    void request_screenshot() {
        if (!active_) return;
        std::string tag = std::string(preset_name(vstate_.preset)) + "_" +
                          hdr_output_short_tag(pipe_.active_hdr_mode());
        if (vstate_.split_compare) tag += "_split";
        pending_screenshot_path_ = make_screenshot_path(cfg_.resolve_screenshot_dir(), tag);
    }

    void start(HWND target_hwnd, bool is_resume = false) {
        stop(/*manual=*/false);
        if (!target_hwnd || !IsWindow(target_hwnd) || IsIconic(target_hwnd)) {
            throw std::runtime_error("Cannot scale minimized or invalid window");
        }
        if (target_hwnd == GetShellWindow() || target_hwnd == GetDesktopWindow()) {
            throw std::runtime_error("Refusing to scale desktop/shell window");
        }

        if (pipe_.is_device_removed()) {
            log_event(cfg_.resolve_cache_dir(), "D3D11 device was removed before start -> reinitializing.");
            pipe_.reinitialize_device();
        }

        target_hwnd_ = target_hwnd;
        pending_resize_w_ = 0;
        pending_resize_h_ = 0;
        pending_resize_frames_ = 0;
        tdr_recoveries_ = 0;
        active_profile_name_.clear();
        last_stop_was_focus_loss_ = false;
        timeBeginPeriod(1);
        timer_boosted_ = true;
        SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_ABOVE_NORMAL);

        std::string title = query_window_title(target_hwnd_);
        std::string exe_name = query_window_exe_basename(target_hwnd_);

        RECT crc{};
        GetClientRect(target_hwnd_, &crc);
        client_w_ = (std::max<UINT>)(64, static_cast<UINT>(crc.right - crc.left));
        client_h_ = (std::max<UINT>)(64, static_cast<UINT>(crc.bottom - crc.top));

        // Query monitor HDR capabilities, refresh rate, and Windows SDR White Level!
        disp_hdr_ = query_display_hdr_info(pipe_.factory(), target_hwnd_);

        // Apply matching [profile.<name>] from config.toml (unless resuming user's active tweaks)
        bool use_auto_preset = cfg_.auto_preset;
        if (!is_resume) {
            if (const GameProfile* prof = match_game_profile(cfg_, exe_name, title)) {
                active_profile_name_ = prof->name;
                if (prof->preset_auto) {
                    use_auto_preset = true;
                } else if (prof->preset.has_value()) {
                    use_auto_preset = false;
                    vstate_.preset = *prof->preset;
                }
                if (prof->hdr_mode.has_value()) vstate_.hdr_mode = *prof->hdr_mode;
                if (prof->fit_mode.has_value()) vstate_.fit_mode = *prof->fit_mode;
                if (prof->rcas_sharpness.has_value()) vstate_.rcas_sharpness = *prof->rcas_sharpness;
                if (prof->temporal_enabled.has_value()) vstate_.temporal_enabled = *prof->temporal_enabled;
                std::cout << "[npu-play] Profile matched: \"" << prof->name << "\" (" << exe_name << ")\n";
            }
            if (use_auto_preset) {
                vstate_.preset =
                    choose_auto_preset(client_w_, client_h_, disp_hdr_.refresh_hz, is_on_battery());
            }
        }

        HdrOutputMode resolved_hdr = resolve_hdr_output_mode(vstate_.hdr_mode, disp_hdr_);

        // Keep overlay hidden until NPU session & WGC capture are ready (never show an un-pumped window during cold compile!).
        overlay_.create_for_monitor_of(target_hwnd_, /*visible=*/false,
                                       /*exclude_from_capture=*/!cfg_.allow_screen_capture);
        pipe_.create_swap_chain(overlay_.hwnd(), overlay_.width(), overlay_.height(),
                                cfg_.allow_tearing, cfg_.vblank_paced, resolved_hdr, &disp_hdr_);

        bool want_hdr_fp16 = (pipe_.active_hdr_mode() != HdrOutputMode::Sdr);
        capture_.start(target_hwnd_, pipe_.device(), want_hdr_fp16);
        pipe_.set_hdr_capture_active(capture_.is_hdr_fp16());

        rebuild_npu_if_needed(/*force=*/true);
        overlay_.show();
        active_ = true;
        last_pdh_time_ = Clock::now();
        last_fps_time_ = Clock::now();
        frames_since_fps_ = 0;
        game_frames_since_fps_ = 0;

        auto vp = pipe_.viewport_rect();
        std::ostringstream start_msg;
        start_msg << "Scaling started: \"" << title << "\" (" << client_w_ << "x" << client_h_
                  << " -> " << static_cast<UINT>(std::round(vp.width)) << "x"
                  << static_cast<UINT>(std::round(vp.height)) << " on " << overlay_.width() << "x"
                  << overlay_.height() << " @" << disp_hdr_.refresh_hz << "Hz) | Preset: "
                  << preset_display_label(vstate_.preset)
                  << " | Color: " << hdr_output_label(pipe_.active_hdr_mode())
                  << (capture_.is_hdr_fp16() ? " [FP16 WGC->PQ NPU]" : " [BGRA8]")
                  << " | Async 3-Slot UMA: IN=" << (pipe_.uma_input_active() ? "ON" : "OFF")
                  << " OUT=" << (pipe_.uma_output_active() ? "ON" : "OFF")
                  << " | Present: " << (pipe_.vblank_paced() ? "VBlank-Paced (Sync=1, FIFO=2)"
                                                             : "Mailbox/Tearing (Sync=0)")
                  << " | GPU Prio: " << pipe_.gpu_priority_label()
                  << " | Recording: " << (overlay_.excluded_from_capture() ? "Excluded" : "Allowed");
        std::cout << "[npu-play] " << start_msg.str() << "\n";
        log_event(cfg_.resolve_cache_dir(), start_msg.str());

        if (is_resume) {
            show_toast(std::string("Resumed: ") + preset_display_label(vstate_.preset) + " [" +
                           hdr_output_short_tag(pipe_.active_hdr_mode()) + "]",
                       1.8);
        } else if (!active_profile_name_.empty()) {
            show_toast("Profile \"" + active_profile_name_ + "\" | " +
                           preset_display_label(vstate_.preset) + " [" +
                           hdr_output_short_tag(pipe_.active_hdr_mode()) + "]",
                       2.4);
        }

        if (overlay_.display_mode_downscaled()) {
            std::cout << "[npu-play] WARNING: Windows display mode is currently "
                      << overlay_.width() << "x" << overlay_.height()
                      << " (panel native is " << overlay_.native_width() << "x"
                      << overlay_.native_height() << ")!\n"
                      << "           The game appears to be in Exclusive Fullscreen (which shrunk "
                         "the monitor resolution).\n"
                      << "           Switch the game to WINDOWED mode so Windows stays at "
                      << overlay_.native_width() << "x" << overlay_.native_height()
                      << " and npu-play can upscale to full panel resolution!\n";
        }
    }

    void stop(bool manual = true) noexcept {
        if (!active_) return;
        active_ = false;
        if (manual) {
            last_stop_was_focus_loss_ = false;
            last_focus_lost_hwnd_ = nullptr;
        }
        pipe_.drain_async_pipeline();
        cursor_mapper_.release();
        capture_.stop();
        pipe_.release_swap_chain();
        overlay_.destroy();
        target_hwnd_ = nullptr;
        SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_NORMAL);
        if (timer_boosted_) {
            timeEndPeriod(1);
            timer_boosted_ = false;
        }
        std::cout << "[npu-play] Scaling stopped (overlay destroyed, cursor restored).\n";
    }

    bool is_active() const noexcept { return active_; }
    HWND target_hwnd() const noexcept { return target_hwnd_; }
    bool last_stop_was_focus_loss() const noexcept { return last_stop_was_focus_loss_; }
    HWND last_focus_lost_hwnd() const noexcept { return last_focus_lost_hwnd_; }
    void clear_focus_loss_watch() noexcept {
        last_stop_was_focus_loss_ = false;
        last_focus_lost_hwnd_ = nullptr;
    }
    HdrOutputMode active_hdr_mode() const noexcept { return pipe_.active_hdr_mode(); }

    void on_preset_changed() {
        if (!active_) return;
        pipe_.drain_async_pipeline();
        pipe_.reset_temporal_history();
        try {
            rebuild_npu_if_needed(/*force=*/true);
            show_toast(std::string("Preset -> ") + preset_display_label(vstate_.preset));
        } catch (const std::exception& ex) {
            std::cerr << "[npu-play] Preset switch error (" << ex.what()
                      << "); falling back to gpu-sgsr.\n";
            vstate_.preset = UpscalePreset::GpuSgsr;
            npu_runner_.reset();
            pipe_.ensure_frame_resources(client_w_, client_h_, 0, 0, 0, 0, vstate_.fit_mode);
            show_toast("Preset fallback -> GPU-SGSR v1");
        }
    }

    void on_hdr_mode_changed() {
        if (!active_ || !target_hwnd_) return;
        pipe_.drain_async_pipeline();
        capture_.stop();
        disp_hdr_ = query_display_hdr_info(pipe_.factory(), target_hwnd_);
        HdrOutputMode resolved = resolve_hdr_output_mode(vstate_.hdr_mode, disp_hdr_);
        pipe_.create_swap_chain(overlay_.hwnd(), overlay_.width(), overlay_.height(),
                                cfg_.allow_tearing, cfg_.vblank_paced, resolved, &disp_hdr_);
        bool want_fp16 = (pipe_.active_hdr_mode() != HdrOutputMode::Sdr);
        capture_.start(target_hwnd_, pipe_.device(), want_fp16);
        pipe_.set_hdr_capture_active(capture_.is_hdr_fp16());
        UINT nin_w = npu_runner_ ? static_cast<UINT>(npu_runner_->input_width()) : 0;
        UINT nin_h = npu_runner_ ? static_cast<UINT>(npu_runner_->input_height()) : 0;
        UINT nout_w = npu_runner_ ? static_cast<UINT>(npu_runner_->output_width()) : 0;
        UINT nout_h = npu_runner_ ? static_cast<UINT>(npu_runner_->output_height()) : 0;
        pipe_.ensure_frame_resources(client_w_, client_h_, nin_w, nin_h, nout_w, nout_h,
                                     vstate_.fit_mode);
        pipe_.reset_temporal_history();
        std::string msg = std::string("HDR -> ") + hdr_mode_name(vstate_.hdr_mode) + " (" +
                          hdr_output_label(pipe_.active_hdr_mode()) + ")";
        std::cout << "[npu-play] " << msg << "\n";
        show_toast(msg);
    }

    void on_visual_param_changed(bool reset_history = false) {
        if (reset_history) pipe_.reset_temporal_history();
    }

    // Runs one tick of the event-driven 3-slot async overlapped live scaling loop!
    bool tick(const AsyncPdhMonitor& pdh) {
        if (!active_) return false;

        if (!IsWindow(target_hwnd_) || IsIconic(target_hwnd_) || capture_.target_closed()) {
            std::cout << "[npu-play] Target window closed or minimized -> auto-unscaling.\n";
            stop(/*manual=*/true);
            return false;
        }
        HWND fg = GetForegroundWindow();
        if (fg != target_hwnd_ && fg != overlay_.hwnd()) {
            HWND lost_hwnd = target_hwnd_;
            std::cout << "[npu-play] Target window lost focus (Alt-Tab) -> auto-unscaling"
                      << (cfg_.auto_rescale_on_return ? " (will auto-resume on return).\n" : ".\n");
            stop(/*manual=*/false);
            last_stop_was_focus_loss_ = true;
            last_focus_lost_hwnd_ = lost_hwnd;
            return false;
        }

        auto build_hud = [&]() -> HudMetrics {
            float virt_cx = 0.0f, virt_cy = 0.0f;
            bool draw_cursor = cursor_mapper_.update(target_hwnd_, pipe_.viewport_rect(),
                                                     overlay_.monitor_rect(),
                                                     cfg_.cursor_idle_hide_sec, virt_cx, virt_cy);
            last_npu_pct_ = pdh.npu_percent();
            last_gpu_pct_ = pdh.gpu_process_percent();

            if (!toast_text_.empty() && Clock::now() >= toast_expires_) {
                toast_text_.clear();
            }

            HudMetrics hud{};
            hud.capture_ms = smooth_cap_ms_;
            hud.pack_copy_ms = smooth_pack_ms_;
            hud.npu_ms = smooth_npu_ms_;
            hud.shader_present_ms = smooth_shdr_ms_;
            hud.adreno_gpu_ms = smooth_gpu_ms_;
            hud.total_ms = smooth_pack_ms_ + smooth_npu_ms_ + smooth_shdr_ms_;
            hud.game_fps = game_fps_;
            hud.display_fps = display_fps_;
            hud.npu_util_pct = last_npu_pct_;
            hud.gpu_proc_pct = last_gpu_pct_;
            hud.preset_label = preset_display_label(vstate_.preset);
            hud.split_ref_label = preset_display_label(vstate_.split_reference);
            hud.rcas_sharpness = vstate_.rcas_sharpness;
            hud.temporal_enabled = vstate_.temporal_enabled;
            hud.split_compare = vstate_.split_compare;
            hud.split_position = vstate_.split_position;
            hud.hud_mode = vstate_.hud_mode;
            hud.hdr_output_mode = pipe_.active_hdr_mode();
            hud.active_profile_name = active_profile_name_;
            hud.toast_text = toast_text_;
            hud.src_w = client_w_;
            hud.src_h = client_h_;
            hud.npu_w = npu_runner_ ? static_cast<UINT>(npu_runner_->output_width()) : 0;
            hud.npu_h = npu_runner_ ? static_cast<UINT>(npu_runner_->output_height()) : 0;
            hud.disp_w = overlay_.width();
            hud.disp_h = overlay_.height();
            hud.ssaa_active = pipe_.ssaa_active();
            hud.draw_virtual_cursor = draw_cursor;
            hud.cursor_x = virt_cx;
            hud.cursor_y = virt_cy;
            return hud;
        };

        auto consume_pending_screenshot = [&]() -> std::filesystem::path {
            std::filesystem::path p;
            if (!pending_screenshot_path_.empty()) {
                p = std::move(pending_screenshot_path_);
                pending_screenshot_path_.clear();
            }
            return p;
        };

        auto notify_screenshot_done = [&](const std::filesystem::path& p) {
            if (p.empty()) return;
            std::error_code ec;
            if (std::filesystem::is_regular_file(p, ec)) {
                std::cout << "[npu-play] Screenshot saved: " << p.string() << "\n";
                show_toast("Saved PNG: " + p.filename().string(), 2.5);
            } else {
                show_toast("Screenshot failed", 2.0);
            }
        };

        auto record_presented = [&](const FrameTimingsMs& timings, uint64_t game_frames_cov) {
            auto ema = [](double& cur, double val) {
                constexpr double a = 0.15;
                cur = (cur == 0.0) ? val : (cur * (1.0 - a) + val * a);
            };
            ema(smooth_cap_ms_, timings.capture_ms);
            ema(smooth_pack_ms_, timings.pack_copy_ms);
            ema(smooth_npu_ms_, timings.npu_ms);
            ema(smooth_shdr_ms_, timings.shader_present_ms);
            if (timings.adreno_gpu_ms > 0.0) ema(smooth_gpu_ms_, timings.adreno_gpu_ms);

            ++frames_since_fps_;
            game_frames_since_fps_ += (std::max<uint64_t>)(1, game_frames_cov);
            double fps_dt = ms_since(last_fps_time_);
            if (fps_dt >= 500.0) {
                display_fps_ = (static_cast<double>(frames_since_fps_) * 1000.0) / fps_dt;
                game_fps_ = (static_cast<double>(game_frames_since_fps_) * 1000.0) / fps_dt;
                frames_since_fps_ = 0;
                game_frames_since_fps_ = 0;
                last_fps_time_ = Clock::now();
            }
        };

        auto apply_resize = [&](UINT new_w, UINT new_h) {
            pipe_.drain_async_pipeline();
            client_w_ = new_w;
            client_h_ = new_h;
            pending_resize_frames_ = 0;
            std::string rmsg = "Game resized to " + std::to_string(client_w_) + "x" +
                               std::to_string(client_h_) + " -> adapting NPU graph & buffers...";
            std::cout << "[npu-play] " << rmsg << "\n";
            log_event(cfg_.resolve_cache_dir(), rmsg);
            overlay_.hide();
            rebuild_npu_if_needed(/*force=*/true);
            overlay_.show();
        };

        UINT resize_to_w = 0, resize_to_h = 0;
        auto try_pull_wgc = [&](PiggybackFrame& out) -> bool {
            auto t0 = Clock::now();
            CapturedFrame cf{};
            if (!capture_.try_acquire_latest_frame(cf)) return false;
            D3D11_BOX crop{};
            UINT cw = 0, ch = 0;
            if (!WgcCapture::compute_client_crop_box(target_hwnd_, cf.width, cf.height, crop, cw,
                                                     ch)) {
                return false;
            }
            if (cw >= 160 && ch >= 120 && (cw != client_w_ || ch != client_h_)) {
                if (cw == pending_resize_w_ && ch == pending_resize_h_) {
                    ++pending_resize_frames_;
                } else {
                    pending_resize_w_ = cw;
                    pending_resize_h_ = ch;
                    pending_resize_frames_ = 1;
                }
                if (pending_resize_frames_ >= 3) {
                    resize_to_w = cw;
                    resize_to_h = ch;
                }
                return false;
            }
            pending_resize_frames_ = 0;
            out.texture = cf.texture.Get();
            out.crop = crop;
            out.frame_guard = std::move(cf.frame_guard);
            out.capture_ms = ms_since(t0);
            out.game_frames_covered = 1 + cf.dropped_since_last;
            return true;
        };

        // PATH A: Pure GPU Presets (gpu-sgsr / gpu-bicubic)
        if (!preset_uses_npu(vstate_.preset) || !npu_runner_) {
            auto t_cap0 = Clock::now();
            CapturedFrame cf{};
            if (!capture_.acquire_latest_frame(cf, 8)) {
                float cx = 0.0f, cy = 0.0f;
                cursor_mapper_.update(target_hwnd_, pipe_.viewport_rect(), overlay_.monitor_rect(),
                                      cfg_.cursor_idle_hide_sec, cx, cy);
                return true;
            }
            double cap_ms = ms_since(t_cap0);
            D3D11_BOX crop{};
            UINT cw = 0, ch = 0;
            if (!WgcCapture::compute_client_crop_box(target_hwnd_, cf.width, cf.height, crop, cw,
                                                     ch)) {
                return true;
            }
            if (cw >= 160 && ch >= 120 && (cw != client_w_ || ch != client_h_)) {
                if (cw == pending_resize_w_ && ch == pending_resize_h_) ++pending_resize_frames_;
                else {
                    pending_resize_w_ = cw;
                    pending_resize_h_ = ch;
                    pending_resize_frames_ = 1;
                }
                if (pending_resize_frames_ >= 3) apply_resize(cw, ch);
                return true;
            }
            pending_resize_frames_ = 0;
            auto hud = build_hud();
            auto snap = consume_pending_screenshot();
            auto timings =
                pipe_.process_and_present(cf.texture.Get(), crop, nullptr, vstate_, hud, snap);
            notify_screenshot_done(snap);
            timings.capture_ms = cap_ms;
            if (!timings.skipped) record_presented(timings, 1 + cf.dropped_since_last);
            return true;
        }

        // PATH B: TRUE 3-SLOT ASYNC OVERLAPPED + VBLANK-PACED ZERO-COLLISION ENGINE (SDR + HDR10/scRGB)
        bool did_work = false;

        if (pipe_.has_ready_present()) {
            FrameTimingsMs timings{};
            uint64_t cov = 0;
            auto hud = build_hud();
            auto snap = consume_pending_screenshot();
            if (pipe_.try_present_completed_async(vstate_, hud, timings, cov, try_pull_wgc, snap)) {
                notify_screenshot_done(snap);
                record_presented(timings, cov);
                did_work = true;
            } else if (!snap.empty()) {
                pending_screenshot_path_ = std::move(snap);
            }
            if (resize_to_w > 0 && resize_to_h > 0) {
                apply_resize(resize_to_w, resize_to_h);
                return true;
            }
        }

        if (pipe_.pump_packed_to_npu(npu_runner_.get(), vstate_)) {
            did_work = true;
        }

        if (pipe_.can_accept_pack(vstate_.temporal_enabled)) {
            PiggybackFrame pf{};
            if (try_pull_wgc(pf) && pf.texture) {
                if (pipe_.submit_pack_async(pf.texture, pf.crop, std::move(pf.frame_guard), vstate_,
                                            pf.capture_ms, pf.game_frames_covered,
                                            /*flush_now=*/true)) {
                    did_work = true;
                    pipe_.pump_packed_to_npu(npu_runner_.get(), vstate_);
                }
            }
            if (resize_to_w > 0 && resize_to_h > 0) {
                apply_resize(resize_to_w, resize_to_h);
                return true;
            }
        }

        if (!did_work) {
            HANDLE waits[4]{};
            DWORD n_waits = 0;
            DWORD pres_wait_idx = static_cast<DWORD>(-1);
            if (HANDLE npu_ev = pipe_.npu_done_event()) {
                waits[n_waits++] = npu_ev;
            }
            if (pipe_.has_ready_present() && !pipe_.present_slot_acquired()) {
                if (HANDLE pres_ev = pipe_.present_waitable()) {
                    pres_wait_idx = n_waits;
                    waits[n_waits++] = pres_ev;
                }
            }
            if (pipe_.can_accept_pack(vstate_.temporal_enabled)) {
                if (HANDLE wgc_ev = capture_.frame_event()) {
                    waits[n_waits++] = wgc_ev;
                }
            }
            DWORD timeout_ms = 8;
            if (pipe_.has_packing_slot() && poll_timer_) {
                LARGE_INTEGER due{};
                due.QuadPart = -4000;
                SetWaitableTimer(poll_timer_, &due, 0, nullptr, nullptr, FALSE);
                waits[n_waits++] = poll_timer_;
                timeout_ms = 2;
            }
            DWORD wr = MsgWaitForMultipleObjectsEx(n_waits, waits, timeout_ms, QS_ALLINPUT,
                                                   MWMO_INPUTAVAILABLE);
            if (pres_wait_idx != static_cast<DWORD>(-1) && wr == WAIT_OBJECT_0 + pres_wait_idx) {
                pipe_.mark_present_slot_acquired();
            }
            if (!pipe_.has_in_flight_work()) {
                float cx = 0.0f, cy = 0.0f;
                cursor_mapper_.update(target_hwnd_, pipe_.viewport_rect(), overlay_.monitor_rect(),
                                      cfg_.cursor_idle_hide_sec, cx, cy);
            }
        }
        return true;
    }

    bool recover_from_device_lost() noexcept {
        if (tdr_recoveries_ >= 3) return false;
        HWND prev_target = target_hwnd_;
        ++tdr_recoveries_;
        log_event(cfg_.resolve_cache_dir(),
                  "GPU TDR / device-removed detected -> attempting automatic recovery #" +
                      std::to_string(tdr_recoveries_));
        stop(/*manual=*/false);
        try {
            Sleep(150);
            pipe_.reinitialize_device();
            if (prev_target && IsWindow(prev_target) && !IsIconic(prev_target) &&
                GetForegroundWindow() == prev_target) {
                start(prev_target, /*is_resume=*/true);
                return true;
            }
        } catch (const std::exception& ex) {
            log_event(cfg_.resolve_cache_dir(), std::string("TDR recovery failed: ") + ex.what());
        }
        return false;
    }

private:
    void rebuild_npu_if_needed(bool force) {
        if (!preset_uses_npu(vstate_.preset)) {
            npu_runner_.reset();
            pipe_.ensure_frame_resources(client_w_, client_h_, 0, 0, 0, 0, vstate_.fit_mode);
            return;
        }
        auto model_path = model_override_.empty() ? cfg_.resolve_model_path(vstate_.preset)
                                                  : model_override_;
        auto contract = inspect_onnx_contract(model_path);
        UINT nin_w = 0, nin_h = 0;
        choose_npu_input_dims(client_w_, client_h_, contract.scale, nin_w, nin_h);

        if (!force && npu_runner_ && npu_runner_->input_width() == static_cast<int>(nin_w) &&
            npu_runner_->input_height() == static_cast<int>(nin_h) &&
            active_model_path_ == model_path) {
            pipe_.ensure_frame_resources(client_w_, client_h_, nin_w, nin_h,
                                         static_cast<UINT>(npu_runner_->output_width()),
                                         static_cast<UINT>(npu_runner_->output_height()),
                                         vstate_.fit_mode);
            return;
        }

        OrtQnnUpscaler::Options nopts;
        nopts.source_onnx = model_path;
        nopts.cache_dir = cfg_.resolve_cache_dir();
        nopts.input_width = static_cast<int>(nin_w);
        nopts.input_height = static_cast<int>(nin_h);
        nopts.htp_performance_mode = cfg_.htp_performance_mode;
        nopts.verbose = verbose_;
        npu_runner_ = std::make_unique<OrtQnnUpscaler>(nopts);
        active_model_path_ = model_path;

        pipe_.ensure_frame_resources(client_w_, client_h_, nin_w, nin_h,
                                     static_cast<UINT>(npu_runner_->output_width()),
                                     static_cast<UINT>(npu_runner_->output_height()),
                                     vstate_.fit_mode);

        const auto& ev = npu_runner_->evidence();
        std::cout << "[npu-play] NPU Ready: " << model_path.filename().string() << " [" << nin_w
                  << "x" << nin_h << " -> " << ev.output_width << "x" << ev.output_height << "] "
                  << (ev.context_cache_hit ? "(cache HIT " : "(compiled ")
                  << std::fixed << std::setprecision(0) << ev.startup_total_ms << " ms)"
                  << (pipe_.ssaa_active() ? " + SSAA downsample" : "") << "\n";
    }

    const AppConfig& cfg_;
    D3DPipeline& pipe_;
    VisualState& vstate_;
    std::filesystem::path model_override_;
    bool verbose_ = false;

    bool active_ = false;
    bool timer_boosted_ = false;
    HWND target_hwnd_ = nullptr;
    bool last_stop_was_focus_loss_ = false;
    HWND last_focus_lost_hwnd_ = nullptr;
    DisplayHdrInfo disp_hdr_{};
    std::string active_profile_name_;
    std::string toast_text_;
    Clock::time_point toast_expires_{};
    std::filesystem::path pending_screenshot_path_;

    UINT client_w_ = 0;
    UINT client_h_ = 0;
    UINT pending_resize_w_ = 0;
    UINT pending_resize_h_ = 0;
    int pending_resize_frames_ = 0;
    int tdr_recoveries_ = 0;

    OverlayWindow overlay_;
    WgcCapture capture_;
    CursorMapper cursor_mapper_;
    std::unique_ptr<OrtQnnUpscaler> npu_runner_;
    std::filesystem::path active_model_path_;

    Clock::time_point last_pdh_time_{};
    Clock::time_point last_fps_time_{};
    uint64_t frames_since_fps_ = 0;
    uint64_t game_frames_since_fps_ = 0;
    double display_fps_ = 0.0;
    double game_fps_ = 0.0;
    double last_npu_pct_ = 0.0;
    double last_gpu_pct_ = 0.0;
    double smooth_cap_ms_ = 0.0;
    double smooth_pack_ms_ = 0.0;
    double smooth_npu_ms_ = 0.0;
    double smooth_shdr_ms_ = 0.0;
    double smooth_gpu_ms_ = 0.0;
    HANDLE poll_timer_ = nullptr;
};

int run_prepare_models(const AppConfig& cfg, const std::string& res_list, bool verbose) {
    std::vector<std::pair<UINT, UINT>> resolutions;
    std::stringstream ss(res_list);
    std::string tok;
    while (std::getline(ss, tok, ',')) {
        UINT w = 0, h = 0;
        if (parse_resolution(tok, w, h)) resolutions.push_back({w, h});
    }
    if (resolutions.empty()) {
        resolutions = {{960, 540}, {1280, 720}, {1600, 900}};
    }

    UpscalePreset presets[] = {UpscalePreset::NpuSharp, UpscalePreset::NpuQuality,
                               UpscalePreset::NpuAnime};
    for (auto p : presets) {
        auto mp = cfg.resolve_model_path(p);
        std::error_code ec;
        if (!std::filesystem::is_regular_file(mp, ec)) {
            std::cout << "[skip] " << preset_name(p) << " missing: " << mp.string() << "\n";
            continue;
        }
        auto contract = inspect_onnx_contract(mp);
        for (auto [w, h] : resolutions) {
            UINT nin_w = 0, nin_h = 0;
            choose_npu_input_dims(w, h, contract.scale, nin_w, nin_h);
            std::cout << "[prepare] " << preset_name(p) << " (" << mp.filename().string() << ") "
                      << w << "x" << h << " -> NPU(" << nin_w << "x" << nin_h << ") ... "
                      << std::flush;
            try {
                OrtQnnUpscaler::Options nopts;
                nopts.source_onnx = mp;
                nopts.cache_dir = cfg.resolve_cache_dir();
                nopts.input_width = static_cast<int>(nin_w);
                nopts.input_height = static_cast<int>(nin_h);
                nopts.htp_performance_mode = cfg.htp_performance_mode;
                nopts.verbose = verbose;
                OrtQnnUpscaler runner(nopts);
                std::cout << (runner.evidence().context_cache_hit ? "HIT" : "CACHED") << " ("
                          << std::fixed << std::setprecision(0)
                          << runner.evidence().startup_total_ms << " ms, proof "
                          << std::setprecision(2) << runner.evidence().proof_inference_ms
                          << " ms)\n";
            } catch (const std::exception& ex) {
                std::cout << "FAIL (" << ex.what() << ")\n";
            }
        }
    }
    return 0;
}

}  // namespace

}  // namespace npu_play

int main(int argc, char** argv) {
    using namespace npu_play;

    SetProcessDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2);
    DisableProcessWindowsGhosting();
    winrt::init_apartment(winrt::apartment_type::multi_threaded);
    OverlayWindow::install_crash_safety_handlers();

    std::filesystem::path config_path = find_default_config_path();
    std::string mode = "daemon";
    std::string window_query;
    std::string preset_arg;
    std::string hdr_arg;
    std::string hud_arg;
    std::string fit_arg;
    std::filesystem::path model_override;
    std::filesystem::path screenshot_dir_override;
    std::string res_arg = "540p";
    std::string prepare_res = "540p,720p";
    int bench_frames = 300;
    int bench_warmup = 30;
    float rcas_override = -1.0f;
    int temporal_override = -1;
    int capture_override = -1;
    int vblank_override = -1;
    int auto_rescale_override = -1;
    int tray_override = -1;
    bool start_compare = false;
    bool no_hud = false;
    bool direct_out_map = true;
    bool test_cursor = false;
    bool gpu_stress = false;
    std::filesystem::path save_frame_bmp;
    bool verbose = false;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next_arg = [&]() -> std::string {
            if (i + 1 >= argc) throw std::runtime_error("Missing value after " + a);
            return argv[++i];
        };
        if (a == "-h" || a == "--help" || a == "help") {
            print_usage();
            return 0;
        } else if (a == "--bench" || a == "bench") {
            mode = "bench";
        } else if (a == "doctor" || a == "--doctor") {
            mode = "doctor";
        } else if (a == "list-windows" || a == "--list-windows") {
            mode = "list-windows";
        } else if (a == "prepare-models") {
            mode = "prepare-models";
        } else if (a == "scale") {
            mode = "scale";
        } else if (a == "--config") {
            config_path = next_arg();
        } else if (a == "--window") {
            window_query = next_arg();
            if (mode == "daemon") mode = "scale";
        } else if (a == "--preset") {
            preset_arg = next_arg();
        } else if (a == "--hdr") {
            hdr_arg = next_arg();
        } else if (a == "--hud") {
            hud_arg = next_arg();
        } else if (a == "--model") {
            model_override = next_arg();
        } else if (a == "--screenshot-dir") {
            screenshot_dir_override = next_arg();
        } else if (a == "--res") {
            res_arg = next_arg();
            prepare_res = res_arg;
        } else if (a == "--frames") {
            bench_frames = std::stoi(next_arg());
        } else if (a == "--warmup") {
            bench_warmup = std::stoi(next_arg());
        } else if (a == "--rcas") {
            rcas_override = std::clamp(std::stof(next_arg()), 0.0f, 1.0f);
        } else if (a == "--fit") {
            fit_arg = next_arg();
        } else if (a == "--temporal") {
            temporal_override = 1;
        } else if (a == "--no-temporal") {
            temporal_override = 0;
        } else if (a == "--allow-capture") {
            capture_override = 1;
        } else if (a == "--exclude-capture") {
            capture_override = 0;
        } else if (a == "--vsync" || a == "--vblank-paced") {
            vblank_override = 1;
        } else if (a == "--mailbox" || a == "--tearing") {
            vblank_override = 0;
        } else if (a == "--auto-rescale") {
            auto_rescale_override = 1;
        } else if (a == "--no-auto-rescale") {
            auto_rescale_override = 0;
        } else if (a == "--no-tray") {
            tray_override = 0;
        } else if (a == "--test-cursor") {
            test_cursor = true;
        } else if (a == "--gpu-stress") {
            gpu_stress = true;
        } else if (a == "--compare") {
            start_compare = true;
        } else if (a == "--no-hud") {
            no_hud = true;
        } else if (a == "--direct-out-map") {
            direct_out_map = true;
        } else if (a == "--staged-out-copy") {
            direct_out_map = false;
        } else if (a == "--save-frame") {
            save_frame_bmp = next_arg();
        } else if (a == "--verbose" || a == "-v") {
            verbose = true;
        } else {
            std::cerr << "Unknown argument: " << a << "\n";
            print_usage();
            return 2;
        }
    }

    try {
        AppConfig cfg = load_config(config_path);
        if (!preset_arg.empty()) {
            if (is_auto_preset_token(preset_arg)) {
                cfg.auto_preset = true;
            } else {
                cfg.auto_preset = false;
                cfg.default_preset = parse_preset(preset_arg, cfg.default_preset);
            }
        }
        if (!hdr_arg.empty()) cfg.hdr_mode = parse_hdr_mode(hdr_arg, cfg.hdr_mode);
        if (!hud_arg.empty()) {
            cfg.hud_mode = parse_hud_mode(hud_arg, cfg.hud_mode);
            cfg.show_hud = (cfg.hud_mode != HudMode::Off);
        }
        if (!fit_arg.empty()) cfg.fit_mode = parse_fit_mode(fit_arg, cfg.fit_mode);
        if (!screenshot_dir_override.empty()) cfg.screenshot_dir = screenshot_dir_override;
        if (rcas_override >= 0.0f) cfg.rcas_sharpness = rcas_override;
        if (temporal_override >= 0) cfg.temporal_enabled = (temporal_override == 1);
        if (capture_override >= 0) cfg.allow_screen_capture = (capture_override == 1);
        if (vblank_override >= 0) cfg.vblank_paced = (vblank_override == 1);
        if (auto_rescale_override >= 0) cfg.auto_rescale_on_return = (auto_rescale_override == 1);
        if (tray_override >= 0) cfg.tray_enabled = (tray_override == 1);
        if (start_compare) cfg.split_compare = true;
        if (no_hud) {
            cfg.show_hud = false;
            cfg.hud_mode = HudMode::Off;
        }

        if (mode == "doctor") {
            return run_doctor(cfg, verbose);
        }

        if (mode == "list-windows") {
            auto wins = enumerate_capturable_windows();
            std::cout << "Capturable Windows (" << wins.size() << "):\n";
            for (const auto& w : wins) {
                std::cout << "  [" << w.client_w << "x" << w.client_h << "] " << w.title;
                if (!w.exe_name.empty()) std::cout << "  (" << w.exe_name << ")";
                std::cout << "\n";
            }
            return 0;
        }

        if (mode == "prepare-models") {
            return run_prepare_models(cfg, prepare_res, verbose);
        }

        if (mode == "bench") {
            BenchOptions bopts{};
            if (!parse_resolution(res_arg, bopts.width, bopts.height)) {
                std::cerr << "Invalid --res value: " << res_arg << "\n";
                return 2;
            }
            bopts.preset = cfg.auto_preset
                               ? choose_auto_preset(bopts.width, bopts.height, 60, is_on_battery())
                               : cfg.default_preset;
            bopts.model_override = model_override;
            bopts.measured_frames = bench_frames;
            bopts.warmup_frames = bench_warmup;
            bopts.temporal_enabled = cfg.temporal_enabled;
            bopts.rcas_sharpness = cfg.rcas_sharpness;
            bopts.split_compare = cfg.split_compare;
            bopts.show_hud = cfg.show_hud;
            bopts.direct_output_map = direct_out_map;
            bopts.test_cursor = test_cursor;
            bopts.gpu_stress = gpu_stress;
            bopts.vblank_paced = (vblank_override == 1);
            bopts.hdr_mode = hdr_arg.empty() ? HdrMode::Off : cfg.hdr_mode;
            bopts.save_frame_bmp = save_frame_bmp;
            bopts.verbose = verbose;

            auto report = run_end_to_end_benchmark(cfg, bopts);
            print_bench_report(report);
            return report.passed ? 0 : 1;
        }

        // Live interactive mode (hotkey daemon + optional system tray or immediate --window scale)
        D3DPipeline pipe;
        pipe.initialize_device();

        VisualState vstate{};
        vstate.preset = cfg.default_preset;
        vstate.split_reference = cfg.split_reference;
        vstate.fit_mode = cfg.fit_mode;
        vstate.hdr_mode = cfg.hdr_mode;
        vstate.hud_mode = cfg.hud_mode;
        vstate.rcas_sharpness = cfg.rcas_sharpness;
        vstate.temporal_enabled = cfg.temporal_enabled;
        vstate.temporal_strength = cfg.temporal_strength;
        vstate.temporal_motion_threshold = cfg.temporal_motion_threshold;
        vstate.split_compare = cfg.split_compare;
        vstate.split_position = cfg.split_position;
        vstate.dither_enabled = cfg.dither_enabled;
        vstate.show_hud = cfg.show_hud;
        vstate.direct_output_map = direct_out_map;

        LiveScalingSession session(cfg, pipe, vstate, model_override, verbose);
        HotkeyManager hotkeys;
        hotkeys.register_from_config(cfg);
        AsyncPdhMonitor pdh;

        // Lightweight System Tray icon (runs on this thread's message loop — zero overhead!)
        TrayIcon tray;
        if (cfg.tray_enabled) {
            TrayCallbacks tcb{};
            tcb.get_state = [&]() {
                TrayStateSnapshot s{};
                s.preset = vstate.preset;
                s.hdr_mode = vstate.hdr_mode;
                s.hud_mode = vstate.hud_mode;
                s.temporal_enabled = vstate.temporal_enabled;
                s.auto_rescale_on_return = cfg.auto_rescale_on_return;
                s.scaling_active = session.is_active();
                if (session.is_active()) {
                    s.active_status_line =
                        std::string("ACTIVE: ") + preset_display_label(vstate.preset) + " [" +
                        hdr_output_short_tag(session.active_hdr_mode()) + "]";
                } else {
                    s.active_status_line = "npu-play Ready (Press " + cfg.hk_toggle_scale.spec + ")";
                }
                return s;
            };
            tcb.set_preset = [&](UpscalePreset p) {
                vstate.preset = p;
                std::cout << "[npu-play] Preset -> " << preset_display_label(vstate.preset) << "\n";
                session.on_preset_changed();
            };
            tcb.set_hdr_mode = [&](HdrMode hm) {
                vstate.hdr_mode = hm;
                std::cout << "[npu-play] HDR Mode -> " << hdr_mode_name(hm) << "\n";
                session.on_hdr_mode_changed();
            };
            tcb.set_hud_mode = [&](HudMode hm) {
                vstate.hud_mode = hm;
                vstate.show_hud = (hm != HudMode::Off);
                std::cout << "[npu-play] Telemetry HUD -> " << hud_mode_name(hm) << "\n";
                session.show_toast(std::string("HUD -> ") + hud_mode_name(hm));
            };
            tcb.toggle_temporal = [&]() {
                vstate.temporal_enabled = !vstate.temporal_enabled;
                std::cout << "[npu-play] Temporal Anti-Shimmer -> "
                          << (vstate.temporal_enabled ? "ON" : "OFF") << "\n";
                session.on_visual_param_changed(/*reset_history=*/true);
                session.show_toast(std::string("Temporal -> ") +
                                   (vstate.temporal_enabled ? "ON" : "OFF"));
            };
            tcb.toggle_auto_rescale = [&]() {
                cfg.auto_rescale_on_return = !cfg.auto_rescale_on_return;
                std::cout << "[npu-play] Auto-Rescale on Alt-Tab Return -> "
                          << (cfg.auto_rescale_on_return ? "ON" : "OFF") << "\n";
                if (!cfg.auto_rescale_on_return) session.clear_focus_loss_watch();
            };
            tcb.open_config = [&]() {
                ShellExecuteW(nullptr, L"open", config_path.c_str(), nullptr, nullptr, SW_SHOWNORMAL);
            };
            tcb.open_screenshots = [&]() {
                auto sdir = cfg.resolve_screenshot_dir();
                std::error_code ec;
                std::filesystem::create_directories(sdir, ec);
                ShellExecuteW(nullptr, L"open", sdir.c_str(), nullptr, nullptr, SW_SHOWNORMAL);
            };
            tcb.exit_app = [&]() {
                session.stop(/*manual=*/true);
                OverlayWindow::request_emergency_exit();
            };
            tray.create(std::move(tcb));
        }

        std::cout << "npu-play live ready! Preset: "
                  << (cfg.auto_preset ? "Auto (Res/Hz-Aware)" : preset_display_label(vstate.preset))
                  << " | HDR: " << hdr_mode_name(vstate.hdr_mode)
                  << " | RCAS: " << std::fixed << std::setprecision(2) << vstate.rcas_sharpness
                  << " | Temporal: " << (vstate.temporal_enabled ? "ON" : "OFF")
                  << " | Recording: " << (cfg.allow_screen_capture ? "Allowed" : "Excluded")
                  << " | Profiles: " << cfg.profiles.size() << "\n"
                  << "Press " << cfg.hk_toggle_scale.spec
                  << " while focused on any windowed/borderless game to scale/unscale.\n"
                  << "Hotkeys: " << cfg.hk_cycle_preset.spec << " Preset | "
                  << cfg.hk_toggle_hdr.spec << " HDR | " << cfg.hk_screenshot.spec
                  << " Screenshot | " << cfg.hk_toggle_hud.spec << " HUD | Ctrl+Alt+Esc Exit\n";

        if (mode == "scale" && !window_query.empty()) {
            auto wins = enumerate_capturable_windows();
            std::string q = to_lower_ascii(window_query);
            HWND found = nullptr;
            for (const auto& w : wins) {
                if (to_lower_ascii(w.title).find(q) != std::string::npos ||
                    to_lower_ascii(w.exe_name).find(q) != std::string::npos) {
                    found = w.hwnd;
                    break;
                }
            }
            if (!found) {
                std::cerr << "No visible window matching \"" << window_query << "\" found.\n";
                return 1;
            }
            SetForegroundWindow(found);
            Sleep(120);
            session.start(found);
        }

        // State for Smart Auto-Rescale on Alt-Tab return & Profile auto_scale watchlist
        HWND manually_stopped_hwnd = nullptr;
        HWND watch_candidate_hwnd = nullptr;
        Clock::time_point watch_candidate_since{};

        while (!OverlayWindow::emergency_exit_requested()) {
            hotkeys.poll([&](HotkeyAction act) {
                switch (act) {
                    case HotkeyAction::ToggleScale:
                        if (session.is_active()) {
                            manually_stopped_hwnd = session.target_hwnd();
                            session.stop(/*manual=*/true);
                        } else {
                            HWND fg = GetForegroundWindow();
                            if (fg) {
                                manually_stopped_hwnd = nullptr;
                                session.clear_focus_loss_watch();
                                try {
                                    session.start(fg);
                                } catch (const std::exception& ex) {
                                    std::cerr << "[npu-play] Could not scale focused window: "
                                              << ex.what() << "\n";
                                }
                            }
                        }
                        break;
                    case HotkeyAction::CyclePreset:
                        vstate.preset = next_preset(vstate.preset);
                        std::cout << "[npu-play] Preset -> " << preset_display_label(vstate.preset)
                                  << "\n";
                        session.on_preset_changed();
                        break;
                    case HotkeyAction::ToggleHdr:
                        vstate.hdr_mode = next_hdr_mode(vstate.hdr_mode);
                        std::cout << "[npu-play] HDR Mode -> " << hdr_mode_name(vstate.hdr_mode)
                                  << "\n";
                        session.on_hdr_mode_changed();
                        break;
                    case HotkeyAction::Screenshot:
                        if (session.is_active()) {
                            session.request_screenshot();
                        }
                        break;
                    case HotkeyAction::ToggleTemporal:
                        vstate.temporal_enabled = !vstate.temporal_enabled;
                        std::cout << "[npu-play] Temporal Anti-Shimmer -> "
                                  << (vstate.temporal_enabled ? "ON" : "OFF") << "\n";
                        session.on_visual_param_changed(/*reset_history=*/true);
                        session.show_toast(std::string("Temporal -> ") +
                                           (vstate.temporal_enabled ? "ON" : "OFF"));
                        break;
                    case HotkeyAction::ToggleCompare:
                        vstate.split_compare = !vstate.split_compare;
                        std::cout << "[npu-play] Split-Screen A/B Compare -> "
                                  << (vstate.split_compare ? "ON" : "OFF") << "\n";
                        session.show_toast(std::string("Split A/B Compare -> ") +
                                           (vstate.split_compare ? "ON" : "OFF"));
                        break;
                    case HotkeyAction::RcasUp:
                        vstate.rcas_sharpness =
                            std::clamp(std::round((vstate.rcas_sharpness + 0.05f) * 20.0f) / 20.0f,
                                       0.0f, 1.0f);
                        std::cout << "[npu-play] AMD RCAS -> " << std::fixed << std::setprecision(2)
                                  << vstate.rcas_sharpness << "\n";
                        session.on_visual_param_changed(/*reset_history=*/true);
                        {
                            char tbuf[64]{};
                            std::snprintf(tbuf, sizeof(tbuf), "AMD RCAS Sharpness -> %.2f",
                                          vstate.rcas_sharpness);
                            session.show_toast(tbuf, 1.5);
                        }
                        break;
                    case HotkeyAction::RcasDown:
                        vstate.rcas_sharpness =
                            std::clamp(std::round((vstate.rcas_sharpness - 0.05f) * 20.0f) / 20.0f,
                                       0.0f, 1.0f);
                        std::cout << "[npu-play] AMD RCAS -> " << std::fixed << std::setprecision(2)
                                  << vstate.rcas_sharpness << "\n";
                        session.on_visual_param_changed(/*reset_history=*/true);
                        {
                            char tbuf[64]{};
                            std::snprintf(tbuf, sizeof(tbuf), "AMD RCAS Sharpness -> %.2f",
                                          vstate.rcas_sharpness);
                            session.show_toast(tbuf, 1.5);
                        }
                        break;
                    case HotkeyAction::ToggleHud:
                        vstate.hud_mode = next_hud_mode(vstate.hud_mode);
                        vstate.show_hud = (vstate.hud_mode != HudMode::Off);
                        std::cout << "[npu-play] Telemetry HUD -> "
                                  << hud_mode_name(vstate.hud_mode) << "\n";
                        session.show_toast(std::string("HUD -> ") + hud_mode_name(vstate.hud_mode),
                                           1.5);
                        break;
                    case HotkeyAction::SplitLeft:
                        vstate.split_position = std::clamp(vstate.split_position - 0.05f, 0.05f, 0.95f);
                        break;
                    case HotkeyAction::SplitRight:
                        vstate.split_position = std::clamp(vstate.split_position + 0.05f, 0.05f, 0.95f);
                        break;
                    case HotkeyAction::EmergencyStop:
                        session.stop(/*manual=*/true);
                        OverlayWindow::request_emergency_exit();
                        break;
                }
            });

            if (session.is_active()) {
                watch_candidate_hwnd = nullptr;
                try {
                    session.tick(pdh);
                } catch (const DeviceLostError& ex) {
                    std::cerr << "[npu-play] GPU driver reset/TDR (" << ex.what()
                              << ") -> auto-recovering D3D11 pipeline...\n";
                    if (!session.recover_from_device_lost()) {
                        std::cerr << "[npu-play] Could not auto-resume; press "
                                  << cfg.hk_toggle_scale.spec << " once game is ready.\n";
                    }
                } catch (const winrt::hresult_error& ex) {
                    std::ostringstream oss;
                    oss << "Frame WinRT error (0x" << std::hex
                        << static_cast<uint32_t>(ex.code().value) << std::dec
                        << "): " << winrt::to_string(ex.message());
                    std::cerr << "[npu-play] " << oss.str() << " -> auto-unscaling safely.\n";
                    log_event(cfg.resolve_cache_dir(), oss.str());
                    session.stop(/*manual=*/true);
                } catch (const std::exception& ex) {
                    std::cerr << "[npu-play] Frame error: " << ex.what()
                              << " -> auto-unscaling safely.\n";
                    log_event(cfg.resolve_cache_dir(), std::string("Frame error: ") + ex.what());
                    if (pipe.is_device_removed()) {
                        session.recover_from_device_lost();
                    } else {
                        session.stop(/*manual=*/true);
                    }
                }
            } else {
                // Idle daemon checks:
                //   1) Smart Auto-Rescale on Alt-Tab return (450 ms settle delay)
                //   2) Per-game [profile.*] auto_scale = true watchlist
                HWND fg = GetForegroundWindow();
                if (manually_stopped_hwnd && !IsWindow(manually_stopped_hwnd)) {
                    manually_stopped_hwnd = nullptr;
                }
                if (fg && IsWindow(fg) && !IsIconic(fg) && fg != manually_stopped_hwnd) {
                    bool wants_resume = cfg.auto_rescale_on_return &&
                                        session.last_stop_was_focus_loss() &&
                                        fg == session.last_focus_lost_hwnd();
                    int delay_ms = 450;
                    bool wants_profile_auto = false;
                    if (!wants_resume && !cfg.profiles.empty()) {
                        std::string exe = query_window_exe_basename(fg);
                        std::string ttl = query_window_title(fg);
                        if (const GameProfile* p = match_game_profile(cfg, exe, ttl)) {
                            if (p->auto_scale.value_or(false)) {
                                wants_profile_auto = true;
                                delay_ms = p->auto_scale_delay_ms;
                            }
                        }
                    }

                    if (wants_resume || wants_profile_auto) {
                        if (fg != watch_candidate_hwnd) {
                            watch_candidate_hwnd = fg;
                            watch_candidate_since = Clock::now();
                        } else if (ms_since(watch_candidate_since) >= static_cast<double>(delay_ms)) {
                            watch_candidate_hwnd = nullptr;
                            try {
                                session.start(fg, /*is_resume=*/wants_resume);
                            } catch (const std::exception& ex) {
                                std::cerr << "[npu-play] Auto-scale skipped: " << ex.what() << "\n";
                                session.clear_focus_loss_watch();
                                manually_stopped_hwnd = fg;
                            }
                        }
                    } else {
                        watch_candidate_hwnd = nullptr;
                    }
                } else {
                    watch_candidate_hwnd = nullptr;
                }
                Sleep(20);
            }
        }

        tray.destroy();
        session.stop(/*manual=*/true);
        return 0;
    } catch (const winrt::hresult_error& ex) {
        ClipCursor(nullptr);
        emergency_restore_os_cursor();
        std::cerr << "WINRT ERROR (0x" << std::hex << static_cast<uint32_t>(ex.code().value)
                  << std::dec << "): " << winrt::to_string(ex.message()) << std::endl;
        return 1;
    } catch (const std::exception& ex) {
        ClipCursor(nullptr);
        emergency_restore_os_cursor();
        std::cerr << "ERROR: " << ex.what() << std::endl;
        return 1;
    }
}
