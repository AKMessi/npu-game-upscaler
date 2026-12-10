#include "npu_runner.hpp"

#include "graph_cache.hpp"
#include "telemetry_pdh.hpp"
#include "winml_qnn.hpp"

#include <windows.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <random>
#include <sstream>
#include <stdexcept>

namespace npu_play {

namespace {

using Clock = std::chrono::steady_clock;

double elapsed_ms(Clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

std::string random_token() {
    std::random_device rd;
    std::ostringstream oss;
    oss << std::hex << rd() << rd();
    return oss.str();
}

// Extracts the string value for a named JSON key inside `obj`, tolerating arbitrary
// whitespace around ':' (ORT Chrome Trace emits `"cat" : "Node"` and `"provider" : "QNNExecutionProvider"`).
std::string extract_json_string_field(std::string_view obj, std::string_view key) {
    std::string quoted_key;
    quoted_key.reserve(key.size() + 2);
    quoted_key.push_back('"');
    quoted_key.append(key);
    quoted_key.push_back('"');

    size_t pos = 0;
    while (true) {
        auto kpos = obj.find(quoted_key, pos);
        if (kpos == std::string_view::npos) return {};
        size_t cur = kpos + quoted_key.size();
        while (cur < obj.size() && (obj[cur] == ' ' || obj[cur] == '\t' || obj[cur] == '\r' || obj[cur] == '\n')) {
            ++cur;
        }
        if (cur >= obj.size() || obj[cur] != ':') {
            pos = kpos + quoted_key.size();
            continue;
        }
        ++cur;
        while (cur < obj.size() && (obj[cur] == ' ' || obj[cur] == '\t' || obj[cur] == '\r' || obj[cur] == '\n')) {
            ++cur;
        }
        if (cur >= obj.size() || obj[cur] != '"') {
            pos = cur;
            continue;
        }
        ++cur;
        size_t val_start = cur;
        while (cur < obj.size() && obj[cur] != '"') {
            if (obj[cur] == '\\' && cur + 1 < obj.size()) cur += 2;
            else ++cur;
        }
        if (cur <= obj.size()) {
            return std::string(obj.substr(val_start, cur - val_start));
        }
        return {};
    }
}

// Proper brace-depth JSON scanner for ORT Chrome Trace profiling output:
// iterates every top-level event object `{ ... }` in the trace array and counts
// executed Node events grouped by args.provider.
std::map<std::string, int> parse_ort_profile_providers(const std::filesystem::path& profile_path) {
    std::ifstream ifs(profile_path, std::ios::binary);
    if (!ifs.is_open()) {
        throw std::runtime_error("Cannot open ORT profile trace: " + profile_path.string());
    }
    std::ostringstream ss;
    ss << ifs.rdbuf();
    std::string json = ss.str();

    std::map<std::string, int> counts;
    size_t n = json.size();
    size_t i = 0;
    while (i < n) {
        while (i < n && json[i] != '{') ++i;
        if (i >= n) break;
        size_t obj_start = i;
        int depth = 0;
        bool in_str = false;
        while (i < n) {
            char c = json[i++];
            if (in_str) {
                if (c == '\\' && i < n) {
                    ++i;
                } else if (c == '"') {
                    in_str = false;
                }
            } else {
                if (c == '"') in_str = true;
                else if (c == '{') ++depth;
                else if (c == '}') {
                    --depth;
                    if (depth == 0) break;
                }
            }
        }
        std::string_view obj(json.data() + obj_start, i - obj_start);
        if (extract_json_string_field(obj, "cat") != "Node") continue;

        std::string prov = extract_json_string_field(obj, "provider");
        if (!prov.empty()) counts[prov] += 1;
    }
    return counts;
}

// Process-wide remembered QNN HTP config tier so Snapdragon chips/drivers that reject
// explicit device overrides (e.g. vtcm_mb=8 or rpc_control_latency=10 -> QNN_DEVICE_ERROR_INVALID_CONFIG)
// step down once automatically and never retry rejected configs on subsequent preset/res switches.
std::atomic<int> g_preferred_qnn_tier{0};

constexpr int kNumQnnTiers = 5;

const char* qnn_tier_cache_tag(int tier) noexcept {
    switch (tier) {
        case 0: return "|opt=3|vtcm=8";  // Preserves existing v1.0.0 warm QNN context caches!
        case 1: return "|tier=standard|opt=3";
        case 2: return "|tier=compat";
        case 3: return "|tier=minimal";
        default: return "|tier=winml-default";
    }
}

std::string qnn_tier_label(int tier, const std::string& perf_mode) {
    switch (tier) {
        case 0: return "tuned (vtcm=8, rpc=10, high, opt=3, " + perf_mode + ")";
        case 1: return "standard (auto-vtcm/rpc, high, opt=3, " + perf_mode + ")";
        case 2: return "compat (auto-vtcm/rpc, " + perf_mode + ")";
        case 3: return "minimal (backend_type=htp)";
        default: return "winml-default (OrtEpDevice NPU defaults)";
    }
}

int read_forced_qnn_tier_env() noexcept {
    const char* v = std::getenv("NPU_PLAY_QNN_TIER");
    if (!v || !*v) return -1;
    try {
        int t = std::stoi(v);
        if (t >= 0 && t < kNumQnnTiers) return t;
    } catch (...) {
    }
    return -1;
}

}  // namespace

OrtQnnUpscaler::OrtQnnUpscaler(const Options& opts)
    : perf_mode_(opts.htp_performance_mode), verbose_(opts.verbose) {
    auto t_start = Clock::now();
    auto& rt = WinMlQnnRuntime::instance();
    rt.initialize(opts.verbose);
    api_ = rt.api();

    // 1. Specialize static NHWC uint8-IO graph on disk (cached by source SHA-256 + WxH).
    auto spec = specialize_or_load_nhwc_uint8(opts.source_onnx, opts.input_width,
                                              opts.input_height, opts.cache_dir);

    evidence_.model_path = opts.source_onnx.string();
    evidence_.ort_version = rt.ort_version();
    evidence_.qnn_package_version = rt.discovery().qnn_package_version;
    evidence_.htp_performance_mode = perf_mode_;
    evidence_.quantized = spec.quantized;
    evidence_.input_width = spec.input_width;
    evidence_.input_height = spec.input_height;
    evidence_.output_width = spec.output_width;
    evidence_.output_height = spec.output_height;
    evidence_.scale = spec.scale;

    in_shape_[0] = 1;
    in_shape_[1] = spec.input_height;
    in_shape_[2] = spec.input_width;
    in_shape_[3] = 3;
    out_shape_[0] = 1;
    out_shape_[1] = spec.output_height;
    out_shape_[2] = spec.output_width;
    out_shape_[3] = 3;
    expected_in_bytes_ = static_cast<size_t>(spec.input_width) * spec.input_height * 3;
    expected_out_bytes_ = static_cast<size_t>(spec.output_width) * spec.output_height * 3;

    // 2. Try progressive QNN HTP config tiers (strictly 100% Hexagon NPU, ZERO CPU fallback!).
    //    If a Snapdragon SoC or older Qualcomm NPU MCDM driver rejects vtcm_mb=8 / rpc_control_latency=10
    //    during QnnDevice_create (QNN_DEVICE_ERROR_INVALID_CONFIG), cleanly steps down through
    //    standard -> compat -> minimal -> winml-default without crashing!
    auto hw = query_hardware_info();
    int forced_tier = read_forced_qnn_tier_env();
    int start_tier =
        (forced_tier >= 0)
            ? forced_tier
            : std::clamp(g_preferred_qnn_tier.load(std::memory_order_acquire), 0, kNumQnnTiers - 1);
    int end_tier = (forced_tier >= 0) ? (forced_tier + 1) : kNumQnnTiers;
    std::string last_error;
    bool created = false;

    for (int tier = start_tier; tier < end_tier; ++tier) {
        std::ostringstream key_ss;
        key_ss << "npuplay-qnn-ctx-v2|" << spec.source_sha256 << "|" << spec.derived_key << "|"
               << spec.input_width << "x" << spec.input_height << "|q=" << (spec.quantized ? 1 : 0)
               << "|ort=" << rt.ort_version() << "|qnn=" << rt.discovery().qnn_package_version
               << "|drv=" << hw.npu_driver << "|perf=" << perf_mode_ << qnn_tier_cache_tag(tier);
        std::string ctx_key = sha256_string(key_ss.str());
        evidence_.qnn_profile_tier = qnn_tier_label(tier, perf_mode_);

        try {
            try {
                create_verified_session(spec.onnx_path, ctx_key, opts.cache_dir, /*allow_cache=*/true,
                                        tier);
            } catch (const std::exception&) {
                if (!evidence_.context_cache_hit) {
                    release_ort_resources();
                    throw;
                }
                // Cached context failed strict verification -> invalidate and recompile once.
                release_ort_resources();
                std::error_code ec;
                std::filesystem::remove(opts.cache_dir / "qnn" / (ctx_key + ".onnx"), ec);
                std::filesystem::remove(opts.cache_dir / "qnn" / (ctx_key + ".sha256"), ec);
                create_verified_session(spec.onnx_path, ctx_key, opts.cache_dir,
                                        /*allow_cache=*/false, tier);
            }
            if (forced_tier < 0 && tier != start_tier) {
                g_preferred_qnn_tier.store(tier, std::memory_order_release);
                std::fprintf(stderr,
                             "[npu-play] QNN HTP auto-selected compatible profile: %s\n",
                             evidence_.qnn_profile_tier.c_str());
            }
            created = true;
            break;
        } catch (const std::exception& ex) {
            release_ort_resources();
            last_error = ex.what();
            if (tier + 1 < end_tier) {
                std::fprintf(stderr,
                             "[npu-play] QNN HTP profile '%s' rejected by driver (%s); "
                             "retrying safer HTP config...\n",
                             evidence_.qnn_profile_tier.c_str(), ex.what());
            }
        }
    }

    if (!created) {
        throw std::runtime_error(
            last_error +
            " (All QNN HTP config profiles failed. Please update your Qualcomm Hexagon NPU "
            "driver via Windows Update / OEM support and ensure Windows App Runtime 2.x + "
            "Windows ML QNN EP are up to date.)");
    }

    // 4. Pre-allocate 3-slot IoBinding ring + CPU MemoryInfo + RunOptions once (zero per-frame allocs!).
    rt.check_status(
        api_->CreateCpuMemoryInfo(OrtArenaAllocator, OrtMemTypeDefault, &cpu_mem_info_),
        "CreateCpuMemoryInfo");
    for (int i = 0; i < kBindingSlots; ++i) {
        rt.check_status(api_->CreateIoBinding(session_, &binding_slots_[i].binding),
                        "CreateIoBinding");
    }
    rt.check_status(api_->CreateRunOptions(&run_opts_), "CreateRunOptions");

    evidence_.startup_total_ms = elapsed_ms(t_start);
}

void OrtQnnUpscaler::create_verified_session(const std::filesystem::path& derived_onnx,
                                             const std::string& context_key,
                                             const std::filesystem::path& cache_dir,
                                             bool allow_cache,
                                             int qnn_tier) {
    auto& rt = WinMlQnnRuntime::instance();
    auto qnn_cache_dir = cache_dir / "qnn";
    std::error_code ec;
    std::filesystem::create_directories(qnn_cache_dir, ec);

    auto ctx_path = qnn_cache_dir / (context_key + ".onnx");
    auto ctx_hash_path = qnn_cache_dir / (context_key + ".sha256");
    auto pending_path = qnn_cache_dir / (context_key + "." + random_token() + ".pending.onnx");

    bool use_cached = false;
    if (allow_cache && std::filesystem::is_regular_file(ctx_path, ec) &&
        std::filesystem::is_regular_file(ctx_hash_path, ec)) {
        std::ifstream ifs(ctx_hash_path);
        std::string saved_hash;
        std::getline(ifs, saved_hash);
        while (!saved_hash.empty() && (saved_hash.back() == '\r' || saved_hash.back() == '\n')) {
            saved_hash.pop_back();
        }
        if (!saved_hash.empty() && saved_hash == sha256_file(ctx_path)) {
            use_cached = true;
        }
    }
    evidence_.context_cache_hit = use_cached;

    OrtSessionOptions* opts = nullptr;
    rt.check_status(api_->CreateSessionOptions(&opts), "CreateSessionOptions");
    struct OptsGuard {
        const OrtApi* api;
        OrtSessionOptions* p;
        ~OptsGuard() {
            if (p) api->ReleaseSessionOptions(p);
        }
    } opts_guard{api_, opts};

    rt.check_status(
        api_->SetSessionLogSeverityLevel(opts, ORT_LOGGING_LEVEL_ERROR),
        "SetSessionLogSeverityLevel");

    // MANDATORY: hard-error if any node attempts to fall back to CPUExecutionProvider!
    rt.check_status(
        api_->AddSessionConfigEntry(opts, "session.disable_cpu_ep_fallback", "1"),
        "AddSessionConfigEntry(session.disable_cpu_ep_fallback=1)");

    // Keep intra-op threads minimal and DISABLE ORT thread-pool spinning so Oryon CPU cores
    // and SoC TDP wattage stay 100% free for the running 3D game!
    rt.check_status(api_->SetIntraOpNumThreads(opts, 1), "SetIntraOpNumThreads");
    rt.check_status(api_->SetInterOpNumThreads(opts, 1), "SetInterOpNumThreads");
    (void)api_->AddSessionConfigEntry(opts, "session.intra_op.allow_spinning", "0");
    (void)api_->AddSessionConfigEntry(opts, "session.inter_op.allow_spinning", "0");
    (void)api_->AddSessionConfigEntry(opts, "session.force_spinning_stop", "1");

    // Configure QNN HTP options by progressive compatibility tier:
    //   Tier 0 (tuned)        : vtcm_mb=8, rpc_control_latency=10, qnn_context_priority=high, opt=3, burst
    //   Tier 1 (standard)     : drops vtcm_mb & rpc_control_latency (fixes QNN_DEVICE_ERROR_INVALID_CONFIG
    //                           on Snapdragon chips/drivers with different VTCM or MCDM FastRPC rules!)
    //   Tier 2 (compat)       : backend_type=htp, enable_htp_fp16_precision, htp_performance_mode
    //   Tier 3 (minimal)      : backend_type=htp, enable_htp_fp16_precision
    //   Tier 4 (winml-default): zero provider overrides (pure OrtEpDevice NPU defaults)
    const char* fp16_flag = evidence_.quantized ? "0" : "1";
    std::vector<const char*> ep_keys;
    std::vector<const char*> ep_vals;
    auto add_opt = [&](const char* k, const char* v) {
        ep_keys.push_back(k);
        ep_vals.push_back(v);
    };
    if (qnn_tier <= 3) {
        add_opt("backend_type", "htp");
        add_opt("enable_htp_fp16_precision", fp16_flag);
    }
    if (qnn_tier <= 2) {
        add_opt("htp_performance_mode", perf_mode_.c_str());
    }
    if (qnn_tier <= 1) {
        add_opt("htp_graph_finalization_optimization_mode", "3");
        add_opt("qnn_context_priority", "high");
    }
    if (qnn_tier == 0) {
        add_opt("vtcm_mb", "8");
        add_opt("rpc_control_latency", "10");
    }

    const OrtEpDevice* npu_dev = rt.npu_device();
    rt.check_status(
        api_->SessionOptionsAppendExecutionProvider_V2(
            opts, rt.env(), &npu_dev, 1, ep_keys.empty() ? nullptr : ep_keys.data(),
            ep_vals.empty() ? nullptr : ep_vals.data(), ep_keys.size()),
        "SessionOptionsAppendExecutionProvider_V2(QNNExecutionProvider NPU)");

    std::filesystem::path session_model_path = derived_onnx;
    if (use_cached) {
        session_model_path = ctx_path;
    } else {
        rt.check_status(api_->AddSessionConfigEntry(opts, "ep.context_enable", "1"),
                        "ep.context_enable");
        rt.check_status(api_->AddSessionConfigEntry(opts, "ep.context_embed_mode", "1"),
                        "ep.context_embed_mode");
        std::string pending_utf8 = pending_path.u8string().empty()
                                       ? pending_path.string()
                                       : std::string(reinterpret_cast<const char*>(
                                                         pending_path.u8string().data()),
                                                     pending_path.u8string().size());
        rt.check_status(
            api_->AddSessionConfigEntry(opts, "ep.context_file_path", pending_utf8.c_str()),
            "ep.context_file_path");
    }

    // Enable temporary profiling to prove 100% QNNExecutionProvider execution on first run.
    auto temp_dir = std::filesystem::temp_directory_path() / ("npu-play-proof-" + random_token());
    std::filesystem::create_directories(temp_dir, ec);
    struct TempGuard {
        std::filesystem::path dir;
        std::filesystem::path pending;
        ~TempGuard() {
            std::error_code e;
            std::filesystem::remove_all(dir, e);
            std::filesystem::remove(pending, e);
        }
    } temp_guard{temp_dir, pending_path};

    auto prof_prefix = temp_dir / L"ort";
    rt.check_status(api_->EnableProfiling(opts, prof_prefix.c_str()), "EnableProfiling");

    if (verbose_) std::fprintf(stderr, "[npu_runner] 1. Calling CreateSession...\n");
    std::fflush(stderr);
    auto t_create = Clock::now();
    rt.check_status(
        api_->CreateSession(rt.env(), session_model_path.c_str(), opts, &session_),
        "CreateSession(QNN HTP)");
    evidence_.session_create_ms = elapsed_ms(t_create);
    if (verbose_) std::fprintf(stderr, "[npu_runner] 2. CreateSession done in %.1f ms\n", evidence_.session_create_ms);
    std::fflush(stderr);

    // Query exact input/output names and validate fixed uint8 NHWC shapes.
    OrtAllocator* allocator = nullptr;
    rt.check_status(api_->GetAllocatorWithDefaultOptions(&allocator),
                    "GetAllocatorWithDefaultOptions");

    size_t num_in = 0, num_out = 0;
    rt.check_status(api_->SessionGetInputCount(session_, &num_in), "SessionGetInputCount");
    rt.check_status(api_->SessionGetOutputCount(session_, &num_out), "SessionGetOutputCount");
    if (num_in != 1 || num_out != 1) {
        throw std::runtime_error("Expected 1 input and 1 output on compiled QNN session");
    }

    char* in_name_ptr = nullptr;
    char* out_name_ptr = nullptr;
    rt.check_status(api_->SessionGetInputName(session_, 0, allocator, &in_name_ptr),
                    "SessionGetInputName");
    rt.check_status(api_->SessionGetOutputName(session_, 0, allocator, &out_name_ptr),
                    "SessionGetOutputName");
    input_name_ = in_name_ptr;
    output_name_ = out_name_ptr;
    (void)api_->AllocatorFree(allocator, in_name_ptr);
    (void)api_->AllocatorFree(allocator, out_name_ptr);

    // Strict proof inference (1 frame) + ORT profiling verification.
    OrtMemoryInfo* mem = nullptr;
    rt.check_status(api_->CreateCpuMemoryInfo(OrtArenaAllocator, OrtMemTypeDefault, &mem),
                    "CreateCpuMemoryInfo(proof)");
    struct MemGuard {
        const OrtApi* api;
        OrtMemoryInfo* p;
        ~MemGuard() {
            if (p) api->ReleaseMemoryInfo(p);
        }
    } mem_guard{api_, mem};

    std::vector<uint8_t> proof_in(expected_in_bytes_, 128);
    std::vector<uint8_t> proof_out(expected_out_bytes_, 0);
    OrtValue* in_val = nullptr;
    OrtValue* out_val = nullptr;
    rt.check_status(
        api_->CreateTensorWithDataAsOrtValue(mem, proof_in.data(), proof_in.size(), in_shape_, 4,
                                             ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8, &in_val),
        "CreateTensorWithDataAsOrtValue(proof_in)");
    rt.check_status(
        api_->CreateTensorWithDataAsOrtValue(mem, proof_out.data(), proof_out.size(), out_shape_, 4,
                                             ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8, &out_val),
        "CreateTensorWithDataAsOrtValue(proof_out)");
    struct ValGuard {
        const OrtApi* api;
        OrtValue* a;
        OrtValue* b;
        ~ValGuard() {
            if (a) api->ReleaseValue(a);
            if (b) api->ReleaseValue(b);
        }
    } val_guard{api_, in_val, out_val};

    const char* in_names[] = {input_name_.c_str()};
    const char* out_names[] = {output_name_.c_str()};

    if (verbose_) std::fprintf(stderr, "[npu_runner] 3. Running proof inference...\n");
    std::fflush(stderr);
    auto t_proof = Clock::now();
    rt.check_status(
        api_->Run(session_, nullptr, in_names, &in_val, 1, out_names, 1, &out_val),
        "Proof Run(QNN HTP)");
    evidence_.proof_inference_ms = elapsed_ms(t_proof);
    if (verbose_) std::fprintf(stderr, "[npu_runner] 4. Proof Run done in %.2f ms\n", evidence_.proof_inference_ms);
    std::fflush(stderr);

    // End profiling and verify strictly 100% QNNExecutionProvider kernels (ZERO CPU fallback!).
    char* prof_file_raw = nullptr;
    rt.check_status(api_->SessionEndProfiling(session_, allocator, &prof_file_raw),
                    "SessionEndProfiling");
    std::string prof_file_str = prof_file_raw ? prof_file_raw : "";
    if (prof_file_raw) (void)api_->AllocatorFree(allocator, prof_file_raw);
    if (verbose_) std::fprintf(stderr, "[npu_runner] 5. Profile file: %s\n", prof_file_str.c_str());
    std::fflush(stderr);

    auto kernel_counts = parse_ort_profile_providers(std::filesystem::path(prof_file_str));
    evidence_.executed_kernels = kernel_counts;
    if (verbose_) {
        std::fprintf(stderr, "[npu_runner] 6. Parsed providers count=%zu\n", kernel_counts.size());
        if (kernel_counts.empty()) {
            std::ifstream pfs(prof_file_str);
            std::string line;
            int ln = 0;
            while (std::getline(pfs, line) && ln < 15) {
                std::fprintf(stderr, "  prof[%d]: %.220s\n", ln++, line.c_str());
            }
        }
        std::fflush(stderr);
    }

    auto qnn_it = kernel_counts.find("QNNExecutionProvider");
    if (qnn_it == kernel_counts.end() || qnn_it->second <= 0) {
        throw std::runtime_error(
            "Strict NPU proof failed: ORT profiling recorded zero QNNExecutionProvider kernels!");
    }
    for (const auto& [prov, cnt] : kernel_counts) {
        if (prov != "QNNExecutionProvider") {
            throw std::runtime_error(
                "Strict NPU proof rejected partial/CPU fallback: provider '" + prov +
                "' executed " + std::to_string(cnt) + " kernel(s)!");
        }
    }

    // Publish embedded QNN context cache atomically ONLY after strict proof passed.
    if (!use_cached && std::filesystem::is_regular_file(pending_path, ec)) {
        std::string ctx_digest = sha256_file(pending_path);
        std::filesystem::remove(ctx_path, ec);
        std::filesystem::rename(pending_path, ctx_path, ec);
        if (!ec) {
            auto tmp_hash = qnn_cache_dir / (context_key + "." + random_token() + ".sha256.tmp");
            {
                std::ofstream ofs(tmp_hash, std::ios::trunc);
                ofs << ctx_digest << "\n";
            }
            std::filesystem::remove(ctx_hash_path, ec);
            std::filesystem::rename(tmp_hash, ctx_hash_path, ec);
        }
    }
}

void OrtQnnUpscaler::run_into(const NpuFrameInput& input, uint8_t* output_rgb, size_t output_bytes) {
    if (!input.curr_rgb || input.curr_bytes != expected_in_bytes_) {
        throw std::runtime_error("NPU input buffer size mismatch");
    }
    if (!output_rgb || output_bytes < expected_out_bytes_) {
        throw std::runtime_error("NPU output buffer size mismatch");
    }

    auto& rt = WinMlQnnRuntime::instance();

    // Fast path: check 2-slot pre-bound IoBinding ring (100% cache hit on double-buffered UMA ring ->
    // ZERO OrtValue creation, ZERO BindInput/BindOutput overhead per frame!).
    BindingSlot* matched = nullptr;
    for (int i = 0; i < kBindingSlots; ++i) {
        if (binding_slots_[i].in_ptr == input.curr_rgb &&
            binding_slots_[i].out_ptr == output_rgb) {
            matched = &binding_slots_[i];
            break;
        }
    }

    if (!matched) {
        // Reuse an empty slot first, or evict round-robin.
        int idx = -1;
        for (int i = 0; i < kBindingSlots; ++i) {
            if (binding_slots_[i].in_ptr == nullptr) {
                idx = i;
                break;
            }
        }
        if (idx < 0) {
            idx = next_evict_slot_;
            next_evict_slot_ = (next_evict_slot_ + 1) % kBindingSlots;
        }
        matched = &binding_slots_[idx];

        if (matched->in_ptr != input.curr_rgb) {
            if (matched->in_val) {
                api_->ReleaseValue(matched->in_val);
                matched->in_val = nullptr;
            }
            rt.check_status(
                api_->CreateTensorWithDataAsOrtValue(
                    cpu_mem_info_, const_cast<uint8_t*>(input.curr_rgb), expected_in_bytes_,
                    in_shape_, 4, ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8, &matched->in_val),
                "CreateTensorWithDataAsOrtValue(input)");
            rt.check_status(api_->BindInput(matched->binding, input_name_.c_str(), matched->in_val),
                            "BindInput");
            matched->in_ptr = input.curr_rgb;
        }

        if (matched->out_ptr != output_rgb) {
            if (matched->out_val) {
                api_->ReleaseValue(matched->out_val);
                matched->out_val = nullptr;
            }
            rt.check_status(
                api_->CreateTensorWithDataAsOrtValue(
                    cpu_mem_info_, output_rgb, expected_out_bytes_, out_shape_, 4,
                    ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8, &matched->out_val),
                "CreateTensorWithDataAsOrtValue(output)");
            rt.check_status(
                api_->BindOutput(matched->binding, output_name_.c_str(), matched->out_val),
                "BindOutput");
            matched->out_ptr = output_rgb;
        }
    }

    rt.check_status(api_->RunWithBinding(session_, run_opts_, matched->binding), "RunWithBinding");
}

void OrtQnnUpscaler::release_ort_resources() noexcept {
    if (!api_) return;
    for (int i = 0; i < kBindingSlots; ++i) {
        if (binding_slots_[i].in_val) {
            api_->ReleaseValue(binding_slots_[i].in_val);
            binding_slots_[i].in_val = nullptr;
        }
        if (binding_slots_[i].out_val) {
            api_->ReleaseValue(binding_slots_[i].out_val);
            binding_slots_[i].out_val = nullptr;
        }
        if (binding_slots_[i].binding) {
            api_->ReleaseIoBinding(binding_slots_[i].binding);
            binding_slots_[i].binding = nullptr;
        }
        binding_slots_[i].in_ptr = nullptr;
        binding_slots_[i].out_ptr = nullptr;
    }
    if (run_opts_) {
        api_->ReleaseRunOptions(run_opts_);
        run_opts_ = nullptr;
    }
    if (cpu_mem_info_) {
        api_->ReleaseMemoryInfo(cpu_mem_info_);
        cpu_mem_info_ = nullptr;
    }
    if (session_) {
        api_->ReleaseSession(session_);
        session_ = nullptr;
    }
}

OrtQnnUpscaler::~OrtQnnUpscaler() { release_ort_resources(); }

}  // namespace npu_play
