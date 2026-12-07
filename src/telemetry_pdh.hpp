#pragma once

#include <windows.h>

#include <atomic>
#include <cstdint>
#include <string>
#include <thread>
#include <vector>

namespace npu_play {

struct AcceleratorSample {
    double npu_percent = 0.0;
    double gpu_process_percent = 0.0;
    double gpu_total_percent = 0.0;
    bool valid = false;
};

struct HardwareInfo {
    std::string processor = "unknown";
    std::string npu_driver = "unknown";
    std::string power_scheme = "unknown";
    std::string ac_line = "unknown";
    int battery_percent = -1;
};

struct MemoryStats {
    uint64_t working_set_bytes = 0;
    uint64_t peak_working_set_bytes = 0;
};

struct LatencyPercentiles {
    double p50_ms = 0.0;
    double p95_ms = 0.0;
    double p99_ms = 0.0;
    double mean_ms = 0.0;
    double min_ms = 0.0;
    double max_ms = 0.0;
};

// Native Windows pdh.dll hardware utilization sampler (<1 ms per poll, zero subprocesses).
class PdhTelemetry {
public:
    PdhTelemetry();
    ~PdhTelemetry();

    PdhTelemetry(const PdhTelemetry&) = delete;
    PdhTelemetry& operator=(const PdhTelemetry&) = delete;

    AcceleratorSample sample(DWORD target_pid = GetCurrentProcessId());
    bool available() const noexcept { return query_ != nullptr && counter_ != nullptr; }

private:
    void* query_ = nullptr;
    void* counter_ = nullptr;
    std::vector<uint8_t> scratch_buf_;
};

// Non-blocking background PDH sampler so PdhCollectQueryData never stalls the live game loop.
class AsyncPdhMonitor {
public:
    AsyncPdhMonitor();
    ~AsyncPdhMonitor();

    AsyncPdhMonitor(const AsyncPdhMonitor&) = delete;
    AsyncPdhMonitor& operator=(const AsyncPdhMonitor&) = delete;

    double npu_percent() const noexcept { return npu_pct_.load(std::memory_order_relaxed); }
    double gpu_process_percent() const noexcept { return gpu_pct_.load(std::memory_order_relaxed); }

private:
    std::atomic<bool> stop_{false};
    std::atomic<double> npu_pct_{0.0};
    std::atomic<double> gpu_pct_{0.0};
    std::thread worker_;
};

HardwareInfo query_hardware_info();
MemoryStats query_process_memory();
LatencyPercentiles compute_percentiles(std::vector<double> samples);

}  // namespace npu_play
