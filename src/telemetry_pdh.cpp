#include "telemetry_pdh.hpp"

#include <pdh.h>
#include <pdhmsg.h>
#include <powrprof.h>
#include <psapi.h>

#include <algorithm>
#include <cmath>
#include <cwctype>
#include <numeric>
#include <sstream>

namespace npu_play {

namespace {

std::wstring to_lower(const wchar_t* s) {
    if (!s) return {};
    std::wstring out(s);
    for (wchar_t& c : out) c = static_cast<wchar_t>(std::towlower(c));
    return out;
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

std::string trim(const std::string& s) {
    auto b = s.find_first_not_of(" \t\r\n");
    if (b == std::string::npos) return {};
    auto e = s.find_last_not_of(" \t\r\n");
    return s.substr(b, e - b + 1);
}

std::string read_reg_string(HKEY root, const wchar_t* subkey, const wchar_t* value_name) {
    HKEY hkey = nullptr;
    if (RegOpenKeyExW(root, subkey, 0, KEY_READ, &hkey) != ERROR_SUCCESS) return {};
    DWORD type = 0;
    DWORD bytes = 0;
    std::string out;
    if (RegQueryValueExW(hkey, value_name, nullptr, &type, nullptr, &bytes) == ERROR_SUCCESS &&
        (type == REG_SZ || type == REG_EXPAND_SZ) && bytes >= sizeof(wchar_t)) {
        std::wstring buf(bytes / sizeof(wchar_t), L'\0');
        if (RegQueryValueExW(hkey, value_name, nullptr, &type,
                             reinterpret_cast<LPBYTE>(buf.data()), &bytes) == ERROR_SUCCESS) {
            while (!buf.empty() && buf.back() == L'\0') buf.pop_back();
            out = trim(wide_to_utf8(buf));
        }
    }
    RegCloseKey(hkey);
    return out;
}

}  // namespace

PdhTelemetry::PdhTelemetry() {
    PDH_HQUERY query = nullptr;
    PDH_HCOUNTER counter = nullptr;
    if (PdhOpenQueryW(nullptr, 0, &query) != ERROR_SUCCESS) {
        return;
    }
    if (PdhAddEnglishCounterW(query, L"\\GPU Engine(*)\\Utilization Percentage", 0, &counter) !=
        ERROR_SUCCESS) {
        PdhCloseQuery(query);
        return;
    }
    PdhCollectQueryData(query);
    query_ = query;
    counter_ = counter;
}

PdhTelemetry::~PdhTelemetry() {
    if (query_) {
        PdhCloseQuery(static_cast<PDH_HQUERY>(query_));
        query_ = nullptr;
        counter_ = nullptr;
    }
}

AcceleratorSample PdhTelemetry::sample(DWORD target_pid) {
    AcceleratorSample res;
    if (!query_ || !counter_) return res;

    if (PdhCollectQueryData(static_cast<PDH_HQUERY>(query_)) != ERROR_SUCCESS) {
        return res;
    }

    DWORD buf_size = 0;
    DWORD item_count = 0;
    PDH_STATUS st = PdhGetFormattedCounterArrayW(
        static_cast<PDH_HCOUNTER>(counter_), PDH_FMT_DOUBLE, &buf_size, &item_count, nullptr);
    if (st != static_cast<PDH_STATUS>(PDH_MORE_DATA) || buf_size == 0) {
        return res;
    }

    if (scratch_buf_.size() < buf_size) {
        scratch_buf_.resize(buf_size);
    }

    auto* items = reinterpret_cast<PPDH_FMT_COUNTERVALUE_ITEM_W>(scratch_buf_.data());
    st = PdhGetFormattedCounterArrayW(static_cast<PDH_HCOUNTER>(counter_), PDH_FMT_DOUBLE,
                                      &buf_size, &item_count, items);
    if (st != ERROR_SUCCESS) {
        return res;
    }

    std::wstring pid_tag = L"pid_" + std::to_wstring(target_pid) + L"_";
    double npu_pid = 0.0;
    double npu_sys = 0.0;
    double gpu_pid = 0.0;
    double gpu_sys = 0.0;

    for (DWORD i = 0; i < item_count; ++i) {
        const auto& item = items[i];
        if (item.FmtValue.CStatus != ERROR_SUCCESS || !item.szName) continue;
        double val = item.FmtValue.doubleValue;
        if (!(val > 0.0) || !std::isfinite(val)) continue;
        std::wstring name = to_lower(item.szName);
        bool matches_pid = (name.rfind(pid_tag, 0) == 0);

        // On Qualcomm Snapdragon X Windows 11, Hexagon NPU exposes MCDM engtype_Compute.
        if (name.find(L"engtype_compute") != std::wstring::npos) {
            npu_sys = (std::max)(npu_sys, val);
            if (matches_pid) npu_pid = (std::max)(npu_pid, val);
        } else if (name.find(L"engtype_3d") != std::wstring::npos) {
            gpu_sys += val;
            if (matches_pid) gpu_pid = (std::max)(gpu_pid, val);
        }
    }

    res.npu_percent = (std::min)(npu_pid > 0.0 ? npu_pid : npu_sys, 100.0);
    res.gpu_process_percent = (std::min)(gpu_pid, 100.0);
    res.gpu_total_percent = (std::min)(gpu_sys, 100.0);
    res.valid = true;
    return res;
}

HardwareInfo query_hardware_info() {
    HardwareInfo info;
    if (auto cpu = read_reg_string(HKEY_LOCAL_MACHINE,
                                   L"HARDWARE\\DESCRIPTION\\System\\CentralProcessor\\0",
                                   L"ProcessorNameString");
        !cpu.empty()) {
        info.processor = cpu;
    }

    // Compute Accelerator device class GUID (same <1 ms registry path verified in npu-sr).
    constexpr const wchar_t* kAccelClass =
        L"SYSTEM\\CurrentControlSet\\Control\\Class\\{f01a9d53-3ff6-48d2-9f97-c8a7004be10c}";
    HKEY class_key = nullptr;
    if (RegOpenKeyExW(HKEY_LOCAL_MACHINE, kAccelClass, 0, KEY_READ, &class_key) == ERROR_SUCCESS) {
        wchar_t subname[64]{};
        for (DWORD idx = 0;; ++idx) {
            DWORD sublen = static_cast<DWORD>(std::size(subname));
            if (RegEnumKeyExW(class_key, idx, subname, &sublen, nullptr, nullptr, nullptr,
                              nullptr) != ERROR_SUCCESS) {
                break;
            }
            std::wstring full = std::wstring(kAccelClass) + L"\\" + subname;
            auto desc = read_reg_string(HKEY_LOCAL_MACHINE, full.c_str(), L"DriverDesc");
            std::string desc_l = desc;
            std::transform(desc_l.begin(), desc_l.end(), desc_l.begin(),
                           [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
            if (desc_l.find("hexagon") != std::string::npos ||
                desc_l.find("npu") != std::string::npos) {
                auto ver = read_reg_string(HKEY_LOCAL_MACHINE, full.c_str(), L"DriverVersion");
                if (!ver.empty()) {
                    info.npu_driver = ver;
                    break;
                }
            }
        }
        RegCloseKey(class_key);
    }

    SYSTEM_POWER_STATUS ps{};
    if (GetSystemPowerStatus(&ps)) {
        if (ps.ACLineStatus == 0) info.ac_line = "battery";
        else if (ps.ACLineStatus == 1) info.ac_line = "plugged-in";
        if (ps.BatteryLifePercent <= 100) info.battery_percent = ps.BatteryLifePercent;
    }

    GUID* scheme = nullptr;
    if (PowerGetActiveScheme(nullptr, &scheme) == ERROR_SUCCESS && scheme) {
        constexpr GUID kBalanced = {0x381b4222, 0xf694, 0x41f0,
                                    {0x96, 0x85, 0xff, 0x5b, 0xb2, 0x60, 0xdf, 0x2e}};
        constexpr GUID kHighPerf = {0x8c5e7fda, 0xe8bf, 0x4a96,
                                    {0x9a, 0x85, 0xa6, 0xe2, 0x3a, 0x8c, 0x63, 0x5c}};
        constexpr GUID kPowerSaver = {0xa1841308, 0x3541, 0x4fab,
                                      {0xbc, 0x81, 0xf7, 0x15, 0x56, 0xf2, 0x0b, 0x4a}};
        if (IsEqualGUID(*scheme, kBalanced)) info.power_scheme = "Balanced";
        else if (IsEqualGUID(*scheme, kHighPerf)) info.power_scheme = "High performance";
        else if (IsEqualGUID(*scheme, kPowerSaver)) info.power_scheme = "Power saver";
        else info.power_scheme = "custom";
        LocalFree(scheme);
    }

    return info;
}

MemoryStats query_process_memory() {
    MemoryStats st;
    PROCESS_MEMORY_COUNTERS pmc{};
    pmc.cb = sizeof(pmc);
    if (GetProcessMemoryInfo(GetCurrentProcess(), &pmc, sizeof(pmc))) {
        st.working_set_bytes = static_cast<uint64_t>(pmc.WorkingSetSize);
        st.peak_working_set_bytes = static_cast<uint64_t>(pmc.PeakWorkingSetSize);
    }
    return st;
}

LatencyPercentiles compute_percentiles(std::vector<double> samples) {
    LatencyPercentiles res;
    if (samples.empty()) return res;
    std::sort(samples.begin(), samples.end());
    auto at_pct = [&](double p) -> double {
        double idx = p * static_cast<double>(samples.size() - 1);
        size_t lo = static_cast<size_t>(std::floor(idx));
        size_t hi = static_cast<size_t>(std::ceil(idx));
        double frac = idx - static_cast<double>(lo);
        return samples[lo] * (1.0 - frac) + samples[hi] * frac;
    };
    res.min_ms = samples.front();
    res.max_ms = samples.back();
    res.mean_ms = std::accumulate(samples.begin(), samples.end(), 0.0) /
                  static_cast<double>(samples.size());
    res.p50_ms = at_pct(0.50);
    res.p95_ms = at_pct(0.95);
    res.p99_ms = at_pct(0.99);
    return res;
}

AsyncPdhMonitor::AsyncPdhMonitor() {
    DWORD pid = GetCurrentProcessId();
    worker_ = std::thread([this, pid]() {
        PdhTelemetry pdh;
        while (!stop_.load(std::memory_order_acquire)) {
            for (int i = 0; i < 10 && !stop_.load(std::memory_order_acquire); ++i) {
                Sleep(50);
            }
            if (stop_.load(std::memory_order_acquire)) break;
            auto s = pdh.sample(pid);
            if (s.valid) {
                npu_pct_.store(s.npu_percent, std::memory_order_relaxed);
                gpu_pct_.store(s.gpu_process_percent, std::memory_order_relaxed);
            }
        }
    });
}

AsyncPdhMonitor::~AsyncPdhMonitor() {
    stop_.store(true, std::memory_order_release);
    if (worker_.joinable()) worker_.join();
}

}  // namespace npu_play
