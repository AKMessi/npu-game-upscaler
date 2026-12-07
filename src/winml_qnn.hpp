#pragma once

#include <onnxruntime_c_api.h>
#include <windows.h>

#include <filesystem>
#include <string>
#include <vector>

namespace npu_play {

struct WinMlQnnDiscovery {
    std::filesystem::path ort_dll_path;
    std::filesystem::path qnn_ep_dll_path;
    std::string ort_package_version;
    std::string qnn_package_version;
};

struct EpDeviceInfo {
    std::string ep_name;
    std::string ep_vendor;
    OrtHardwareDeviceType device_type = OrtHardwareDeviceType_CPU;
    uint32_t vendor_id = 0;
    uint32_t device_id = 0;
};

// Manages process-lifetime ONNX Runtime dynamic library loading and explicit
// QNNExecutionProvider registration bound strictly to OrtHardwareDeviceType_NPU.
class WinMlQnnRuntime {
public:
    static WinMlQnnRuntime& instance();

    WinMlQnnRuntime(const WinMlQnnRuntime&) = delete;
    WinMlQnnRuntime& operator=(const WinMlQnnRuntime&) = delete;

    // Discovers Windows App Runtime 2.x ORT + Windows ML QNN EP paths on disk.
    static WinMlQnnDiscovery discover_packages();

    // Initializes ORT C API, registers QNNExecutionProvider, and verifies an NPU device.
    // Throws std::runtime_error with actionable diagnostics on failure.
    void initialize(bool verbose = false);

    bool is_initialized() const noexcept { return initialized_; }
    const OrtApi* api() const noexcept { return api_; }
    OrtEnv* env() const noexcept { return env_; }
    const OrtEpDevice* npu_device() const noexcept { return npu_device_; }
    const WinMlQnnDiscovery& discovery() const noexcept { return discovery_; }
    const std::string& ort_version() const noexcept { return ort_version_; }
    std::vector<EpDeviceInfo> list_ep_devices() const;

    // Checks OrtStatus*, releases it, and throws std::runtime_error if non-null.
    void check_status(OrtStatus* status, const char* context) const;

private:
    WinMlQnnRuntime() = default;
    ~WinMlQnnRuntime();

    bool initialized_ = false;
    HMODULE ort_module_ = nullptr;
    DLL_DIRECTORY_COOKIE qnn_dir_cookie_ = nullptr;
    const OrtApiBase* api_base_ = nullptr;
    const OrtApi* api_ = nullptr;
    OrtEnv* env_ = nullptr;
    const OrtEpDevice* npu_device_ = nullptr;
    WinMlQnnDiscovery discovery_;
    std::string ort_version_;
};

}  // namespace npu_play
