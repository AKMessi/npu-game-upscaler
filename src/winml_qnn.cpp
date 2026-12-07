#include "winml_qnn.hpp"

#include <appmodel.h>
#include <shlobj.h>

#include <algorithm>
#include <array>
#include <cstdlib>
#include <cstring>
#include <sstream>
#include <stdexcept>
#include <tuple>

namespace npu_play {

namespace {

struct PackageMatch {
    std::filesystem::path install_path;
    std::array<uint16_t, 4> version{0, 0, 0, 0};
    std::string version_string;
};

std::string format_version(const std::array<uint16_t, 4>& v) {
    return std::to_string(v[0]) + "." + std::to_string(v[1]) + "." +
           std::to_string(v[2]) + "." + std::to_string(v[3]);
}

bool parse_version_from_dir_name(const std::wstring& dir_name, std::array<uint16_t, 4>& out_ver) {
    // Pattern: <Name>_<major>.<minor>.<build>.<rev>_arm64__<pubid>
    auto first_us = dir_name.find(L'_');
    if (first_us == std::wstring::npos) return false;
    auto second_us = dir_name.find(L'_', first_us + 1);
    if (second_us == std::wstring::npos) return false;
    std::wstring ver_str = dir_name.substr(first_us + 1, second_us - first_us - 1);
    std::array<uint16_t, 4> parts{0, 0, 0, 0};
    size_t start = 0;
    for (int i = 0; i < 4; ++i) {
        auto dot = ver_str.find(L'.', start);
        std::wstring token = (dot == std::wstring::npos) ? ver_str.substr(start)
                                                         : ver_str.substr(start, dot - start);
        if (token.empty()) return false;
        try {
            parts[i] = static_cast<uint16_t>(std::stoul(token));
        } catch (...) {
            return false;
        }
        if (dot == std::wstring::npos) {
            if (i < 3) return false;
        } else {
            start = dot + 1;
        }
    }
    out_ver = parts;
    return true;
}

std::vector<PackageMatch> find_arm64_packages_by_family(const wchar_t* family_name,
                                                        const wchar_t* required_rel_file) {
    std::vector<PackageMatch> matches;

    // 1. Primary sanctioned Win32 AppModel lookup (works for unpackaged desktop processes).
    UINT32 count = 0;
    UINT32 buffer_len = 0;
    LONG rc = FindPackagesByPackageFamily(family_name,
                                          PACKAGE_FILTER_HEAD | PACKAGE_FILTER_DIRECT |
                                              PACKAGE_FILTER_RESOURCE | PACKAGE_FILTER_BUNDLE |
                                              PACKAGE_FILTER_OPTIONAL,
                                          &count, nullptr, &buffer_len, nullptr, nullptr);
    // Also query without restrictive filter flags because Framework packages require direct lookup.
    if (rc != ERROR_INSUFFICIENT_BUFFER || count == 0) {
        count = 0;
        buffer_len = 0;
        rc = GetPackagesByPackageFamily(family_name, &count, nullptr, &buffer_len, nullptr);
    }

    if (rc == ERROR_INSUFFICIENT_BUFFER && count > 0 && buffer_len > 0) {
        std::vector<PWSTR> full_names(count);
        std::vector<wchar_t> buffer(buffer_len);
        rc = GetPackagesByPackageFamily(family_name, &count, full_names.data(), &buffer_len,
                                        buffer.data());
        if (rc == ERROR_SUCCESS) {
            for (UINT32 i = 0; i < count; ++i) {
                if (!full_names[i]) continue;
                std::wstring fn(full_names[i]);
                if (fn.find(L"_arm64_") == std::wstring::npos &&
                    fn.find(L"_ARM64_") == std::wstring::npos) {
                    continue;
                }
                UINT32 path_len = 0;
                LONG prc = GetPackagePathByFullName(full_names[i], &path_len, nullptr);
                if (prc != ERROR_INSUFFICIENT_BUFFER || path_len == 0) continue;
                std::wstring path_buf(path_len, L'\0');
                prc = GetPackagePathByFullName(full_names[i], &path_len, path_buf.data());
                if (prc != ERROR_SUCCESS) continue;
                while (!path_buf.empty() && path_buf.back() == L'\0') path_buf.pop_back();

                std::filesystem::path pkg_dir(path_buf);
                std::error_code ec;
                if (!std::filesystem::is_regular_file(pkg_dir / required_rel_file, ec)) continue;

                PackageMatch m;
                m.install_path = pkg_dir;
                if (parse_version_from_dir_name(fn, m.version)) {
                    m.version_string = format_version(m.version);
                } else {
                    m.version_string = "unknown";
                }
                matches.push_back(std::move(m));
            }
        }
    }

    // 2. Fallback: scan standard WindowsApps root for installed framework/app packages
    //    (covers Framework MSIX packages not returned by GetPackagesByPackageFamily for unpackaged procs).
    if (matches.empty()) {
        std::wstring family(family_name);
        auto us = family.rfind(L'_');
        std::wstring prefix = (us != std::wstring::npos) ? family.substr(0, us) + L"_" : family;
        std::filesystem::path winapps(L"C:\\Program Files\\WindowsApps");
        std::error_code ec;
        for (const auto& entry : std::filesystem::directory_iterator(winapps, ec)) {
            if (ec) break;
            if (!entry.is_directory(ec)) continue;
            std::wstring name = entry.path().filename().wstring();
            if (name.rfind(prefix, 0) != 0) continue;
            if (name.find(L"_arm64_") == std::wstring::npos &&
                name.find(L"_ARM64_") == std::wstring::npos) {
                continue;
            }
            if (!std::filesystem::is_regular_file(entry.path() / required_rel_file, ec)) continue;
            PackageMatch m;
            m.install_path = entry.path();
            if (parse_version_from_dir_name(name, m.version)) {
                m.version_string = format_version(m.version);
            } else {
                m.version_string = "unknown";
            }
            matches.push_back(std::move(m));
        }
    }

    std::sort(matches.begin(), matches.end(), [](const PackageMatch& a, const PackageMatch& b) {
        return a.version > b.version;
    });
    return matches;
}

std::filesystem::path get_env_path(const wchar_t* name) {
    wchar_t buf[MAX_PATH * 4]{};
    DWORD n = GetEnvironmentVariableW(name, buf, static_cast<DWORD>(std::size(buf)));
    if (n > 0 && n < std::size(buf)) {
        return std::filesystem::path(buf);
    }
    return {};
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

}  // namespace

WinMlQnnRuntime& WinMlQnnRuntime::instance() {
    static WinMlQnnRuntime inst;
    return inst;
}

WinMlQnnDiscovery WinMlQnnRuntime::discover_packages() {
    WinMlQnnDiscovery result;
    std::error_code ec;

    // 1. Optional explicit overrides via environment variables.
    if (auto env_ort = get_env_path(L"NPU_PLAY_ORT_DLL");
        !env_ort.empty() && std::filesystem::is_regular_file(env_ort, ec)) {
        result.ort_dll_path = env_ort;
        result.ort_package_version = "env-override";
    }
    if (auto env_qnn = get_env_path(L"NPU_PLAY_QNN_DLL");
        !env_qnn.empty() && std::filesystem::is_regular_file(env_qnn, ec)) {
        result.qnn_ep_dll_path = env_qnn;
        result.qnn_package_version = "env-override";
    }

    // 2. Discover Windows App Runtime 2.x ARM64 onnxruntime.dll.
    if (result.ort_dll_path.empty()) {
        auto ort_pkgs = find_arm64_packages_by_family(
            L"Microsoft.WindowsAppRuntime.2_8wekyb3d8bbwe", L"onnxruntime.dll");
        if (!ort_pkgs.empty()) {
            result.ort_dll_path = ort_pkgs.front().install_path / L"onnxruntime.dll";
            result.ort_package_version = ort_pkgs.front().version_string;
        }
    }

    // 3. Discover Windows ML Qualcomm QNN Execution Provider ARM64 package.
    if (result.qnn_ep_dll_path.empty()) {
        auto qnn_pkgs = find_arm64_packages_by_family(
            L"Microsoft.WinML.Qualcomm.QNN.EP.2_8wekyb3d8bbwe",
            L"ExecutionProvider\\onnxruntime_providers_qnn.dll");
        if (!qnn_pkgs.empty()) {
            result.qnn_ep_dll_path =
                qnn_pkgs.front().install_path / L"ExecutionProvider" / L"onnxruntime_providers_qnn.dll";
            result.qnn_package_version = qnn_pkgs.front().version_string;
        }
    }

    return result;
}

void WinMlQnnRuntime::check_status(OrtStatus* status, const char* context) const {
    if (!status) return;
    std::string msg = api_ ? api_->GetErrorMessage(status) : "unknown ORT error";
    OrtErrorCode code = api_ ? api_->GetErrorCode(status) : ORT_FAIL;
    if (api_) api_->ReleaseStatus(status);
    std::ostringstream oss;
    oss << context << " failed (ORT code " << static_cast<int>(code) << "): " << msg;
    throw std::runtime_error(oss.str());
}

void WinMlQnnRuntime::initialize(bool verbose) {
    (void)verbose;
    if (initialized_) return;

    discovery_ = discover_packages();
    if (discovery_.ort_dll_path.empty()) {
        throw std::runtime_error(
            "Could not locate ARM64 onnxruntime.dll from Microsoft.WindowsAppRuntime.2. "
            "Install Windows App Runtime 2.x or set NPU_PLAY_ORT_DLL.");
    }
    if (discovery_.qnn_ep_dll_path.empty()) {
        throw std::runtime_error(
            "Could not locate ARM64 onnxruntime_providers_qnn.dll from "
            "Microsoft.WinML.Qualcomm.QNN.EP.2. Ensure Windows ML QNN provider is installed "
            "or set NPU_PLAY_QNN_DLL.");
    }

    // Ensure QNN's companion DLLs (QnnHtp.dll, QnnHtpPrepare.dll, QnnHtpV73Stub.dll) are discoverable.
    auto qnn_dir = discovery_.qnn_ep_dll_path.parent_path();
    SetDefaultDllDirectories(LOAD_LIBRARY_SEARCH_DEFAULT_DIRS | LOAD_LIBRARY_SEARCH_USER_DIRS);
    qnn_dir_cookie_ = AddDllDirectory(qnn_dir.c_str());

    ort_module_ = LoadLibraryExW(discovery_.ort_dll_path.c_str(), nullptr,
                                 LOAD_WITH_ALTERED_SEARCH_PATH);
    if (!ort_module_) {
        DWORD err = GetLastError();
        throw std::runtime_error("LoadLibraryExW failed for " +
                                 wide_to_utf8(discovery_.ort_dll_path.wstring()) +
                                 " (Win32 error " + std::to_string(err) + ")");
    }

    using OrtGetApiBaseFn = const OrtApiBase*(ORT_API_CALL*)();
    auto get_api_base =
        reinterpret_cast<OrtGetApiBaseFn>(GetProcAddress(ort_module_, "OrtGetApiBase"));
    if (!get_api_base) {
        throw std::runtime_error("onnxruntime.dll is missing OrtGetApiBase export.");
    }

    api_base_ = get_api_base();
    if (!api_base_) {
        throw std::runtime_error("OrtGetApiBase() returned null.");
    }
    ort_version_ = api_base_->GetVersionString() ? api_base_->GetVersionString() : "unknown";

    // Request ORT API v22 (introduced RegisterExecutionProviderLibrary, GetEpDevices,
    // SessionOptionsAppendExecutionProvider_V2, HardwareDevice_Type, EpDevice_EpName).
    // Strictly append-only ABI: works identically on ORT 1.22 through 1.32+.
    constexpr uint32_t kRequiredApiVersion = 22;
    api_ = api_base_->GetApi(kRequiredApiVersion);
    if (!api_) {
        throw std::runtime_error("onnxruntime.dll (" + ort_version_ +
                                 ") does not support ORT API v22 required for plugin EP devices.");
    }

    OrtLoggingLevel log_level = ORT_LOGGING_LEVEL_ERROR;
    check_status(api_->CreateEnv(log_level, "npu-play", &env_), "OrtApi::CreateEnv");
    if (api_->DisableTelemetryEvents) {
        OrtStatus* st = api_->DisableTelemetryEvents(env_);
        if (st) api_->ReleaseStatus(st);
    }

    // Register QNN Execution Provider library dynamically into our ORT environment.
    check_status(api_->RegisterExecutionProviderLibrary(
                     env_, "QNNExecutionProvider", discovery_.qnn_ep_dll_path.c_str()),
                 "OrtApi::RegisterExecutionProviderLibrary(QNNExecutionProvider)");

    const OrtEpDevice* const* ep_devices = nullptr;
    size_t num_devices = 0;
    check_status(api_->GetEpDevices(env_, &ep_devices, &num_devices), "OrtApi::GetEpDevices");

    npu_device_ = nullptr;
    for (size_t i = 0; i < num_devices; ++i) {
        const OrtEpDevice* ep = ep_devices[i];
        const char* name = api_->EpDevice_EpName(ep);
        const OrtHardwareDevice* hw = api_->EpDevice_Device(ep);
        if (name && hw && std::strcmp(name, "QNNExecutionProvider") == 0 &&
            api_->HardwareDevice_Type(hw) == OrtHardwareDeviceType_NPU) {
            npu_device_ = ep;
            break;
        }
    }

    if (!npu_device_) {
        throw std::runtime_error(
            "QNNExecutionProvider registered, but no OrtHardwareDeviceType_NPU device was "
            "enumerated. Update the Qualcomm Hexagon NPU driver via Windows Update.");
    }

    initialized_ = true;
}

std::vector<EpDeviceInfo> WinMlQnnRuntime::list_ep_devices() const {
    std::vector<EpDeviceInfo> out;
    if (!api_ || !env_) return out;
    const OrtEpDevice* const* ep_devices = nullptr;
    size_t num_devices = 0;
    OrtStatus* st = api_->GetEpDevices(env_, &ep_devices, &num_devices);
    if (st) {
        api_->ReleaseStatus(st);
        return out;
    }
    for (size_t i = 0; i < num_devices; ++i) {
        const OrtEpDevice* ep = ep_devices[i];
        const OrtHardwareDevice* hw = api_->EpDevice_Device(ep);
        EpDeviceInfo info;
        info.ep_name = api_->EpDevice_EpName(ep) ? api_->EpDevice_EpName(ep) : "";
        info.ep_vendor = api_->EpDevice_EpVendor(ep) ? api_->EpDevice_EpVendor(ep) : "";
        if (hw) {
            info.device_type = api_->HardwareDevice_Type(hw);
            info.vendor_id = api_->HardwareDevice_VendorId(hw);
            info.device_id = api_->HardwareDevice_DeviceId(hw);
        }
        out.push_back(std::move(info));
    }
    return out;
}

WinMlQnnRuntime::~WinMlQnnRuntime() {
    // Intentionally keep OrtEnv and registered QNN plugin EP alive until OS process termination
    // (matches npu-sr qnn.py). Calling ReleaseEnv during CRT static teardown can deadlock with
    // Qualcomm HTP/MCDM background worker threads under Windows loader lock.
    if (qnn_dir_cookie_) {
        RemoveDllDirectory(qnn_dir_cookie_);
        qnn_dir_cookie_ = nullptr;
    }
}

}  // namespace npu_play
