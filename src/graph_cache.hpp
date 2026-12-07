#pragma once

#include <cstdint>
#include <filesystem>
#include <string>

namespace npu_play {

struct OnnxModelContract {
    std::string input_name;
    std::string output_name;
    int64_t orig_in_h = 0;
    int64_t orig_in_w = 0;
    int64_t orig_out_h = 0;
    int64_t orig_out_w = 0;
    int scale = 2;
    bool quantized = false;
    bool already_nhwc_uint8 = false;
};

struct SpecializedGraphInfo {
    std::filesystem::path onnx_path;
    std::string source_sha256;
    std::string derived_key;
    int input_width = 0;
    int input_height = 0;
    int output_width = 0;
    int output_height = 0;
    int scale = 2;
    bool quantized = false;
    bool cache_hit = false;
};

// Hardware-accelerated SHA-256 via Windows CNG (bcrypt.dll).
std::string sha256_bytes(const uint8_t* data, size_t size);
std::string sha256_string(const std::string& text);
std::string sha256_file(const std::filesystem::path& path);

// Inspects an ONNX model's static input/output contract without external dependencies.
OnnxModelContract inspect_onnx_contract(const std::filesystem::path& source_onnx);

// Pure native C++20 NHWC uint8-IO ONNX graph specializer & atomic disk cache.
// Zero Python runtime dependency; strips redundant AIMET Q->DQ entry nodes and
// wraps the graph in full-range uint8 [0..255] NHWC boundary ops for QNN HTP v73.
SpecializedGraphInfo specialize_or_load_nhwc_uint8(const std::filesystem::path& source_onnx,
                                                   int target_width,
                                                   int target_height,
                                                   const std::filesystem::path& cache_dir);

}  // namespace npu_play
