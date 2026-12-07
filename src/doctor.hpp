#pragma once

#include "config.hpp"

namespace npu_play {

// Runs full hardware, WinML/QNN, shader, model, and strict Hexagon NPU proof diagnostics.
// Returns 0 if ready for strict NPU gaming upscaling, non-zero otherwise.
int run_doctor(const AppConfig& cfg, bool verbose);

}  // namespace npu_play
