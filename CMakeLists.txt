cmake_minimum_required(VERSION 3.24)
project(npu_play LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(MSVC)
    # Link CRT statically in Release so prebuilt ARM64 binaries run cleanly without VC++ Redist
    set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")
    add_compile_options(/W4 /EHsc /permissive- /utf-8 /Zc:__cplusplus)
    add_compile_options("$<$<CONFIG:Release>:/O2;/Oi;/Gy>")
    add_link_options("$<$<CONFIG:Release>:/OPT:REF;/OPT:ICF>")
    add_compile_definitions(NOMINMAX WIN32_LEAN_AND_MEAN UNICODE _UNICODE _CRT_SECURE_NO_WARNINGS)
endif()

set(NPU_PLAY_CORE_SOURCES
    src/config.cpp
    src/hdr_display.cpp
    src/winml_qnn.cpp
    src/graph_cache.cpp
    src/npu_runner.cpp
    src/telemetry_pdh.cpp
    src/capture_wgc.cpp
    src/d3d_pipeline.cpp
    src/overlay_window.cpp
    src/input_mapper.cpp
    src/hud_d2d.cpp
    src/tray_icon.cpp
    src/bench_harness.cpp
    src/doctor.cpp
)

add_library(npu_play_core STATIC ${NPU_PLAY_CORE_SOURCES})
target_include_directories(npu_play_core PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/src
    ${CMAKE_CURRENT_SOURCE_DIR}/third_party/onnxruntime
)
target_link_libraries(npu_play_core PUBLIC
    d3d11
    dxgi
    d3dcompiler
    d2d1
    dwrite
    dwmapi
    pdh
    bcrypt
    psapi
    powrprof
    windowsapp
    user32
    gdi32
    ole32
    shlwapi
    shell32
    windowscodecs
    winmm
)

add_executable(npu-play src/main.cpp)
target_link_libraries(npu-play PRIVATE npu_play_core)

# Copy shaders and default config beside executable for out-of-the-box execution
add_custom_command(TARGET npu-play POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_directory
        ${CMAKE_CURRENT_SOURCE_DIR}/shaders
        $<TARGET_FILE_DIR:npu-play>/shaders
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
        ${CMAKE_CURRENT_SOURCE_DIR}/config.toml
        $<TARGET_FILE_DIR:npu-play>/config.toml
)

enable_testing()
add_executable(npu_play_tests tests/unit_tests.cpp)
target_link_libraries(npu_play_tests PRIVATE npu_play_core)
add_custom_command(TARGET npu_play_tests POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_directory
        ${CMAKE_CURRENT_SOURCE_DIR}/shaders
        $<TARGET_FILE_DIR:npu_play_tests>/shaders
)
add_test(NAME npu_play_tests COMMAND npu_play_tests)
