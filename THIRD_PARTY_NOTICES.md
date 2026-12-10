# Third-Party Notices

`npu-play` itself is licensed under the MIT License (see `LICENSE`).
The repository headers and optional prebuilt release model bundles incorporate or rely on the following third-party components:

## 1. ONNX Runtime C API Headers (`third_party/onnxruntime/`)
- **Project:** Microsoft ONNX Runtime (`https://github.com/microsoft/onnxruntime`)
- **License:** MIT License
- **Copyright:** Copyright (c) Microsoft Corporation. All rights reserved.

## 2. QuickSRNet-Small & QuickSRNet-Medium INT8 QAT Models (bundled in release zips)
- **Files:** `models/quicksrnet-small-rgb-x2-int8.onnx`, `models/quicksrnet-medium-rgb-x2-int8.onnx`
- **Source:** Qualcomm Innovation Center AIMET Model Zoo (`https://github.com/quic/aimet-model-zoo`)
- **License:** BSD-3-Clause License
- **Copyright:** Copyright (c) Qualcomm Innovation Center, Inc.

## 3. Real-ESRGAN AnimeVideo v3 Compact Model (bundled in release zips)
- **File:** `models/realesr-animevideov3-x4.onnx`
- **Source:** Real-ESRGAN (`https://github.com/xinntao/Real-ESRGAN`)
- **License:** BSD-3-Clause License
- **Copyright:** Copyright (c) 2021, Xintao Wang. All rights reserved.

## 4. Shader Algorithm References (`shaders/upscaler_present.hlsl`)
- **AMD FidelityFX RCAS:** Inspired by AMD FidelityFX Super Resolution 1.0 RCAS (MIT License, Copyright (c) Advanced Micro Devices, Inc.).
- **Qualcomm Snapdragon Game Super Resolution (SGSR v1):** Inspired by Qualcomm SGSR v1 12-tap edge-directed spatial upscaling (BSD-3-Clause License, Copyright (c) Qualcomm Technologies, Inc.).
