"""Offline ONNX NHWC uint8-IO graph specializer for npu-play.

NOTE: Never executed in the real-time frame loop! Used only for offline model
preparation, verification, or optional on-demand cache population.
Matches the exact proven Hexagon HTP v73 specialization from npu-sr:
  - Full-range uint8 [0..255] NHWC input [1, H, W, 3] -> DequantizeLinear(1/255, 0)
  - Strips redundant AIMET QAT entry QuantizeLinear -> DequantizeLinear
  - Transpose NHWC->NCHW -> core SR graph -> (Clip) -> Transpose NCHW->NHWC
  - QuantizeLinear(1/255, 0) -> uint8 NHWC output [1, scale*H, scale*W, 3]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import uuid
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def detect_model_contract(model: onnx.ModelProto) -> tuple[int, bool]:
    """Detect spatial scale factor (2 or 4) and whether the graph is QAT INT8."""
    in_dims = [d.dim_value for d in model.graph.input[0].type.tensor_type.shape.dim]
    out_dims = [d.dim_value for d in model.graph.output[0].type.tensor_type.shape.dim]
    if len(in_dims) != 4 or len(out_dims) != 4 or in_dims[2] <= 0 or out_dims[2] <= 0:
        raise ValueError(f"Expected static 4D NCHW shapes, got {in_dims} -> {out_dims}")
    scale = out_dims[2] // in_dims[2]
    if scale not in (2, 4) or out_dims[3] != in_dims[3] * scale:
        raise ValueError(f"Unsupported spatial scale: {in_dims} -> {out_dims}")
    quantized = any(n.op_type == "QuantizeLinear" for n in model.graph.node)
    return scale, quantized


def specialize_nhwc_uint8(
    source_onnx: Path,
    out_onnx: Path,
    width: int,
    height: int,
    *,
    force: bool = False,
) -> dict:
    """Specialize a static NCHW float32 RGB SR model to static NHWC uint8 [1,H,W,3]."""
    if out_onnx.is_file() and not force:
        return {"path": str(out_onnx), "cached": True}

    base = onnx.load(str(source_onnx))
    scale, quantized = detect_model_contract(base)
    orig_in = base.graph.input[0].name
    orig_out = base.graph.output[0].name
    inner_in = "__npuplay_inner_in_nchw"
    inner_out = "__npuplay_inner_out_nchw"

    # Strip redundant entry Q->DQ on AIMET QAT INT8 models (same proven trick as npu-sr).
    skip_nodes = 0
    replaced_in_name = orig_in
    if (
        quantized
        and len(base.graph.node) >= 2
        and base.graph.node[0].op_type == "QuantizeLinear"
        and base.graph.node[1].op_type == "DequantizeLinear"
        and base.graph.node[0].input[0] == orig_in
        and base.graph.node[1].input[0] == base.graph.node[0].output[0]
    ):
        skip_nodes = 2
        replaced_in_name = base.graph.node[1].output[0]

    core_nodes = []
    for node in base.graph.node[skip_nodes:]:
        cloned = onnx.NodeProto()
        cloned.CopyFrom(node)
        for i, name in enumerate(cloned.input):
            if name == replaced_in_name:
                cloned.input[i] = inner_in
        for i, name in enumerate(cloned.output):
            if name == orig_out:
                cloned.output[i] = inner_out
        core_nodes.append(cloned)

    initializers = list(base.graph.initializer)
    initializers.extend(
        [
            numpy_helper.from_array(np.array(1.0 / 255.0, np.float32), "__npuplay_io_scale"),
            numpy_helper.from_array(np.array(0, np.uint8), "__npuplay_io_zp"),
            numpy_helper.from_array(np.array(0.0, np.float32), "__npuplay_clip_min"),
            numpy_helper.from_array(np.array(1.0, np.float32), "__npuplay_clip_max"),
        ]
    )

    pre_nodes = [
        helper.make_node(
            "DequantizeLinear",
            [orig_in, "__npuplay_io_scale", "__npuplay_io_zp"],
            ["__npuplay_in_dq"],
        ),
        helper.make_node("Transpose", ["__npuplay_in_dq"], [inner_in], perm=[0, 3, 1, 2]),
    ]

    if quantized:
        post_nodes = [
            helper.make_node("Transpose", [inner_out], ["__npuplay_out_nhwc"], perm=[0, 2, 3, 1]),
            helper.make_node(
                "QuantizeLinear",
                ["__npuplay_out_nhwc", "__npuplay_io_scale", "__npuplay_io_zp"],
                [orig_out],
            ),
        ]
    else:
        post_nodes = [
            helper.make_node(
                "Clip",
                [inner_out, "__npuplay_clip_min", "__npuplay_clip_max"],
                ["__npuplay_out_clamped"],
            ),
            helper.make_node(
                "Transpose",
                ["__npuplay_out_clamped"],
                ["__npuplay_out_nhwc"],
                perm=[0, 2, 3, 1],
            ),
            helper.make_node(
                "QuantizeLinear",
                ["__npuplay_out_nhwc", "__npuplay_io_scale", "__npuplay_io_zp"],
                [orig_out],
            ),
        ]

    in_shape = [1, height, width, 3]
    out_shape = [1, height * scale, width * scale, 3]
    graph = helper.make_graph(
        [*pre_nodes, *core_nodes, *post_nodes],
        f"{source_onnx.stem}_nhwc_{width}x{height}",
        [helper.make_tensor_value_info(orig_in, TensorProto.UINT8, in_shape)],
        [helper.make_tensor_value_info(orig_out, TensorProto.UINT8, out_shape)],
        initializers,
    )
    opset = max([13] + [imp.version for imp in base.opset_import if imp.domain == ""])
    model = helper.make_model(
        graph,
        opset_imports=[helper.make_opsetid("", opset)],
        producer_name="npu-play",
    )
    model.ir_version = max(8, base.ir_version)
    onnx.checker.check_model(model)

    out_onnx.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_onnx.with_name(f".{out_onnx.stem}.{uuid.uuid4().hex}.tmp.onnx")
    try:
        onnx.save(model, str(tmp))
        os.replace(tmp, out_onnx)
    finally:
        tmp.unlink(missing_ok=True)

    return {
        "path": str(out_onnx),
        "cached": False,
        "scale": scale,
        "quantized": quantized,
        "input_shape": in_shape,
        "output_shape": out_shape,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Offline NHWC uint8-IO ONNX graph specializer")
    parser.add_argument("source", type=Path, help="Source static NCHW float32 ONNX model")
    parser.add_argument("output", type=Path, help="Output NHWC uint8-IO ONNX model path")
    parser.add_argument("--width", type=int, required=True)
    parser.add_argument("--height", type=int, required=True)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    info = specialize_nhwc_uint8(args.source, args.output, args.width, args.height, force=args.force)
    print(json.dumps(info))
    return 0


if __name__ == "__main__":
    sys.exit(main())
