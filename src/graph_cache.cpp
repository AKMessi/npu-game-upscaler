#include "graph_cache.hpp"

#include <windows.h>
#include <bcrypt.h>

#include <array>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <random>
#include <sstream>
#include <stdexcept>
#include <vector>

namespace npu_play {

namespace {

// Minimal spec-compliant Protobuf wire reader/writer tailored for ONNX ModelProto/GraphProto.
struct Span {
    const uint8_t* data = nullptr;
    size_t size = 0;
};

bool read_varint(const uint8_t* data, size_t size, size_t& pos, uint64_t& out) {
    out = 0;
    int shift = 0;
    while (pos < size && shift < 64) {
        uint8_t b = data[pos++];
        out |= static_cast<uint64_t>(b & 0x7Fu) << shift;
        if ((b & 0x80u) == 0) return true;
        shift += 7;
    }
    return false;
}

bool skip_field(const uint8_t* data, size_t size, size_t& pos, uint32_t wire_type, Span& raw_payload) {
    size_t start = pos;
    switch (wire_type) {
        case 0: {
            uint64_t dummy = 0;
            if (!read_varint(data, size, pos, dummy)) return false;
            raw_payload = {data + start, pos - start};
            return true;
        }
        case 1: {
            if (pos + 8 > size) return false;
            pos += 8;
            raw_payload = {data + start, 8};
            return true;
        }
        case 2: {
            uint64_t len = 0;
            if (!read_varint(data, size, pos, len)) return false;
            if (pos + len > size) return false;
            raw_payload = {data + pos, static_cast<size_t>(len)};
            pos += static_cast<size_t>(len);
            return true;
        }
        case 5: {
            if (pos + 4 > size) return false;
            pos += 4;
            raw_payload = {data + start, 4};
            return true;
        }
        default:
            return false;
    }
}

void write_varint(std::vector<uint8_t>& dst, uint64_t v) {
    while (v >= 0x80u) {
        dst.push_back(static_cast<uint8_t>((v & 0x7Fu) | 0x80u));
        v >>= 7;
    }
    dst.push_back(static_cast<uint8_t>(v));
}

void write_tag(std::vector<uint8_t>& dst, uint32_t field_num, uint32_t wire_type) {
    write_varint(dst, (static_cast<uint64_t>(field_num) << 3) | wire_type);
}

void write_bytes_field(std::vector<uint8_t>& dst, uint32_t field_num, const uint8_t* data, size_t size) {
    write_tag(dst, field_num, 2);
    write_varint(dst, size);
    dst.insert(dst.end(), data, data + size);
}

void write_string_field(std::vector<uint8_t>& dst, uint32_t field_num, const std::string& s) {
    write_bytes_field(dst, field_num, reinterpret_cast<const uint8_t*>(s.data()), s.size());
}

void write_varint_field(std::vector<uint8_t>& dst, uint32_t field_num, uint64_t v) {
    write_tag(dst, field_num, 0);
    write_varint(dst, v);
}

struct ParsedValueInfo {
    std::string name;
    int32_t elem_type = 0;
    std::vector<int64_t> dims;
};

ParsedValueInfo parse_value_info(Span sp) {
    ParsedValueInfo vi;
    size_t pos = 0;
    while (pos < sp.size) {
        uint64_t tag = 0;
        if (!read_varint(sp.data, sp.size, pos, tag)) break;
        uint32_t fnum = static_cast<uint32_t>(tag >> 3);
        uint32_t wt = static_cast<uint32_t>(tag & 7u);
        Span payload{};
        if (!skip_field(sp.data, sp.size, pos, wt, payload)) break;
        if (fnum == 1 && wt == 2) {
            vi.name.assign(reinterpret_cast<const char*>(payload.data), payload.size);
        } else if (fnum == 2 && wt == 2) {
            // TypeProto -> field 1: Tensor tensor_type
            size_t tpos = 0;
            while (tpos < payload.size) {
                uint64_t ttag = 0;
                if (!read_varint(payload.data, payload.size, tpos, ttag)) break;
                uint32_t tf = static_cast<uint32_t>(ttag >> 3);
                uint32_t twt = static_cast<uint32_t>(ttag & 7u);
                Span tp{};
                if (!skip_field(payload.data, payload.size, tpos, twt, tp)) break;
                if (tf == 1 && twt == 2) {
                    // TypeProto.Tensor -> field 1 elem_type, field 2 shape
                    size_t cpos = 0;
                    while (cpos < tp.size) {
                        uint64_t ctag = 0;
                        if (!read_varint(tp.data, tp.size, cpos, ctag)) break;
                        uint32_t cf = static_cast<uint32_t>(ctag >> 3);
                        uint32_t cwt = static_cast<uint32_t>(ctag & 7u);
                        Span cp{};
                        if (cf == 1 && cwt == 0) {
                            uint64_t et = 0;
                            if (!read_varint(tp.data, tp.size, cpos, et)) break;
                            vi.elem_type = static_cast<int32_t>(et);
                        } else if (cf == 2 && cwt == 2) {
                            if (!skip_field(tp.data, tp.size, cpos, cwt, cp)) break;
                            // TensorShapeProto -> repeated field 1 Dimension
                            size_t spos = 0;
                            while (spos < cp.size) {
                                uint64_t stag = 0;
                                if (!read_varint(cp.data, cp.size, spos, stag)) break;
                                uint32_t sf = static_cast<uint32_t>(stag >> 3);
                                uint32_t swt = static_cast<uint32_t>(stag & 7u);
                                Span sp_dim{};
                                if (!skip_field(cp.data, cp.size, spos, swt, sp_dim)) break;
                                if (sf == 1 && swt == 2) {
                                    int64_t dval = -1;
                                    size_t dpos = 0;
                                    while (dpos < sp_dim.size) {
                                        uint64_t dtag = 0;
                                        if (!read_varint(sp_dim.data, sp_dim.size, dpos, dtag)) break;
                                        uint32_t df = static_cast<uint32_t>(dtag >> 3);
                                        uint32_t dwt = static_cast<uint32_t>(dtag & 7u);
                                        if (df == 1 && dwt == 0) {
                                            uint64_t v = 0;
                                            if (!read_varint(sp_dim.data, sp_dim.size, dpos, v)) break;
                                            dval = static_cast<int64_t>(v);
                                        } else {
                                            Span dummy{};
                                            if (!skip_field(sp_dim.data, sp_dim.size, dpos, dwt, dummy)) break;
                                        }
                                    }
                                    vi.dims.push_back(dval);
                                }
                            }
                        } else {
                            if (!skip_field(tp.data, tp.size, cpos, cwt, cp)) break;
                        }
                    }
                }
            }
        }
    }
    return vi;
}

struct ParsedNode {
    std::vector<std::string> inputs;
    std::vector<std::string> outputs;
    std::string op_type;
    Span raw;
};

ParsedNode parse_node(Span sp) {
    ParsedNode n;
    n.raw = sp;
    size_t pos = 0;
    while (pos < sp.size) {
        uint64_t tag = 0;
        if (!read_varint(sp.data, sp.size, pos, tag)) break;
        uint32_t fnum = static_cast<uint32_t>(tag >> 3);
        uint32_t wt = static_cast<uint32_t>(tag & 7u);
        Span payload{};
        if (!skip_field(sp.data, sp.size, pos, wt, payload)) break;
        if (fnum == 1 && wt == 2) {
            n.inputs.emplace_back(reinterpret_cast<const char*>(payload.data), payload.size);
        } else if (fnum == 2 && wt == 2) {
            n.outputs.emplace_back(reinterpret_cast<const char*>(payload.data), payload.size);
        } else if (fnum == 4 && wt == 2) {
            n.op_type.assign(reinterpret_cast<const char*>(payload.data), payload.size);
        }
    }
    return n;
}

std::vector<uint8_t> rewrite_node_io(Span raw_node,
                                     const std::string& old_in,
                                     const std::string& new_in,
                                     const std::string& old_out,
                                     const std::string& new_out) {
    std::vector<uint8_t> out;
    out.reserve(raw_node.size + 64);
    size_t pos = 0;
    while (pos < raw_node.size) {
        size_t field_start = pos;
        uint64_t tag = 0;
        if (!read_varint(raw_node.data, raw_node.size, pos, tag)) break;
        uint32_t fnum = static_cast<uint32_t>(tag >> 3);
        uint32_t wt = static_cast<uint32_t>(tag & 7u);
        Span payload{};
        if (!skip_field(raw_node.data, raw_node.size, pos, wt, payload)) break;

        if (fnum == 1 && wt == 2) {
            std::string s(reinterpret_cast<const char*>(payload.data), payload.size);
            write_string_field(out, 1, (s == old_in) ? new_in : s);
        } else if (fnum == 2 && wt == 2) {
            std::string s(reinterpret_cast<const char*>(payload.data), payload.size);
            write_string_field(out, 2, (s == old_out) ? new_out : s);
        } else {
            out.insert(out.end(), raw_node.data + field_start, raw_node.data + pos);
        }
    }
    return out;
}

std::vector<uint8_t> make_value_info(const std::string& name,
                                     int32_t elem_type,
                                     const std::vector<int64_t>& dims) {
    std::vector<uint8_t> shape;
    for (int64_t d : dims) {
        std::vector<uint8_t> dim;
        write_varint_field(dim, 1, static_cast<uint64_t>(d));
        write_bytes_field(shape, 1, dim.data(), dim.size());
    }
    std::vector<uint8_t> tensor_type;
    write_varint_field(tensor_type, 1, static_cast<uint64_t>(elem_type));
    write_bytes_field(tensor_type, 2, shape.data(), shape.size());

    std::vector<uint8_t> type_proto;
    write_bytes_field(type_proto, 1, tensor_type.data(), tensor_type.size());

    std::vector<uint8_t> vi;
    write_string_field(vi, 1, name);
    write_bytes_field(vi, 2, type_proto.data(), type_proto.size());
    return vi;
}

std::vector<uint8_t> make_scalar_float_tensor(const std::string& name, float value) {
    std::vector<uint8_t> t;
    write_varint_field(t, 2, 1);  // TensorProto::FLOAT
    write_string_field(t, 8, name);
    uint8_t raw[4];
    std::memcpy(raw, &value, 4);
    write_bytes_field(t, 9, raw, 4);
    return t;
}

std::vector<uint8_t> make_scalar_uint8_tensor(const std::string& name, uint8_t value) {
    std::vector<uint8_t> t;
    write_varint_field(t, 2, 2);  // TensorProto::UINT8
    write_string_field(t, 8, name);
    write_bytes_field(t, 9, &value, 1);
    return t;
}

std::vector<uint8_t> make_ints_attribute(const std::string& name, const std::vector<int64_t>& vals) {
    std::vector<uint8_t> a;
    write_string_field(a, 1, name);
    // Field 8 in ONNX AttributeProto is `repeated int64 ints` (field 7 is `floats`).
    for (int64_t v : vals) {
        write_varint_field(a, 8, static_cast<uint64_t>(v));
    }
    write_varint_field(a, 20, 7);  // AttributeProto::INTS
    return a;
}

std::vector<uint8_t> make_simple_node(const std::string& op_type,
                                      const std::vector<std::string>& inputs,
                                      const std::vector<std::string>& outputs,
                                      const std::string& node_name,
                                      const std::vector<std::vector<uint8_t>>& attrs = {}) {
    std::vector<uint8_t> n;
    for (const auto& in : inputs) write_string_field(n, 1, in);
    for (const auto& out : outputs) write_string_field(n, 2, out);
    if (!node_name.empty()) write_string_field(n, 3, node_name);
    write_string_field(n, 4, op_type);
    for (const auto& a : attrs) write_bytes_field(n, 5, a.data(), a.size());
    return n;
}

std::vector<uint8_t> read_file_bytes(const std::filesystem::path& path) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs.is_open()) {
        throw std::runtime_error("Cannot open ONNX file: " + path.string());
    }
    auto sz = ifs.tellg();
    if (sz <= 0) throw std::runtime_error("Empty ONNX file: " + path.string());
    std::vector<uint8_t> data(static_cast<size_t>(sz));
    ifs.seekg(0, std::ios::beg);
    if (!ifs.read(reinterpret_cast<char*>(data.data()), sz)) {
        throw std::runtime_error("Failed reading ONNX file: " + path.string());
    }
    return data;
}

struct ParsedModel {
    uint64_t ir_version = 8;
    Span graph_raw{};
    std::vector<Span> opset_imports;
    std::vector<Span> metadata_props;
};

ParsedModel parse_model(const std::vector<uint8_t>& buf) {
    ParsedModel m;
    size_t pos = 0;
    while (pos < buf.size()) {
        uint64_t tag = 0;
        if (!read_varint(buf.data(), buf.size(), pos, tag)) break;
        uint32_t fnum = static_cast<uint32_t>(tag >> 3);
        uint32_t wt = static_cast<uint32_t>(tag & 7u);
        if (fnum == 1 && wt == 0) {
            uint64_t v = 0;
            if (!read_varint(buf.data(), buf.size(), pos, v)) break;
            m.ir_version = v;
            continue;
        }
        Span payload{};
        if (!skip_field(buf.data(), buf.size(), pos, wt, payload)) break;
        if (fnum == 7 && wt == 2) m.graph_raw = payload;
        else if (fnum == 8 && wt == 2) m.opset_imports.push_back(payload);
        else if (fnum == 14 && wt == 2) m.metadata_props.push_back(payload);
    }
    if (!m.graph_raw.data || m.graph_raw.size == 0) {
        throw std::runtime_error("Invalid ONNX ModelProto: missing GraphProto");
    }
    return m;
}

struct ParsedGraph {
    std::vector<ParsedNode> nodes;
    std::string name;
    std::vector<Span> initializers;
    std::vector<ParsedValueInfo> inputs;
    std::vector<ParsedValueInfo> outputs;
};

ParsedGraph parse_graph(Span sp) {
    ParsedGraph g;
    size_t pos = 0;
    while (pos < sp.size) {
        uint64_t tag = 0;
        if (!read_varint(sp.data, sp.size, pos, tag)) break;
        uint32_t fnum = static_cast<uint32_t>(tag >> 3);
        uint32_t wt = static_cast<uint32_t>(tag & 7u);
        Span payload{};
        if (!skip_field(sp.data, sp.size, pos, wt, payload)) break;
        if (fnum == 1 && wt == 2) g.nodes.push_back(parse_node(payload));
        else if (fnum == 2 && wt == 2) g.name.assign(reinterpret_cast<const char*>(payload.data), payload.size);
        else if (fnum == 5 && wt == 2) g.initializers.push_back(payload);
        else if (fnum == 11 && wt == 2) g.inputs.push_back(parse_value_info(payload));
        else if (fnum == 12 && wt == 2) g.outputs.push_back(parse_value_info(payload));
    }
    return g;
}

std::string random_hex_suffix() {
    std::random_device rd;
    std::ostringstream oss;
    oss << std::hex << rd() << rd();
    return oss.str();
}

}  // namespace

std::string sha256_bytes(const uint8_t* data, size_t size) {
    BCRYPT_ALG_HANDLE alg = nullptr;
    BCRYPT_HASH_HANDLE hash = nullptr;
    if (BCryptOpenAlgorithmProvider(&alg, BCRYPT_SHA256_ALGORITHM, nullptr, 0) != 0) {
        throw std::runtime_error("BCryptOpenAlgorithmProvider(SHA256) failed");
    }
    std::array<uint8_t, 32> digest{};
    NTSTATUS st = BCryptCreateHash(alg, &hash, nullptr, 0, nullptr, 0, 0);
    if (st == 0 && size > 0) {
        st = BCryptHashData(hash, const_cast<PUCHAR>(data), static_cast<ULONG>(size), 0);
    }
    if (st == 0) {
        st = BCryptFinishHash(hash, digest.data(), static_cast<ULONG>(digest.size()), 0);
    }
    if (hash) BCryptDestroyHash(hash);
    BCryptCloseAlgorithmProvider(alg, 0);
    if (st != 0) throw std::runtime_error("BCrypt SHA-256 computation failed");

    std::ostringstream oss;
    oss << std::hex << std::setfill('0');
    for (uint8_t b : digest) oss << std::setw(2) << static_cast<int>(b);
    return oss.str();
}

std::string sha256_string(const std::string& text) {
    return sha256_bytes(reinterpret_cast<const uint8_t*>(text.data()), text.size());
}

std::string sha256_file(const std::filesystem::path& path) {
    auto bytes = read_file_bytes(path);
    return sha256_bytes(bytes.data(), bytes.size());
}

OnnxModelContract inspect_onnx_contract(const std::filesystem::path& source_onnx) {
    auto bytes = read_file_bytes(source_onnx);
    auto model = parse_model(bytes);
    auto graph = parse_graph(model.graph_raw);
    if (graph.inputs.size() != 1 || graph.outputs.size() != 1) {
        throw std::runtime_error("Expected single-input/single-output SR ONNX graph: " +
                                 source_onnx.string());
    }
    const auto& in = graph.inputs[0];
    const auto& out = graph.outputs[0];
    if (in.dims.size() != 4 || out.dims.size() != 4) {
        throw std::runtime_error("Expected 4D tensor contract in ONNX graph: " +
                                 source_onnx.string());
    }

    OnnxModelContract c;
    c.input_name = in.name;
    c.output_name = out.name;
    if (in.elem_type == 2 && out.elem_type == 2 && in.dims[3] == 3 && out.dims[3] == 3) {
        c.already_nhwc_uint8 = true;
        c.orig_in_h = in.dims[1];
        c.orig_in_w = in.dims[2];
        c.orig_out_h = out.dims[1];
        c.orig_out_w = out.dims[2];
    } else if (in.elem_type == 1 && out.elem_type == 1 && in.dims[1] == 3 && out.dims[1] == 3) {
        c.already_nhwc_uint8 = false;
        c.orig_in_h = in.dims[2];
        c.orig_in_w = in.dims[3];
        c.orig_out_h = out.dims[2];
        c.orig_out_w = out.dims[3];
    } else {
        throw std::runtime_error("Unsupported ONNX I/O layout/dtype (expected 3-ch RGB NCHW FP32 "
                                 "or NHWC UINT8): " + source_onnx.string());
    }
    if (c.orig_in_h <= 0 || c.orig_in_w <= 0 || c.orig_out_h <= 0 || c.orig_out_w <= 0) {
        throw std::runtime_error("ONNX model must have positive static spatial dimensions");
    }
    c.scale = static_cast<int>(c.orig_out_h / c.orig_in_h);
    if ((c.scale != 2 && c.scale != 4) || c.orig_out_w != c.orig_in_w * c.scale) {
        throw std::runtime_error("Unsupported SR scale factor (expected 2x or 4x)");
    }
    for (const auto& n : graph.nodes) {
        if (n.op_type == "QuantizeLinear") {
            c.quantized = true;
            break;
        }
    }
    return c;
}

SpecializedGraphInfo specialize_or_load_nhwc_uint8(const std::filesystem::path& source_onnx,
                                                   int target_width,
                                                   int target_height,
                                                   const std::filesystem::path& cache_dir) {
    if (target_width <= 0 || target_height <= 0) {
        throw std::runtime_error("Target specialization dimensions must be positive");
    }
    auto bytes = read_file_bytes(source_onnx);
    std::string src_hash = sha256_bytes(bytes.data(), bytes.size());
    auto model = parse_model(bytes);
    auto graph = parse_graph(model.graph_raw);
    auto contract = inspect_onnx_contract(source_onnx);

    SpecializedGraphInfo info;
    info.source_sha256 = src_hash;
    info.input_width = target_width;
    info.input_height = target_height;
    info.scale = contract.scale;
    info.output_width = target_width * contract.scale;
    info.output_height = target_height * contract.scale;
    info.quantized = contract.quantized;

    if (contract.already_nhwc_uint8 && contract.orig_in_w == target_width &&
        contract.orig_in_h == target_height) {
        info.onnx_path = source_onnx;
        info.derived_key = src_hash;
        info.cache_hit = true;
        return info;
    }

    std::ostringstream key_payload;
    key_payload << "npuplay-nhwc-u8-v2:" << src_hash << ":" << target_width << "x" << target_height
                << "x3:scale=" << contract.scale << ":q=" << (contract.quantized ? 1 : 0);
    info.derived_key = sha256_string(key_payload.str());

    auto derived_dir = cache_dir / "derived";
    std::error_code ec;
    std::filesystem::create_directories(derived_dir, ec);
    info.onnx_path = derived_dir / (info.derived_key + ".onnx");
    if (std::filesystem::is_regular_file(info.onnx_path, ec)) {
        info.cache_hit = true;
        return info;
    }

    const std::string orig_in = contract.input_name;
    const std::string orig_out = contract.output_name;
    const std::string inner_in = "__npuplay_inner_in_nchw";
    const std::string inner_out = "__npuplay_inner_out_nchw";

    // Strip redundant AIMET QAT entry Q->DQ (matches npu-sr fast_graph.py).
    size_t skip_nodes = 0;
    std::string replaced_in_name = orig_in;
    if (contract.quantized && graph.nodes.size() >= 2 &&
        graph.nodes[0].op_type == "QuantizeLinear" &&
        graph.nodes[1].op_type == "DequantizeLinear" &&
        !graph.nodes[0].inputs.empty() && graph.nodes[0].inputs[0] == orig_in &&
        !graph.nodes[0].outputs.empty() && !graph.nodes[1].inputs.empty() &&
        graph.nodes[1].inputs[0] == graph.nodes[0].outputs[0] &&
        !graph.nodes[1].outputs.empty()) {
        skip_nodes = 2;
        replaced_in_name = graph.nodes[1].outputs[0];
    }

    std::vector<uint8_t> new_graph;
    new_graph.reserve(model.graph_raw.size + 4096);

    // 1. Pre-nodes: DequantizeLinear(uint8 -> [0,1] fp32) + Transpose(NHWC -> NCHW)
    auto n_in_dq = make_simple_node(
        "DequantizeLinear", {orig_in, "__npuplay_io_scale", "__npuplay_io_zp"},
        {"__npuplay_in_dq"}, "__npuplay_pre_dq");
    auto n_in_tr = make_simple_node(
        "Transpose", {"__npuplay_in_dq"}, {inner_in}, "__npuplay_pre_transpose",
        {make_ints_attribute("perm", {0, 3, 1, 2})});
    write_bytes_field(new_graph, 1, n_in_dq.data(), n_in_dq.size());
    write_bytes_field(new_graph, 1, n_in_tr.data(), n_in_tr.size());

    // 2. Core nodes with input/output endpoints remapped
    for (size_t i = skip_nodes; i < graph.nodes.size(); ++i) {
        auto rewritten =
            rewrite_node_io(graph.nodes[i].raw, replaced_in_name, inner_in, orig_out, inner_out);
        write_bytes_field(new_graph, 1, rewritten.data(), rewritten.size());
    }

    // 3. Post-nodes: (Clip for non-QAT) + Transpose(NCHW -> NHWC) + QuantizeLinear([0,1] -> uint8)
    std::string post_src = inner_out;
    if (!contract.quantized) {
        auto n_clip = make_simple_node(
            "Clip", {inner_out, "__npuplay_clip_min", "__npuplay_clip_max"},
            {"__npuplay_out_clamped"}, "__npuplay_post_clip");
        write_bytes_field(new_graph, 1, n_clip.data(), n_clip.size());
        post_src = "__npuplay_out_clamped";
    }
    auto n_out_tr = make_simple_node(
        "Transpose", {post_src}, {"__npuplay_out_nhwc"}, "__npuplay_post_transpose",
        {make_ints_attribute("perm", {0, 2, 3, 1})});
    auto n_out_q = make_simple_node(
        "QuantizeLinear", {"__npuplay_out_nhwc", "__npuplay_io_scale", "__npuplay_io_zp"},
        {orig_out}, "__npuplay_post_q");
    write_bytes_field(new_graph, 1, n_out_tr.data(), n_out_tr.size());
    write_bytes_field(new_graph, 1, n_out_q.data(), n_out_q.size());

    // 4. Graph name
    std::string gname = (graph.name.empty() ? "sr_graph" : graph.name) + "_nhwc_" +
                        std::to_string(target_width) + "x" + std::to_string(target_height);
    write_string_field(new_graph, 2, gname);

    // 5. Preserve all original initializers verbatim + append our 4 tiny scalar initializers
    for (const auto& init : graph.initializers) {
        write_bytes_field(new_graph, 5, init.data, init.size);
    }
    auto t_scale = make_scalar_float_tensor("__npuplay_io_scale", 1.0f / 255.0f);
    auto t_zp = make_scalar_uint8_tensor("__npuplay_io_zp", 0);
    auto t_cmin = make_scalar_float_tensor("__npuplay_clip_min", 0.0f);
    auto t_cmax = make_scalar_float_tensor("__npuplay_clip_max", 1.0f);
    write_bytes_field(new_graph, 5, t_scale.data(), t_scale.size());
    write_bytes_field(new_graph, 5, t_zp.data(), t_zp.size());
    write_bytes_field(new_graph, 5, t_cmin.data(), t_cmin.size());
    write_bytes_field(new_graph, 5, t_cmax.data(), t_cmax.size());

    // 6. New static NHWC UINT8 input and output ValueInfoProto
    auto vi_in = make_value_info(orig_in, 2 /* UINT8 */, {1, target_height, target_width, 3});
    auto vi_out = make_value_info(orig_out, 2 /* UINT8 */,
                                  {1, info.output_height, info.output_width, 3});
    write_bytes_field(new_graph, 11, vi_in.data(), vi_in.size());
    write_bytes_field(new_graph, 12, vi_out.data(), vi_out.size());

    // 7. Wrap in ModelProto
    std::vector<uint8_t> new_model;
    new_model.reserve(new_graph.size() + 256);
    write_varint_field(new_model, 1, (std::max<uint64_t>)(8, model.ir_version));
    write_string_field(new_model, 2, "npu-play");
    write_bytes_field(new_model, 7, new_graph.data(), new_graph.size());

    // Opset import: ensure default domain "" >= 13
    uint64_t default_opset = 13;
    std::vector<Span> extra_opsets;
    for (const auto& op : model.opset_imports) {
        std::string domain;
        uint64_t ver = 0;
        size_t opos = 0;
        while (opos < op.size) {
            uint64_t otag = 0;
            if (!read_varint(op.data, op.size, opos, otag)) break;
            uint32_t of = static_cast<uint32_t>(otag >> 3);
            uint32_t owt = static_cast<uint32_t>(otag & 7u);
            if (of == 1 && owt == 2) {
                Span p{};
                if (!skip_field(op.data, op.size, opos, owt, p)) break;
                domain.assign(reinterpret_cast<const char*>(p.data), p.size);
            } else if (of == 2 && owt == 0) {
                if (!read_varint(op.data, op.size, opos, ver)) break;
            } else {
                Span p{};
                if (!skip_field(op.data, op.size, opos, owt, p)) break;
            }
        }
        if (domain.empty()) {
            default_opset = (std::max)(default_opset, ver);
        } else {
            extra_opsets.push_back(op);
        }
    }
    std::vector<uint8_t> def_op_msg;
    write_varint_field(def_op_msg, 2, default_opset);
    write_bytes_field(new_model, 8, def_op_msg.data(), def_op_msg.size());
    for (const auto& op : extra_opsets) {
        write_bytes_field(new_model, 8, op.data, op.size);
    }
    for (const auto& md : model.metadata_props) {
        write_bytes_field(new_model, 14, md.data, md.size);
    }

    // Atomic write to disk
    auto tmp_path = derived_dir / ("." + info.derived_key + "." + random_hex_suffix() + ".tmp.onnx");
    {
        std::ofstream ofs(tmp_path, std::ios::binary | std::ios::trunc);
        if (!ofs.is_open()) {
            throw std::runtime_error("Cannot create temp specialized ONNX: " + tmp_path.string());
        }
        ofs.write(reinterpret_cast<const char*>(new_model.data()),
                  static_cast<std::streamsize>(new_model.size()));
        ofs.flush();
        if (!ofs.good()) {
            throw std::runtime_error("Failed writing specialized ONNX: " + tmp_path.string());
        }
    }
    std::filesystem::rename(tmp_path, info.onnx_path, ec);
    if (ec) {
        std::filesystem::remove(info.onnx_path, ec);
        std::filesystem::rename(tmp_path, info.onnx_path, ec);
        if (ec) {
            std::filesystem::remove(tmp_path, ec);
            throw std::runtime_error("Atomic publish of specialized ONNX failed: " + ec.message());
        }
    }

    info.cache_hit = false;
    return info;
}

}  // namespace npu_play
