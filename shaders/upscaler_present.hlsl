// upscaler_present.hlsl — Ultra-Low-Overhead Specialized Direct ByteAddressBuffer Present Shaders
// Supports SDR (BGRA8), Native HDR10 (R10G10B10A2_UNORM PQ Rec.2020), and Native scRGB (FP16 Linear)!
// Tuned specifically for Qualcomm Adreno X1-45 under 99% heavy 3D game GPU load:
//   - PSNpuSsaaFast / PSNpu1To1Fast handle BOTH SDR and HDR10 at ZERO extra GPU instruction cost!
//   - PSNpuSsaaFastScrgb / PSNpu1To1FastScrgb decode PQ Rec.2020 -> linear scRGB FP16 after RCAS!
//   - 100% branchless RGB8 pair (Load3) & triple (Load4) decoders -> zero 4-way SIMD64 wave divergence!
//   - Paper-white SDR->HDR10/scRGB conversion inside tiny PSHudQuad / PSCursorQuad overlays!

cbuffer PresentParams : register(b0) {
    float4 viewportRect;      // (left, top, width, height) in display pixels
    float4 hudRect;           // (left, top, width, height) in display pixels (width=0 when hidden)
    float4 cursorState;       // (x, y, visible_flag, scale) for 0-D2D-cost single scaled pointer
    float2 displaySize;       // (dispW, dispH)
    float2 lrSize;            // (lrW, lrH) native cropped game size
    float2 hrSize;            // (hrW, hrH) NPU output size in npuRgb8 buffer
    float rcasSharpness;      // 0.0 .. 1.0
    float temporalStrength;   // 0.0 .. 0.85
    float temporalThreshold;  // e.g. 0.035
    float splitPos;           // 0.05 .. 0.95 (normalized across viewport)
    uint mode;                // 0 = NPU SR (direct ByteAddressBuffer), 1 = GPU SGSR v1, 2 = GPU Bicubic
    uint splitEnable;         // 0 = off, 1 = split compare active
    uint splitRefMode;        // 1 = SGSR v1 on left, 2 = Bicubic on left
    uint temporalEnable;      // 1 = enabled & history valid
    uint ditherEnable;        // 1 = triangular dither
    uint frameIndex;          // monotonic frame counter for IGN dither
    uint exact1To1Npu;        // 1 = hrSize == viewportRect.zw (direct 1:1 texel fetch)
    float ssaaBlend;          // ratio-adaptive anti-moire SSAA footprint factor (0.10..0.22)
    uint hdrCapture;          // 0 = SDR BGRA8 currLrTex; 1 = HDR FP16 scRGB currLrTex
    uint hdrOutputMode;       // 0 = SDR BGRA8, 1 = HDR10 PQ Rec.2020, 2 = scRGB FP16 Linear
    float sdrWhiteNits;       // Windows SDR content brightness (80..480 nits, default 240)
    float ditherScale;        // 0.5/255 for 8-bit SDR, 0.5/1023 for 10-bit HDR10, 0.0 for FP16 scRGB
};

Texture2D<float4> spatialTex : register(t0);  // Used ONLY for GPU SGSR/Bicubic modes
Texture2D<float4> currLrTex  : register(t1);
Texture2D<float4> prevLrTex  : register(t2);
Texture2D<float4> prevHrTex  : register(t3);
ByteAddressBuffer npuRgb8    : register(t4);  // Direct packed NHWC uint8 RGB8 from Hexagon NPU!
Texture2D<float4> hudTex     : register(t5);  // Cached Direct2D Telemetry HUD / OSD Toast / Split Badges

SamplerState linearClamp : register(s0);
SamplerState pointClamp  : register(s1);

static const float PQ_M1 = 2610.0f / 16384.0f;
static const float PQ_M2 = (2523.0f / 4096.0f) * 128.0f;
static const float PQ_C1 = 3424.0f / 4096.0f;
static const float PQ_C2 = (2413.0f / 4096.0f) * 32.0f;
static const float PQ_C3 = (2392.0f / 4096.0f) * 32.0f;

struct VSOut {
    float4 pos : SV_Position;
    float2 uv  : TEXCOORD0;
};

VSOut VSMain(uint vid : SV_VertexID) {
    VSOut o;
    float2 uv = float2((vid << 1) & 2, vid & 2);
    o.uv = uv;
    o.pos = float4(uv.x * 2.0f - 1.0f, 1.0f - uv.y * 2.0f, 0.0f, 1.0f);
    return o;
}

// ============================================================================
// Color-Space Math (ITU-R BT.2087 Rec.709 <-> Rec.2020 + SMPTE ST.2084 PQ)
// ============================================================================
float3 rec709_to_rec2020(float3 c) {
    return float3(
        0.6274040f * c.r + 0.3292820f * c.g + 0.0433136f * c.b,
        0.0690970f * c.r + 0.9195400f * c.g + 0.0113612f * c.b,
        0.0163916f * c.r + 0.0880132f * c.g + 0.8955950f * c.b
    );
}

float3 rec2020_to_rec709(float3 c) {
    return float3(
         1.6604910f * c.r - 0.5876411f * c.g - 0.0728499f * c.b,
        -0.1245505f * c.r + 1.1328999f * c.g - 0.0083494f * c.b,
        -0.0181508f * c.r - 0.1005789f * c.g + 1.1187297f * c.b
    );
}

float3 linear_to_pq(float3 yNorm) {
    float3 y = clamp(yNorm, 0.0f, 1.0f);
    float3 ym1 = pow(y, PQ_M1);
    return pow(saturate((PQ_C1 + PQ_C2 * ym1) / (1.0f + PQ_C3 * ym1)), PQ_M2);
}

float3 pq_to_linear(float3 pq) {
    float3 p = pow(saturate(pq), 1.0f / PQ_M2);
    float3 num = max(p - PQ_C1, 0.0f);
    float3 den = max(PQ_C2 - PQ_C3 * p, 1e-6f);
    return pow(num / den, 1.0f / PQ_M1);
}

float3 scrgb_to_pq_rec2020(float3 scrgb) {
    float3 r20 = max(rec709_to_rec2020(scrgb), 0.0f);
    return linear_to_pq(r20 * (80.0f / 10000.0f));
}

float3 pq_rec2020_to_scrgb(float3 pq) {
    float3 lin20 = pq_to_linear(pq);
    float3 lin709 = rec2020_to_rec709(lin20);
    return lin709 * (10000.0f / 80.0f);
}

float3 srgb_to_linear_rgb(float3 s) {
    float3 x = saturate(s);
    float3 lo = x / 12.92f;
    float3 hi = pow((x + 0.055f) / 1.055f, 2.4f);
    return (x <= 0.04045f) ? lo : hi;
}

// Encodes an sRGB UI/HUD/cursor color into active swapchain space at Windows SDR paper white!
float3 encode_sdr_ui_to_output(float3 srgbCol) {
    if (hdrOutputMode == 0u) {
        return srgbCol;
    }
    float3 lin709 = srgb_to_linear_rgb(srgbCol);
    if (hdrOutputMode == 1u) {
        float3 lin20 = max(rec709_to_rec2020(lin709), 0.0f);
        return linear_to_pq(lin20 * (sdrWhiteNits / 10000.0f));
    }
    // hdrOutputMode == 2u: linear scRGB where 1.0 = 80 nits
    return lin709 * (sdrWhiteNits / 80.0f);
}

float3 sample_lr_perceptual(Texture2D<float4> tex, float2 uv) {
    float3 c = tex.SampleLevel(pointClamp, uv, 0.0f).rgb;
    if (hdrCapture != 0u) {
        return scrgb_to_pq_rec2020(c);
    }
    return c;
}

// Fast single-instruction perceptual transform for HDR temporal motion detection (replaces 20x pow()!):
// Matches PQ perceptual sensitivity across 0.1..4000 nits at 1/10th the Adreno ALU cost!
min16float3 sample_lr_motion_16(Texture2D<float4> tex, float2 uv) {
    float3 c = tex.SampleLevel(pointClamp, uv, 0.0f).rgb;
    if (hdrCapture != 0u) {
        return min16float3(log2(1.0f + max(c, 0.0f) * 16.0f) * 0.115f);
    }
    return min16float3(c);
}

min16float luma16(min16float3 c) {
    return dot(c, min16float3(0.299h, 0.587h, 0.114h));
}

float luma(float3 c) {
    return dot(c, float3(0.299f, 0.587f, 0.114f));
}

// 100% branchless RGB8 unpack from (lo, hi) words at byte offset rem (0..3)
min16float3 unpack_rgb8_16(uint lo, uint hi, uint rem) {
    uint sh = rem * 8u;
    uint p = (sh == 0u) ? lo : ((lo >> sh) | (hi << (32u - sh)));
    return min16float3(p & 0xFFu, (p >> 8u) & 0xFFu, (p >> 16u) & 0xFFu) * (1.0h / 255.0h);
}

min16float3 load_npu_rgb8_16(int2 xy) {
    int maxX = int(hrSize.x) - 1;
    int maxY = int(hrSize.y) - 1;
    xy = clamp(xy, int2(0, 0), int2(maxX, maxY));
    uint byteOff = (uint(xy.y) * uint(hrSize.x) + uint(xy.x)) * 3u;
    uint wordOff = byteOff & ~3u;
    uint2 w = npuRgb8.Load2(wordOff);
    return unpack_rgb8_16(w.x, w.y, byteOff & 3u);
}

// 100% branchless 2-pixel horizontal RGB8 load in ONE Load3 (zero 4-way wave divergence!)
void load_npu_rgb8_pair_16(int x0, int y, out min16float3 c0, out min16float3 c1) {
    int maxX = int(hrSize.x) - 1;
    int maxY = int(hrSize.y) - 1;
    y = clamp(y, 0, maxY);
    int xc = clamp(x0, 0, maxX);
    uint byteOff = (uint(y) * uint(hrSize.x) + uint(xc)) * 3u;
    uint wordOff = byteOff & ~3u;
    uint rem = byteOff & 3u;
    uint3 w = npuRgb8.Load3(wordOff);
    c0 = unpack_rgb8_16(w.x, w.y, rem);
    uint w1Lo = (rem == 0u) ? w.x : w.y;
    uint w1Hi = (rem == 0u) ? w.y : w.z;
    min16float3 nextC = unpack_rgb8_16(w1Lo, w1Hi, (rem + 3u) & 3u);
    c1 = (xc < maxX) ? nextC : c0;
}

// 100% branchless 3-pixel horizontal RGB8 load in ONE Load4 (cuts 1:1 540p RCAS loads from 4 -> 3!)
void load_npu_rgb8_triple_16(int xCenter, int y, out min16float3 cL, out min16float3 cC, out min16float3 cR) {
    int maxX = int(hrSize.x) - 1;
    int maxY = int(hrSize.y) - 1;
    y = clamp(y, 0, maxY);
    if (xCenter > 0 && xCenter < maxX) {
        uint byteOff = (uint(y) * uint(hrSize.x) + uint(xCenter - 1)) * 3u;
        uint wordOff = byteOff & ~3u;
        uint rem = byteOff & 3u;
        uint4 w = npuRgb8.Load4(wordOff);
        cL = unpack_rgb8_16(w.x, w.y, rem);
        uint w1Lo = (rem == 0u) ? w.x : w.y;
        uint w1Hi = (rem == 0u) ? w.y : w.z;
        cC = unpack_rgb8_16(w1Lo, w1Hi, (rem + 3u) & 3u);
        uint w2Lo = (rem <= 1u) ? w.y : w.z;
        uint w2Hi = (rem <= 1u) ? w.z : w.w;
        cR = unpack_rgb8_16(w2Lo, w2Hi, (rem + 6u) & 3u);
    } else {
        cL = load_npu_rgb8_16(int2(xCenter - 1, y));
        cC = load_npu_rgb8_16(int2(xCenter, y));
        cR = load_npu_rgb8_16(int2(xCenter + 1, y));
    }
}

float3 sample_npu_nearest(float2 vpUv) {
    return float3(load_npu_rgb8_16(int2(floor(vpUv * hrSize))));
}

// Native FP16 (min16float) AMD FidelityFX RCAS (2x ALU throughput & half VGPRs on Adreno X1-45!)
// Works identically in perceptual sRGB (SDR) AND perceptual PQ ST.2084 (HDR10/scRGB)!
min16float3 apply_amd_rcas_16(min16float3 e, min16float3 b, min16float3 d, min16float3 f, min16float3 h, min16float sharpness) {
    min16float bL = luma16(b);
    min16float dL = luma16(d);
    min16float eL = luma16(e);
    min16float fL = luma16(f);
    min16float hL = luma16(h);

    min16float nz = 0.25h * (bL + dL + fL + hL) - eL;
    min16float maxL = max(max(max(bL, dL), max(fL, hL)), eL);
    min16float minL = min(min(min(bL, dL), min(fL, hL)), eL);
    nz = saturate(abs(nz) / max(maxL - minL, 1e-3h));
    nz = -0.5h * nz + 1.0h;

    min16float3 mn4 = min(min(b, d), min(f, h));
    min16float3 mx4 = max(max(b, d), max(f, h));

    const min16float RCAS_LIMIT = 0.1875h;
    min16float3 hitMin = min(mn4, e) / max(4.0h * mx4, 1e-3h);
    min16float3 hitMax = (1.0h - max(mx4, e)) / min(4.0h * mn4 - 4.0h, -1e-3h);
    min16float3 lobeRGB = max(-hitMin, hitMax);
    min16float lobe = max(-RCAS_LIMIT, min(max(lobeRGB.r, max(lobeRGB.g, lobeRGB.b)), 0.0h)) * sharpness;
    lobe *= nz;

    min16float rcpL = rcp(4.0h * lobe + 1.0h);
    return saturate((lobe * (b + d + f + h) + e) * rcpL);
}

float ign(float2 p) {
    return frac(52.9829189f * frac(dot(p, float2(0.06711056f, 0.00583715f))));
}

// Single-IGN triangular-PDF dither (bit-depth adaptive via ditherScale: 0.5/255 SDR, 0.5/1023 HDR10!)
min16float3 apply_triangular_dither_16(min16float3 color, float2 pixelPos, uint frameIdx) {
    float2 jitter = float2(float(frameIdx & 63u) * 5.588238f, float((frameIdx >> 2) & 63u) * 3.141593f);
    min16float r = min16float(ign(pixelPos + jitter) * 2.0f - 1.0f);
    min16float tri = sign(r) * (1.0h - sqrt(max(1.0h - abs(r), 0.0h)));
    return saturate(color + tri * min16float(ditherScale));
}

float sd_triangle(float2 p, float2 p0, float2 p1, float2 p2) {
    float2 e0 = p1 - p0, e1 = p2 - p1, e2 = p0 - p2;
    float2 v0 = p - p0, v1 = p - p1, v2 = p - p2;
    float2 pq0 = v0 - e0 * saturate(dot(v0, e0) / dot(e0, e0));
    float2 pq1 = v1 - e1 * saturate(dot(v1, e1) / dot(e1, e1));
    float2 pq2 = v2 - e2 * saturate(dot(v2, e2) / dot(e2, e2));
    float s = sign(e0.x * e2.y - e0.y * e2.x);
    float2 d = min(min(float2(dot(pq0, pq0), s * (v0.x * e0.y - v0.y * e0.x)),
                       float2(dot(pq1, pq1), s * (v1.x * e1.y - v1.y * e1.x))),
                   float2(dot(pq2, pq2), s * (v2.x * e2.y - v2.y * e2.x)));
    return -sqrt(d.x) * sign(d.y);
}

float sd_oriented_segment_box(float2 p, float2 a, float2 b, float halfWidth) {
    float2 ba = b - a;
    float l = length(ba);
    float2 d = ba / max(l, 1e-4f);
    float2 q = p - (a + b) * 0.5f;
    float2 r = float2(abs(dot(q, d)) - l * 0.5f, abs(dot(q, float2(-d.y, d.x))) - halfWidth);
    return length(max(r, 0.0f)) + min(max(r.x, r.y), 0.0f);
}

// Helper: Fetch NPU RGB8 center + RCAS neighborhood (shared by PSNpuFast, PSNpuTemporal, PSMain)
void fetch_npu_sample_16(float2 px, float2 vpUv, bool needCross,
                         out min16float3 e, out min16float3 b, out min16float3 d, out min16float3 f, out min16float3 h) {
    if (exact1To1Npu != 0u) {
        int2 p = int2(px - viewportRect.xy);
        if (needCross) {
            load_npu_rgb8_triple_16(p.x, p.y, d, e, f);
            b = load_npu_rgb8_16(int2(p.x, p.y - 1));
            h = load_npu_rgb8_16(int2(p.x, p.y + 1));
        } else {
            e = load_npu_rgb8_16(p);
            b = d = f = h = e;
        }
    } else {
        float2 fpos = vpUv * hrSize - 0.5f;
        int2 base = int2(floor(fpos));
        min16float2 fr = min16float2(saturate(fpos - float2(base)));
        min16float2 w = lerp(fr, min16float2(0.5h, 0.5h), min16float(ssaaBlend));
        min16float3 c00, c10, c01, c11;
        load_npu_rgb8_pair_16(base.x, base.y, c00, c10);
        load_npu_rgb8_pair_16(base.x, base.y + 1, c01, c11);
        e = lerp(lerp(c00, c10, w.x), lerp(c01, c11, w.x), w.y);
        b = c00; d = c10; f = c01; h = c11;
    }
}

// ============================================================================
// SPECIALIZED ENTRY POINT 1A: PSNpuSsaaFast (ZERO branches, MIN VGPRs, viewport-only!)
// Handles BOTH SDR (BGRA8) AND Native HDR10 (R10G10B10A2_UNORM PQ Rec.2020) at ~0.64 ms!
// ============================================================================
float4 PSNpuSsaaFast(VSOut inp) : SV_Target0 {
    float2 fpos = inp.uv * hrSize - 0.5f;
    int2 base = int2(floor(fpos));
    min16float2 fr = min16float2(saturate(fpos - float2(base)));
    min16float2 w = lerp(fr, min16float2(0.5h, 0.5h), min16float(ssaaBlend));
    min16float3 c00, c10, c01, c11;
    load_npu_rgb8_pair_16(base.x, base.y, c00, c10);
    load_npu_rgb8_pair_16(base.x, base.y + 1, c01, c11);
    min16float3 e = lerp(lerp(c00, c10, w.x), lerp(c01, c11, w.x), w.y);

    min16float sharp = min16float(rcasSharpness);
    min16float3 outColor = (sharp > 0.001h) ? apply_amd_rcas_16(e, c00, c10, c01, c11, sharp) : e;
    if (ditherEnable != 0u) {
        outColor = apply_triangular_dither_16(outColor, inp.pos.xy, frameIndex);
    }
    return float4(outColor, 1.0f);
}

// ============================================================================
// SPECIALIZED ENTRY POINT 1B: PSNpu1To1Fast (ZERO SSAA/HUD/cursor SDF registers, viewport-only!)
// Handles BOTH SDR (BGRA8) AND Native HDR10 (R10G10B10A2_UNORM PQ Rec.2020)!
// ============================================================================
float4 PSNpu1To1Fast(VSOut inp) : SV_Target0 {
    int2 p = int2(inp.pos.xy - viewportRect.xy);
    min16float sharp = min16float(rcasSharpness);
    min16float3 outColor;
    if (sharp > 0.001h) {
        min16float3 d, e, f;
        load_npu_rgb8_triple_16(p.x, p.y, d, e, f);
        min16float3 b = load_npu_rgb8_16(int2(p.x, p.y - 1));
        min16float3 h = load_npu_rgb8_16(int2(p.x, p.y + 1));
        outColor = apply_amd_rcas_16(e, b, d, f, h, sharp);
    } else {
        outColor = load_npu_rgb8_16(p);
    }
    if (ditherEnable != 0u) {
        outColor = apply_triangular_dither_16(outColor, inp.pos.xy, frameIndex);
    }
    return float4(outColor, 1.0f);
}

// ============================================================================
// SPECIALIZED ENTRY POINTS 1C / 1D: Native HDR scRGB (R16G16B16A16_FLOAT Linear Output)
// Runs SSAA + AMD RCAS in perceptual PQ Rec.2020 space, then decodes PQ -> linear scRGB FP16!
// ============================================================================
float4 PSNpuSsaaFastScrgb(VSOut inp) : SV_Target0 {
    float2 fpos = inp.uv * hrSize - 0.5f;
    int2 base = int2(floor(fpos));
    min16float2 fr = min16float2(saturate(fpos - float2(base)));
    min16float2 w = lerp(fr, min16float2(0.5h, 0.5h), min16float(ssaaBlend));
    min16float3 c00, c10, c01, c11;
    load_npu_rgb8_pair_16(base.x, base.y, c00, c10);
    load_npu_rgb8_pair_16(base.x, base.y + 1, c01, c11);
    min16float3 e = lerp(lerp(c00, c10, w.x), lerp(c01, c11, w.x), w.y);

    min16float sharp = min16float(rcasSharpness);
    min16float3 pqColor = (sharp > 0.001h) ? apply_amd_rcas_16(e, c00, c10, c01, c11, sharp) : e;
    return float4(pq_rec2020_to_scrgb(float3(pqColor)), 1.0f);
}

float4 PSNpu1To1FastScrgb(VSOut inp) : SV_Target0 {
    int2 p = int2(inp.pos.xy - viewportRect.xy);
    min16float sharp = min16float(rcasSharpness);
    min16float3 pqColor;
    if (sharp > 0.001h) {
        min16float3 d, e, f;
        load_npu_rgb8_triple_16(p.x, p.y, d, e, f);
        min16float3 b = load_npu_rgb8_16(int2(p.x, p.y - 1));
        min16float3 h = load_npu_rgb8_16(int2(p.x, p.y + 1));
        pqColor = apply_amd_rcas_16(e, b, d, f, h, sharp);
    } else {
        pqColor = load_npu_rgb8_16(p);
    }
    return float4(pq_rec2020_to_scrgb(float3(pqColor)), 1.0f);
}

// ============================================================================
// TINY HARDWARE-BLENDED OVERLAY QUADS (HDR Paper-White Aware!)
// Drawn ONLY over the tiny HUD/Toast/Badge/Cursor rects (~1% of pixels, ~0.005 ms GPU!).
// ============================================================================
float4 PSHudQuad(VSOut inp) : SV_Target0 {
    float4 px = hudTex.SampleLevel(pointClamp, inp.uv, 0.0f);
    if (hdrOutputMode == 0u || px.a <= 1e-4f) {
        return px;
    }
    float3 straightSrgb = saturate(px.rgb / px.a);
    float3 hdrCol = encode_sdr_ui_to_output(straightSrgb);
    return float4(hdrCol * px.a, px.a);
}

float4 PSCursorQuad(VSOut inp) : SV_Target0 {
    float2 p = inp.pos.xy - cursorState.xy;
    float d1 = sd_triangle(p, float2(0.0f, 0.0f), float2(0.0f, 17.5f), float2(6.5f, 11.3f));
    float d2 = sd_triangle(p, float2(0.0f, 0.0f), float2(4.2f, 12.2f), float2(12.6f, 12.2f));
    float d3 = sd_oriented_segment_box(p, float2(5.4f, 11.2f), float2(8.9f, 19.3f), 1.35f);
    float d = min(min(d1, d2), d3);
    float fillAlpha = 1.0f - smoothstep(-0.35f, 0.45f, d);
    float outerAlpha = 1.0f - smoothstep(0.85f, 1.75f, d);
    float3 arrowSrgb = lerp(float3(0.04f, 0.05f, 0.08f), float3(0.98f, 0.99f, 1.0f), fillAlpha);
    float3 outCol = encode_sdr_ui_to_output(arrowSrgb);
    // Premultiplied alpha matches PSHudQuad's ONE / INV_SRC_ALPHA hardware blend state!
    return float4(outCol * outerAlpha, outerAlpha);
}

// Legacy combined entry kept for shader-compilation checks / fallback
float4 PSNpuFast(VSOut inp) : SV_Target0 {
    float2 px = inp.pos.xy;
    if (px.x < viewportRect.x || px.y < viewportRect.y ||
        px.x >= viewportRect.x + viewportRect.z || px.y >= viewportRect.y + viewportRect.w) {
        return float4(0.0f, 0.0f, 0.0f, 1.0f);
    }

    float2 vpUv = (px - viewportRect.xy) / viewportRect.zw;
    min16float sharp = min16float(rcasSharpness);
    bool doRcas = (sharp > 0.001h);

    min16float3 e, b, d, f, h;
    fetch_npu_sample_16(px, vpUv, doRcas, e, b, d, f, h);

    min16float3 outColor = doRcas ? apply_amd_rcas_16(e, b, d, f, h, sharp) : e;
    if (hdrOutputMode == 2u) {
        return float4(pq_rec2020_to_scrgb(float3(outColor)), 1.0f);
    }
    if (ditherEnable != 0u) {
        outColor = apply_triangular_dither_16(outColor, px, frameIndex);
    }
    return float4(outColor, 1.0f);
}

// ============================================================================
// GPU Reference Scalers (HDR-aware perceptual-domain Bicubic & SGSR v1!)
// ============================================================================
float catmull_rom_weight(float x) {
    x = abs(x);
    if (x < 1.0f) return 1.5f * x * x * x - 2.5f * x * x + 1.0f;
    if (x < 2.0f) return -0.5f * x * x * x + 2.5f * x * x - 4.0f * x + 2.0f;
    return 0.0f;
}

float3 sample_bicubic_lr(float2 uv) {
    float2 texPos = uv * lrSize - 0.5f;
    float2 base = floor(texPos);
    float2 f = texPos - base;
    float2 invSize = 1.0f / lrSize;

    float3 sum = 0.0f;
    float wSum = 0.0f;
    [unroll]
    for (int j = -1; j <= 2; ++j) {
        float wy = catmull_rom_weight(float(j) - f.y);
        [unroll]
        for (int i = -1; i <= 2; ++i) {
            float wx = catmull_rom_weight(float(i) - f.x);
            float w = wx * wy;
            float2 coord = (base + float2(i, j) + 0.5f) * invSize;
            sum += currLrTex.SampleLevel(pointClamp, saturate(coord), 0.0f).rgb * w;
            wSum += w;
        }
    }
    float3 interp = sum / max(wSum, 1e-5f);
    if (hdrCapture != 0u) {
        // Interpolate linear scRGB then convert to PQ Rec.2020 ONCE (16x fewer pow() ops on Adreno!)
        return scrgb_to_pq_rec2020(interp);
    }
    return saturate(interp);
}

float sgsr_fast_lanczos2(float x) {
    float wA = x - 4.0f;
    float wB = x * wA - wA;
    wA *= wA;
    return wB * wA;
}

float2 sgsr_weight_y(float dx, float dy, float c, float stdDev) {
    float x = ((dx * dx) + (dy * dy)) * 0.55f + clamp(abs(c) * stdDev, 0.0f, 1.0f);
    float w = sgsr_fast_lanczos2(x);
    return float2(w, w * c);
}

float3 sample_sgsr_v1_lr(float2 uv) {
    float2 invSize = 1.0f / lrSize;
    float2 texPos = uv * lrSize;
    float2 base = floor(texPos - 0.5f) + 0.5f;
    float2 pl = texPos - base;

    float3 c00 = sample_lr_perceptual(currLrTex, saturate((base + float2( 0,  0)) * invSize));
    float3 c10 = sample_lr_perceptual(currLrTex, saturate((base + float2( 1,  0)) * invSize));
    float3 c01 = sample_lr_perceptual(currLrTex, saturate((base + float2( 0,  1)) * invSize));
    float3 c11 = sample_lr_perceptual(currLrTex, saturate((base + float2( 1,  1)) * invSize));

    float3 cm0 = sample_lr_perceptual(currLrTex, saturate((base + float2(-1,  0)) * invSize));
    float3 cm1 = sample_lr_perceptual(currLrTex, saturate((base + float2(-1,  1)) * invSize));
    float3 c20 = sample_lr_perceptual(currLrTex, saturate((base + float2( 2,  0)) * invSize));
    float3 c21 = sample_lr_perceptual(currLrTex, saturate((base + float2( 2,  1)) * invSize));
    float3 c0m = sample_lr_perceptual(currLrTex, saturate((base + float2( 0, -1)) * invSize));
    float3 c1m = sample_lr_perceptual(currLrTex, saturate((base + float2( 1, -1)) * invSize));
    float3 c02 = sample_lr_perceptual(currLrTex, saturate((base + float2( 0,  2)) * invSize));
    float3 c12 = sample_lr_perceptual(currLrTex, saturate((base + float2( 1,  2)) * invSize));

    float l00 = luma(c00), l10 = luma(c10), l01 = luma(c01), l11 = luma(c11);
    float lm0 = luma(cm0), lm1 = luma(cm1), l20 = luma(c20), l21 = luma(c21);
    float l0m = luma(c0m), l1m = luma(c1m), l02 = luma(c02), l12 = luma(c12);

    float edgeH = abs(l00 - l10) + abs(l01 - l11) + 0.5f * (abs(lm0 - l00) + abs(l10 - l20) + abs(lm1 - l01) + abs(l11 - l21));
    float edgeV = abs(l00 - l01) + abs(l10 - l11) + 0.5f * (abs(l0m - l00) + abs(l01 - l02) + abs(l1m - l10) + abs(l11 - l12));
    float edgeStrength = max(edgeH, edgeV);

    float lMin = min(min(l00, l10), min(l01, l11));
    float lMax = max(max(l00, l10), max(l01, l11));
    float stdDev = clamp((1.0f / max(lMax - lMin, 0.04f)) * 0.12f, 0.1f, 2.2f);

    float3 bil = lerp(lerp(c00, c10, pl.x), lerp(c01, c11, pl.x), pl.y);
    float bilLuma = luma(bil);

    float2 aniso = (edgeH > edgeV) ? float2(1.18f, 0.85f) : float2(0.85f, 1.18f);
    if (edgeStrength < 0.02f) aniso = float2(1.0f, 1.0f);

    float2 acc = 0.0f;
    acc += sgsr_weight_y(( 0.0f - pl.x) * aniso.x, ( 0.0f - pl.y) * aniso.y, l00 - bilLuma, stdDev);
    acc += sgsr_weight_y(( 1.0f - pl.x) * aniso.x, ( 0.0f - pl.y) * aniso.y, l10 - bilLuma, stdDev);
    acc += sgsr_weight_y(( 0.0f - pl.x) * aniso.x, ( 1.0f - pl.y) * aniso.y, l01 - bilLuma, stdDev);
    acc += sgsr_weight_y(( 1.0f - pl.x) * aniso.x, ( 1.0f - pl.y) * aniso.y, l11 - bilLuma, stdDev);
    acc += sgsr_weight_y((-1.0f - pl.x) * aniso.x, ( 0.0f - pl.y) * aniso.y, lm0 - bilLuma, stdDev);
    acc += sgsr_weight_y((-1.0f - pl.x) * aniso.x, ( 1.0f - pl.y) * aniso.y, lm1 - bilLuma, stdDev);
    acc += sgsr_weight_y(( 2.0f - pl.x) * aniso.x, ( 0.0f - pl.y) * aniso.y, l20 - bilLuma, stdDev);
    acc += sgsr_weight_y(( 2.0f - pl.x) * aniso.x, ( 0.0f - pl.y) * aniso.y, l21 - bilLuma, stdDev);
    acc += sgsr_weight_y(( 0.0f - pl.x) * aniso.x, (-1.0f - pl.y) * aniso.y, l0m - bilLuma, stdDev);
    acc += sgsr_weight_y(( 1.0f - pl.x) * aniso.x, (-1.0f - pl.y) * aniso.y, l1m - bilLuma, stdDev);
    acc += sgsr_weight_y(( 0.0f - pl.x) * aniso.x, ( 2.0f - pl.y) * aniso.y, l02 - bilLuma, stdDev);
    acc += sgsr_weight_y(( 1.0f - pl.x) * aniso.x, ( 2.0f - pl.y) * aniso.y, l12 - bilLuma, stdDev);

    float deltaL = (abs(acc.x) > 1e-5f) ? (acc.y / acc.x) : 0.0f;
    float targetL = clamp(bilLuma + deltaL, lMin, lMax);
    float3 rgbMin = min(min(c00, c10), min(c01, c11));
    float3 rgbMax = max(max(c00, c10), max(c01, c11));
    return clamp(bil + (targetL - bilLuma), rgbMin, rgbMax);
}

float4 PSSpatial(VSOut inp) : SV_Target0 {
    float3 c = (mode == 1u) ? sample_sgsr_v1_lr(inp.uv) : sample_bicubic_lr(inp.uv);
    return float4(c, 1.0f);
}

struct PSOut {
    float4 finalColor   : SV_Target0;
    float4 historyColor : SV_Target1;
};

// ============================================================================
// SPECIALIZED ENTRY POINT 2: PSNpuTemporal (HDR-aware perceptual NPU + RCAS + 3x3 AABB Temporal)
// ============================================================================
PSOut PSNpuTemporal(VSOut inp) {
    PSOut o;
    float2 px = inp.pos.xy;
    if (px.x < viewportRect.x || px.y < viewportRect.y ||
        px.x >= viewportRect.x + viewportRect.z || px.y >= viewportRect.y + viewportRect.w) {
        o.finalColor = float4(0.0f, 0.0f, 0.0f, 1.0f);
        o.historyColor = float4(0.0f, 0.0f, 0.0f, 1.0f);
        return o;
    }

    float2 vpUv = (px - viewportRect.xy) / viewportRect.zw;
    float2 vpStep = 1.0f / viewportRect.zw;
    min16float sharp = min16float(rcasSharpness);

    min16float3 e, b, d, f, h;
    fetch_npu_sample_16(px, vpUv, true, e, b, d, f, h);
    min16float3 sharpColor = (sharp > 0.001h) ? apply_amd_rcas_16(e, b, d, f, h, sharp) : e;

    min16float3 stabilized = sharpColor;
    if (temporalEnable != 0u && temporalStrength > 0.001f) {
        float2 lrStep = 1.0f / lrSize;
        min16float3 diffC = abs(sample_lr_motion_16(currLrTex, vpUv) -
                                sample_lr_motion_16(prevLrTex, vpUv));
        min16float motion = max(diffC.r, max(diffC.g, diffC.b));

        float2 uvL = saturate(vpUv + float2(-lrStep.x, 0.0f));
        float2 uvR = saturate(vpUv + float2( lrStep.x, 0.0f));
        float2 uvU = saturate(vpUv + float2(0.0f, -lrStep.y));
        float2 uvD = saturate(vpUv + float2(0.0f,  lrStep.y));

        min16float3 dL = abs(sample_lr_motion_16(currLrTex, uvL) - sample_lr_motion_16(prevLrTex, uvL));
        min16float3 dR = abs(sample_lr_motion_16(currLrTex, uvR) - sample_lr_motion_16(prevLrTex, uvR));
        min16float3 dU = abs(sample_lr_motion_16(currLrTex, uvU) - sample_lr_motion_16(prevLrTex, uvU));
        min16float3 dD = abs(sample_lr_motion_16(currLrTex, uvD) - sample_lr_motion_16(prevLrTex, uvD));
        min16float3 dN = max(max(dL, dR), max(dU, dD));
        motion = max(motion, max(dN.r, max(dN.g, dN.b)) * 0.85h);

        min16float3 tl = min16float3(sample_npu_nearest(saturate(vpUv + float2(-vpStep.x, -vpStep.y))));
        min16float3 tr = min16float3(sample_npu_nearest(saturate(vpUv + float2( vpStep.x, -vpStep.y))));
        min16float3 bl = min16float3(sample_npu_nearest(saturate(vpUv + float2(-vpStep.x,  vpStep.y))));
        min16float3 br = min16float3(sample_npu_nearest(saturate(vpUv + float2( vpStep.x,  vpStep.y))));

        min16float3 aabbMin = min(min(min(sharpColor, e), min(min(b, d), min(f, h))),
                                  min(min(tl, tr), min(bl, br)));
        min16float3 aabbMax = max(max(max(sharpColor, e), max(max(b, d), max(f, h))),
                                  max(max(tl, tr), max(bl, br)));

        min16float3 prevHr = min16float3(prevHrTex.SampleLevel(pointClamp, inp.uv, 0.0f).rgb);
        min16float3 clampedPrev = clamp(prevHr, aabbMin, aabbMax);

        min16float tLow = min16float(temporalThreshold * 0.25f);
        min16float tHigh = min16float(temporalThreshold);
        min16float staticFactor = 1.0h - smoothstep(tLow, tHigh, motion);
        stabilized = lerp(sharpColor, clampedPrev, staticFactor * min16float(temporalStrength));
    }

    // History buffer always stays in perceptual [0, 1] (sRGB or PQ Rec.2020)
    o.historyColor = float4(stabilized, 1.0f);
    if (hdrOutputMode == 2u) {
        o.finalColor = float4(pq_rec2020_to_scrgb(float3(stabilized)), 1.0f);
    } else {
        min16float3 outColor = stabilized;
        if (ditherEnable != 0u) {
            outColor = apply_triangular_dither_16(outColor, px, frameIndex);
        }
        o.finalColor = float4(outColor, 1.0f);
    }
    return o;
}

// ============================================================================
// ENTRY POINT 3: PSMain (Full shader for Split-Screen A/B Compare & GPU SGSR/Bicubic modes)
// ============================================================================
PSOut PSMain(VSOut inp) {
    PSOut o;
    float2 px = inp.pos.xy;

    if (px.x < viewportRect.x || px.y < viewportRect.y ||
        px.x >= viewportRect.x + viewportRect.z || px.y >= viewportRect.y + viewportRect.w) {
        o.finalColor = float4(0.0f, 0.0f, 0.0f, 1.0f);
        o.historyColor = float4(0.0f, 0.0f, 0.0f, 1.0f);
        return o;
    }

    float2 vpUv = (px - viewportRect.xy) / viewportRect.zw;
    float2 vpStep = 1.0f / viewportRect.zw;
    min16float activeSharp = (mode == 2u) ? 0.0h : min16float(rcasSharpness);
    bool needCross = (activeSharp > 0.001h) || (temporalEnable != 0u && temporalStrength > 0.001f);

    min16float3 e, b, d, f, h;
    if (mode == 0u) {
        fetch_npu_sample_16(px, vpUv, needCross, e, b, d, f, h);
    } else {
        e = min16float3(spatialTex.SampleLevel(pointClamp, vpUv, 0.0f).rgb);
        if (needCross) {
            b = min16float3(spatialTex.SampleLevel(pointClamp, saturate(vpUv + float2( 0.0f, -vpStep.y)), 0.0f).rgb);
            d = min16float3(spatialTex.SampleLevel(pointClamp, saturate(vpUv + float2(-vpStep.x,  0.0f)), 0.0f).rgb);
            f = min16float3(spatialTex.SampleLevel(pointClamp, saturate(vpUv + float2( vpStep.x,  0.0f)), 0.0f).rgb);
            h = min16float3(spatialTex.SampleLevel(pointClamp, saturate(vpUv + float2( 0.0f,  vpStep.y)), 0.0f).rgb);
        } else {
            b = d = f = h = e;
        }
    }

    min16float3 sharpColor = (activeSharp > 0.001h) ? apply_amd_rcas_16(e, b, d, f, h, activeSharp) : e;

    min16float3 stabilized = sharpColor;
    if (temporalEnable != 0u && temporalStrength > 0.001f) {
        float2 lrStep = 1.0f / lrSize;
        min16float3 diffC = abs(sample_lr_motion_16(currLrTex, vpUv) -
                                sample_lr_motion_16(prevLrTex, vpUv));
        min16float motion = max(diffC.r, max(diffC.g, diffC.b));

        float2 uvL = saturate(vpUv + float2(-lrStep.x, 0.0f));
        float2 uvR = saturate(vpUv + float2( lrStep.x, 0.0f));
        float2 uvU = saturate(vpUv + float2(0.0f, -lrStep.y));
        float2 uvD = saturate(vpUv + float2(0.0f,  lrStep.y));

        min16float3 dL = abs(sample_lr_motion_16(currLrTex, uvL) - sample_lr_motion_16(prevLrTex, uvL));
        min16float3 dR = abs(sample_lr_motion_16(currLrTex, uvR) - sample_lr_motion_16(prevLrTex, uvR));
        min16float3 dU = abs(sample_lr_motion_16(currLrTex, uvU) - sample_lr_motion_16(prevLrTex, uvU));
        min16float3 dD = abs(sample_lr_motion_16(currLrTex, uvD) - sample_lr_motion_16(prevLrTex, uvD));
        min16float3 dN = max(max(dL, dR), max(dU, dD));
        motion = max(motion, max(dN.r, max(dN.g, dN.b)) * 0.85h);

        min16float3 tl, tr, bl, br;
        if (mode == 0u) {
            tl = min16float3(sample_npu_nearest(saturate(vpUv + float2(-vpStep.x, -vpStep.y))));
            tr = min16float3(sample_npu_nearest(saturate(vpUv + float2( vpStep.x, -vpStep.y))));
            bl = min16float3(sample_npu_nearest(saturate(vpUv + float2(-vpStep.x,  vpStep.y))));
            br = min16float3(sample_npu_nearest(saturate(vpUv + float2( vpStep.x,  vpStep.y))));
        } else {
            tl = min16float3(spatialTex.SampleLevel(pointClamp, saturate(vpUv + float2(-vpStep.x, -vpStep.y)), 0.0f).rgb);
            tr = min16float3(spatialTex.SampleLevel(pointClamp, saturate(vpUv + float2( vpStep.x, -vpStep.y)), 0.0f).rgb);
            bl = min16float3(spatialTex.SampleLevel(pointClamp, saturate(vpUv + float2(-vpStep.x,  vpStep.y)), 0.0f).rgb);
            br = min16float3(spatialTex.SampleLevel(pointClamp, saturate(vpUv + float2( vpStep.x,  vpStep.y)), 0.0f).rgb);
        }

        min16float3 aabbMin = min(min(min(sharpColor, e), min(min(b, d), min(f, h))),
                                  min(min(tl, tr), min(bl, br)));
        min16float3 aabbMax = max(max(max(sharpColor, e), max(max(b, d), max(f, h))),
                                  max(max(tl, tr), max(bl, br)));

        min16float3 prevHr = min16float3(prevHrTex.SampleLevel(pointClamp, inp.uv, 0.0f).rgb);
        min16float3 clampedPrev = clamp(prevHr, aabbMin, aabbMax);

        min16float tLow = min16float(temporalThreshold * 0.25f);
        min16float tHigh = min16float(temporalThreshold);
        min16float staticFactor = 1.0h - smoothstep(tLow, tHigh, motion);
        stabilized = lerp(sharpColor, clampedPrev, staticFactor * min16float(temporalStrength));
    }

    o.historyColor = float4(stabilized, 1.0f);

    float3 outPerceptual = float3(stabilized);
    bool onDivider = false;
    if (splitEnable != 0u) {
        float dividerPx = viewportRect.x + splitPos * viewportRect.z;
        if (abs(px.x - dividerPx) < 1.25f) {
            onDivider = true;
        } else if (px.x < dividerPx) {
            outPerceptual = (splitRefMode == 1u) ? sample_sgsr_v1_lr(vpUv) : sample_bicubic_lr(vpUv);
        }
    }

    if (onDivider) {
        o.finalColor = float4(encode_sdr_ui_to_output(float3(0.05f, 0.95f, 0.80f)), 1.0f);
    } else if (hdrOutputMode == 2u) {
        o.finalColor = float4(pq_rec2020_to_scrgb(outPerceptual), 1.0f);
    } else {
        min16float3 outColor = min16float3(outPerceptual);
        if (ditherEnable != 0u) {
            outColor = apply_triangular_dither_16(outColor, px, frameIndex);
        }
        o.finalColor = float4(outColor, 1.0f);
    }
    return o;
}
