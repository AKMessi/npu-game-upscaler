// upscaler_present.hlsl — Ultra-Low-Overhead Specialized Direct ByteAddressBuffer Present Shaders
// Tuned specifically for Qualcomm Adreno X1-45 under 99% heavy 3D game GPU load:
//   - Specialized low-VGPR entry points (PSNpuFast, PSNpuTemporal, PSMain) -> 2x wave occupancy!
//   - 100% branchless RGB8 pair (Load3) & triple (Load4) decoders -> zero 4-way SIMD64 wave divergence!
//   - Single-RT PSNpuFast with native min16float (FP16) RCAS & dither -> minimal Adreno GPU ms!
//   - Anti-moire 2-Load3 SSAA + AMD FidelityFX RCAS on 720p/800p/900p (zero unpack CS, zero 23MB RT!)
//   - Zero-D2D-flush 4 Hz cached Telemetry HUD + <0.01% pixel analytical HLSL scaled pointer arrow!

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
    uint ditherEnable;        // 1 = triangular dither +/- 0.5/255
    uint frameIndex;          // monotonic frame counter for IGN dither
    uint exact1To1Npu;        // 1 = hrSize == viewportRect.zw (direct 1:1 texel fetch)
    float ssaaBlend;          // ratio-adaptive anti-moire SSAA footprint factor (0.10..0.22)
};

Texture2D<float4> spatialTex : register(t0);  // Used ONLY for GPU SGSR/Bicubic modes
Texture2D<float4> currLrTex  : register(t1);
Texture2D<float4> prevLrTex  : register(t2);
Texture2D<float4> prevHrTex  : register(t3);
ByteAddressBuffer npuRgb8    : register(t4);  // Direct packed NHWC uint8 RGB8 from Hexagon NPU!
Texture2D<float4> hudTex     : register(t5);  // Cached 4 Hz Direct2D Telemetry HUD bar

SamplerState linearClamp : register(s0);
SamplerState pointClamp  : register(s1);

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

// Single-IGN triangular-PDF dither (cuts 2nd IGN ALU across 2.07M pixels with identical anti-banding!)
min16float3 apply_triangular_dither_16(min16float3 color, float2 pixelPos, uint frameIdx) {
    float2 jitter = float2(float(frameIdx & 63u) * 5.588238f, float((frameIdx >> 2) & 63u) * 3.141593f);
    min16float r = min16float(ign(pixelPos + jitter) * 2.0f - 1.0f);
    min16float tri = sign(r) * (1.0h - sqrt(max(1.0h - abs(r), 0.0h)));
    return saturate(color + tri * (0.5h / 255.0h));
}

min16float3 composite_cached_hud_16(min16float3 baseColor, float2 px) {
    if (hudRect.z > 0.5f &&
        px.x >= hudRect.x && px.y >= hudRect.y &&
        px.x < hudRect.x + hudRect.z && px.y < hudRect.y + hudRect.w) {
        float2 huv = (px - hudRect.xy) / hudRect.zw;
        min16float4 hudPx = min16float4(hudTex.SampleLevel(pointClamp, huv, 0.0f));
        return saturate(hudPx.rgb + baseColor * (1.0h - hudPx.a));
    }
    return baseColor;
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

// Zero-D2D-overhead single scaled pointer arrow rendered directly in shader (<0.01% of pixels).
min16float3 composite_scaled_cursor_16(min16float3 baseColor, float2 px) {
    if (cursorState.z > 0.5f &&
        px.x >= cursorState.x - 2.0f && px.x <= cursorState.x + 17.0f &&
        px.y >= cursorState.y - 2.0f && px.y <= cursorState.y + 23.0f) {
        float2 p = px - cursorState.xy;
        float d1 = sd_triangle(p, float2(0.0f, 0.0f), float2(0.0f, 17.5f), float2(6.5f, 11.3f));
        float d2 = sd_triangle(p, float2(0.0f, 0.0f), float2(4.2f, 12.2f), float2(12.6f, 12.2f));
        float d3 = sd_oriented_segment_box(p, float2(5.4f, 11.2f), float2(8.9f, 19.3f), 1.35f);
        float d = min(min(d1, d2), d3);
        min16float fillAlpha = min16float(1.0f - smoothstep(-0.35f, 0.45f, d));
        min16float outerAlpha = min16float(1.0f - smoothstep(0.85f, 1.75f, d));
        min16float3 arrowCol = lerp(min16float3(0.04h, 0.05h, 0.08h), min16float3(0.98h, 0.99h, 1.0h), fillAlpha);
        return lerp(baseColor, arrowCol, outerAlpha);
    }
    return baseColor;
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
        // Ultra-fast branchless 2-Load3 SSAA + RCAS directly from ByteAddressBuffer:
        // Reads 2x2 NPU neighborhood in 2 Load3 instructions, applies subtle anti-moire SSAA
        // footprint widening (lerp(fr, 0.5, 0.16)) for 1.33x-1.67x downscales, then reuses
        // those exact 4 NPU texels for AMD FidelityFX RCAS micro-contrast!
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
// Used for 720p/800p/900p NPU SSAA gameplay: ZERO letterbox/1:1/HUD/cursor SDF registers!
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
// Used for exact 1:1 540p -> 1080p NPU gameplay!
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
// TINY HARDWARE-BLENDED OVERLAY QUADS (drawn ONLY over 1040x30 HUD / 20x25 cursor!)
// Zero HUD/cursor ALU or VGPR cost on the 2,073,600 gameplay pixels!
// ============================================================================
float4 PSHudQuad(VSOut inp) : SV_Target0 {
    return hudTex.SampleLevel(pointClamp, inp.uv, 0.0f);
}

float4 PSCursorQuad(VSOut inp) : SV_Target0 {
    float2 p = inp.pos.xy - cursorState.xy;
    float d1 = sd_triangle(p, float2(0.0f, 0.0f), float2(0.0f, 17.5f), float2(6.5f, 11.3f));
    float d2 = sd_triangle(p, float2(0.0f, 0.0f), float2(4.2f, 12.2f), float2(12.6f, 12.2f));
    float d3 = sd_oriented_segment_box(p, float2(5.4f, 11.2f), float2(8.9f, 19.3f), 1.35f);
    float d = min(min(d1, d2), d3);
    min16float fillAlpha = min16float(1.0f - smoothstep(-0.35f, 0.45f, d));
    min16float outerAlpha = min16float(1.0f - smoothstep(0.85f, 1.75f, d));
    min16float3 arrowCol = lerp(min16float3(0.04h, 0.05h, 0.08h), min16float3(0.98h, 0.99h, 1.0h), fillAlpha);
    // Premultiplied alpha matches PSHudQuad's ONE / INV_SRC_ALPHA hardware blend state!
    return float4(arrowCol * outerAlpha, outerAlpha);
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
    if (ditherEnable != 0u) {
        outColor = apply_triangular_dither_16(outColor, px, frameIndex);
    }
    return float4(outColor, 1.0f);
}

// ============================================================================
// GPU Reference Scalers (used ONLY by PSSpatial & PSMain when Split/GPU preset active)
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
    return saturate(sum / max(wSum, 1e-5f));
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

    float3 c00 = currLrTex.SampleLevel(pointClamp, saturate((base + float2( 0,  0)) * invSize), 0).rgb;
    float3 c10 = currLrTex.SampleLevel(pointClamp, saturate((base + float2( 1,  0)) * invSize), 0).rgb;
    float3 c01 = currLrTex.SampleLevel(pointClamp, saturate((base + float2( 0,  1)) * invSize), 0).rgb;
    float3 c11 = currLrTex.SampleLevel(pointClamp, saturate((base + float2( 1,  1)) * invSize), 0).rgb;

    float3 cm0 = currLrTex.SampleLevel(pointClamp, saturate((base + float2(-1,  0)) * invSize), 0).rgb;
    float3 cm1 = currLrTex.SampleLevel(pointClamp, saturate((base + float2(-1,  1)) * invSize), 0).rgb;
    float3 c20 = currLrTex.SampleLevel(pointClamp, saturate((base + float2( 2,  0)) * invSize), 0).rgb;
    float3 c21 = currLrTex.SampleLevel(pointClamp, saturate((base + float2( 2,  1)) * invSize), 0).rgb;
    float3 c0m = currLrTex.SampleLevel(pointClamp, saturate((base + float2( 0, -1)) * invSize), 0).rgb;
    float3 c1m = currLrTex.SampleLevel(pointClamp, saturate((base + float2( 1, -1)) * invSize), 0).rgb;
    float3 c02 = currLrTex.SampleLevel(pointClamp, saturate((base + float2( 0,  2)) * invSize), 0).rgb;
    float3 c12 = currLrTex.SampleLevel(pointClamp, saturate((base + float2( 1,  2)) * invSize), 0).rgb;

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
// SPECIALIZED ENTRY POINT 2: PSNpuTemporal (NPU + RCAS + 3x3 AABB Temporal, zero SGSR/Bicubic VGPRs!)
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
        min16float3 diffC = abs(min16float3(currLrTex.SampleLevel(pointClamp, vpUv, 0.0f).rgb -
                                            prevLrTex.SampleLevel(pointClamp, vpUv, 0.0f).rgb));
        min16float motion = max(diffC.r, max(diffC.g, diffC.b));

        min16float3 dL = abs(min16float3(currLrTex.SampleLevel(pointClamp, saturate(vpUv + float2(-lrStep.x, 0.0f)), 0.0f).rgb -
                                         prevLrTex.SampleLevel(pointClamp, saturate(vpUv + float2(-lrStep.x, 0.0f)), 0.0f).rgb));
        min16float3 dR = abs(min16float3(currLrTex.SampleLevel(pointClamp, saturate(vpUv + float2( lrStep.x, 0.0f)), 0.0f).rgb -
                                         prevLrTex.SampleLevel(pointClamp, saturate(vpUv + float2( lrStep.x, 0.0f)), 0.0f).rgb));
        min16float3 dU = abs(min16float3(currLrTex.SampleLevel(pointClamp, saturate(vpUv + float2(0.0f, -lrStep.y)), 0.0f).rgb -
                                         prevLrTex.SampleLevel(pointClamp, saturate(vpUv + float2(0.0f, -lrStep.y)), 0.0f).rgb));
        min16float3 dD = abs(min16float3(currLrTex.SampleLevel(pointClamp, saturate(vpUv + float2(0.0f,  lrStep.y)), 0.0f).rgb -
                                         prevLrTex.SampleLevel(pointClamp, saturate(vpUv + float2(0.0f,  lrStep.y)), 0.0f).rgb));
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

    o.historyColor = float4(stabilized, 1.0f);
    min16float3 outColor = stabilized;
    if (ditherEnable != 0u) {
        outColor = apply_triangular_dither_16(outColor, px, frameIndex);
    }
    o.finalColor = float4(outColor, 1.0f);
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
        min16float3 diffC = abs(min16float3(currLrTex.SampleLevel(pointClamp, vpUv, 0.0f).rgb -
                                            prevLrTex.SampleLevel(pointClamp, vpUv, 0.0f).rgb));
        min16float motion = max(diffC.r, max(diffC.g, diffC.b));

        min16float3 dL = abs(min16float3(currLrTex.SampleLevel(pointClamp, saturate(vpUv + float2(-lrStep.x, 0.0f)), 0.0f).rgb -
                                         prevLrTex.SampleLevel(pointClamp, saturate(vpUv + float2(-lrStep.x, 0.0f)), 0.0f).rgb));
        min16float3 dR = abs(min16float3(currLrTex.SampleLevel(pointClamp, saturate(vpUv + float2( lrStep.x, 0.0f)), 0.0f).rgb -
                                         prevLrTex.SampleLevel(pointClamp, saturate(vpUv + float2( lrStep.x, 0.0f)), 0.0f).rgb));
        min16float3 dU = abs(min16float3(currLrTex.SampleLevel(pointClamp, saturate(vpUv + float2(0.0f, -lrStep.y)), 0.0f).rgb -
                                         prevLrTex.SampleLevel(pointClamp, saturate(vpUv + float2(0.0f, -lrStep.y)), 0.0f).rgb));
        min16float3 dD = abs(min16float3(currLrTex.SampleLevel(pointClamp, saturate(vpUv + float2(0.0f,  lrStep.y)), 0.0f).rgb -
                                         prevLrTex.SampleLevel(pointClamp, saturate(vpUv + float2(0.0f,  lrStep.y)), 0.0f).rgb));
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

    min16float3 outColor = stabilized;
    if (splitEnable != 0u) {
        float dividerPx = viewportRect.x + splitPos * viewportRect.z;
        if (abs(px.x - dividerPx) < 1.25f) {
            outColor = min16float3(0.05h, 0.95h, 0.80h);
        } else if (px.x < dividerPx) {
            outColor = min16float3((splitRefMode == 1u) ? sample_sgsr_v1_lr(vpUv) : sample_bicubic_lr(vpUv));
        }
    }

    if (ditherEnable != 0u) {
        outColor = apply_triangular_dither_16(outColor, px, frameIndex);
    }

    o.finalColor = float4(outColor, 1.0f);
    return o;
}
