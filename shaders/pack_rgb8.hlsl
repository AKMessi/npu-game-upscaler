// pack_rgb8.hlsl — Zero-CPU-Pixel-Loop GPU Pack Compute Shader (SDR + Native HDR PQ ST.2084)
// Optimized for Qualcomm Adreno X1-45:
//   - main_2d        ([16,16,1]): SDR fast 2D coalesced path (ZERO integer divisions!)
//   - main           ([256,1,1]): SDR 1D fallback for non-multiple-of-4 widths
//   - main_2d_hdr_pq ([16,16,1]): HDR WGC R16G16B16A16_FLOAT scRGB -> Rec.2020 -> PQ ST.2084 -> RGB8
//   - main_1d_hdr_pq ([256,1,1]): HDR 1D fallback for arbitrary widths
//   - Reads directly from WGC texture using (cropLeft, cropTop) offset (zero extra GPU copy!)

cbuffer PackParams : register(b0) {
    uint cropLeft;
    uint cropTop;
    uint srcWidth;
    uint srcHeight;
    uint dstWidth;
    uint dstHeight;
    uint totalQuads;
    uint exactCopy;   // 1 = bit-exact integer Load; 0 = bilinear SampleLevel (e.g. 2x downsample for 4x anime)
};

Texture2D<float4> srcTex : register(t0);
SamplerState linearClamp : register(s0);
RWByteAddressBuffer outRgb8 : register(u0);

static const float PQ_M1 = 2610.0f / 16384.0f;
static const float PQ_M2 = (2523.0f / 4096.0f) * 128.0f;
static const float PQ_C1 = 3424.0f / 4096.0f;
static const float PQ_C2 = (2413.0f / 4096.0f) * 32.0f;
static const float PQ_C3 = (2392.0f / 4096.0f) * 32.0f;

float3 rec709_to_rec2020(float3 c) {
    return float3(
        0.6274040f * c.r + 0.3292820f * c.g + 0.0433136f * c.b,
        0.0690970f * c.r + 0.9195400f * c.g + 0.0113612f * c.b,
        0.0163916f * c.r + 0.0880132f * c.g + 0.8955950f * c.b
    );
}

float3 linear_to_pq(float3 yNorm) {
    float3 y = clamp(yNorm, 0.0f, 1.0f);
    float3 ym1 = pow(y, PQ_M1);
    return pow(saturate((PQ_C1 + PQ_C2 * ym1) / (1.0f + PQ_C3 * ym1)), PQ_M2);
}

float3 fetch_raw_rgb(uint x, uint y, uint texW, uint texH) {
    if (exactCopy != 0u) {
        return srcTex.Load(int3(int(cropLeft + x), int(cropTop + y), 0)).rgb;
    }
    float2 localUv = (float2(x, y) + 0.5f) / float2(dstWidth, dstHeight);
    float2 uv = (float2(cropLeft, cropTop) + localUv * float2(srcWidth, srcHeight)) / float2(texW, texH);
    return srcTex.SampleLevel(linearClamp, uv, 0.0f).rgb;
}

uint3 fetch_xy(uint x, uint y, uint texW, uint texH) {
    float3 rgb = fetch_raw_rgb(x, y, texW, texH);
    return (uint3)clamp(rgb * 255.0f + 0.5f, 0.0f, 255.0f);
}

float ign_pack(float2 p) {
    return frac(52.9829189f * frac(dot(p, float2(0.06711056f, 0.00583715f))));
}

// Perceptual PQ ST.2084 Rec.2020 packer for WGC R16G16B16A16_FLOAT linear scRGB (1.0 = 80 nits):
// Maps full 0..10,000 nit HDR + wide-gamut negative scRGB primaries cleanly into perceptual [0, 255]
// with static spatial IGN sub-LSB dither (+/-0.42/255) so 2x SSAA recovers smooth ~10-bit OLED gradients!
uint3 fetch_xy_hdr_pq(uint x, uint y, uint texW, uint texH) {
    float3 scrgb = fetch_raw_rgb(x, y, texW, texH);
    float3 rec2020 = max(rec709_to_rec2020(scrgb), 0.0f);
    float3 pq = linear_to_pq(rec2020 * (80.0f / 10000.0f));
    float d = (ign_pack(float2(x, y)) - 0.5f) * 0.85f;
    return (uint3)clamp(pq * 255.0f + 0.5f + d, 0.0f, 255.0f);
}

void store_quad(uint quad, uint3 p0, uint3 p1, uint3 p2, uint3 p3) {
    uint w0 = (p0.r) | (p0.g << 8u) | (p0.b << 16u) | (p1.r << 24u);
    uint w1 = (p1.g) | (p1.b << 8u) | (p2.r << 16u) | (p2.g << 24u);
    uint w2 = (p2.b) | (p3.r << 8u) | (p3.g << 16u) | (p3.b << 24u);
    outRgb8.Store3(quad * 12u, uint3(w0, w1, w2));
}

// Fast 2D coalesced SDR path for all standard resolutions (dstWidth % 4 == 0): ZERO integer divisions!
[numthreads(16, 16, 1)]
void main_2d(uint3 gid : SV_DispatchThreadID) {
    uint quadX = gid.x;
    uint y = gid.y;
    uint quadsPerRow = dstWidth >> 2u;
    if (quadX >= quadsPerRow || y >= dstHeight) return;

    uint texW = 1u, texH = 1u;
    if (exactCopy == 0u) {
        srcTex.GetDimensions(texW, texH);
    }

    uint x0 = quadX << 2u;
    uint3 p0 = fetch_xy(x0 + 0u, y, texW, texH);
    uint3 p1 = fetch_xy(x0 + 1u, y, texW, texH);
    uint3 p2 = fetch_xy(x0 + 2u, y, texW, texH);
    uint3 p3 = fetch_xy(x0 + 3u, y, texW, texH);
    store_quad(y * quadsPerRow + quadX, p0, p1, p2, p3);
}

// Fast 2D coalesced HDR PQ ST.2084 path for WGC R16G16B16A16_FLOAT scRGB capture!
[numthreads(16, 16, 1)]
void main_2d_hdr_pq(uint3 gid : SV_DispatchThreadID) {
    uint quadX = gid.x;
    uint y = gid.y;
    uint quadsPerRow = dstWidth >> 2u;
    if (quadX >= quadsPerRow || y >= dstHeight) return;

    uint texW = 1u, texH = 1u;
    if (exactCopy == 0u) {
        srcTex.GetDimensions(texW, texH);
    }

    uint x0 = quadX << 2u;
    uint3 p0 = fetch_xy_hdr_pq(x0 + 0u, y, texW, texH);
    uint3 p1 = fetch_xy_hdr_pq(x0 + 1u, y, texW, texH);
    uint3 p2 = fetch_xy_hdr_pq(x0 + 2u, y, texW, texH);
    uint3 p3 = fetch_xy_hdr_pq(x0 + 3u, y, texW, texH);
    store_quad(y * quadsPerRow + quadX, p0, p1, p2, p3);
}

uint3 fetch_linear(uint linearPixel, uint totalPixels, uint texW, uint texH) {
    if (linearPixel >= totalPixels) return uint3(0, 0, 0);
    uint y = linearPixel / dstWidth;
    uint x = linearPixel - y * dstWidth;
    return fetch_xy(x, y, texW, texH);
}

uint3 fetch_linear_hdr_pq(uint linearPixel, uint totalPixels, uint texW, uint texH) {
    if (linearPixel >= totalPixels) return uint3(0, 0, 0);
    uint y = linearPixel / dstWidth;
    uint x = linearPixel - y * dstWidth;
    return fetch_xy_hdr_pq(x, y, texW, texH);
}

// 1D fallback for arbitrary non-multiple-of-4 game window widths (SDR)
[numthreads(256, 1, 1)]
void main(uint3 gid : SV_DispatchThreadID) {
    uint quad = gid.x;
    if (quad >= totalQuads) return;

    uint texW = 1u, texH = 1u;
    if (exactCopy == 0u) {
        srcTex.GetDimensions(texW, texH);
    }

    uint totalPixels = dstWidth * dstHeight;
    uint base = quad * 4u;
    store_quad(quad,
               fetch_linear(base + 0u, totalPixels, texW, texH),
               fetch_linear(base + 1u, totalPixels, texW, texH),
               fetch_linear(base + 2u, totalPixels, texW, texH),
               fetch_linear(base + 3u, totalPixels, texW, texH));
}

// 1D fallback for arbitrary non-multiple-of-4 game window widths (HDR PQ)
[numthreads(256, 1, 1)]
void main_1d_hdr_pq(uint3 gid : SV_DispatchThreadID) {
    uint quad = gid.x;
    if (quad >= totalQuads) return;

    uint texW = 1u, texH = 1u;
    if (exactCopy == 0u) {
        srcTex.GetDimensions(texW, texH);
    }

    uint totalPixels = dstWidth * dstHeight;
    uint base = quad * 4u;
    store_quad(quad,
               fetch_linear_hdr_pq(base + 0u, totalPixels, texW, texH),
               fetch_linear_hdr_pq(base + 1u, totalPixels, texW, texH),
               fetch_linear_hdr_pq(base + 2u, totalPixels, texW, texH),
               fetch_linear_hdr_pq(base + 3u, totalPixels, texW, texH));
}
