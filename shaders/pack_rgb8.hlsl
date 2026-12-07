// pack_rgb8.hlsl — Zero-CPU-Pixel-Loop GPU Pack Compute Shader
// Optimized for Qualcomm Adreno X1-45:
//   - main_2d ([16,16,1]): ZERO integer divisions + coalesced 2D texture-cache tile access (dstWidth % 4 == 0)
//   - main    ([256,1,1]): 1D fallback for odd/non-multiple-of-4 widths
//   - Reads directly from WGC BGRA8 texture using (cropLeft, cropTop) offset (zero extra GPU copy!)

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

uint3 fetch_xy(uint x, uint y, uint texW, uint texH) {
    float3 rgb;
    if (exactCopy != 0u) {
        rgb = srcTex.Load(int3(int(cropLeft + x), int(cropTop + y), 0)).rgb;
    } else {
        float2 localUv = (float2(x, y) + 0.5f) / float2(dstWidth, dstHeight);
        float2 uv = (float2(cropLeft, cropTop) + localUv * float2(srcWidth, srcHeight)) / float2(texW, texH);
        rgb = srcTex.SampleLevel(linearClamp, uv, 0.0f).rgb;
    }
    return (uint3)clamp(rgb * 255.0f + 0.5f, 0.0f, 255.0f);
}

// Fast 2D coalesced path for all standard resolutions (dstWidth % 4 == 0): ZERO integer divisions!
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

    uint w0 = (p0.r) | (p0.g << 8u) | (p0.b << 16u) | (p1.r << 24u);
    uint w1 = (p1.g) | (p1.b << 8u) | (p2.r << 16u) | (p2.g << 24u);
    uint w2 = (p2.b) | (p3.r << 8u) | (p3.g << 16u) | (p3.b << 24u);

    uint quad = y * quadsPerRow + quadX;
    outRgb8.Store3(quad * 12u, uint3(w0, w1, w2));
}

uint3 fetch_linear(uint linearPixel, uint totalPixels, uint texW, uint texH) {
    if (linearPixel >= totalPixels) {
        return uint3(0, 0, 0);
    }
    uint y = linearPixel / dstWidth;
    uint x = linearPixel - y * dstWidth;
    return fetch_xy(x, y, texW, texH);
}

// 1D fallback for arbitrary non-multiple-of-4 game window widths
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

    uint3 p0 = fetch_linear(base + 0u, totalPixels, texW, texH);
    uint3 p1 = fetch_linear(base + 1u, totalPixels, texW, texH);
    uint3 p2 = fetch_linear(base + 2u, totalPixels, texW, texH);
    uint3 p3 = fetch_linear(base + 3u, totalPixels, texW, texH);

    uint w0 = (p0.r) | (p0.g << 8u) | (p0.b << 16u) | (p1.r << 24u);
    uint w1 = (p1.g) | (p1.b << 8u) | (p2.r << 16u) | (p2.g << 24u);
    uint w2 = (p2.b) | (p3.r << 8u) | (p3.g << 16u) | (p3.b << 24u);

    outRgb8.Store3(quad * 12u, uint3(w0, w1, w2));
}
