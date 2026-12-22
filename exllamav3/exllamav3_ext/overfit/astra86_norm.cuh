#pragma once
#include "astra86_warp.cuh"

namespace astra86 {

constexpr int NormThreads = 1024;

A86_D float squares(float4 v, float s = 0.f) {
    s = fmaf(v.x, v.x, s);
    s = fmaf(v.y, v.y, s);
    s = fmaf(v.z, v.z, s);
    return fmaf(v.w, v.w, s);
}

A86_D float inverse_rms(float s, float eps, float* sm) {
    s = warp_sum(s);
    if (!laneid()) sm[threadIdx.x >> 5] = s;
    __syncthreads();
    s = warp_sum(sm[laneid()]);
    __syncthreads();
    return rsqrtf(s / float(H) + eps);
}

A86_D float4 weighted(float4 a, const void* w, int c, bool bf, float bias, float inv) {
    return make_float4(a.x * (weight(w, c, bf) + bias) * inv,
                       a.y * (weight(w, c + 1, bf) + bias) * inv,
                       a.z * (weight(w, c + 2, bf) + bias) * inv,
                       a.w * (weight(w, c + 3, bf) + bias) * inv);
}

A86_D float4 rounded(float4 a) {
    return make_float4(round_half(a.x), round_half(a.y), round_half(a.z), round_half(a.w));
}

} // namespace astra86
