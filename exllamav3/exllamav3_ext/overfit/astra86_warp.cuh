#pragma once
#include "astra86.cuh"
#include "astra86_layout.cuh"
#include <cuda_bf16.h>
#include <math_constants.h>

namespace astra86 {

#define A86_D __device__ __forceinline__
constexpr uint32_t Full = 0xffffffffu;

A86_D int laneid() { return threadIdx.x & 31; }

A86_D float warp_sum(float v) {
    #pragma unroll
    for (int i = 16; i; i >>= 1) v += __shfl_xor_sync(Full, v, i);
    return v;
}

A86_D float warp_max(float v) {
    #pragma unroll
    for (int i = 16; i; i >>= 1) v = fmaxf(v, __shfl_xor_sync(Full, v, i));
    return v;
}

A86_D float h32(float x) {
    #pragma unroll
    for (int i = 1; i < 32; i *= 2)
        x = fmaf(x, (laneid() & i) ? -1.f : 1.f, __shfl_xor_sync(Full, x, i));
    return x * 0.17677669529663688f;
}

A86_D float4 had128(float4 v) {
    float a = v.x + v.y, b = v.x - v.y, c = v.z + v.w, d = v.z - v.w;
    return make_float4(h32(a + c) * .5f, h32(b + d) * .5f, h32(a - c) * .5f, h32(b - d) * .5f);
}

A86_D float4 scale4(float4 x, float4 y) { return make_float4(x.x * y.x, x.y * y.y, x.z * y.z, x.w * y.w); }

A86_D float4 read4(const half* p) {
    const auto* q = reinterpret_cast<const half2*>(p);
    float2 lo = __half22float2(q[0]), hi = __half22float2(q[1]);
    return make_float4(lo.x, lo.y, hi.x, hi.y);
}

A86_D void write4(half* p, float4 x) {
    auto* q = reinterpret_cast<half2*>(p);
    q[0] = __floats2half2_rn(x.x, x.y);
    q[1] = __floats2half2_rn(x.z, x.w);
}

A86_D float round_half(float f) { return __half2float(__float2half_rn(f)); }

// Matches Triton _rot_h32 FP16 rounding semantics (8 lanes per H32 group).
A86_D float rot8(float x) {
    #pragma unroll
    for (int s = 1; s <= 4; s *= 2) x = ((laneid() & s) ? -x : x) + __shfl_xor_sync(Full, x, s);
    return round_half(x * 0.1767578125f);
}

A86_D float4 rotated_half4(float4 y) {
    float a = round_half(y.x), b = round_half(y.y), c = round_half(y.z), d = round_half(y.w);
    return make_float4(rot8((a + b) + (c + d)), rot8((a - b) + (c - d)),
                       rot8((a + b) - (c + d)), rot8((a - b) - (c - d)));
}

A86_D float weight(const void* p, int i, bool bf16) {
    return bf16 ? __bfloat162float(static_cast<const __nv_bfloat16*>(p)[i])
                : __half2float(static_cast<const half*>(p)[i]);
}

A86_D void cp16(void* dst, const void* src, bool valid) {
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(dst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(addr), "l"(src), "r"(valid ? 16 : 0) : "memory");
}

A86_D void commit_async() { asm volatile("cp.async.commit_group;" ::: "memory"); }
A86_D void wait_one() { asm volatile("cp.async.wait_group 1;" ::: "memory"); }
A86_D void wait_all() { asm volatile("cp.async.wait_group 0;" ::: "memory"); }

A86_D uint4 matrix4(const void* ptr) {
    uint4 a;
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(a.x), "=r"(a.y), "=r"(a.z), "=r"(a.w) : "r"(addr));
    return a;
}

A86_D void mma_f32(uint4 a, uint2 b, float4& c) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                 "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                 : "+f"(c.x), "+f"(c.y), "+f"(c.z), "+f"(c.w)
                 : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b.x), "r"(b.y));
}

A86_D void mma_half(uint4 a, uint2 b, uint2& c) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
                 "{%0,%1},{%2,%3,%4,%5},{%6,%7},{%0,%1};"
                 : "+r"(c.x), "+r"(c.y)
                 : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b.x), "r"(b.y));
}

A86_D uint32_t pack2(float x, float y) {
    return __half_as_ushort(__float2half_rn(x)) | (uint32_t(__half_as_ushort(__float2half_rn(y))) << 16);
}

A86_D float low(uint32_t x) { return __half2float(__ushort_as_half(static_cast<unsigned short>(x))); }
A86_D float high(uint32_t x) { return low(x >> 16); }

} // namespace astra86
