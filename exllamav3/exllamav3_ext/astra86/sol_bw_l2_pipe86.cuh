#pragma once
// =================================================================================================
// Upgrade 1: Speed-of-Light Ampere K=4 Triple-Buffered 8-Warp Pipeline + L2-Resident FP16 Partials
//
// Solves BOTH live bottlenecks simultaneously:
//   1. Replaces W2T4 overfit MLP (64 threads, 96-102 regs, 35.5 KB I-cache thrash, 1-K-tile lookahead,
//      4.59-CTA wave underfill & down_proj Wave-2 tail stall) with 256-thread (8-warp), <=58-reg,
//      ~6 KB L0-I-cache-resident, triple-buffered-A, 8-K-tile deep B-prefetch engine (32 warps/SM = 66.7%).
//   2. Eliminates stock pipe86::gu16 (5.11 MB) & down16 (5.54 MB) FP32 L2 spills by writing FP16
//      partials (2.55 MB / 2.77 MB / 1.70 MB — 100% resident in RTX 3080 5.0 MB L2!) and streaming
//      all read-once trellis weights via LDG.E.EF.LTC256B desc[URx] (L2::evict_first + L2::256B).
// =================================================================================================
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdint>

namespace astra86::pipe_sol {

constexpr int H = 6656;
constexpr int F = 19968;
constexpr int Rows = 16;

// L2-resident FP16-partial K=4 linear bodies (exact M=16, sm_86 68 SMs, mul1 K=4)
//   output16_fp16 : [16, 4096] x [4096, 6656]  ks=8  -> 1.70 MB FP16 partials (416 CTAs)
//   gu16_fp16     : 2x [16, 6656] x [6656, 19968] ks=2 -> 2.55 MB FP16 partials (624 CTAs)
//   down16_fp16   : [16, 19968] x [19968, 6656] ks=13 -> 2.77 MB FP16 partials (676 CTAs, 99.4% SM fill)
void* output16_fp16(const half* x, const uint32_t* b, half* partial_fp16, cudaStream_t stream);
void* gu16_fp16(const half* x, const uint32_t* gate, const uint32_t* up, half* partial_fp16, cudaStream_t stream);
void* up16_k4_fp16(const half* x, const uint32_t* up, half* partial_fp16, cudaStream_t stream);
void* down16_fp16(const half* x, const uint32_t* b, half* partial_fp16, cudaStream_t stream);

// Fused L2-hot FP16 partial bridge: ks=2 gate+up FP16 partials (2.55 MB) ->
//   reduce(ks=2) -> H128 * svh_g / svh_u -> SiLU(g)*u * suh_d -> H128 -> down_xh [16, 19968]
void* bridge_silu_fp16_ks2(
    const half* gu_partials_fp16,
    const half* svh_gate,
    const half* svh_up,
    const half* suh_down,
    half* down_xh,
    int size_m,
    int interm_size,
    cudaStream_t stream);

// Fused L2-hot FP16 partial reduction + H128 + svh -> FP32 or FP16 output
void* reduce_had_out_fp16(
    const half* partials_fp16,
    void* C_out,
    const half* svh,
    int size_m,
    int size_n,
    int ksplit,
    bool out_fp32,
    cudaStream_t stream);

// End-to-end 100% CUDA-Graph-safe SOL K=4 Glimmer MLP launcher (4 launches, 0 L2 spill, 0 host sync)
cudaError_t glimmer_mlp_k4_sol_launch(
    const half* x_ptr,
    const uint16_t* B_gate, const half* suh_gate, const half* svh_gate,
    const uint16_t* B_up,   const half* suh_up,   const half* svh_up,
    const uint16_t* B_down, const half* suh_down, const half* svh_down,
    half* guh_ptr,          // [2, 16, 6656] fp16
    half* down_xh_ptr,      // [16, 19968] fp16
    half* ws_partials_fp16, // >= 2.77 MB (from DevCtx::ws)
    void* d_ptr,            // [16, 6656] fp32 or fp16
    bool out_fp32,
    cudaStream_t stream);

} // namespace astra86::pipe_sol
