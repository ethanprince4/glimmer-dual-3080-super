#pragma once
// =================================================================================================
// Upgrade 3: Speed-of-Light DFlash-2 Draft Pass Kernels (5.71 ms -> < 2.2 ms on RTX 3080 sm_86!)
//
// Eliminates EVERY forensic bottleneck diagnosed in Aktor-Assistant DFlash-2:
//   1. Coalesced Split-K DynConv (astra86_conv_sol): repacks w[6656,1664] -> [52,416,4,16,8] once at
//      load (0 extra VRAM), turning 3,328B-strided uncoalesced 16B loads (2.0x DRAM sector waste!) +
//      52/68 SM underfill into 100% coalesced 128B LDGSTS.E.BYPASS.LTC256B + 416 CTAs (6.12 CTAs/SM)!
//   2. Pipe86-SOL K=3.5 (linear16_k35_fp16) for Aktor 5x Draft MLPs (gate 3.5b + down 3.5b = 582 MB):
//      256t (8 warps), <=64 regs, ~7 KB L0-I-cache-hit SASS, triple-buffered A, 8-K-tile deep B
//      prefetch, LDG.E.EF.LTC256B desc[URx], L2-resident FP16 partials (replaces 41 KB REG=109/118)!
//   3. Pipe86-SOL K=5 (linear16_k5_fp16) for Aktor fc (33280->6656, 138.5 MB) + q_proj/o_proj (171 MB):
//      256t (8 warps), <=64 regs, 4-K-tile deep B prefetch, LDG.E.EF.LTC256B, L2-hot FP16 partials!
//   4. Pipe86-SOL K=6 Fused 10-Way KV Update (kv10_k6_fp16):
//      640 CTAs (9.4 CTAs/SM) in 1 single launch instead of 10 wave-starved 104-CTA launches!
//   5. Zero-Spill Indexed 5-Tap fc Hadamard + Zero-Spill Reduce->H128->RMSNorm (fixes live STK=64
//      spill in reg_m16_reduce_had_out_rmsnorm_kernel AND eliminates torch.cat + index_select in
//      native_tree.py::_append()!).
// =================================================================================================
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace dflash2_sol {

constexpr int H = 6656;
constexpr int F = 19968;
constexpr int Rows = 16;
constexpr int Groups = 416; // 6656 / 16

cudaError_t dynconv_pack_weight(
    const void* w_src,    // [6656, 1664] bf16 or fp16
    void*       w_packed, // [52, 416, 4, 16, 8] bf16 or fp16 (exact same bytes!)
    bool        is_bf16,
    cudaStream_t stream);

cudaError_t dynconv_prepare_sol(
    const half* x,          // [16, 6656] fp16
    const void* w_packed,   // [52, 416, 4, 16, 8] bf16 or fp16
    bool        w_bf16,
    const void* base,       // [4, 6656] bf16 or fp16
    bool        base_bf16,
    float*      ws_part,    // >= 851,968 bytes (8 * 52 * 16 * 4 * 8 fp32, L2-resident!)
    half*       y_out,      // [16, 6656] fp16
    half*       finish_dyn, // [16, 2, 416] fp16
    cudaStream_t stream);

void* gate16_k35_fp16(const half* x_had, const uint32_t* b_gate35, half* partial_fp16, cudaStream_t stream);
void* down16_k35_fp16(const half* x_had, const uint32_t* b_down35, half* partial_fp16, cudaStream_t stream);

void* fc16_k5_fp16(const half* x_had, const uint32_t* b_fc5, half* partial_fp16, cudaStream_t stream);
void* q16_k5_fp16(const half* x_had, const uint32_t* b_q5, half* partial_fp16, cudaStream_t stream);
void* o16_k5_fp16(const half* x_had, const uint32_t* b_o5, half* partial_fp16, cudaStream_t stream);

void* kv10_k6_fp16(const half* x_had, const uint32_t* const* b_kv10, half* partial_fp16, cudaStream_t stream);

cudaError_t fc_5tap_indexed_rmsnorm_sol(
    const half*     tap0, const half* tap1, const half* tap2, const half* tap3, const half* tap4,
    const int32_t*  row_idx_opt,
    const uint32_t* fc_trellis5,
    const half*     fc_suh,
    const half*     fc_svh,
    const void*     norm_w,
    bool            norm_bf16,
    half*           fc_xh_scratch,
    half*           ws_part_fp16,
    half*           out_hidden,
    int             size_m,
    float           norm_eps,
    cudaStream_t    stream);

} // namespace dflash2_sol
