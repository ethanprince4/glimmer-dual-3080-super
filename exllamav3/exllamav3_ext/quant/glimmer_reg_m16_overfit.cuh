#pragma once

#if !defined(USE_ROCM)

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <ATen/Tensor.h>
#include <c10/util/Optional.h>
#include "../graph.cuh"

// =================================================================================================
// Muse-Glimmer-1.5-30B + Aktor-Assistant (DFlash-2) Overfitted sm_86 (RTX 3080 68-SM / 5MB L2)
// Register-Staged Warp-Shuffle EXL3 GEMM Suite
//
// Phase-2A: L2-Resident Glimmer MLP (W2T4 ks=1 Direct-Epilogue Gate+Up -> 0 partials spill;
//           FP16-partial Split-K Down/O/QKVG -> keeps partials <= 2.77 MB < 5 MB RTX 3080 L2)
// Phase-2C: Complete Aktor-Assistant Coverage:
//           - K=5 (dq8_5bits_reg, shfl40) for fc (33280x6656), q_proj, o_proj
//           - K=6 (dq8_6bits_reg, shfl48) split-K gemm & mgemm for k_proj/v_proj (incl. 10x all-5 KV!)
//           - Heterogeneous 3.5b/4.0b/3.5b fused GatedMLP (Aktor layers 0..4)
// Phase-2E: Zero-torch.cat 5-Tap DFlash-2 fc input Hadamard + fused fc reduce->RMSNorm
// Phase-2G: Fused 6-bit Glimmer lm_head (in-epilogue pre_scale + softcap, AND 136-CTA persistent
//           Top-16 Draft / Top-64+top_p+temp Verify with ZERO 6.5 MB logit materialization!)
// =================================================================================================

bool exl3_gemm_reg_m16_overfit_try_launch
(
    const half* A_ptr,
    const uint16_t* B_ptr,
    void* C_ptr,
    const half* suh_ptr,
    half* A_had_ptr,
    const half* svh_ptr,
    int size_m,
    int size_k,
    int size_n,
    int K,
    bool half_k,
    int cb,
    bool c_fp32,
    int device,
    int cc,
    int num_sms,
    cudaStream_t stream,
    Graph* graph
);

bool exl3_mgemm_reg_m16_overfit_try_launch
(
    const half* A_ptr,
    const uint16_t** B_ptr_ptr,
    void* C_ptr,
    const half** suh_ptr_ptr,
    half* A_had_ptr,
    const half** svh_ptr_ptr,
    int size_m,
    int size_k,
    int size_n,
    int bszm_in,
    int bszm_out,
    int K,
    bool half_k,
    int cb,
    bool c_fp32,
    const int* size_n_list_ptr,
    const uintptr_t* c_list_ptr,
    const int* n_stride_list_ptr,
    const int* had_src_list_ptr,
    int num_had_src,
    int n_div,
    int device,
    int cc,
    int num_sms,
    cudaStream_t stream,
    Graph* graph
);

// Supports BOTH homogeneous Glimmer (4.0/4.0/4.0) AND heterogeneous Aktor (3.5/4.0/3.5)!
// gu_fp16_ptr: caller's static [2, size_m, interm_size] fp16 buffer (BC_GatedMLP::gu) for ks=1 direct epilogue.
bool exl3_mlp_reg_m16_overfit_try_launch
(
    const half* x_ptr,
    const uint16_t* B_gate,
    const half* suh_gate,
    const half* svh_gate,
    const uint16_t* B_up,
    const half* suh_up,
    const half* svh_up,
    const uint16_t* B_down,
    const half* suh_down,
    const half* svh_down,
    half* guh_ptr,
    half* gu_fp16_ptr,
    half* down_xh_ptr,
    void* d_ptr,
    int size_m,
    int hidden_size,
    int interm_size,
    int K_gate,
    bool half_k_gate,
    int K_up,
    bool half_k_up,
    int K_down,
    bool half_k_down,
    bool c_fp32,
    int device,
    cudaStream_t stream,
    Graph* graph
);

// Zero-torch.cat DFlash-2 5-tap fc + hidden_norm:
// Reads 5 separate tap tensors [1, M, 6656] fp16 directly, runs 5-bit fc (33280x6656) + hidden_norm -> out [1, M, 6656] fp16
void glimmer_dflash2_fc_5tap_rmsnorm
(
    const at::Tensor& tap0,
    const at::Tensor& tap1,
    const at::Tensor& tap2,
    const at::Tensor& tap3,
    const at::Tensor& tap4,
    const at::Tensor& fc_trellis,
    const at::Tensor& fc_suh,
    const at::Tensor& fc_svh,
    const at::Tensor& norm_weight,
    at::Tensor& fc_xh_scratch,    // static [M, 33280] fp16
    at::Tensor& out_hidden,       // [1, M, 6656] fp16
    float norm_eps
);

// Fused Glimmer 6-bit lm_head with in-epilogue pre_scale + softcap (eliminates 25.9 MB DRAM + 2 launches)
void glimmer_lm_head_6bit_softcap
(
    const at::Tensor& x_norm,     // [1, M, 6656] fp16
    const at::Tensor& trellis,    // [416, 12632, 96] int16 (6-bit, N=202112)
    const at::Tensor& suh,
    const at::Tensor& svh,
    at::Tensor& x_had,            // static [M, 6656] fp16
    at::Tensor& logits_out,       // [1, M, 202112] fp16 or fp32
    float pre_scale,              // 0.196116135f
    float softcap                 // 20.0f (0.0f disables)
);

// 136-CTA Persistent Fused 6-bit lm_head -> Exact Top-16 (DFlash-2 Draft M=15, ZERO 6.1 MB logit write!)
void glimmer_lm_head_6bit_draft_topk16
(
    const at::Tensor& x_norm,     // [1, M, 6656] fp16 (M <= 16, typically 15)
    const at::Tensor& trellis,    // 6-bit lm_head trellis
    const at::Tensor& suh,
    const at::Tensor& svh,
    at::Tensor& x_had,            // static [M, 6656] fp16
    at::Tensor& out_unary,        // [1, M, 16] fp32
    at::Tensor& out_cands,        // [1, M, 16] int64
    int64_t vocab_size,           // 202048
    float scale,                  // dflash output_multiplier (1.0f)
    float softcap                 // dflash topk_cap (0.0f)
);

// 136-CTA Persistent Fused 6-bit lm_head -> Exact Verify Sample (M=16, ZERO 6.5 MB logit write!)
// Supports:
//   - top_k == 1 or temperature <= 1e-6: greedy argmax (exact)
//   - top_k in [2..64] (e.g. Meta default top_k=64, top_p=0.95, temperature=1.0, min_p=0.0): exact Top-64 + nucleus sample!
//   - top_k == 0, top_p >= 1.0, min_p == 0.0: exact Gumbel-max over full 202,048 vocab in epilogue!
void glimmer_lm_head_6bit_verify_sample
(
    const at::Tensor& x_norm,     // [1, M, 6656] fp16 (M <= 16)
    const at::Tensor& trellis,
    const at::Tensor& suh,
    const at::Tensor& svh,
    at::Tensor& x_had,            // static [M, 6656] fp16
    at::Tensor& out_ids,          // [M] int64
    int64_t vocab_size,           // 202048
    float pre_scale,              // 0.196116135f
    float softcap,                // 20.0f
    float temperature,
    int top_k,                    // 0, 1, or 2..64
    float top_p,
    float min_p,
    uint64_t rng_seed
);

#endif
