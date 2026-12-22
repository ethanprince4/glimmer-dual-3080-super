#pragma once

#if !defined(USE_ROCM)

#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <ATen/Tensor.h>
#include <c10/util/Optional.h>

// =================================================================================================
// Muse-Glimmer-1.5-30B + Aktor-Assistant (DFlash-2) Fused Norm / RoPE / DynConv / Selector Suite
//
// Overfit targets (sm_86 RTX 3080, hidden=6656 = 26 warps * 32 lanes * 8 elems, head_dim=128):
//   1. glimmer_sandwich_post_pre_norm         : Fuses post-norm + resid add + optional clamped
//                                               FP16 tap export + next pre-norm (104 sites/step)
//   2. glimmer_dflash2_dynconv_prepare_vec    : 128-bit vectorized group=16, taps=2 prepare conv
//   3. glimmer_dflash2_dynconv_finish_rmsnorm : 832-thread fused finish conv + resid add + next RMSNorm
//   4. glimmer_rope_qknorm_swa_write          : 39 SWA layers: 0-SMEM warp QK-norm + NeoX RoPE +
//                                               direct K/V SWA cache write (-39 k_update launches)
//   5. glimmer_nope_qknorm                    : 13 Global NoPE layers: single-launch unweighted
//                                               Q+K RMSNorm (-13 launches, zero dummy weights)
//   6. glimmer_dflash2_kv_rope_ring_write_all5: Single-launch weighted K-norm + RoPE + K/V ring
//                                               write across all 5 Aktor layers (-14 launches)
//   7. glimmer_dflash2_selector_tree_int4     : 128-bit int4 PCIe codebook gather for rank=256
//                                               (8x fewer PCIe read TLPs with EXL3_DFLASH2_HOST_CB=1)
//   8. glimmer_batched_verify_sample_splitv   : 256-CTA split-V int4 vectorized greedy/Gumbel sampler
// =================================================================================================

// 1. Fused Glimmer-1.5 Sandwich Post-Norm + Residual Add + Optional Tap Export + Pre-Norm
//    x [rows, dim] fp32 (in/out): x += rmsnorm(y, w_post, eps_post, bias_post)
//    tap_out (optional) [rows, dim] fp16: clamp(x, -65504, 65504) as fp16 (for DFlash-2 tap layers)
//    y_next_out (optional, when w_pre is defined) [rows, dim] fp16: rmsnorm(x, w_pre, eps_pre, bias_pre)
void glimmer_sandwich_post_pre_norm
(
    const at::Tensor& y,                       // [..., dim] fp16 or fp32
    at::Tensor& x_resid,                       // [..., dim] fp32 (updated in-place)
    const at::Tensor& w_post,                  // [dim] bf16 or fp16
    const c10::optional<at::Tensor>& w_pre,    // [dim] bf16 or fp16 (nullopt on final GPU split)
    const c10::optional<at::Tensor>& y_next,   // [..., dim] fp16 (required if w_pre defined)
    const c10::optional<at::Tensor>& tap_out,  // [..., dim] fp16 (optional DFlash-2 tap export)
    float eps_post,                            // 1e-8f on Glimmer-1.5
    float bias_post,                           // 1.0f on Glimmer-1.5
    float eps_pre,                             // 1e-5f on Glimmer-1.5
    float bias_pre                             // 1.0f on Glimmer-1.5
);

// 2. Vectorized 128-bit DFlash-2 DynConv Prepare (taps=2, group_size=16, hidden%8==0)
void glimmer_dflash2_dynconv_prepare_vec
(
    const at::Tensor& x,                       // [bsz, seqlen, hidden] fp16 contiguous
    const at::Tensor& dyn,                     // [bsz, seqlen, 2, hidden/16] fp16 (any strides)
    const at::Tensor& base,                    // [2, hidden] bf16 or fp16 contiguous
    at::Tensor& out                            // [bsz, seqlen, hidden] fp16 contiguous
);

// 3. Fused DFlash-2 DynConv Finish + FP32 Residual Add + Optional Next RMSNorm (832 threads for H=6656)
void glimmer_dflash2_dynconv_finish_rmsnorm
(
    const at::Tensor& y,                       // [bsz, seqlen, hidden] fp16 or fp32 contiguous
    const at::Tensor& dyn,                     // [bsz, seqlen, 2, hidden/16] fp16 (any strides)
    const at::Tensor& base,                    // [2, hidden] bf16 or fp16 contiguous
    at::Tensor& x_resid,                       // [bsz, seqlen, hidden] fp32 contiguous (in/out)
    const c10::optional<at::Tensor>& w_next,   // [hidden] bf16 or fp16 (optional)
    const c10::optional<at::Tensor>& y_next,   // [bsz, seqlen, hidden] fp16 contiguous
    float eps_next,                            // 1e-6f on Aktor-Assistant
    float bias_next                            // 0.0f on Aktor-Assistant
);

// 4. Glimmer-1.5 SWA-2048 Fused Unweighted QK-Norm + NeoX RoPE + Direct K/V Cache Write
//    - q: [bsz, q_len, 32, 128] fp16 (updated in-place)
//    - k: [bsz, q_len, 2, 128] fp16 (updated in-place if write_k_inplace, AND written to k_cache)
//    - v: [bsz, q_len, 2, 128] fp16 (written to v_cache)
//    - k_cache, v_cache: either paged [num_pages, page_size, 2, 128] (block_table != nullopt)
//                        or contiguous ring [max_bsz, kv_state_size, 2, 128] (block_table == nullopt)
//    - cache_seqlens: [bsz] int32 (write starts at cache_seqlens[b] + q_pos)
void glimmer_rope_qknorm_swa_write
(
    at::Tensor& q,
    at::Tensor& k,
    const at::Tensor& v,
    at::Tensor& k_cache,
    at::Tensor& v_cache,
    const at::Tensor& inv_freq,                // [64] fp32
    const at::Tensor& cache_seqlens,           // [bsz] int32
    const c10::optional<at::Tensor>& block_table,  // [bsz, max_pages] int32 (optional)
    const c10::optional<at::Tensor>& positions,    // [bsz] int32 (optional)
    const c10::optional<at::Tensor>& position_ids, // [bsz, q_len] int32 (optional, e.g. tree depths)
    int64_t position,
    int64_t page_size,
    float norm_eps,                            // 1e-5f
    float attn_factor                          // 1.0f
);

// 5. Glimmer-1.5 Global NoPE Single-Launch Unweighted Q + K RMSNorm (head_dim=128)
void glimmer_nope_qknorm
(
    at::Tensor& q,                             // [bsz, q_len, n_q, 128] fp16 (in-place)
    at::Tensor& k,                             // [bsz, q_len, n_kv, 128] fp16 (in-place)
    float norm_eps                             // 1e-5f
);

// 6. Aktor-Assistant Single-Launch All-5-Layer Weighted K-Norm + NeoX RoPE + SWA Ring Write
//    Reads output of 10-matrix K=6 mgemm: kv_all [10, seqlen, 8, 128] fp16
//    (slots 2*L = K_L, 2*L+1 = V_L for L in 0..4) and writes directly into all 5 layers' rings.
void glimmer_dflash2_kv_rope_ring_write_all5
(
    const at::Tensor& kv_all,                  // [10, seqlen, 8, 128] (or [10, seqlen, 1024]) fp16
    const at::Tensor& k_norm_ptrs,             // [5] int64 device pointers to bf16 or fp16 [128]
    const at::Tensor& k_ring_ptrs,             // [5] int64 device pointers to fp16 [kv_state_size, 8, 128]
    const at::Tensor& v_ring_ptrs,             // [5] int64 device pointers to fp16 [kv_state_size, 8, 128]
    const at::Tensor& inv_freq,                // [64] fp32
    const at::Tensor& cache_seqlens,           // [1] int32 (RoPE start pos)
    const at::Tensor& ring_write_pos,          // [1] int32 (ring write offset = pos - window_beg)
    bool norm_is_bf16,
    float norm_eps,                            // 1e-6f
    float norm_constant_bias,                  // 0.0f
    float attn_factor                          // 1.0f
);

// 7. 128-bit Vectorized PCIe Codebook Gather Tree-16 Selector (drop-in for dflash2_selector_tree)
void glimmer_dflash2_selector_tree_int4
(
    const at::Tensor& unary,
    const at::Tensor& cands,
    const at::Tensor& gate,
    const at::Tensor& pred_cb,
    const at::Tensor& succ_cb,
    const at::Tensor& anchor,
    double temp_scale,
    int64_t tree_size,
    bool force_spine,
    at::Tensor& out_ids,
    at::Tensor& out_parent,
    at::Tensor& out_depth,
    at::Tensor& out_tree_meta,
    const c10::optional<at::Tensor>& hint_tokens,
    int64_t hint_match_len
);

// 8. 256-CTA Split-V 128-bit Vectorized Verify Sampler (drop-in for batched_verify_sample)
void glimmer_batched_verify_sample_splitv
(
    const at::Tensor& logits,
    int64_t vocab_size,
    double temperature,
    uint64_t rng_seed,
    at::Tensor& out_ids
);

#endif
