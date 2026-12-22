#pragma once

#if !defined(USE_ROCM)

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <ATen/Tensor.h>
#include <c10/util/Optional.h>

// =================================================================================================
// Muse-Glimmer-1.5-30B + Aktor-Assistant (DFlash-2) Overfitted sm_86 Tensor-Core Sparse LM Head
//
// Replaces SparseHead.topk() (FP16 hgemm 218 MB + 983 KB FP32 logits + torch.topk) AND replaces
// full 6-bit lm_head (1,009 MB -> ~1.55 ms) during DFlash-2 draft (M <= 16, typically M = 15):
//   - Reads ONLY weight_i8 [K, N_alloc] (109 MB at N_active=16384 -> 9.2x LESS DRAM than 6-bit head!)
//   - Group-128 scale factoring: accumulates exact int8 weights in FP32 via sm_86 mma.m16n8k16,
//     multiplies by weight_scale[grp, n] ONCE per 128-K group (8x fewer scale ops, zero FP16 loss!)
//   - L2::evict_first cp.async_stream for weight_i8 keeps A (213 KB) & scales (1.7 MB) L2-resident
//   - 136-CTA persistent Top-16 epilogue: ZERO global logit materialization, applies monotone
//     head/draft transforms ONLY to the 16 winning logits per row, maps cols[idx] -> vocab IDs!
//   - 100% CUDA-Graph capture safe (uses pre-allocated DevCtx workspace, zero cudaMalloc/host sync)
//   - Expected latency at N_active=16384, M=15 on RTX 3080: ~175-195 us (vs ~1,550 us full head!)
// =================================================================================================

void glimmer_sparse_head_m16_topk16
(
    const at::Tensor& x,                       // [..., K] fp16 contiguous (M = numel/K <= 16, K % 128 == 0)
    const at::Tensor& weight_i8,               // [K, N_alloc] int8 contiguous (N_alloc % 128 == 0)
    const at::Tensor& weight_scale,            // [K/128, N_alloc] fp16 contiguous
    const c10::optional<at::Tensor>& bias,     // [N_alloc] fp32 contiguous (optional)
    const at::Tensor& cols,                    // [>= N_active] int64 vocab IDs
    int64_t n_active,                          // active columns (<= N_alloc)
    int64_t vocab_size,                        // unpadded vocab size (202048); cols >= vocab_size filtered
    at::Tensor& out_unary,                     // [..., 16] fp32 contiguous
    at::Tensor& out_cands,                     // [..., 16] int64 contiguous
    float head_pre_scale,                      // 1.0f when raw_unscaled=True (Muse-Glimmer DFlash-2)
    float head_softcap,                        // 0.0f when raw=True
    float head_post_scale,                     // 1.0f
    float draft_scale,                         // output_multiplier (1.0f)
    float draft_softcap                        // topk_cap (0.0f)
);

#endif
