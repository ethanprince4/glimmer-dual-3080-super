#pragma once

#if !defined(USE_ROCM)

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <ATen/Tensor.h>
#include <c10/util/Optional.h>

// =================================================================================================
// Muse-Glimmer-1.5-30B + Aktor-Assistant (DFlash-2) Overfitted sm_86 Tensor-Core Flash-Decoding
//
// Key upgrades over BOTH triton_paged.py (BLOCK_ROWS=32) AND SIMT exl3_tree_attn_sm86.cu (8 rows/CTA):
//   1. Tensor Core mma.sync.aligned.m16n8k16 with BLOCK_ROWS=64 (4 warps * 16 rows/warp):
//      - Muse-Glimmer (GQA=16, q_len=16 -> 256 rows/kv_head): ONLY 4 row-blocks (2x LESS KV DRAM
//        traffic than Triton's BLOCK_ROWS=32, 8x LESS than SIMT!)
//      - Aktor-Assistant (GQA=4, q_len=16 -> 64 rows/kv_head): ONLY 1 row-block (reads KV ONCE!)
//   2. Fixes all 4 gaps in exl3_tree_attn_sm86.cu:
//      - Exact total_k_len = cache_seqlens[b] + kv_append_len (matches ExLlamaV3 convention)
//      - Exact per-node SWA-2048 depth masking: q_eff = prefix_len + tree_meta[q_len + qi]
//      - Fused full output gate o *= sigmoid(g) in combine kernel (-52 launches, -13.6 MB DRAM)
//      - Bidirectional non-causal SWA mode (window_left=2047, window_right=2047) for Aktor-Assistant
//   3. Zero-Triton pure CUDA sm_86, 100% CUDA-Graph capture safe (uses pre-allocated DevCtx WS
//      or caller-provided static workspace; zero host sync, zero JIT compile latency).
//   4. Supports BOTH:
//      - FP16 Paged / SWA-Ring KV Cache (39 Glimmer SWA layers + 5 Aktor SWA layers)
//      - Q4 Hadamard-32 Paged KV Cache (13 Glimmer Global NoPE layers; 5-stage warp H32 butterfly)
// =================================================================================================

// Mode 1: FP16 Paged or Contiguous SWA-Ring Flash-Decoding (Tree-16 / Causal / Bidirectional)
void glimmer_tree_attn_fp16_tc
(
    const at::Tensor& q,                           // [bsz, q_len, n_q_heads, 128] fp16
    const at::Tensor& k_cache,                     // paged [num_pages, page_size, n_kv, 128] or ring [bsz, ring, n_kv, 128]
    const at::Tensor& v_cache,                     // same layout as k_cache
    const c10::optional<at::Tensor>& block_table,  // [bsz, max_pages] int32 (nullopt -> contiguous ring)
    const at::Tensor& cache_seqlens,               // [bsz] int32 (past_len before kv_append_len)
    const c10::optional<at::Tensor>& tree_meta,    // [2 * q_len] int32 (nullopt -> standard causal/bidir)
    const c10::optional<at::Tensor>& gate,         // [bsz, q_len, n_q_heads, 128] or [bsz, q_len, n_q*128] fp16 (optional full gate)
    at::Tensor& out,                               // [bsz, q_len, n_q_heads, 128] or [bsz, q_len, n_q*128] fp16
    int64_t kv_append_len,                         // normally q_len (tokens just appended at cache_seqlens[b])
    int64_t page_size,                             // 256 (ignored if block_table == nullopt)
    int64_t window_left,                           // 2047 for SWA-2048, -1 for full attention
    int64_t window_right,                          // 0 for causal, 2047 for Aktor bidirectional, -1 for unbounded
    bool is_causal,                                // true for Glimmer, false for Aktor
    float sm_scale,                                // 3.87 / sqrt(128) for Glimmer, 1 / sqrt(128) for Aktor
    int64_t num_splits                             // 0 = auto (up to 16); explicit >0 for fixed graph grid
);

// Mode 2: Q4 Hadamard-32 Paged Flash-Decoding (Glimmer 13 Global NoPE layers, k_bits=4, v_bits=4)
void glimmer_tree_attn_q4_tc
(
    const at::Tensor& q,                           // [bsz, q_len, n_q_heads, 128] fp16
    const at::Tensor& k_qwords,                    // [num_pages, page_size, n_kv * 16] int32/uint32
    const at::Tensor& k_scales,                    // [num_pages, page_size, n_kv * 4] fp16
    const at::Tensor& v_qwords,                    // [num_pages, page_size, n_kv * 16] int32/uint32
    const at::Tensor& v_scales,                    // [num_pages, page_size, n_kv * 4] fp16
    const at::Tensor& block_table,                 // [bsz, max_pages] int32
    const at::Tensor& cache_seqlens,               // [bsz] int32 (past_len before kv_append_len)
    const c10::optional<at::Tensor>& tree_meta,    // [2 * q_len] int32 (optional)
    const c10::optional<at::Tensor>& gate,         // [bsz, q_len, n_q_heads * 128] fp16 (optional full gate)
    at::Tensor& out,                               // [bsz, q_len, n_q_heads * 128] fp16
    int64_t kv_append_len,                         // normally q_len
    int64_t page_size,                             // 256
    float sm_scale,                                // 3.87 / sqrt(128) for Glimmer
    int64_t num_splits                             // 0 = auto (up to 16)
);

#endif
