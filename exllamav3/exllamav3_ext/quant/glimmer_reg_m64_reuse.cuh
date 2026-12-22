#pragma once

#if !defined(USE_ROCM)

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include "../graph.cuh"

// =================================================================================================
// Multi-M Weight-Reusing sm_86 EXL3 GEMM / MGEMM / Fused MLP / 6-bit LM Head (M = 17..64)
//
// Breaks the M <= 16 speculative & multi-agent fleet ceiling with ZERO extra GDDR6X weight reads
// and ZERO extra trellis dequantization:
//   - Dequantizes each 16x16 EXL3 mul1 trellis tile ONCE in registers (0 SMEM for B)
//   - Loops MTILES in {2 (M=17..32), 3 (M=33..48), 4 (M=49..64)} M=16 activation tiles through
//     mma.sync.m16n8k16 against the SAME in-register (fb0, fb1) B-fragment
//   - Folds FP16 MMA accumulators into FP32 every 4 K-chunks (256 K-elements) -> eliminates the
//     cooperative exl3_gemm_inner.cuh EXL3_GEMM_H_ACC=1 long-K FP16 overflow NaN bug on K=19968!
//   - Direct-epilogue ks=1 Gate+Up MLP and 6-bit wide lm_head reuse sh_a (0 split-K partials)
//   - Gated by EXL3_REG_M64_REUSE (default 1 on CUDA Ampere sm_86)
// =================================================================================================

bool exl3_gemm_reg_m64_reuse_enabled();

bool exl3_gemm_reg_m64_reuse_try_launch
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

bool exl3_mgemm_reg_m64_reuse_try_launch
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

bool exl3_mlp_reg_m64_reuse_try_launch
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

#endif
