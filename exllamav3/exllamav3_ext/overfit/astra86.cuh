#pragma once
// Standalone CUDA ABI for B=1 Muse-Glimmer-1.5-30B + Aktor-Assistant (DFlash-2) on sm_86.
// Merged from Astra Track 1 with DevCtx zero-allocation workspace & clean ATen bindings.
#if !defined(USE_ROCM)

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdint>
#include <cstddef>
#include <tuple>
#include <ATen/Tensor.h>
#include <c10/util/Optional.h>

namespace astra86 {

constexpr int H = 6656, F = 19968, V = 202112, RealV = 202048;
constexpr int Rows = 16, QH = 32, KVH = 2, HD = 128, Page = 256;
constexpr int Groups = H / 16, HeadTiles = V / 128;
constexpr int MaxK = 32, Fan = 32;
static_assert(H == 52 * 128 && F == 3 * H && HeadTiles == 1579, "Muse-Glimmer geometry invariant");

// Runtime weight [H, 1664] fp16/bf16, base [2, 2, H] fp16/bf16.
// Fuses Tensor-Core 6656x1664 GEMM + Group-16 2-tap prepare conv, emitting y [16, H] and finish [16, 2, 416].
cudaError_t conv_prepare(const half* x, const void* weight, bool w_bf16, const void* base,
                         bool base_bf16, half* y, half* finish, cudaStream_t stream);
cudaError_t conv_finish(const void* x, bool fp32, const void* base, bool base_bf16,
                        const half* finish, float* residual, cudaStream_t stream);

// Compact LM head: fused optional final FP32 RMSNorm + suh + H128 + 1579-CTA EXL3 GEMM (K in {4,5,6})
// + exact 1/sqrt(26) & tanh softcap 20 + exact full-vocab LSE + wanted target token logit gathering
// + 3-level deterministic 32-way Top-K merge (K <= 32).
void* head_dense(const half* had, const uint32_t* w, void* c, const half* svh,
                 int m, int bits, bool fp32, cudaStream_t stream);

struct Head {
    const void* x;          // [m, H], fp32 residual if norm != nullptr, normalized half otherwise
    const void* norm;       // optional final RMS weight [H] bf16 or half, no +1 offset
    bool norm_bf16;
    const uint32_t* w;      // [416, 12632, 8*bits] uint32
    const half* suh;
    const half* svh;
    int bits, m, vocab, k;  // bits in {4, 5, 6}; 1..16 rows; 1..32 winners
    bool raw_half;          // reproduce LinearEXL3's half boundary before scaling
    bool target;            // target: *1/sqrt(26), tanh softcap 20 with Linear rounding
    float scale, cap;       // extra selector transform; raw draft: 1, 0 unless configured
    bool selector_ties;     // DFlash2 lane/load order instead of lowest token id
    const int64_t* wanted;  // optional [m, count] token IDs
    float* selected;        // [m, count] transformed logits, invalid ID -> -inf
    int count;              // 0..16
    float* values;          // [m, k], descending
    int64_t* ids;           // [m, k]
    float* lse;             // optional [m] full-vocab logsumexp, NOT a shortlist reduction
};

size_t head_bytes(int m, int k);
cudaError_t head_compact(const Head& h, void* workspace, size_t bytes, cudaStream_t stream);

// Target QK-Norm + RoPE (with exact 2*pi reduction) + direct paged SWA write, OR NoPE QK-Norm + H32 Q rotation.
struct QKV {
    half* q;
    half* k;
    const half* v;
    const float* inv_freq;         // NEOX [64], null for global NoPE
    int base;                      // scalar position fallback
    const int32_t* positions;      // [1] starting position (if not null)
    const int32_t* ids;            // [16] absolute tree positions, e.g. base + depth
    int stride;                    // one rotary dimension for Muse
    const int32_t* prior;          // [1], pre-append length in this slot's coordinates
    const int32_t* pages;          // logical -> physical page, may be null for circular mode
    int page_count;                // bound, or physical ring pages if pages == nullptr
    half *cache_k, *cache_v;
};
cudaError_t prepare_qkv(const QKV& p, cudaStream_t stream, void** site = nullptr);

// Target Tree-16 Tensor-Core Flash-Decoding (double-buffered cp.async + ldmatrix, BLOCK_ROWS=64,
// FP16 SWA-2048 & Q4-H32 Global NoPE + fused output gate o *= sigmoid(g)).
// prior is BEFORE the 16 rows just appended.
struct Tree {
    const half* q;                 // [16, 32, 128]
    const void *k, *v;             // row stride 256 half (SWA) or 32 uint32 (Q4)
    const int32_t* pages;          // null ONLY for circular fp16
    const int32_t* prior;
    half* out;
    float *partial, *ml;           // [512, cap, 128], [512, cap, 2] contiguous
    const half *ks, *vs;           // Q4 scales [physical_tokens, 8], both null for SWA
    const int32_t* meta;           // [2, 16] mask, depth; null means causal triangle
    const half* gate;              // [16, 32, 128] sigmoid gate, null for ungated output
    int page_count, splits, cap;
    float scale;
    bool rotated_q = false;        // true when prepare_qkv already rotated Q for global Q4
};
struct TreeKernels { void *split, *combine; };
int tree_splits(bool q4, int pages, int cap);
cudaError_t tree_attention(const Tree& p, cudaStream_t stream, TreeKernels* sites = nullptr);

} // namespace astra86

// PyTorch / pybind11 host entry points (called from bindings.cpp)
std::tuple<at::Tensor, at::Tensor> astra86_conv_prepare_torch(
    const at::Tensor& x, const at::Tensor& w, const at::Tensor& base);

void astra86_conv_finish_torch(
    const at::Tensor& x, const at::Tensor& base, const at::Tensor& dyn, at::Tensor& residual);

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor> astra86_head_compact_torch(
    const at::Tensor& x,
    const at::Tensor& w,
    const at::Tensor& suh,
    const at::Tensor& svh,
    const c10::optional<at::Tensor>& norm,
    int k,
    bool target,
    bool raw_half,
    double scale,
    double cap,
    bool lse,
    const c10::optional<at::Tensor>& wanted);

#endif
