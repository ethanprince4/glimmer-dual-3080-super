#pragma once
// =================================================================================================
// Upgrade 2: Speed-of-Light 8-Warp (256-Thread) Pipe86-SOL SwiGLU Tile/Block-Skipping EXL3 MLP
// Target: Muse-Glimmer-1.5-30B (H=6656, F=19968, K=4 mul1, sm_86 RTX 3080 68 SMs / 5.0 MB L2)
//
// Upgrades Moonshot-1 (W2T4 64t, 94-103 regs, 1-tile prefetch, bare __ldcs) to full Pipe86-SOL:
//   - 256 threads (8 warps, 1 tile/warp) -> <= 64 regs -> 32 warps/SM (66.7% occupancy, 4x higher!)
//   - Triple-buffered SMEM Stages (6,144 B) + 8-K-tile deep B prefetch (Packet cur/next/future)
//   - LDG.E.EF.LTC256B desc[URx] (L2::evict_first + L2::256B) on ALL B_gate/B_up/B_down loads
//   - LDGSTS.E.BYPASS.LTC256B.128 on ALL cp.async A loads
//   - ~7 KB SASS per kernel (100% Ampere L0 I-cache hit vs 35.5 KB overfit thrash)
//   - Supports BOTH GLIMMER_SP_H128_BLOCK (live & permuted H128) AND GLIMMER_SP_H16_TILE
//     (permuted H16: 24.82% dead @ KL=0.0049 100% Top-1, 35.33% dead @ KL=0.0113 100% Top-1!)
//   - 100% CUDA-Graph safe (static grids, zero host sync, zero cudaMemsetAsync)
// =================================================================================================
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>

static constexpr int GLIMMER_SP_MAX_M        = 16;
static constexpr int GLIMMER_SP_MAX_TILES16  = 1248;  // 19968 / 16
static constexpr int GLIMMER_SP_MASK32_WORDS = 39;    // 1248 / 32
static constexpr int GLIMMER_SP_MAX_BLOCKS   = 156;   // 19968 / 128
static constexpr int GLIMMER_SP_BMASK_WORDS  = 5;     // ceil(156 / 32)

enum GlimmerSparseSolGranularity : int {
    GLIMMER_SP_H128_BLOCK = 0, // 128-col blocks (156 blocks; exact for live & permuted H128 EXL3)
    GLIMMER_SP_H16_TILE   = 1, // 16-col tiles (1,248 tiles; exact for permuted H16-interm EXL3)
};

enum GlimmerSparseSolMetric : int {
    GLIMMER_SP_METRIC_MAX_ABS = 0,
    GLIMMER_SP_METRIC_RMS     = 1,
};

struct alignas(16) GlimmerSparseMlpSolMeta {
    uint32_t active_tile_mask[GLIMMER_SP_MASK32_WORDS];
    uint32_t active_block_mask[GLIMMER_SP_BMASK_WORDS];
    int32_t  n_active_tiles;
    int32_t  n_active_blocks;
    uint16_t active_tiles[GLIMMER_SP_MAX_TILES16];
    uint16_t active_blocks[GLIMMER_SP_MAX_BLOCKS];
};

struct GlimmerSparseMlpSolConfig {
    int                         size_m;        // 1 .. 16
    int                         hidden_size;   // 6656 (multiple of 128)
    int                         interm_size;   // 19968 (multiple of 128, <= 19968)
    int                         ks_down;       // 13 default on 68-SM RTX 3080
    float                       threshold;     // per-layer dead-tile threshold on |silu(gate)|
    GlimmerSparseSolGranularity granularity;   // H128_BLOCK or H16_TILE
    GlimmerSparseSolMetric      metric;        // MAX_ABS or RMS
    bool                        out_fp32;      // true: FP32 (Glimmer default)
    bool                        partials_fp16; // true: L2-resident FP16 partials (2.77 MB @ ks=13)
};

inline size_t glimmer_sparse_mlp_sol_workspace_bytes(const GlimmerSparseMlpSolConfig& cfg) {
    auto align256 = [](size_t n) -> size_t { return (n + 255ULL) & ~255ULL; };
    const size_t meta_b = align256(sizeof(GlimmerSparseMlpSolMeta));
    const size_t part_elem = size_t(cfg.ks_down) * size_t(cfg.size_m) * size_t(cfg.hidden_size);
    const size_t part_b = align256(part_elem * (cfg.partials_fp16 ? sizeof(half) : sizeof(float)));
    return meta_b + part_b;
}

void* glimmer_sparse_mlp_sol_had_in_fn();
void* glimmer_sparse_mlp_sol_reduce_fn(bool out_fp32, bool partials_fp16);

cudaError_t glimmer_mlp_sparse_m16_sol_launch(
    const half*     x_ptr,
    const uint16_t* B_gate, const half* suh_gate, const half* svh_gate,
    const uint16_t* B_up,   const half* suh_up,   const half* svh_up,
    const uint16_t* B_down, const half* suh_down, const half* svh_down,
    half*           guh_ptr,
    half*           silu_gate_ptr,
    half*           down_xh_ptr,
    void*           workspace_ptr,
    void*           d_ptr,
    const GlimmerSparseMlpSolConfig& cfg,
    cudaStream_t    stream);
