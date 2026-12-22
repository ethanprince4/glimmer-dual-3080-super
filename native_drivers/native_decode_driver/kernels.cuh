#pragma once
#include "protocol.h"
#include "sampling.cuh"
#include <cuda_bf16.h>

namespace nd {
struct CacheView {
    const Plane* planes;
    int count, target_cap, draft_cap;
    int* pages;
    int* target_bt;
    int* draft_bt;
};
struct alignas(16) Scratch {
    uint32_t seeds[max_flush + M];
    uint64_t sample[M];
    float ws[M * FUSED_SAMPLER_MAX_BLOCKS * 3];
    uint8_t histogram[M * FUSED_SAMPLER_HIST_STRIDE];
};

// One owner updates both cursors before C. The entire packet is passed to A; no
// independently evolving device counters. Global mappings are immutable per lease.
__global__ void update_step_metadata_kernel(State* s, CacheView c) {
    const int t = threadIdx.x;
    if (!t) advance_metadata(*s, c.target_cap, c.draft_cap);
    __syncthreads();
    if (t < M) s->physical[t] = logical_row(c.pages, s->start + t);
    for (int i = t; i < c.target_cap / page; i += blockDim.x)
        c.target_bt[i] = s->slot * (c.target_cap / page) + i;
    for (int i = t; i < c.draft_cap / page; i += blockDim.x)
        c.draft_bt[i] = s->draft_slot * (c.draft_cap / page) + i;
}

__global__ void finish_tree(State* s, const int64_t* ids, const int* parents,
                            const int* meta, int vocab) {
    const int t = threadIdx.x;
    if (t < M) {
        s->ids[t] = ids[t] >= 0 && ids[t] < vocab ? static_cast<int>(ids[t]) : -1;
        s->parent[t] = parents[t];
    }
    s->meta[t] = meta[t];
    __syncthreads();
    if (!t && !is_tree(*s, vocab)) s->error = Tree;
    __syncthreads();
    if (t < M) {
        // An invalid selector must not feed an out-of-range token or RoPE index
        // to the rest of this already-enqueued graph. The host discards the lease.
        if (s->error) {
            s->ids[t] = 0;
            s->meta[t] = (1 << (t+1)) - 1;
            s->meta[M+t] = t;
        }
        s->positions[t] = s->start + s->meta[M+t];
    }
}

__global__ void bind_target(const State* s, int* meta, int* bt, int cap) {
    int i = threadIdx.x;
    if (i < 2*M) meta[i] = s->meta[i];
    if (bt) for (; i < cap / page; i += blockDim.x) bt[i] = s->slot * (cap / page) + i;
}

__global__ void causal_reset(int* meta) {
    int i = threadIdx.x;
    meta[i] = (1 << (i+1))-1;
    meta[i+M] = i;
}

__global__ void slide(const State* s, CacheView c) {
    const Plane p = c.planes[blockIdx.x];
    if (p.kind == Global) return;
    const bool draft = p.kind == DraftRing;
    if (!(draft ? s->draft_shift : s->shift)) return;
    const int slot = draft ? s->draft_slot : s->slot;
    const int cap = draft ? c.draft_cap : c.target_cap;
    int width = int(p.bytes / sizeof(int4));
    auto* start = reinterpret_cast<int4*>(p.base) + size_t(slot)*cap*width;
    shift_lane(start, width, cap, int(blockIdx.y*blockDim.x + threadIdx.x), int(gridDim.y*blockDim.x));
}

__global__ void compact(const State* s, CacheView c) {
    const Plane p = c.planes[blockIdx.x];
    if (p.kind == DraftRing || s->accepted <= 1) return;
    compact_lane(reinterpret_cast<int4*>(p.base), int(p.bytes/sizeof(int4)),
                 threadIdx.x, blockDim.x, *s, c.target_cap, p.kind == Global);
}

// Each draft layer gets a fixed projection of the 16 ordered tap rows. Only the
// accepted prefix is persisted. K has already been normalized and rotated at start+i.
__global__ void append_rows(const State* s, int cap, int width,
                            const int4* k, const int4* v, int4* ks, int4* vs) {
    const int row = blockIdx.x;
    if (row >= s->accepted) return;
    const size_t dst = (size_t(s->draft_slot)*cap + s->draft_ring + row)*width;
    for (int col = threadIdx.x; col < width; col += blockDim.x) {
        ks[dst+col] = k[row*width+col];
        vs[dst+col] = v[row*width+col];
    }
}

// Dense CPU embedding table, mapped read-only by contract. Do not duplicate the
// vocabulary in either GPU's VRAM. Coalesce PCIe reads; broadcast the mask row.
template<class T>
__global__ void embed(const State* s, const T* table, float* out, int hidden,
                      bool draft, int mask, float scale) {
    const int row = blockIdx.y;
    const int tok = draft ? (row ? mask : int(s->anchor)) : s->ids[row];
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= hidden) return;
    float value = static_cast<float>(table[size_t(tok)*hidden+col]) * scale;
    for (int r = row; r < ((draft && row) ? M : row + 1); ++r) out[r*hidden+col] = value;
}

template<class T>
__global__ void finite_check(const T* x, int dim, int vocab, State* s) {
    int col = blockDim.x*blockIdx.x + threadIdx.x;
    if (col < vocab && !isfinite(fs_to_float(x[blockIdx.y*dim+col]))) atomicCAS(&s->error, int(Ok), int(NonFinite));
}

__global__ void walk(State* s, const uint64_t* samples, int vocab) {
    accept(*s, samples, vocab);
}

// Same per-row launch geometry, truncation order and Philox column as 16 separate
// fused_sampler calls. Each row consumes its own seed, not a captured host scalar.
template<class T>
cudaError_t sample16(cudaStream_t stream, State* s, const T* x, int dim, Scratch* mem, Sampling a) {
    const int blocks = min((a.size + FS_THREADS*4-1)/(FS_THREADS*4), FUSED_SAMPLER_MAX_BLOCKS);
    const dim3 grid(blocks, M);
    auto* winners = reinterpret_cast<ValIdx*>(mem->ws + M*FUSED_SAMPLER_MAX_BLOCKS);
    uint8_t* hist = a.mode == 3 ? mem->histogram : nullptr;
    finite_check<<<dim3((a.size+255)/256, M),256,0,stream>>>(x, dim, a.size, s);
    if (hist) {
        cudaError_t rc = cudaMemsetAsync(hist, 0, sizeof(mem->histogram), stream);
        if (rc != cudaSuccess) return rc;
    }
    if (a.mode >= 2) fs_partial_max_kernel<T><<<grid, FS_THREADS, 0, stream>>>(
        x, nullptr, nullptr, mem->ws, dim, a.size, blocks, false, 0);
    if (hist) {
        fs_histogram_kernel<T><<<grid, FS_THREADS, 0, stream>>>(
            x, nullptr, nullptr, mem->ws, hist, dim, a.size, blocks, false, 0,
            a.filters, a.minp_log, a.inv_filter);
        fs_select_kernel<<<M, FS_THREADS, 0, stream>>>(hist, 0, a.filters, a.k, a.p, a.minp_log, a.inv_filter);
        int passes = ((a.filters & FUSED_SAMPLER_F_TOPK) && (a.filters & FUSED_SAMPLER_F_TOPP)) ? 2 : 1;
        for (int i = 0; i < passes; ++i) {
            fs_histogram_refine_kernel<T><<<grid, FS_THREADS, 0, stream>>>(
                x, nullptr, nullptr, hist, dim, a.size, blocks, false, 0, a.filters, a.minp_log, a.inv_filter);
            fs_select_kernel<<<M, FS_THREADS, 0, stream>>>(hist, 1, a.filters, a.k, a.p, a.minp_log, a.inv_filter);
        }
    }
#define SAMPLE_CASE(mode_id) case mode_id: \
    fs_partial_argmax_kernel<T,mode_id><<<grid,FS_THREADS,0,stream>>>( \
        x, nullptr, nullptr, mem->ws, winners, hist, dim, a.size, blocks, false, 0, \
        a.inv_temp, a.minp_log, a.filters, a.inv_filter, mem->seeds, &s->total); break
    switch (a.mode) {
        SAMPLE_CASE(0); SAMPLE_CASE(1); SAMPLE_CASE(2); SAMPLE_CASE(3);
    }
#undef SAMPLE_CASE
    fs_finalize_kernel<<<M,FUSED_SAMPLER_MAX_BLOCKS,0,stream>>>(winners, mem->sample, blocks);
    walk<<<1,1,0,stream>>>(s, mem->sample, a.size);
    return cudaPeekAtLastError();
}
} // namespace nd
