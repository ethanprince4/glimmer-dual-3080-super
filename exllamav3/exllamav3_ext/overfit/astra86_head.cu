#if !defined(USE_ROCM)

#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAException.h>
#include <climits>
#include "astra86_reg_m16.cuh"
#include "astra86_norm.cuh"
#include "../quant/exl3_devctx.cuh"

namespace astra86 {
namespace {

// 202112 / 128 = 1579 CTAs (23 full 68-SM waves + 15 CTAs). Zero split-K, zero global partials.
union HeadStorage { Stage input; float row[8][136]; };
struct alignas(8) Item { float val; int id; };
struct Lists { Item* top; float2* ml; };
constexpr int Groups1 = (HeadTiles + Fan - 1) / Fan;
constexpr int Groups2 = (Groups1 + Fan - 1) / Fan;
static_assert(Groups1 == 50 && Groups2 == 2 && sizeof(Item) == 8, "Head merge geometry");

__global__ __launch_bounds__(NormThreads)
void rms_had(const float* x, const void* norm, bool bf16, const half* suh, half* had) {
    __shared__ float sm[32];
    int row = blockIdx.x * H;
    float4 v[2];
    float sum = 0.f;
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
        int c = 4 * (threadIdx.x + j * NormThreads);
        if (c < H) {
            v[j] = *reinterpret_cast<const float4*>(x + row + c);
            sum = squares(v[j], sum);
        }
    }
    float inv = inverse_rms(sum, 1.e-5f, sm);
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
        int c = 4 * (threadIdx.x + j * NormThreads);
        if (c < H) {
            float4 a = rounded(weighted(v[j], norm, c, bf16, 0.f, inv));
            write4(had + row + c, had128(scale4(a, read4(suh + c))));
        }
    }
}

__global__ void draft_had(const half* x, const half* suh, half* had, int rows) {
    int w = blockIdx.x * 8 + threadIdx.x / 32;
    if (w >= rows * (H / 128)) return;
    int off = w * 128 + laneid() * 4;
    write4(had + off, had128(scale4(read4(x + off), read4(suh + off % H))));
}

A86_D void scatter(HeadStorage& sm, const Fragment& f, int pass) {
    const int r = laneid() / 4, c = (threadIdx.x >> 5) * 32 + 2 * (laneid() & 3);
    __syncthreads();
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float4 v = f.x[j];
        *reinterpret_cast<float2*>(&sm.row[r][c + 8 * j]) =
            pass ? make_float2(v.z, v.w) : make_float2(v.x, v.y);
    }
    __syncthreads();
}

A86_D float4 finish_row(const HeadStorage& sm, int r, float4 sc) {
    auto v = *reinterpret_cast<const float4*>(&sm.row[r][laneid() * 4]);
    return scale4(had128(v), sc);
}

template<int Bits, bool FP32>
__global__ __launch_bounds__(128, 3)
void reg_m16_gemm_direct(const half* a, const uint32_t* w, void* out, const half* svh, int m) {
    __shared__ HeadStorage sm;
    Fragment f = reg_tile<2 * Bits>(sm.input, a, w, m, H, V, 1);
    int col = blockIdx.x * 128 + laneid() * 4;
    float4 sc = read4(svh + col);
    #pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
        scatter(sm, f, pass);
        #pragma unroll
        for (int r = threadIdx.x / 32; r < 8; r += 4) {
            int row = pass * 8 + r;
            if (row < m) {
                float4 v = finish_row(sm, r, sc);
                if constexpr (FP32)
                    *reinterpret_cast<float4*>(static_cast<float*>(out) + row * V + col) = v;
                else
                    write4(static_cast<half*>(out) + row * V + col, v);
            }
        }
    }
}

template<int Bits, bool FP32>
void* dense(const half* a, const uint32_t* w, void* out, const half* svh, int m, cudaStream_t stream) {
    reg_m16_gemm_direct<Bits, FP32><<<HeadTiles, 128, 0, stream>>>(a, w, out, svh, m);
    return reinterpret_cast<void*>(reg_m16_gemm_direct<Bits, FP32>);
}

A86_D float transform(float x, const Head& h) {
    if (h.raw_half) x = round_half(x);
    if (h.target) {
        x *= 0.19611613513818404f;
        if (h.raw_half) x = round_half(x);
        x = 20.f * tanhf(x / 20.f);
        if (h.raw_half) x = round_half(x);
    }
    x *= h.scale;
    if (h.cap > 0.f) x = h.cap * tanhf(x / h.cap);
    return x;
}

A86_D Item empty_item() { return {-CUDART_INF_F, INT_MAX}; }
A86_D int key(Item a, const Head& h) { return a.id == INT_MAX ? INT_MAX : tie_order(a.id, h.selector_ties, h.raw_half); }
A86_D bool better(Item a, Item b, const Head& h) {
    return a.val > b.val || (a.val == b.val && key(a, h) < key(b, h));
}

A86_D Item best_warp(Item a, const Head& h) {
    uint32_t u = __float_as_uint(a.val == 0.f ? 0.f : a.val);
    u = (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
    uint32_t mx = __reduce_max_sync(Full, u);
    int k = (u == mx) ? key(a, h) : INT_MAX;
    int best = __reduce_min_sync(Full, k);
    int lane = __ffs(__ballot_sync(Full, k == best)) - 1;
    return {__shfl_sync(Full, a.val, lane), __shfl_sync(Full, a.id, lane)};
}

A86_D float mass(float x, float m) {
    if (x == -CUDART_INF_F) return 0.f;
    return x == m ? 1.f : __expf(x - m);
}

A86_D void extract_wanted(float4 v, int row, int tile, const Head& h) {
    int lane = laneid();
    int64_t id = (lane < h.count) ? h.wanted[row * h.count + lane] : -1;
    bool valid = (id >= 0 && id < h.vocab);
    int local = valid ? (int(id) & 127) : 0;
    bool owner = (lane < h.count) && (valid ? (int(id) / 128 == tile) : (tile == 0));
    if (__any_sync(Full, owner)) {
        int src = local >> 2;
        float a = __shfl_sync(Full, v.x, src), b = __shfl_sync(Full, v.y, src);
        float c = __shfl_sync(Full, v.z, src), d = __shfl_sync(Full, v.w, src);
        if (owner) {
            h.selected[row * h.count + lane] = !valid ? -CUDART_INF_F :
                ((local & 2) ? ((local & 1) ? d : c) : ((local & 1) ? b : a));
        }
    }
}

A86_D void emit(float4 v, int row, const Head& h, Lists dst) {
    int tile = blockIdx.x, start = tile * 128 + 4 * laneid(), slot = row * HeadTiles + tile;
    Item x[4];
    float raw[4] = {v.x, v.y, v.z, v.w};
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        x[i] = (start + i < h.vocab) ? Item{transform(raw[i], h), start + i} : empty_item();
    if (h.count) extract_wanted(make_float4(x[0].val, x[1].val, x[2].val, x[3].val), row, tile, h);
    if (h.lse) {
        float m = warp_max(fmaxf(fmaxf(x[0].val, x[1].val), fmaxf(x[2].val, x[3].val)));
        float sum = warp_sum(mass(x[0].val, m) + mass(x[1].val, m) + mass(x[2].val, m) + mass(x[3].val, m));
        if (!laneid()) dst.ml[slot] = make_float2(m, sum);
    }
    for (int i = 0; i < h.k; ++i) {
        Item a = better(x[0], x[1], h) ? x[0] : x[1];
        Item b = better(x[2], x[3], h) ? x[2] : x[3];
        Item win = best_warp(better(a, b, h) ? a : b, h);
        if (!laneid()) dst.top[slot * h.k + i] = win;
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            if (x[j].id == win.id) x[j] = empty_item();
    }
}

template<int Bits>
__global__ __launch_bounds__(128, 3)
void project_compact(const half* a, Head h, Lists dst) {
    __shared__ HeadStorage sm;
    Fragment f = reg_tile<2 * Bits>(sm.input, a, h.w, h.m, H, V, 1);
    int col = blockIdx.x * 128 + laneid() * 4;
    float4 sc = read4(h.svh + col);
    #pragma unroll 1
    for (int pass = 0; pass < 2; ++pass) {
        scatter(sm, f, pass);
        #pragma unroll 1
        for (int r = threadIdx.x / 32; r < 8; r += 4) {
            int row = pass * 8 + r;
            if (row < h.m) emit(finish_row(sm, r, sc), row, h, dst);
        }
    }
}

template<int Children>
__global__ void merge(Head h, Lists src, Lists dst) {
    constexpr int Parents = (Children + Fan - 1) / Fan;
    int p = blockIdx.x, row = p / Parents, child = (p % Parents) * Fan + laneid();
    bool live = (child < Children);
    int off = row * Children + child;
    if (h.lse) {
        float2 ml = live ? src.ml[off] : make_float2(-CUDART_INF_F, 0.f);
        float m = warp_max(ml.x), s = warp_sum(ml.y * mass(ml.x, m));
        if (!laneid()) {
            if constexpr (Parents == 1) h.lse[row] = (s > 0.f) ? (m + logf(s)) : -CUDART_INF_F;
            else dst.ml[p] = make_float2(m, s);
        }
    }
    int i = 0;
    Item a = live ? src.top[off * h.k] : empty_item();
    for (int j = 0; j < h.k; ++j) {
        Item win = best_warp(a, h);
        if (!laneid()) {
            if constexpr (Parents == 1) {
                h.values[row * h.k + j] = win.val;
                h.ids[row * h.k + j] = win.id;
            } else {
                dst.top[p * h.k + j] = win;
            }
        }
        if (j + 1 < h.k && a.id == win.id && live) {
            ++i;
            a = (i < h.k) ? src.top[off * h.k + i] : empty_item();
        }
    }
}

void check_buf(const at::Tensor& t, const at::Tensor& ref, at::ScalarType type, int64_t count) {
    TORCH_CHECK(t.is_cuda() && t.device() == ref.device() && t.scalar_type() == type && t.numel() == count &&
                t.is_contiguous() && (reinterpret_cast<uintptr_t>(t.data_ptr()) & 15) == 0,
                "astra86_head: bad CUDA buffer, expected ", count, " aligned contiguous ", type, " on ", ref.device());
}

bool is_bf16(const at::Tensor& w, const at::Tensor& ref, int64_t count) {
    bool bf = (w.scalar_type() == at::kBFloat16);
    check_buf(w, ref, bf ? at::kBFloat16 : at::kHalf, count);
    return bf;
}

} // namespace

void* head_dense(const half* had, const uint32_t* w, void* c, const half* svh,
                 int m, int bits, bool fp32, cudaStream_t stream) {
    #define A86_DIRECT(B) (fp32 ? dense<B, true>(had, w, c, svh, m, stream) : dense<B, false>(had, w, c, svh, m, stream))
    switch (bits) {
        case 4: return A86_DIRECT(4);
        case 5: return A86_DIRECT(5);
        case 6: return A86_DIRECT(6);
        default: return nullptr;
    }
    #undef A86_DIRECT
}

size_t head_bytes(int m, int k) {
    if (m < 1 || m > Rows || k < 1 || k > MaxK) return 0;
    return size_t(m) * (H * sizeof(half) + (HeadTiles + Groups1) * (sizeof(float2) + k * sizeof(Item)));
}

cudaError_t head_compact(const Head& h, void* ws, size_t bytes, cudaStream_t stream) {
    size_t need = head_bytes(h.m, h.k);
    if (!need || !ws || (reinterpret_cast<uintptr_t>(ws) & 15) || bytes < need || !h.x || !h.w || !h.suh || !h.svh ||
        !h.values || !h.ids || h.bits < 4 || h.bits > 6 || h.vocab < h.k || h.vocab > RealV ||
        h.count < 0 || h.count > 16 || (h.count && (!h.wanted || !h.selected))) {
        return cudaErrorInvalidValue;
    }
    auto* had = static_cast<half*>(ws);
    auto* top = reinterpret_cast<Item*>(had + h.m * H);
    auto* ml = reinterpret_cast<float2*>(top + h.m * (HeadTiles + Groups1) * h.k);
    Lists a{top, ml};
    Lists b{top + h.m * HeadTiles * h.k, ml + h.m * HeadTiles};
    if (h.norm)
        rms_had<<<h.m, NormThreads, 0, stream>>>(static_cast<const float*>(h.x), h.norm, h.norm_bf16, h.suh, had);
    else
        draft_had<<<(h.m * (H / 128) + 7) / 8, 256, 0, stream>>>(static_cast<const half*>(h.x), h.suh, had, h.m);
    if (h.bits == 4)      project_compact<4><<<HeadTiles, 128, 0, stream>>>(had, h, a);
    else if (h.bits == 5) project_compact<5><<<HeadTiles, 128, 0, stream>>>(had, h, a);
    else                  project_compact<6><<<HeadTiles, 128, 0, stream>>>(had, h, a);
    merge<HeadTiles><<<h.m * Groups1, 32, 0, stream>>>(h, a, b);
    merge<Groups1><<<h.m * Groups2, 32, 0, stream>>>(h, b, a);
    merge<Groups2><<<h.m, 32, 0, stream>>>(h, a, b);
    return cudaPeekAtLastError();
}

} // namespace astra86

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
    const c10::optional<at::Tensor>& wanted)
{
    using namespace astra86;
    TORCH_CHECK(x.is_cuda() && x.dim() == 3 && x.size(0) == 1 && x.size(1) > 0 && x.size(1) <= 16 && x.size(2) == H,
                "astra86_head: expected CUDA [1, 1..16, 6656]");
    const int m = static_cast<int>(x.size(1));
    c10::cuda::CUDAGuard guard(x.device());
    check_buf(x, x, norm.has_value() ? at::kFloat : at::kHalf, int64_t(m) * H);
    check_buf(suh, x, at::kHalf, H);
    check_buf(svh, x, at::kHalf, V);
    TORCH_CHECK(k > 0 && k <= MaxK && w.dim() == 3 && w.size(0) == H / 16 && w.size(1) == V / 16 &&
                (w.size(2) == 64 || w.size(2) == 80 || w.size(2) == 96), "astra86_head: invalid head trellis shape");
    const int bits = static_cast<int>(w.size(2) / 16);
    check_buf(w, x, at::kShort, int64_t(H / 16) * (V / 16) * 16 * bits);

    Head h{};
    h.x = x.data_ptr();
    h.bits = bits;
    h.m = m;
    h.vocab = RealV;
    h.k = k;
    if (norm.has_value()) {
        h.norm_bf16 = is_bf16(norm.value(), x, H);
        h.norm = norm.value().data_ptr();
    }
    h.w = static_cast<const uint32_t*>(w.data_ptr());
    h.suh = static_cast<const half*>(suh.data_ptr());
    h.svh = static_cast<const half*>(svh.data_ptr());
    h.target = target;
    h.raw_half = raw_half;
    h.scale = static_cast<float>(scale);
    h.cap = static_cast<float>(cap);
    h.selector_ties = !target;

    if (wanted.has_value()) {
        TORCH_CHECK(wanted->dim() == 3 && wanted->size(0) == 1 && wanted->size(1) == m &&
                    wanted->size(2) > 0 && wanted->size(2) <= 16,
                    "astra86_head: expected wanted IDs [1, m, 1..16]");
        h.count = static_cast<int>(wanted->size(2));
        check_buf(wanted.value(), x, at::kLong, int64_t(m) * h.count);
        h.wanted = wanted->data_ptr<int64_t>();
    }

    const auto fopts = x.options().dtype(at::kFloat);
    auto values   = at::empty({1, m, k}, fopts);
    auto ids      = at::empty({1, m, k}, x.options().dtype(at::kLong));
    auto norms    = at::empty({1, lse ? m : 0}, fopts);
    auto selected = at::empty({1, m, h.count}, fopts);
    h.values   = values.data_ptr<float>();
    h.ids      = ids.data_ptr<int64_t>();
    h.lse      = lse ? norms.data_ptr<float>() : nullptr;
    h.selected = h.count ? selected.data_ptr<float>() : nullptr;

    // Zero-allocation Graph-safe workspace from pre-allocated 16 MB DevCtx buffer
    // (max head_bytes(16, 32) = 7.09 MB < 16 MB WORKSPACE_SIZE!)
    const size_t bytes = head_bytes(m, k);
    void* ws = (bytes <= WORKSPACE_SIZE) ? DevCtx::instance().get_ws(x.device().index()) : nullptr;
    at::Tensor fallback_ws;
    if (!ws) {
        fallback_ws = at::empty({static_cast<int64_t>(bytes)}, x.options().dtype(at::kByte));
        ws = fallback_ws.data_ptr();
    }
    C10_CUDA_CHECK(head_compact(h, ws, bytes, at::cuda::getCurrentCUDAStream().stream()));
    return {values, ids, norms, selected};
}

#endif
