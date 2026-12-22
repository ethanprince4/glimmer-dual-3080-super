#if !defined(USE_ROCM)

#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAException.h>
#include "astra86_warp.cuh"

namespace astra86 {
namespace {

// One CTA produces 8 groups, all four projection planes and all 16 time steps.
// Each warp owns a disjoint 832-column K slice. Warp-private ping-pong stages use 24 KiB.
struct ConvStage { alignas(16) uint4 a[32], b[4][16]; };
union ConvStorage { ConvStage tile[8][2]; float sums[8][16][4][8]; };
static_assert(sizeof(ConvStorage) == 24576, "ConvStorage size");

A86_D void load_conv(ConvStage& t, const half* x, const uint4* w, int base, int g) {
    int l = laneid();
    cp16(t.a + l, x + (l >> 1) * H + base + 8 * (l & 1), true);
    #pragma unroll
    for (int p = 0; p < 2; ++p) {
        int plane = 2 * p + (l >> 4), row = l & 15;
        cp16(&t.b[plane][row], w + ((base + row) * 4 * Groups + plane * Groups + g) / 8, true);
    }
    commit_async();
}

A86_D uint2 transpose_b(const uint4* tile) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(tile + (laneid() & 15)));
    uint2 b;
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];"
                 : "=r"(b.x), "=r"(b.y) : "r"(addr));
    return b;
}

A86_D uint32_t bf_to_half2(uint32_t pair) {
    return pack2(__uint_as_float(pair << 16), __uint_as_float(pair & 0xffff0000u));
}

template<bool WBF>
__global__ __launch_bounds__(256, 3)
void fused_conv(const half* x, const uint4* w, const void* base, bool bbf, half* y, half* finish) {
    __shared__ ConvStorage sh;
    const int lane = laneid(), warp = threadIdx.x >> 5, g = blockIdx.x * 8;
    constexpr int Slice = H / 8;
    float4 acc[4] = {};
    load_conv(sh.tile[warp][0], x, w, warp * Slice, g);
    #pragma unroll 1
    for (int j = 0; j < Slice / 16; ++j) {
        if (j + 1 < Slice / 16) load_conv(sh.tile[warp][1 - (j & 1)], x, w, warp * Slice + 16 * (j + 1), g);
        else commit_async();
        wait_one();
        __syncwarp();
        ConvStage& t = sh.tile[warp][j & 1];
        auto a = matrix4(t.a + 2 * (lane & 15) + (lane >> 4));
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            auto b = transpose_b(t.b[p]);
            if constexpr (WBF) b = make_uint2(bf_to_half2(b.x), bf_to_half2(b.y));
            mma_f32(a, b, acc[p]);
        }
        __syncwarp();
    }
    __syncthreads();
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        int r = lane / 4, c = 2 * (lane & 3);
        *reinterpret_cast<float2*>(&sh.sums[warp][r][p][c])     = make_float2(acc[p].x, acc[p].y);
        *reinterpret_cast<float2*>(&sh.sums[warp][r + 8][p][c]) = make_float2(acc[p].z, acc[p].w);
    }
    __syncthreads();
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
        int i = threadIdx.x + j * 256, r = i >> 5, p = (i >> 3) & 3, c = i & 7;
        float sum = 0.f;
        #pragma unroll
        for (int s = 0; s < 8; ++s) sum += sh.sums[s][r][p][c];
        if (p < 2) sh.sums[0][r][p][c] = round_half(sum);
        else finish[(r * 2 + p - 2) * Groups + g + c] = __float2half_rn(sum);
    }
    __syncthreads();
    const int c = g * 16 + (threadIdx.x & 127), group = (threadIdx.x & 127) / 16;
    const float b0 = weight(base, c, bbf), b1 = weight(base, H + c, bbf);
    #pragma unroll
    for (int r = threadIdx.x / 128; r < Rows; r += 2) {
        int off = r * H + c;
        float v = (b0 + sh.sums[0][r][0][group]) * __half2float(x[off]);
        if (r) v = fmaf(b1 + sh.sums[0][r][1][group], __half2float(x[off - H]), v);
        y[off] = __float2half_rn(v);
    }
}

A86_D float to_f32(float v) { return v; }
A86_D float to_f32(half v) { return __half2float(v); }

template<class T>
__global__ void finish_conv(const T* x, const void* base, bool bbf, const half* dyn, float* residual) {
    const int c = blockIdx.x * 128 + threadIdx.x, r = blockIdx.y, off = r * H + c;
    const int di = 2 * r * Groups + c / 16;
    float v = (weight(base, 2 * H + c, bbf) + __half2float(dyn[di])) * to_f32(x[off]);
    if (r) v = fmaf(weight(base, 3 * H + c, bbf) + __half2float(dyn[di + Groups]), to_f32(x[off - H]), v);
    residual[off] += v;
}

void check_buf(const at::Tensor& t, const at::Tensor& ref, at::ScalarType type, int64_t count) {
    TORCH_CHECK(t.is_cuda() && t.device() == ref.device() && t.scalar_type() == type && t.numel() == count &&
                t.is_contiguous() && (reinterpret_cast<uintptr_t>(t.data_ptr()) & 15) == 0,
                "astra86_conv: bad CUDA buffer");
}

bool is_bf16(const at::Tensor& w, const at::Tensor& ref, int64_t count) {
    bool bf = (w.scalar_type() == at::kBFloat16);
    check_buf(w, ref, bf ? at::kBFloat16 : at::kHalf, count);
    return bf;
}

} // namespace

cudaError_t conv_prepare(const half* x, const void* w, bool wbf, const void* base,
                         bool bbf, half* y, half* finish, cudaStream_t stream) {
    if (!x || !w || !base || !y || !finish || x == y) return cudaErrorInvalidValue;
    auto v = static_cast<const uint4*>(w);
    if (wbf) fused_conv<true><<<Groups / 8, 256, 0, stream>>>(x, v, base, bbf, y, finish);
    else     fused_conv<false><<<Groups / 8, 256, 0, stream>>>(x, v, base, bbf, y, finish);
    return cudaPeekAtLastError();
}

cudaError_t conv_finish(const void* x, bool fp32, const void* base, bool bbf,
                        const half* dyn, float* residual, cudaStream_t stream) {
    if (!x || !base || !dyn || !residual || x == residual) return cudaErrorInvalidValue;
    dim3 grid(H / 128, Rows);
    if (fp32) finish_conv<<<grid, 128, 0, stream>>>(static_cast<const float*>(x), base, bbf, dyn, residual);
    else      finish_conv<<<grid, 128, 0, stream>>>(static_cast<const half*>(x), base, bbf, dyn, residual);
    return cudaPeekAtLastError();
}

} // namespace astra86

std::tuple<at::Tensor, at::Tensor> astra86_conv_prepare_torch(
    const at::Tensor& x, const at::Tensor& w, const at::Tensor& base)
{
    using namespace astra86;
    TORCH_CHECK(x.is_cuda() && x.dim() == 3 && x.size(0) == 1 && x.size(1) == 16 && x.size(2) == H &&
                w.dim() == 2 && w.size(0) == H && w.size(1) == 4 * Groups,
                "astra86_prepare: invalid dynamic conv geometry");
    c10::cuda::CUDAGuard guard(x.device());
    check_buf(x, x, at::kHalf, 16 * H);
    auto y = at::empty_like(x);
    auto dyn = at::empty({1, 16, 2, Groups}, x.options());
    C10_CUDA_CHECK(conv_prepare(
        static_cast<const half*>(x.data_ptr()),
        w.data_ptr(), is_bf16(w, x, int64_t(H) * 4 * Groups),
        base.data_ptr(), is_bf16(base, x, 4 * H),
        static_cast<half*>(y.data_ptr()),
        static_cast<half*>(dyn.data_ptr()),
        at::cuda::getCurrentCUDAStream().stream()));
    return {y, dyn};
}

void astra86_conv_finish_torch(
    const at::Tensor& x, const at::Tensor& base, const at::Tensor& dyn, at::Tensor& residual)
{
    using namespace astra86;
    TORCH_CHECK(x.is_cuda() && x.dim() == 3 && x.size(0) == 1 && x.size(1) == 16 && x.size(2) == H,
                "astra86_finish: expected [1, 16, 6656]");
    c10::cuda::CUDAGuard guard(x.device());
    const bool fp = (x.scalar_type() == at::kFloat);
    check_buf(x, x, fp ? at::kFloat : at::kHalf, 16 * H);
    check_buf(dyn, x, at::kHalf, 16 * 2 * Groups);
    check_buf(residual, x, at::kFloat, 16 * H);
    C10_CUDA_CHECK(conv_finish(
        x.data_ptr(), fp,
        base.data_ptr(), is_bf16(base, x, 4 * H),
        static_cast<const half*>(dyn.data_ptr()),
        residual.data_ptr<float>(),
        at::cuda::getCurrentCUDAStream().stream()));
}

#endif
