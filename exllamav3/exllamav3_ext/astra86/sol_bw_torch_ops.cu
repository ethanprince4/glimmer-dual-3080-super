#if !defined(USE_ROCM)

#include "sol_bw_torch_ops.cuh"
#include "sol_ptx_l2.cuh"
#include "sol_bw_l2_pipe86.cuh"
#include "glimmer_mlp_sparse_m16_sol.cuh"
#include "dflash2_sol_kernels.cuh"
#include "../quant/exl3_devctx.cuh"
#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>

void vn2_bench_mlp_k4_sol(
    const at::Tensor& x,
    const at::Tensor& B_gate, const at::Tensor& suh_gate, const at::Tensor& svh_gate,
    const at::Tensor& B_up,   const at::Tensor& suh_up,   const at::Tensor& svh_up,
    const at::Tensor& B_down, const at::Tensor& suh_down, const at::Tensor& svh_down,
    at::Tensor& guh,
    at::Tensor& down_xh,
    at::Tensor& d_out)
{
    c10::cuda::CUDAGuard guard(x.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    half* ws = static_cast<half*>(DevCtx::instance().get_ws(x.device().index()));
    C10_CUDA_CHECK(astra86::pipe_sol::glimmer_mlp_k4_sol_launch(
        static_cast<const half*>(x.data_ptr()),
        static_cast<const uint16_t*>(B_gate.data_ptr()), static_cast<const half*>(suh_gate.data_ptr()), static_cast<const half*>(svh_gate.data_ptr()),
        static_cast<const uint16_t*>(B_up.data_ptr()),   static_cast<const half*>(suh_up.data_ptr()),   static_cast<const half*>(svh_up.data_ptr()),
        static_cast<const uint16_t*>(B_down.data_ptr()), static_cast<const half*>(suh_down.data_ptr()), static_cast<const half*>(svh_down.data_ptr()),
        static_cast<half*>(guh.data_ptr()),
        static_cast<half*>(down_xh.data_ptr()),
        ws,
        d_out.data_ptr(),
        d_out.scalar_type() == at::kFloat,
        stream));
}

void vn2_bench_mlp_sparse_sol(
    const at::Tensor& x,
    const at::Tensor& B_gate, const at::Tensor& suh_gate, const at::Tensor& svh_gate,
    const at::Tensor& B_up,   const at::Tensor& suh_up,   const at::Tensor& svh_up,
    const at::Tensor& B_down, const at::Tensor& suh_down, const at::Tensor& svh_down,
    at::Tensor& guh,
    at::Tensor& silu_gate,
    at::Tensor& down_xh,
    at::Tensor& d_out,
    float threshold,
    bool h16_tile,
    bool metric_rms)
{
    c10::cuda::CUDAGuard guard(x.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    void* ws = DevCtx::instance().get_ws(x.device().index());
    GlimmerSparseMlpSolConfig cfg{};
    cfg.size_m        = (int)x.size(0);
    cfg.hidden_size   = (int)x.size(1);
    cfg.interm_size   = (int)svh_gate.size(0);
    cfg.ks_down       = 13;
    cfg.threshold     = threshold;
    cfg.granularity   = h16_tile ? GLIMMER_SP_H16_TILE : GLIMMER_SP_H128_BLOCK;
    cfg.metric        = metric_rms ? GLIMMER_SP_METRIC_RMS : GLIMMER_SP_METRIC_MAX_ABS;
    cfg.out_fp32      = (d_out.scalar_type() == at::kFloat);
    cfg.partials_fp16 = true;
    C10_CUDA_CHECK(glimmer_mlp_sparse_m16_sol_launch(
        static_cast<const half*>(x.data_ptr()),
        static_cast<const uint16_t*>(B_gate.data_ptr()), static_cast<const half*>(suh_gate.data_ptr()), static_cast<const half*>(svh_gate.data_ptr()),
        static_cast<const uint16_t*>(B_up.data_ptr()),   static_cast<const half*>(suh_up.data_ptr()),   static_cast<const half*>(svh_up.data_ptr()),
        static_cast<const uint16_t*>(B_down.data_ptr()), static_cast<const half*>(suh_down.data_ptr()), static_cast<const half*>(svh_down.data_ptr()),
        static_cast<half*>(guh.data_ptr()),
        static_cast<half*>(silu_gate.data_ptr()),
        static_cast<half*>(down_xh.data_ptr()),
        ws,
        d_out.data_ptr(),
        cfg,
        stream));
}

at::Tensor vn2_dynconv_pack_weight(const at::Tensor& w)
{
    TORCH_CHECK(w.is_cuda() && w.is_contiguous() && w.dim() == 2 &&
                w.size(0) == dflash2_sol::H && w.size(1) == 4 * dflash2_sol::Groups &&
                (w.scalar_type() == at::kBFloat16 || w.scalar_type() == at::kHalf),
                "vn2_dynconv_pack_weight: expected contiguous CUDA bf16/fp16 [6656, 1664]");
    c10::cuda::CUDAGuard guard(w.device());
    auto packed = at::empty({52, 416, 4, 16, 8}, w.options());
    C10_CUDA_CHECK(dflash2_sol::dynconv_pack_weight(
        w.data_ptr(), packed.data_ptr(), w.scalar_type() == at::kBFloat16,
        at::cuda::getCurrentCUDAStream().stream()));
    return packed;
}

std::tuple<at::Tensor, at::Tensor> vn2_dynconv_prepare_sol(
    const at::Tensor& x,
    const at::Tensor& w_packed,
    const at::Tensor& base)
{
    TORCH_CHECK(x.is_cuda() && x.is_contiguous() && x.scalar_type() == at::kHalf &&
                x.dim() == 3 && x.size(0) == 1 && x.size(1) == 16 && x.size(2) == dflash2_sol::H,
                "vn2_dynconv_prepare_sol: expected contiguous CUDA fp16 [1, 16, 6656]");
    TORCH_CHECK(w_packed.is_cuda() && w_packed.is_contiguous() && w_packed.numel() == int64_t(dflash2_sol::H) * 4 * dflash2_sol::Groups,
                "vn2_dynconv_prepare_sol: invalid w_packed");
    c10::cuda::CUDAGuard guard(x.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    float* ws = static_cast<float*>(DevCtx::instance().get_ws(x.device().index()));
    auto y   = at::empty_like(x);
    auto dyn = at::empty({1, 16, 2, dflash2_sol::Groups}, x.options());
    C10_CUDA_CHECK(dflash2_sol::dynconv_prepare_sol(
        static_cast<const half*>(x.data_ptr()),
        w_packed.data_ptr(), w_packed.scalar_type() == at::kBFloat16,
        base.data_ptr(), base.scalar_type() == at::kBFloat16,
        ws,
        static_cast<half*>(y.data_ptr()),
        static_cast<half*>(dyn.data_ptr()),
        stream));
    return {y, dyn};
}

void vn2_fc_5tap_indexed_rmsnorm_sol(
    const at::Tensor& tap0,
    const at::Tensor& tap1,
    const at::Tensor& tap2,
    const at::Tensor& tap3,
    const at::Tensor& tap4,
    const c10::optional<at::Tensor>& row_idx,
    const at::Tensor& fc_trellis,
    const at::Tensor& fc_suh,
    const at::Tensor& fc_svh,
    const at::Tensor& norm_weight,
    at::Tensor& fc_xh_scratch,
    at::Tensor& out_hidden,
    float norm_eps)
{
    c10::cuda::CUDAGuard guard(tap0.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    half* ws = static_cast<half*>(DevCtx::instance().get_ws(tap0.device().index()));
    const int32_t* idx_ptr = (row_idx.has_value() && row_idx->defined())
        ? row_idx->data_ptr<int32_t>() : nullptr;
    C10_CUDA_CHECK(dflash2_sol::fc_5tap_indexed_rmsnorm_sol(
        static_cast<const half*>(tap0.data_ptr()),
        static_cast<const half*>(tap1.data_ptr()),
        static_cast<const half*>(tap2.data_ptr()),
        static_cast<const half*>(tap3.data_ptr()),
        static_cast<const half*>(tap4.data_ptr()),
        idx_ptr,
        static_cast<const uint32_t*>(fc_trellis.data_ptr()),
        static_cast<const half*>(fc_suh.data_ptr()),
        static_cast<const half*>(fc_svh.data_ptr()),
        norm_weight.data_ptr(),
        norm_weight.scalar_type() == at::kBFloat16,
        static_cast<half*>(fc_xh_scratch.data_ptr()),
        ws,
        static_cast<half*>(out_hidden.data_ptr()),
        (int)tap0.size(1),
        norm_eps,
        stream));
}

void vn2_configure_l2_window(int device, int persist_mb)
{
    c10::cuda::CUDAGuard guard(device);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(device).stream();
    void* ws = DevCtx::instance().get_ws(device);
    if (persist_mb <= 0) {
        C10_CUDA_CHECK(sol_bw::reset_l2_persisting_window(stream));
    } else {
        size_t bytes = size_t(persist_mb) * 1024ULL * 1024ULL;
        C10_CUDA_CHECK(sol_bw::configure_l2_persisting_window(device, stream, ws, bytes, bytes, 1.0f));
    }
}

#endif
