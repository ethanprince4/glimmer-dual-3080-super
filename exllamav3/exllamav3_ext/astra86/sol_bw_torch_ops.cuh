#pragma once
#if !defined(USE_ROCM)

#include <ATen/Tensor.h>
#include <c10/util/Optional.h>
#include <tuple>

// PyTorch / pybind11 entrypoints for Von Neumann Path #2 SOL-BW & Sparse MLP microbenchmarks and ops
void vn2_bench_mlp_k4_sol(
    const at::Tensor& x,
    const at::Tensor& B_gate, const at::Tensor& suh_gate, const at::Tensor& svh_gate,
    const at::Tensor& B_up,   const at::Tensor& suh_up,   const at::Tensor& svh_up,
    const at::Tensor& B_down, const at::Tensor& suh_down, const at::Tensor& svh_down,
    at::Tensor& guh,
    at::Tensor& down_xh,
    at::Tensor& d_out);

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
    bool metric_rms);

at::Tensor vn2_dynconv_pack_weight(const at::Tensor& w);

std::tuple<at::Tensor, at::Tensor> vn2_dynconv_prepare_sol(
    const at::Tensor& x,
    const at::Tensor& w_packed,
    const at::Tensor& base);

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
    float norm_eps);

void vn2_configure_l2_window(int device, int persist_mb);

#endif
