#pragma once

#include <ATen/Tensor.h>

void dflash2_dynconv
(
    const at::Tensor& x,
    const at::Tensor& dyn,
    const at::Tensor& base,
    at::Tensor& out,
    int64_t group_size,
    bool accumulate
);

void dflash2_selector_walk
(
    const at::Tensor& unary,
    const at::Tensor& cands,
    const at::Tensor& gate,
    const at::Tensor& pred_cb,
    const at::Tensor& succ_cb,
    const at::Tensor& anchor,
    at::Tensor& out,
    const c10::optional<at::Tensor>& conf
);

void dflash2_topk
(
    const at::Tensor& logits,
    int64_t vocab,
    double scale,
    double softcap,
    at::Tensor& values,
    at::Tensor& indices,
    const c10::optional<at::Tensor>& out_tail_lse = c10::nullopt,
    double lse_inv_temp = 0.0
);

#if !defined(USE_ROCM)
void dflash2_opt_tree_v3
(
    const at::Tensor& unary,
    const at::Tensor& cands,
    const at::Tensor& gate,
    const at::Tensor& pred_cb,
    const at::Tensor& succ_cb,
    const at::Tensor& anchor,
    const c10::optional<at::Tensor>& tail_lse,
    const c10::optional<at::Tensor>& trails,
    int64_t trail_flags,
    double temperature,
    double alpha,
    int64_t stop_tok0,
    int64_t stop_tok1,
    bool force_spine,
    bool enable_fork_opt,
    bool enable_bayes_sam,
    at::Tensor& out_ids,
    at::Tensor& out_parent,
    at::Tensor& out_depth,
    at::Tensor& out_tree_meta,
    const c10::optional<at::Tensor>& out_trace = c10::nullopt
);

void dflash2_ze_margin_tree_v3
(
    const at::Tensor& unary,
    const at::Tensor& cands,
    const at::Tensor& gate,
    const at::Tensor& pred_cb,
    const at::Tensor& succ_cb,
    const at::Tensor& anchor,
    const c10::optional<at::Tensor>& tail_lse,
    double tail_lse_inv_temp,
    const c10::optional<at::Tensor>& trails,
    int64_t trail_flags,
    const c10::optional<at::Tensor>& ze_seeds,
    double ze_logit_scale,
    double ze_inv_temp,
    double ze_minp_log,
    int64_t ze_top_k,
    double ze_top_p,
    double ze_inv_temp_filter,
    double ze_uncertainty,
    double ze_drift,
    double ze_fallback,
    double temperature,
    double alpha,
    int64_t stop_tok0,
    int64_t stop_tok1,
    bool force_spine,
    bool enable_fork_opt,
    bool enable_bayes_sam,
    at::Tensor& out_ids,
    at::Tensor& out_parent,
    at::Tensor& out_depth,
    at::Tensor& out_tree_meta,
    const c10::optional<at::Tensor>& out_trace = c10::nullopt
);
#endif

void dflash2_selector_tree
(
    const at::Tensor& unary,
    const at::Tensor& cands,
    const at::Tensor& gate,
    const at::Tensor& pred_cb,
    const at::Tensor& succ_cb,
    const at::Tensor& anchor,
    double temp_scale,
    int64_t tree_size,
    bool force_spine,
    at::Tensor& out_ids,
    at::Tensor& out_parent,
    at::Tensor& out_depth,
    at::Tensor& out_tree_meta,
    const c10::optional<at::Tensor>& hint_tokens = c10::nullopt,
    int64_t hint_match_len = 0
);

void compact_kv_rows
(
    const at::Tensor& ptrs,
    const at::Tensor& row_bytes,
    const at::Tensor& src_rows,
    const at::Tensor& dst_rows
);

void batched_verify_sample
(
    const at::Tensor& logits,
    int64_t vocab_size,
    double temperature,
    uint64_t rng_seed,
    at::Tensor& out_ids
);
