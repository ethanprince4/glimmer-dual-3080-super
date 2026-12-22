#if !defined(USE_ROCM)

#include <torch/extension.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "../quant/glimmer_reg_m16_overfit.cuh"
#include "glimmer_fused_norms.cuh"
#include "glimmer_sparse_head_m16.cuh"
#include "glimmer_tree_attn_sm86_tc.cuh"
#include "astra86.cuh"
#include "../astra86/sol_bw_torch_ops.cuh"

namespace py = pybind11;

void register_glimmer_overfit_bindings(py::module_& m)
{
    // Stage-3 Unified Phase-2 Overfit + Astra Track 1 CUDA kernels
    m.attr("HAS_GLIMMER_OVERFIT") = true;
    m.attr("HAS_ASTRA86") = true;

    m.def("glimmer_dflash2_fc_5tap_rmsnorm", &glimmer_dflash2_fc_5tap_rmsnorm,
          py::arg("tap0"), py::arg("tap1"), py::arg("tap2"), py::arg("tap3"), py::arg("tap4"),
          py::arg("fc_trellis"), py::arg("fc_suh"), py::arg("fc_svh"), py::arg("norm_weight"),
          py::arg("fc_xh_scratch"), py::arg("out_hidden"), py::arg("norm_eps"));
    m.def("glimmer_lm_head_6bit_softcap", &glimmer_lm_head_6bit_softcap,
          py::arg("x_norm"), py::arg("trellis"), py::arg("suh"), py::arg("svh"),
          py::arg("x_had"), py::arg("logits_out"), py::arg("pre_scale"), py::arg("softcap"));
    m.def("glimmer_lm_head_6bit_draft_topk16", &glimmer_lm_head_6bit_draft_topk16,
          py::arg("x_norm"), py::arg("trellis"), py::arg("suh"), py::arg("svh"),
          py::arg("x_had"), py::arg("out_unary"), py::arg("out_cands"),
          py::arg("vocab_size"), py::arg("scale") = 1.0f, py::arg("softcap") = 0.0f);
    m.def("glimmer_lm_head_6bit_verify_sample", &glimmer_lm_head_6bit_verify_sample,
          py::arg("x_norm"), py::arg("trellis"), py::arg("suh"), py::arg("svh"),
          py::arg("x_had"), py::arg("out_ids"), py::arg("vocab_size"),
          py::arg("pre_scale"), py::arg("softcap"), py::arg("temperature"),
          py::arg("top_k"), py::arg("top_p"), py::arg("min_p"), py::arg("rng_seed"));

    m.def("glimmer_sandwich_post_pre_norm", &glimmer_sandwich_post_pre_norm,
          py::arg("y"), py::arg("x_resid"), py::arg("w_post"),
          py::arg("w_pre") = py::none(), py::arg("y_next") = py::none(), py::arg("tap_out") = py::none(),
          py::arg("eps_post") = 1e-8f, py::arg("bias_post") = 1.0f,
          py::arg("eps_pre") = 1e-5f, py::arg("bias_pre") = 1.0f);
    m.def("glimmer_dflash2_dynconv_prepare_vec", &glimmer_dflash2_dynconv_prepare_vec,
          py::arg("x"), py::arg("dyn"), py::arg("base"), py::arg("out"));
    m.def("glimmer_dflash2_dynconv_finish_rmsnorm", &glimmer_dflash2_dynconv_finish_rmsnorm,
          py::arg("y"), py::arg("dyn"), py::arg("base"), py::arg("x_resid"),
          py::arg("w_next") = py::none(), py::arg("y_next") = py::none(),
          py::arg("eps_next") = 1e-6f, py::arg("bias_next") = 0.0f);
    m.def("glimmer_rope_qknorm_swa_write", &glimmer_rope_qknorm_swa_write,
          py::arg("q"), py::arg("k"), py::arg("v"), py::arg("k_cache"), py::arg("v_cache"),
          py::arg("inv_freq"), py::arg("cache_seqlens"),
          py::arg("block_table") = py::none(), py::arg("positions") = py::none(), py::arg("position_ids") = py::none(),
          py::arg("position") = 0, py::arg("page_size") = 256,
          py::arg("norm_eps") = 1e-5f, py::arg("attn_factor") = 1.0f);
    m.def("glimmer_nope_qknorm", &glimmer_nope_qknorm,
          py::arg("q"), py::arg("k"), py::arg("norm_eps") = 1e-5f);
    m.def("glimmer_dflash2_kv_rope_ring_write_all5", &glimmer_dflash2_kv_rope_ring_write_all5,
          py::arg("kv_all"), py::arg("k_norm_ptrs"), py::arg("k_ring_ptrs"), py::arg("v_ring_ptrs"),
          py::arg("inv_freq"), py::arg("cache_seqlens"), py::arg("ring_write_pos"),
          py::arg("norm_is_bf16") = true, py::arg("norm_eps") = 1e-6f,
          py::arg("norm_constant_bias") = 0.0f, py::arg("attn_factor") = 1.0f);
    m.def("glimmer_dflash2_selector_tree_int4", &glimmer_dflash2_selector_tree_int4,
          py::arg("unary"), py::arg("cands"), py::arg("gate"), py::arg("pred_cb"), py::arg("succ_cb"),
          py::arg("anchor"), py::arg("temp_scale"), py::arg("tree_size"), py::arg("force_spine"),
          py::arg("out_ids"), py::arg("out_parent"), py::arg("out_depth"), py::arg("out_tree_meta"),
          py::arg("hint_tokens") = py::none(), py::arg("hint_match_len") = 0);
    m.def("glimmer_batched_verify_sample_splitv", &glimmer_batched_verify_sample_splitv,
          py::arg("logits"), py::arg("vocab_size"), py::arg("temperature"), py::arg("rng_seed"), py::arg("out_ids"));

    m.def("glimmer_sparse_head_m16_topk16", &glimmer_sparse_head_m16_topk16,
          py::arg("x"), py::arg("weight_i8"), py::arg("weight_scale"), py::arg("bias") = py::none(),
          py::arg("cols"), py::arg("n_active"), py::arg("vocab_size"),
          py::arg("out_unary"), py::arg("out_cands"),
          py::arg("head_pre_scale") = 1.0f, py::arg("head_softcap") = 0.0f, py::arg("head_post_scale") = 1.0f,
          py::arg("draft_scale") = 1.0f, py::arg("draft_softcap") = 0.0f);

    m.def("glimmer_tree_attn_fp16_tc", &glimmer_tree_attn_fp16_tc,
          py::arg("q"), py::arg("k_cache"), py::arg("v_cache"), py::arg("block_table") = py::none(),
          py::arg("cache_seqlens"), py::arg("tree_meta") = py::none(), py::arg("gate") = py::none(),
          py::arg("out"), py::arg("kv_append_len"), py::arg("page_size") = 256,
          py::arg("window_left") = -1, py::arg("window_right") = -1, py::arg("is_causal") = true,
          py::arg("sm_scale"), py::arg("num_splits") = 0);
    m.def("glimmer_tree_attn_q4_tc", &glimmer_tree_attn_q4_tc,
          py::arg("q"), py::arg("k_qwords"), py::arg("k_scales"), py::arg("v_qwords"), py::arg("v_scales"),
          py::arg("block_table"), py::arg("cache_seqlens"), py::arg("tree_meta") = py::none(),
          py::arg("gate") = py::none(), py::arg("out"),
          py::arg("kv_append_len"), py::arg("page_size") = 256, py::arg("sm_scale"), py::arg("num_splits") = 0);

    // Astra Track 1 compact LM head (exact 1/sqrt(26) + softcap 20 + full-vocab LSE + wanted gather) & TC DynConv
    m.def("astra86_prepare", &astra86_conv_prepare_torch, py::arg("x"), py::arg("w"), py::arg("base"));
    m.def("astra86_finish", &astra86_conv_finish_torch, py::arg("x"), py::arg("base"), py::arg("dyn"), py::arg("residual"));
    m.def("astra86_head", &astra86_head_compact_torch,
          py::arg("x"), py::arg("w"), py::arg("suh"), py::arg("svh"),
          py::arg("norm") = py::none(), py::arg("k") = 16,
          py::arg("target") = false, py::arg("raw_half") = true,
          py::arg("scale") = 1.0, py::arg("cap") = 0.0,
          py::arg("lse") = false, py::arg("wanted") = py::none());

    // Von Neumann Path #2: Ampere SOL-BW, 8-Warp Sparse MLP & DFlash-2 SOL ops
    m.attr("HAS_VN2_SOL_BW") = true;
    m.def("vn2_bench_mlp_k4_sol", &vn2_bench_mlp_k4_sol);
    m.def("vn2_bench_mlp_sparse_sol", &vn2_bench_mlp_sparse_sol);
    m.def("vn2_dynconv_pack_weight", &vn2_dynconv_pack_weight, py::arg("w"));
    m.def("vn2_dynconv_prepare_sol", &vn2_dynconv_prepare_sol, py::arg("x"), py::arg("w_packed"), py::arg("base"));
    m.def("vn2_fc_5tap_indexed_rmsnorm_sol", &vn2_fc_5tap_indexed_rmsnorm_sol,
          py::arg("tap0"), py::arg("tap1"), py::arg("tap2"), py::arg("tap3"), py::arg("tap4"),
          py::arg("row_idx"), py::arg("fc_trellis"), py::arg("fc_suh"), py::arg("fc_svh"),
          py::arg("norm_weight"), py::arg("fc_xh_scratch"), py::arg("out_hidden"), py::arg("norm_eps"));
    m.def("vn2_configure_l2_window", &vn2_configure_l2_window, py::arg("device"), py::arg("persist_mb"));
}

#endif
