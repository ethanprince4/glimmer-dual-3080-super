"""
Muse-Glimmer-1.5-30B + Aktor-Assistant (DFlash-2) Stage-3 Unified CUDA Overfit Glue

Merges Phase-2 Overfit + Astra Track 1 kernels behind 5 independent A/B env-var toggles:
  - EXL3_GLIMMER_OVERFIT_MLP  : L2-resident Glimmer MLP (W2T4 ks=1 + FP16 partials) + Aktor K=5/K=6/3.5b-4b-3.5b
  - EXL3_GLIMMER_SPARSE_I8    : Pure-CUDA sm_86 Tensor-Core INT8 Group-128 M<=16 Top-16 Sparse LM Head
  - EXL3_GLIMMER_FUSED_NORMS  : 832-thread Sandwich Post+Pre Norms + Tap Export, Fused TC DynConv Prepare,
                                832-thread DynConv Finish+RMSNorm, 128-bit PCIe Selector, Static Mask Embed,
                                4-Launch DFlash-2 KV Update, Single-Sync Pinned Tree Controller
  - EXL3_GLIMMER_TC_ATTN      : Pure-CUDA sm_86 Double-Buffered TC BLOCK_ROWS=64 Flash-Decoding inside
                                BC_Attention (zero Triton JIT stalls!) + Triton BLOCK_ROWS=64 fallback
  - EXL3_GLIMMER_VERIFY_HEAD  : Zero-logit-write Fused 6-bit LM Head (1 = Track 1 fused-norm exact astra86_head
                                for greedy/LSE/wanted/draft-6bit + Overfit verify_sample for Top-64/Gumbel;
                                2 = Overfit persistent 136-CTA kernel for all modes)
  - EXL3_GLIMMER_OVERFIT_ALL  : Master toggle (sets all 5 unless an individual var is explicitly set to 0)
"""

from __future__ import annotations
import math
import os
import torch


# =================================================================================================
# 0. Independent Runtime Env-Var Toggle Helpers
# =================================================================================================
def _flag_int(name: str, default: int = 0) -> int:
    val = os.environ.get(name)
    if val is not None:
        try:
            return int(val)
        except ValueError:
            return 0
    master = os.environ.get("EXL3_GLIMMER_OVERFIT_ALL")
    if master is not None:
        try:
            return 1 if int(master) != 0 else 0
        except ValueError:
            return 0
    return default


def flag_overfit_mlp() -> bool:
    return _flag_int("EXL3_GLIMMER_OVERFIT_MLP", 0) != 0


def flag_sparse_i8() -> bool:
    return _flag_int("EXL3_GLIMMER_SPARSE_I8", 0) != 0


def flag_fused_norms() -> bool:
    return _flag_int("EXL3_GLIMMER_FUSED_NORMS", 0) != 0


def flag_tc_attn() -> bool:
    return _flag_int("EXL3_GLIMMER_TC_ATTN", 0) != 0


def flag_verify_head() -> int:
    return _flag_int("EXL3_GLIMMER_VERIFY_HEAD", 0)


def _is_sm86_aligned(x: torch.Tensor) -> bool:
    return (
        x.is_cuda
        and x.is_contiguous()
        and (x.data_ptr() & 15) == 0
        and torch.cuda.get_device_capability(x.device) == (8, 6)
    )


def _linear_plain(layer, params: dict) -> bool:
    return (
        not layer.lora_a_tensors
        and layer.inner.bias is None
        and layer.post_scale == 1.0
        and "ovr" not in params
        and "capture" not in params
        and not params.get("reconstruct")
    )


# =================================================================================================
# 1. Static GPU Mask Embedding Cache for DFlashInputLayer
#    Only the 13 KB anchor row crosses PCIe; 15 constant mask rows stay permanently on GPU.
# =================================================================================================
class DFlashStaticMaskEmbed:
    """Drop-in replacement for DFlashInputLayer.forward() hot path (bsz=1, single anchor)."""

    def __init__(self, input_layer, target_model, device: torch.device):
        self.input_layer = input_layer
        self.target = target_model
        self.device = torch.device(device)
        self.n_mask = input_layer.native_draft_len - 1
        self.hidden = input_layer.hidden_size

        mask_ids = torch.full((1, self.n_mask), input_layer.mask_token_id, dtype=torch.long)
        with torch.no_grad():
            if input_layer.embed_modules == 1:
                m_emb = target_model.modules[0].forward(mask_ids, {})
            else:
                m_emb = mask_ids
                p = {}
                for m in target_model.modules[: input_layer.embed_modules]:
                    m_emb = m.forward(m.prepare_for_device(m_emb, p), p)
            if input_layer.input_embedding_scale != 1.0:
                m_emb = m_emb * input_layer.input_embedding_scale
            if getattr(input_layer, "mask_embedding", None) is not None:
                m_emb = (
                    input_layer.mask_embedding.to(m_emb.dtype)
                    .view(1, 1, -1)
                    .expand(1, self.n_mask, -1)
                    .contiguous()
                )
            self.static_out = torch.empty(
                (1, 1 + self.n_mask, self.hidden), dtype=torch.float16, device=self.device
            )
            self.static_out[:, 1:].copy_(m_emb.to(self.device, dtype=torch.float16))
        self.pinned_anchor = torch.empty((1, 1, self.hidden), dtype=torch.float16, pin_memory=True)

    def embed_anchor_only(self, anchor_id_cpu: torch.Tensor, params: dict) -> torch.Tensor:
        if self.input_layer.embed_modules == 1:
            row = self.target.modules[0].forward(anchor_id_cpu, params)
        else:
            row = anchor_id_cpu
            p = {}
            for m in self.target.modules[: self.input_layer.embed_modules]:
                row = m.forward(m.prepare_for_device(row, p), p)
        if self.input_layer.input_embedding_scale != 1.0:
            row = row * self.input_layer.input_embedding_scale
        if row.device.type == "cpu":
            self.pinned_anchor.copy_(row.to(torch.float16))
            self.static_out[:, :1].copy_(self.pinned_anchor, non_blocking=True)
        else:
            self.static_out[:, :1].copy_(row.to(self.device, dtype=torch.float16), non_blocking=True)
        return self.static_out


# =================================================================================================
# 2. Fused 4-Launch CUDA-Graphable DFlash-2 KV Update (replaces ~40 ungraphed Python launches!)
#    Fixes vs draft glue:
#      - Passes 3D ctx [1, seqlen, 6656] to exl3_mgemm (was 2D -> TORCH_CHECK_DIM crash!)
#      - Zero-allocation contiguous views for kv10_xh & kv10_out (no .contiguous() mallocs!)
#      - Supports BOTH FP32 and FP16 target tap tensors directly in registers!
# =================================================================================================
class GlimmerDFlash2FusedKVUpdater:
    """Pre-builds device pointer tables for Aktor-Assistant's 5 SWA layers for 4-launch KV updates."""

    @staticmethod
    def eligible(draft_model, rsg, ring_plan, target_hidden: list[torch.Tensor], ext) -> bool:
        if (
            not flag_fused_norms()
            or not hasattr(ext, "glimmer_dflash2_fc_5tap_rmsnorm")
            or not hasattr(ext, "glimmer_dflash2_kv_rope_ring_write_all5")
            or len(target_hidden) != 5
            or len(getattr(draft_model, "attn_modules", ())) != 5
            or rsg is None
            or ring_plan is None
            or len(ring_plan) != 1
            or ring_plan[0] is None
            or ring_plan[0][4] != 0  # shift == 0 (no ring wrap-shift this step)
        ):
            return False
        t0 = target_hidden[0]
        if (
            not t0.is_cuda
            or t0.dim() != 3
            or t0.shape[0] != 1
            or not (1 <= t0.shape[1] <= 16)
            or t0.shape[2] != 6656
            or t0.dtype not in (torch.float16, torch.float32)
        ):
            return False
        dev = torch.device(draft_model.input_layer.device)
        if dev.type != "cuda" or t0.device != dev:
            return False
        fc = draft_model.input_layer.proj
        fc_norm = draft_model.input_layer.norm
        if (
            getattr(fc, "quant_type", None) != "exl3"
            or not getattr(fc.inner, "mul1", False)
            or fc.inner.bias is not None
            or fc.inner.trellis.shape != (2080, 416, 80)
            or fc.pre_scale != 1.0
            or fc.post_scale != 1.0
            or fc.softcap != 0.0
            or fc_norm.constant_bias != 0.0
            or fc_norm.constant_scale != 1.0
            or fc_norm.weight is None
        ):
            return False
        for attn in draft_model.attn_modules:
            if torch.device(attn.device) != dev:
                return False
            if attn.num_kv_heads != 8 or attn.head_dim != 128 or attn.rope is None:
                return False
            kp = getattr(attn, "k_proj_ctx", None) or attn.k_proj
            vp = getattr(attn, "v_proj_ctx", None) or attn.v_proj
            for lin in (kp, vp):
                if (
                    getattr(lin, "quant_type", None) != "exl3"
                    or not getattr(lin.inner, "mul1", False)
                    or lin.inner.bias is not None
                    or lin.inner.trellis.shape != (416, 64, 96)
                    or lin.pre_scale != 1.0
                    or lin.post_scale != 1.0
                    or lin.softcap != 0.0
                ):
                    return False
        return True

    def __init__(self, draft_model, rsg_cache, ext, max_seqlen: int = 16, slot: int = 0):
        self.draft = draft_model
        self.ext = ext
        self.device = torch.device(draft_model.input_layer.device)
        self.max_seqlen = max_seqlen
        self.slot = slot

        fc_inner = draft_model.input_layer.proj.inner
        self.fc_trellis = fc_inner.trellis
        self.fc_suh = fc_inner.suh
        self.fc_svh = fc_inner.svh
        self.fc_norm_w = draft_model.input_layer.norm.weight.data
        self.fc_norm_eps = float(draft_model.input_layer.norm.rms_norm_eps)

        ptrs_t, ptrs_suh, ptrs_svh = [], [], []
        k_norm_ptrs, k_ring_ptrs, v_ring_ptrs = [], [], []
        norm_bf16 = None
        for attn in draft_model.attn_modules:
            kp = getattr(attn, "k_proj_ctx", None) or attn.k_proj
            vp = getattr(attn, "v_proj_ctx", None) or attn.v_proj
            for lin in (kp, vp):
                ptrs_t.append(lin.inner.trellis.data_ptr())
                ptrs_suh.append(lin.inner.suh.data_ptr())
                ptrs_svh.append(lin.inner.svh.data_ptr())
            kn = getattr(attn, "k_norm_ctx", None)
            kn_w = attn.k_norm_tensor if kn is None else kn.weight.data
            if kn_w is not None:
                norm_bf16 = (kn_w.dtype == torch.bfloat16)
                k_norm_ptrs.append(kn_w.data_ptr())
            else:
                k_norm_ptrs.append(0)
            rsl = rsg_cache.get_recurrent_layer((attn.layer_idx, 0))
            ks, vs = rsl.get_state_tensors()
            k_ring_ptrs.append(ks[slot].data_ptr())
            v_ring_ptrs.append(vs[slot].data_ptr())

        self.kv10_ptrs_trellis = torch.tensor(ptrs_t, dtype=torch.int64, device=self.device)
        self.kv10_ptrs_suh = torch.tensor(ptrs_suh, dtype=torch.int64, device=self.device)
        self.kv10_ptrs_svh = torch.tensor(ptrs_svh, dtype=torch.int64, device=self.device)
        self.k_norm_ptrs = torch.tensor(k_norm_ptrs, dtype=torch.int64, device=self.device)
        self.k_ring_ptrs = torch.tensor(k_ring_ptrs, dtype=torch.int64, device=self.device)
        self.v_ring_ptrs = torch.tensor(v_ring_ptrs, dtype=torch.int64, device=self.device)

        a0 = draft_model.attn_modules[0]
        self.inv_freq = a0.rope.inv_freq.to(self.device).contiguous()
        self.norm_is_bf16 = bool(norm_bf16) if norm_bf16 is not None else True
        self.norm_eps = float(a0.norm_eps)
        self.norm_bias = float(a0.norm_constant_bias)
        self.attn_factor = float(getattr(a0.rope, "attn_factor", 1.0))

        # Pre-allocated flat static workspaces (100% zero-alloc, contiguous for any seqlen <= max_seqlen!)
        self.fc_xh = torch.empty((max_seqlen, 33280), dtype=torch.float16, device=self.device)
        self.ctx_hidden = torch.empty((1, max_seqlen, 6656), dtype=torch.float16, device=self.device)
        self.kv10_xh_flat = torch.empty((10 * max_seqlen * 6656,), dtype=torch.float16, device=self.device)
        self.kv10_out_flat = torch.empty((10 * max_seqlen * 1024,), dtype=torch.float16, device=self.device)
        self.d_rope_pos = torch.zeros((1,), dtype=torch.int32, device=self.device)
        self.d_ring_pos = torch.zeros((1,), dtype=torch.int32, device=self.device)

    def update(
        self,
        taps5: list[torch.Tensor],
        seqlen: int,
        rope_pos: int | torch.Tensor,
        ring_pos: int | torch.Tensor,
    ):
        assert len(taps5) == 5 and 1 <= seqlen <= self.max_seqlen
        fc_xh = self.fc_xh[:seqlen]
        ctx = self.ctx_hidden[:, :seqlen, :]
        # Exact contiguous views (zero allocation!)
        kv_xh = self.kv10_xh_flat[: 10 * seqlen * 6656].view(10, seqlen, 6656)
        kv_out = self.kv10_out_flat[: 10 * seqlen * 1024].view(10, seqlen, 1024)

        # 1. Zero-torch.cat 5-tap fc (5-bit reg_m16) + hidden_norm (supports FP32 or FP16 taps!)
        self.ext.glimmer_dflash2_fc_5tap_rmsnorm(
            taps5[0][:, :seqlen, :].contiguous(),
            taps5[1][:, :seqlen, :].contiguous(),
            taps5[2][:, :seqlen, :].contiguous(),
            taps5[3][:, :seqlen, :].contiguous(),
            taps5[4][:, :seqlen, :].contiguous(),
            self.fc_trellis, self.fc_suh, self.fc_svh,
            self.fc_norm_w, fc_xh, ctx, self.fc_norm_eps,
        )

        # 2. Single 10-matrix K=6 reg_m16_mgemm for ALL 5 layers' k_proj & v_proj (3D A = [1, seqlen, 6656]!)
        self.ext.exl3_mgemm(
            ctx,
            self.kv10_ptrs_trellis,
            kv_out,
            self.kv10_ptrs_suh,
            kv_xh,
            self.kv10_ptrs_svh,
            None, None,
            6.0,     # K = 6 bits
            -1,      # force_shape_idx = auto -> hits exl3_mgemm_reg_m16_overfit!
            False,   # mcg
            True,    # mul1
            -1, -1, 0, 1,
        )

        # 3. Single-launch weighted K-norm + exact 2*pi NeoX RoPE + direct K/V ring write across all 5 layers!
        if isinstance(rope_pos, int):
            self.d_rope_pos.fill_(rope_pos)
            t_rope = self.d_rope_pos
        else:
            t_rope = rope_pos
        if isinstance(ring_pos, int):
            self.d_ring_pos.fill_(ring_pos)
            t_ring = self.d_ring_pos
        else:
            t_ring = ring_pos

        self.ext.glimmer_dflash2_kv_rope_ring_write_all5(
            kv_out,
            self.k_norm_ptrs, self.k_ring_ptrs, self.v_ring_ptrs,
            self.inv_freq, t_rope, t_ring,
            self.norm_is_bf16, self.norm_eps, self.norm_bias, self.attn_factor,
        )


# =================================================================================================
# 3. Single-Sync Packed 256-Byte Pinned Tree Metadata & Static Pinned KV Compaction Controller
# =================================================================================================
class GlimmerPinnedTreeController:
    """Zero-allocation pinned host staging for Tree-16 metadata & KV row compaction."""

    def __init__(self, tree_n: int, devices: list[torch.device]):
        self.tree_n = tree_n
        self.devices = [torch.device(d) for d in devices]
        # Packed [4*tree_n] int32 = 256 bytes: [0..2n) meta, [2n..3n) parent, [3n..4n) depth
        self.host_pack = torch.empty((4 * tree_n,), dtype=torch.int32, pin_memory=True)
        self.host_pos = torch.empty((1, tree_n), dtype=torch.int32, pin_memory=True)
        self.dev_pos_ids = {
            d: torch.empty((1, tree_n), dtype=torch.int32, device=d) for d in self.devices
        }
        self.host_src = torch.empty((tree_n,), dtype=torch.int64, pin_memory=True)
        self.host_dst = torch.empty((tree_n,), dtype=torch.int64, pin_memory=True)
        self.dev_src = {d: torch.empty((tree_n,), dtype=torch.int64, device=d) for d in self.devices}
        self.dev_dst = {d: torch.empty((tree_n,), dtype=torch.int64, device=d) for d in self.devices}

    def ensure_device(self, d: torch.device):
        d = torch.device(d)
        if d not in self.dev_src:
            self.dev_pos_ids[d] = torch.empty((1, self.tree_n), dtype=torch.int32, device=d)
            self.dev_src[d] = torch.empty((self.tree_n,), dtype=torch.int64, device=d)
            self.dev_dst[d] = torch.empty((self.tree_n,), dtype=torch.int64, device=d)

    def stage_tree_meta_multi_gpu(
        self,
        t_meta_src: torch.Tensor,
        t_parent_src: torch.Tensor,
        t_depth_src: torch.Tensor,
        base_pos: int,
        get_tree_meta_fn,
    ) -> tuple[list[int], torch.Tensor, dict[torch.device, torch.Tensor]]:
        """ONE single D2H sync for meta+parent+depth, then non-blocking pinned H2D to all GPUs!"""
        n = self.tree_n
        self.host_pack[0 : 2 * n].copy_(t_meta_src.view(-1), non_blocking=True)
        self.host_pack[2 * n : 3 * n].copy_(t_parent_src.view(-1), non_blocking=True)
        self.host_pack[3 * n : 4 * n].copy_(t_depth_src.view(-1), non_blocking=True)
        torch.cuda.current_stream(t_meta_src.device).synchronize()

        h_meta = self.host_pack[0 : 2 * n]
        h_parent = self.host_pack[2 * n : 3 * n]
        h_depth = self.host_pack[3 * n : 4 * n]
        torch.add(h_depth, base_pos, out=self.host_pos[0])

        for td in self.devices:
            self.ensure_device(td)
            if td == t_meta_src.device:
                get_tree_meta_fn(td, n).copy_(t_meta_src, non_blocking=True)
                self.dev_pos_ids[td].copy_(self.host_pos, non_blocking=True)
            else:
                get_tree_meta_fn(td, n).copy_(h_meta, non_blocking=True)
                self.dev_pos_ids[td].copy_(self.host_pos, non_blocking=True)
        return h_parent.tolist(), self.host_pos, self.dev_pos_ids

    def compact_kv_zero_alloc(
        self,
        ext,
        dev: torch.device,
        ptrs_t: torch.Tensor,
        row_bytes_t: torch.Tensor,
        src_list: list[int],
        dst_list: list[int],
    ):
        """Zero-allocation pinned H2D + compact_kv_rows launch."""
        m = len(src_list)
        if m == 0 or m > self.tree_n:
            if m > self.tree_n:
                src_t = torch.tensor(src_list, dtype=torch.int64, device=dev)
                dst_t = torch.tensor(dst_list, dtype=torch.int64, device=dev)
                ext.compact_kv_rows(ptrs_t, row_bytes_t, src_t, dst_t)
            return
        self.ensure_device(dev)
        hs = self.host_src
        hd = self.host_dst
        for i in range(m):
            hs[i] = src_list[i]
            hd[i] = dst_list[i]
        d_src = self.dev_src[dev][:m]
        d_dst = self.dev_dst[dev][:m]
        d_src.copy_(hs[:m], non_blocking=True)
        d_dst.copy_(hd[:m], non_blocking=True)
        ext.compact_kv_rows(ptrs_t, row_bytes_t, d_src, d_dst)


# =================================================================================================
# 4. SparseHead M<=16 INT8 Tensor-Core Top-16 Adapter (EXL3_GLIMMER_SPARSE_I8)
# =================================================================================================
def sparse_head_topk16_overfit(
    sparse_head,
    ext,
    x: torch.Tensor,
    k: int,
    scale: float = 1.0,
    softcap: float = 0.0,
    head_softcap: bool = True,
    head_pre_scale: bool = True,
    vocab_size: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Fast path for SparseHead.topk() when EXL3_GLIMMER_SPARSE_I8=1, k==16, M<=16, weight_i8 ready."""
    if (
        not flag_sparse_i8()
        or k != 16
        or not hasattr(ext, "glimmer_sparse_head_m16_topk16")
        or not sparse_head.int8
        or sparse_head.weight_i8 is None
        or sparse_head.n_active < 16
        or x.dtype != torch.float16
    ):
        return None
    shape = x.shape[:-1]
    x2 = x.reshape(-1, x.shape[-1])
    m = x2.shape[0]
    if m < 1 or m > 16 or (sparse_head.k % 128) != 0:
        return None
    if x2.shape[-1] < sparse_head.k:
        x2 = torch.nn.functional.pad(x2, (0, sparse_head.k - x2.shape[-1]))
    x2 = x2.contiguous()

    lin = sparse_head.linear
    out_unary = torch.empty((m, 16), dtype=torch.float32, device=x2.device)
    out_cands = torch.empty((m, 16), dtype=torch.int64, device=x2.device)
    ext.glimmer_sparse_head_m16_topk16(
        x2,
        sparse_head.weight_i8,
        sparse_head.weight_scale,
        sparse_head.bias,
        sparse_head.cols,
        sparse_head.n_active,
        vocab_size if vocab_size is not None else sparse_head.vocab_size,
        out_unary,
        out_cands,
        float(lin.pre_scale) if head_pre_scale else 1.0,
        float(lin.softcap) if head_softcap else 0.0,
        float(lin.post_scale),
        float(scale),
        float(softcap),
    )
    return out_unary.view(*shape, 16), out_cands.view(*shape, 16)


# =================================================================================================
# 5. Fused Sandwich Post+Pre Norm + Optional Clamped FP16 Tap Export (EXL3_GLIMMER_FUSED_NORMS)
# =================================================================================================
def glimmer_sandwich(
    ext,
    x: torch.Tensor,
    y: torch.Tensor,
    post,
    pre,
    params: dict,
    export_tap: bool = False,
) -> tuple[bool, torch.Tensor | None, torch.Tensor | None]:
    """
    Runs 832-thread glimmer_sandwich_post_pre_norm when eligible.
    Returns (ran, y_next_or_None, tap_fp16_or_None).
    """
    if (
        not flag_fused_norms()
        or not hasattr(ext, "glimmer_sandwich_post_pre_norm")
        or post is None
        or params.get("prefill")
        or "capture" in params
        or "ovr" in params
        or params.get("export_state_norm_keys")
        or params.get("backend")
        or not x.is_cuda
        or not y.is_cuda
        or x.device != y.device
        or x.dtype != torch.float32
        or y.dtype not in (torch.float32, torch.float16)
        or x.shape != y.shape
        or not x.is_contiguous()
        or not y.is_contiguous()
        or x.shape[-1] != 6656
        or "forward" in vars(post)
        or post.constant_scale != 1.0
        or post.weight is None
        or post.weight.device != x.device
        or post.weight.dtype not in (torch.bfloat16, torch.float16)
        or post.weight.numel() != 6656
    ):
        return False, None, None

    if pre is not None:
        if (
            "forward" in vars(pre)
            or pre.constant_scale != 1.0
            or pre.weight is None
            or pre.weight.device != x.device
            or pre.weight.dtype != post.weight.dtype
            or pre.weight.numel() != 6656
        ):
            pre = None

    if pre is None and not export_tap:
        return False, None, None

    y_next = torch.empty(x.shape, dtype=torch.float16, device=x.device) if pre is not None else None
    tap_out = torch.empty(x.shape, dtype=torch.float16, device=x.device) if export_tap else None
    ext.glimmer_sandwich_post_pre_norm(
        y,
        x,
        post.weight.data,
        pre.weight.data if pre is not None else None,
        y_next,
        tap_out,
        float(post.rms_norm_eps),
        float(post.constant_bias),
        float(pre.rms_norm_eps) if pre is not None else 1e-5,
        float(pre.constant_bias) if pre is not None else 1.0,
    )
    return True, y_next, tap_out


# =================================================================================================
# 6. Fused Tensor-Core DFlash-2 DynConv Prepare (Track 1) (EXL3_GLIMMER_FUSED_NORMS)
# =================================================================================================
def astra86_conv_prepare(ext, conv, x: torch.Tensor, params: dict):
    """Fuses 6656x1664 FP16/BF16 Tensor-Core GEMM + Group-16 2-tap prepare conv into 1 launch."""
    if not (flag_fused_norms() and hasattr(ext, "astra86_prepare")):
        return None
    layer = conv.proj
    if not (
        x.shape == (1, 16, 6656)
        and x.dtype == torch.float16
        and _is_sm86_aligned(x)
        and conv.kernel_size == 2
        and conv.group_size == 16
        and getattr(layer, "quant_type", None) == "fp16"
        and layer.pre_scale == 1.0
        and not layer.softcap
        and _linear_plain(layer, params)
    ):
        return None
    w = layer.inner.weight
    base = conv.base_kernel
    if not (
        w.shape == (6656, 1664)
        and w.dtype in (torch.float16, torch.bfloat16)
        and w.device == x.device
        and w.is_contiguous()
        and (w.data_ptr() & 15) == 0
        and base is not None
        and base.shape == (2, 2, 6656)
        and base.dtype in (torch.float16, torch.bfloat16)
        and base.device == x.device
        and base.is_contiguous()
        and (base.data_ptr() & 15) == 0
    ):
        return None
    if os.environ.get("EXL3_DFLASH2_SOL", "0") != "0" and hasattr(ext, "vn2_dynconv_prepare_sol"):
        wp = getattr(conv, "_vn2_w_packed", None)
        if wp is None or wp.device != w.device:
            if torch.cuda.is_current_stream_capturing():
                return ext.astra86_prepare(x, w, base)
            wp = ext.vn2_dynconv_pack_weight(w)
            conv._vn2_w_packed = wp
        return ext.vn2_dynconv_prepare_sol(x, wp, base)
    return ext.astra86_prepare(x, w, base)


# =================================================================================================
# 7. Fused Zero-Logit-Write 6-bit LM Head for Target Verify & Draft Fallback (EXL3_GLIMMER_VERIFY_HEAD)
#    Mode 1: Track 1 astra86_head (fused final FP32 RMSNorm + exact 1/sqrt(26) + softcap 20 + LSE/wanted)
#            for greedy verify & draft-6bit, PLUS Overfit glimmer_lm_head_6bit_verify_sample for
#            stochastic Top-K(<=64)+top_p+min_p / Gumbel verify!
#    Mode 2: Overfit persistent 136-CTA glimmer_lm_head_6bit_verify_sample / draft_topk16 for all modes!
# =================================================================================================
def eligible_head_6bit(lm, x: torch.Tensor, params: dict, allow_k45: bool = True) -> bool:
    if not (
        flag_verify_head() != 0
        and x.ndim == 3
        and x.shape[0] == 1
        and 1 <= x.shape[1] <= 16
        and x.shape[2] == 6656
        and _is_sm86_aligned(x)
        and getattr(lm, "quant_type", None) == "exl3"
        and lm.inner.mul1
        and lm.inner.trellis.shape[:2] == (416, 12632)
        and lm.inner.trellis.device == x.device
        and _linear_plain(lm, params)
    ):
        return False
    return lm.inner.K in ((4, 5, 6) if allow_k45 else (6,))


def compact_draft_head(ext, lm, x: torch.Tensor, k: int, *, scale: float = 1.0, cap: float = 0.0):
    """Zero-logit-write draft Top-16 over full 6-bit (or 4/5-bit) lm_head."""
    mode = flag_verify_head()
    a = lm.inner
    if mode == 2 and k == 16 and a.K == 6 and hasattr(ext, "glimmer_lm_head_6bit_draft_topk16"):
        m = x.shape[1]
        x_had = torch.empty((m, 6656), dtype=torch.float16, device=x.device)
        out_u = torch.empty((1, m, 16), dtype=torch.float32, device=x.device)
        out_c = torch.empty((1, m, 16), dtype=torch.int64, device=x.device)
        ext.glimmer_lm_head_6bit_draft_topk16(
            x, a.trellis, a.suh, a.svh, x_had, out_u, out_c, 202048, float(scale), float(cap)
        )
        return out_u, out_c
    if hasattr(ext, "astra86_head"):
        values, ids, _, _ = ext.astra86_head(
            x, a.trellis, a.suh, a.svh, None, k, False,
            a.default_out_dtype == torch.half, float(scale), float(cap), False, None
        )
        return values, ids
    return None


def classify_verify_sampler(job, generator) -> dict | None:
    """
    Returns verify spec dict if job can bypass full 6.5 MB logit materialization, else None:
      {"kind": "greedy"}
      {"kind": "stochastic", "temperature": float, "top_k": int, "top_p": float, "min_p": float}
    """
    mode = flag_verify_head()
    if mode == 0:
        return None
    from ..generator.sampler.presets import ArgmaxSampler, CategoricalSampler, ComboSampler
    from ..generator.sampler.custom import SS_Argmax, SS_Fused

    if (
        len(job.sampler.steps) != 1
        or job.sampler.reqs_past_ids
        or job.filters
        or job.banned_strings
        or job.checkpoint is not None
        or job.forced_ids is not None
        or job.device_logit_mask is not None
        or job.new_tokens < max(job.min_new_tokens, 1)
        or job.return_logits
        or job.return_probs
        or job.return_top_tokens
        or generator.model.loaded_tp
        or generator.solospec_draft
        or generator.mtp_draft
        or generator.tokenizer.actual_vocab_size != 202048
        or "receive_logits" in vars(job)
        or "forward" in vars(job.sampler)
    ):
        return None

    step = job.sampler.steps[0]
    if type(step) is SS_Argmax or (type(step) is SS_Fused and step.mode == SS_Fused.MODE_GREEDY):
        return {"kind": "greedy"}

    if type(step) is SS_Fused and step.mode in (SS_Fused.MODE_SAMPLE, SS_Fused.MODE_SAMPLE_FILTERS):
        if hasattr(step, "temperature"):
            temp = float(step.temperature)
            temp_first = bool(getattr(step, "temp_first", True))
        else:
            inv_t = float(getattr(step, "inv_temp", 1.0))
            inv_tf = float(getattr(step, "inv_temp_filter", 1.0))
            temp = (1.0 / inv_t) if inv_t > 1e-6 else 0.0
            temp_first = abs(inv_tf - inv_t) < 1e-6 or abs(temp - 1.0) < 1e-6
        if temp <= 1e-6:
            return {"kind": "greedy"}
        if step.mode == SS_Fused.MODE_SAMPLE:
            return {"kind": "stochastic", "temperature": temp, "top_k": 0, "top_p": 1.0, "min_p": 0.0}
        # SS_Fused MODE_SAMPLE_FILTERS: glimmer_lm_head_6bit_verify_sample applies temp before min_p/top_p
        if not (temp_first or abs(temp - 1.0) < 1e-6):
            return None
        has_topk = bool(step.filters & SS_Fused.F_TOPK)
        has_topp = bool(step.filters & SS_Fused.F_TOPP)
        has_minp = bool(step.filters & SS_Fused.F_MINP)
        top_k = int(step.top_k) if has_topk else 0
        top_p = float(step.top_p) if has_topp else 1.0
        min_p = math.exp(float(step.minp_log)) if has_minp else 0.0
        if has_topk and 2 <= top_k <= 64:
            return {"kind": "stochastic", "temperature": temp, "top_k": top_k, "top_p": top_p, "min_p": min_p}
        if not has_topk and not has_topp and not has_minp:
            return {"kind": "stochastic", "temperature": temp, "top_k": 0, "top_p": 1.0, "min_p": 0.0}
    return None


def verify_head_forward(ext, norm, lm, x: torch.Tensor, params: dict, spec: dict) -> torch.Tensor | None:
    """
    Runs fused zero-logit-write target verification from pre-norm FP32 residual x [1, 16, 6656].
    Returns [1, 16, 1] int64 token IDs on GPU, or None to fall back to standard norm + lm_head.
    """
    mode = flag_verify_head()
    if mode == 0 or not (
        x.shape == (1, 16, 6656)
        and x.dtype == torch.float32
        and lm.caps.get("logits_output")
        and abs(lm.pre_scale - 26 ** -0.5) < 1e-8
        and lm.softcap == 20.0
        and "forward" not in vars(lm)
        and "forward" not in vars(norm)
        and norm.rms_norm_eps == 1e-5
        and norm.constant_bias == 0.0
        and norm.constant_scale == 1.0
        and norm.weight.device == x.device
        and norm.out_dtype == torch.half
        and not params.get("export_state_norm_keys")
        and not params.get("last_tokens_only")
        and not params.get("head_raw_unscaled")
        and not params.get("head_raw_logits")
        and "resid_pending" not in params
        and "hc_pending" not in params
    ):
        return None

    kind = spec["kind"]
    a = lm.inner

    # Mode 1 + Greedy: Track 1's fused FP32 RMSNorm + exact 1579-CTA head_compact!
    if kind == "greedy" and mode == 1 and hasattr(ext, "astra86_head") and eligible_head_6bit(lm, x, params, allow_k45=True):
        _, ids, _, _ = ext.astra86_head(
            x, a.trellis, a.suh, a.svh, norm.weight.data, 1, True,
            a.default_out_dtype == torch.half, 1.0, 0.0, False, None
        )
        return ids  # [1, 16, 1] int64

    # Mode 2 (any) OR Mode 1 + Stochastic: Overfit's 136-CTA persistent glimmer_lm_head_6bit_verify_sample!
    if hasattr(ext, "glimmer_lm_head_6bit_verify_sample") and eligible_head_6bit(lm, x, params, allow_k45=False):
        x_norm = norm.forward(x, params)
        x_had = torch.empty((16, 6656), dtype=torch.float16, device=x.device)
        out_ids = torch.empty((16,), dtype=torch.int64, device=x.device)
        if kind == "greedy":
            ext.glimmer_lm_head_6bit_verify_sample(
                x_norm, a.trellis, a.suh, a.svh, x_had, out_ids,
                202048, float(lm.pre_scale), float(lm.softcap),
                0.0, 1, 1.0, 0.0, 0,
            )
        else:
            seed = int(spec.get("rng_seed", 0))
            ext.glimmer_lm_head_6bit_verify_sample(
                x_norm, a.trellis, a.suh, a.svh, x_had, out_ids,
                202048, float(lm.pre_scale), float(lm.softcap),
                float(spec["temperature"]), int(spec["top_k"]),
                float(spec["top_p"]), float(spec["min_p"]), seed,
            )
        return out_ids.view(1, 16, 1)

    return None
