"""Opt-in prefilled single-job Tree-16 graph engine, for the pinned ExLlamaV3 build.
The only Python calls during a native run are *outside* nd_run (admission and flush).
"""
from __future__ import annotations

import ctypes as ct
import os
from pathlib import Path
import random
import threading
import time

# CDLL releases the GIL; a concurrent shutdown must not free a live graph or
# pinned buffer. The generator itself still requires a single serving worker.
_lease_lock = threading.RLock()

M, H, PAGE, TABLE, MAX_POS, MAX_FLUSH = 16, 6656, 256, 528, 131072, 256
TAPS = (1, 13, 25, 37, 49)
V, I, U, F = ct.c_void_p, ct.c_int32, ct.c_uint32, ct.c_float


class Sampling(ct.Structure):
    _fields_ = [(k, I) for k in ('mode', 'filters', 'k', 'size')] + [
        (k, F) for k in ('inv_temp', 'minp_log', 'p', 'inv_filter')]


class Binding(ct.Structure):
    _fields_ = [(k, V*2) for k in ('stream', 'state', 'pages', 'target_bt', 'tree', 'planes', 'input')] + [
        ('draft_bt', V), ('taps', V*3), ('split', V), ('weight', V), ('counts', I*2),
        ('target_cap', I), ('draft_cap', I), ('target_slots', I), ('draft_slots', I),
        ('hidden', I), ('vocab', I), ('mask', I), ('dtype', I), ('pinned', I), ('kick', I),
        ('draft_scale', F), ('sampler', Sampling)]


class Output(ct.Structure):
    _fields_ = [(k, I) for k in ('count', 'rounds', 'done', 'pos', 'window', 'draft_window')] + [
        ('tokens', I*MAX_FLUSH), ('lengths', I*MAX_FLUSH)]


def _library():
    # CDLL (not PyDLL) releases the GIL. torch has initialized the CUDA runtime
    # before we load the sibling DLL. The API never accepts Python callbacks.
    override = os.environ.get('EXL3_NATIVE_DRIVER_DLL')
    if override:
        dll_path = Path(override)
    elif os.environ.get('EXL3_SHADOW_LOOKAHEAD', '0') not in ('0', '', 'false', 'False'):
        dll_path = Path(__file__).resolve().with_name(
            'shadow_promote_sm86.dll' if os.name == 'nt' else 'shadow_promote_sm86.so'
        )
    else:
        dll_path = Path(__file__).resolve().with_name(('native_decode_driver.dll' if __import__('os').name == 'nt' else 'native_decode_driver.so'))
    dll = ct.CDLL(str(dll_path))
    dll.nd_error.restype = ct.c_char_p
    dll.nd_error.argtypes = []
    dll.nd_destroy.argtypes = [V]
    dll.nd_destroy.restype = None
    def checked(rc, func, args):
        if rc:
            raise RuntimeError(f'{func.__name__}: {dll.nd_error().decode("utf-8", "replace")}')
    for name, types in {
        'create': [ct.POINTER(Binding), I, I, ct.POINTER(V)],
        'prime': [V, ct.POINTER(I), ct.POINTER(U)], 'capture': [V], 'bind': [V,V,V,V],
        'draft': [V], 'publish': [V,V,V,V], 'first': [V], 'tap': [V,I,V],
        'split': [V,V], 'second': [V], 'verify': [V,V,I,I], 'append': [V,V,V,V,V,I],
        'end': [V], 'run': [V, ct.POINTER(I), ct.POINTER(U), ct.POINTER(Output)],
    }.items():
        fn = getattr(dll, 'nd_' + name)
        fn.argtypes, fn.restype, fn.errcheck = types, I, checked
    return dll


def require(condition, message):
    if not condition:
        raise RuntimeError('native Tree-16: ' + message)


def ptr_of(x, device, dtype, shape):
    require(x.device.index == device and x.is_cuda and x.dtype == dtype and x.is_contiguous()
            and tuple(x.shape) == shape and x.data_ptr() % 16 == 0,
            f'bad tensor, expected contiguous {shape} {dtype} on CUDA {device}, got {x.shape} {x.dtype} {x.device}')
    return x.data_ptr()


def _key(g, job, width):
    # Do not pretend to implement stateful masks, token healing, or arbitrary sampler code.
    if (width != 15 or not g.dflash_draft or g.model.loaded_tp or g.prev_ids or g.hybrid_draft_tokens
            or g.sparse_head is not None or g.draft_calibrator is not None or g.dynamic_draft
            or len(job.sequences) != 1 or not job.is_prefill_done() or job.recurrent_state is None
            or job.new_tokens < max(0, job.min_new_tokens) or job.filters or job.forced_ids is not None
            or job.banned_strings or job.checkpoint is not None or job.embeddings or job.return_logits
            or job.return_probs or job.return_top_tokens or len(job.stop_tokens) > M
            or job.sampler.reqs_past_ids or not getattr(job.sampler, 'fused_only', False)
            or len(job.sampler.steps) != 1 or type(job.rng) is not random.Random):
        return None
    seq = job.sequences[0]
    if len(seq.sequence_ids) != seq.kv_position + 1 or seq.kv_position >= MAX_POS:
        return None
    from exllamav3.generator.sampler.custom import SS_Fused
    f = job.sampler.steps[0]
    if type(f) is not SS_Fused or type(job.sampler).__module__ not in {
            'exllamav3.generator.sampler.presets', 'exllamav3.generator.sampler.custom'}:
        return None
    vocab = min(g.model.config.vocab_size, g.tokenizer.actual_vocab_size)
    return (f.mode, f.filters, f.top_k, vocab, f.inv_temp, f.minp_log, f.top_p, f.inv_temp_filter)


def _limit(pos, allocated, remaining, requeue, flush):
    if not 1 <= flush <= MAX_FLUSH:
        raise ValueError('EXL3_NATIVE_FLUSH must be in [1,256]')
    # A page hash may exchange the page for an existing physical copy. Publish
    # before crossing any boundary. The last round may write M-1 extra rows.
    return min(flush, remaining, requeue, PAGE - pos % PAGE, MAX_POS - pos,
               allocated * PAGE - pos - (M - 1))


def _draws(rng, limit):
    # Match the generator's pinned W-row pass: row j uses draw j, then only
    # positions actually consumed advance the job RNG, regardless of tree shape.
    copy = random.Random(0)
    copy.setstate(rng.getstate())
    return (U * (limit + M))(*(copy.randint(0, 0xffffffff) for _ in range(limit + M)))


def _cache_geometry(cache):
    layers = list(cache.get_all_recurrent_layers().values())
    caps = {(r.module.kv_state_size, r.max_batch_size) for r in layers}
    require(len(caps) == 1 and all(not r.tails and r.module.kv_state_size >= r.module.sliding_window + PAGE + M
                                   for r in layers), 'requires uniform overprovisioned, tail-free SWA')
    return caps.pop()


# An engine stays parked (graphs kept) while other paths serve the batch, so nothing its graphs point into may be
# freed meanwhile. Two kinds of buffer could be:
# - dflash2_topk (exllamav3_ext/dflash2.cu) keeps process-wide per-device scratch (TopkScratch) that it grows by
#   cudaFree + cudaMalloc: part_v/part_ix by rows * splits * k (at least 65536), part_m/part_s by rows * splits
#   (at least 4096), counters by rows (at least 64). The packed/ping-pong paths grow it (2 jobs x 60 rows = 120
#   rows > 64 counters). Every call goes through the guard below, which keeps a lower bound of the real
#   capacities and bumps an epoch whenever a call may have reallocated; an engine captured in an older epoch
#   is rebuilt. The capacities only grow, so after the largest batch shape has run once, parked engines resume.
#   (No pre-reservation: growing the scratch here would free buffers other paths' graphs may have captured.)
# - Grow-on-demand Python caches that replace their tensor (triton_paged _get_identity_bt / _get_zeros_i32) and
#   GTensorCache.drop_all: the engine holds every such tensor alive (_graph_pins) and is rebuilt after drop_all.
_topk = {'epoch': 0, 'caps': {}}
_TOPK_MIN = (65536, 4096, 64)


def _topk_note(device, rows, vocab, k):
    e = 16 if vocab <= 64 * 256 * 16 else 32
    splits = -(-vocab // (256 * e))
    need = (rows * splits * k, rows * splits, rows)
    caps = _topk['caps'].get(device, (0, 0, 0))
    if any(n > c for n, c in zip(need, caps)):
        _topk['epoch'] += 1
        _topk['caps'][device] = tuple(max(n, lo) if n > c else c for n, c, lo in zip(need, caps, _TOPK_MIN))


def _guard_topk(ext):
    fn = ext.dflash2_topk
    if getattr(fn, 'native_tree_guard', False):
        return
    def dflash2_topk(logits, vocab, scale, softcap, values, *args, **kwargs):
        _topk_note(logits.device.index, logits.shape[0] * logits.shape[1], int(vocab), values.shape[-1])
        return fn(logits, vocab, scale, softcap, values, *args, **kwargs)
    dflash2_topk.native_tree_guard = True
    ext.dflash2_topk = dflash2_topk


def _graph_pins():
    from exllamav3.util.tensor import g_tensor_cache
    from exllamav3.modules.attention_fn import triton_paged
    held = [v for _, v in g_tensor_cache.cache.values()]
    for name in ('_id_bt_cache', '_zeros_i32_cache', '_dummy_f32_cache'):
        held.extend(getattr(triton_paged, name, {}).values())
    return g_tensor_cache.gen, held


class Engine:
    def __init__(self, g, job, key):
        import torch
        from exllamav3.ext import exllamav3_ext as ext
        from exllamav3.modules.linear import lora_epoch
        from exllamav3.modules.attention_fn.triton_paged import get_tree_meta
        self.t, self.ext, self.key = torch, ext, key
        self.model, self.draft = g.model, g.draft_model
        self.epoch, self.captured_epoch = lora_epoch, lora_epoch.value
        self.cache, self.dcache = g.cache, g.draft_cache
        self.dll, self.handle, self.graphs = _library(), V(), []
        self.table_ref = None
        self.closed = False
        self.shadow_enabled = False
        self.shadow_graphs = []
        self.shadow_pool = None
        self.shadow_predictor = None
        self.shadow_epoch = 0
        self.topk_epoch, self.pins = -1, None
        self._validate()
        weight = self.model.modules[0].embedding.weight
        self.streams = [torch.cuda.Stream(device=i) for i in (0, 1)]
        self.cap, self.slots = _cache_geometry(self.cache)
        self.dcap, self.dslots = _cache_geometry(self.dcache)
        self.storage = [[], []]
        self.planes = self._describe()
        def pair(shape, dtype):
            return [torch.empty(shape, device=f'cuda:{i}', dtype=dtype) for i in (0, 1)]
        self.state = pair((164,), torch.int32)
        self.pages = pair((1, TABLE), torch.int32)
        self.target_bt = pair((1, self.cap // PAGE), torch.int32)
        self.draft_bt = torch.empty((1, self.dcap // PAGE), dtype=torch.int32, device='cuda:1')
        self.tree = [get_tree_meta(torch.device('cuda', i), M) for i in (0, 1)]
        for i, buf in enumerate(self.tree):
            ptr_of(buf, i, torch.int32, (2*M,))
        self.x = pair((1,M,H), torch.float32)
        self.split = torch.empty_like(self.x[1])
        self.taps = [torch.empty((1,M,H), device='cuda:1', dtype=torch.half) for _ in range(3)]
        self.lengths = pair((1,), torch.int32)
        self.dlength = torch.empty_like(self.lengths[1])
        self.start = torch.empty_like(self.lengths[1])
        self.draft_opts = {'dflash2_tree_size': M,
                           'dflash2_tree_spine': os.environ.get('EXL3_DFLASH2_TREE_SPINE', '0') != '0'}
        if 'EXL3_DFLASH2_TREE_TEMP' in os.environ:
            self.draft_opts['dflash2_tree_temp'] = float(os.environ['EXL3_DFLASH2_TREE_TEMP'])
        def ptrs(ts):
            return (V * len(ts))(*(t.data_ptr() for t in ts))
        b = Binding((V*2)(*(s.cuda_stream for s in self.streams)), ptrs(self.state), ptrs(self.pages),
                    ptrs(self.target_bt), ptrs(self.tree), ptrs(self.planes), ptrs(self.x),
                    self.draft_bt.data_ptr(), ptrs(self.taps), self.split.data_ptr(), weight.data_ptr(),
                    (I*2)(*(len(x) for x in self.storage)), self.cap, self.dcap, self.slots, self.dslots,
                    H, self.model.config.vocab_size, self.draft.config.mask_token_id,
                    (torch.float16, torch.bfloat16, torch.float32).index(weight.dtype), weight.is_pinned(),
                    os.environ.get('EXL3_NATIVE_QUERY') == '1', self.draft.input_layer.input_embedding_scale,
                    Sampling(*key))
        self.weight = weight
        try:
            self.dll.nd_create(ct.byref(b), ct.sizeof(b), ct.sizeof(Output), ct.byref(self.handle))
            if os.environ.get('EXL3_SHADOW_LOOKAHEAD', '0') not in ('0', '', 'false', 'False') and self.slots >= 2:
                self._init_shadow(g, job)
            _guard_topk(ext)
            self._capture(job)
            self.topk_epoch, self.pins = _topk['epoch'], _graph_pins()
        except BaseException:
            self.close()
            raise

    def _validate(self):
        t, model, draft = self.t, self.model, self.draft
        from exllamav3.modules.attention_fn.bc_attn import bc_attn_enable as _bc_attn_enable
        require(type(model).__name__ == 'MuseGlimmerTextModel' and not model.swa_full and
                model.first_block_idx == 2 and model.logit_layer_idx == 55 and len(model.modules) == 56 and
                type(model.modules[1]).__name__ == 'RMSNorm' and model.modules[1].key.endswith('embed_norm'),
                'expected 52-layer Muse Glimmer with initial embed_norm')
        require(type(draft).__name__ == 'DFlash2Model' and not draft.swa_full and
                draft.attached_model() is model and len(draft.attn_modules) == 5 and
                tuple(draft.config.target_layer_ids) == TAPS and draft.config.block_size == M and
                draft.config.is_causal is False and draft.input_layer.embed_modules == 1 and
                draft.input_layer.mask_embedding is None and draft.selector.top_k in (8,16,32),
                'expected attached noncausal DFlash-2 (five SWA layers, fixed taps)')
        require(hasattr(t.cuda.CUDAGraph, 'raw_cuda_graph_exec') and self.ext.HAS_DFLASH2 and
                hasattr(self.ext, 'set_outer_graph_capture') and hasattr(self.ext, 'dflash2_selector_tree'),
                'missing patched CUDA extension or PyTorch raw graph ABI')
        _tree_on = (
            os.environ.get('EXL3_DFLASH2_TREE') == '16'
            or os.environ.get('EXL3_OPT_TREE', '0') not in ('0', '', 'false', 'False')
            or os.environ.get('EXL3_DFLASH2_OPT_TREE', '0') not in ('0', '', 'false', 'False')
        )
        require(_bc_attn_enable and _tree_on,
                'set EXL3_DFLASH2_TREE=16 (or EXL3_OPT_TREE=1) with EXL3_BC_ATTN enabled before importing ExLlamaV3')
        e = model.modules[0]
        w = getattr(e.embedding, 'weight', None)
        require(w is not None and w.device.type == 'cpu' and w.is_contiguous() and not e.normalize and
                e.multiplier == 1 and e.out_dtype == t.float32 and w.ndim == 2 and w.shape[1] == H and
                w.shape[0] >= model.config.vocab_size and w.dtype in (t.half,t.bfloat16,t.float32),
                'dense contiguous CPU embedding required, not a streamed/trellis table')
        # Detect GPU0->GPU1 pipeline split dynamically (K in [26..37] -> split_idx in [28..39],
        # preserving taps (1,13,25) on GPU 0 and (37,49) on GPU 1; default direct_loader K=31 -> 33).
        split_idx = next((i for i, m in enumerate(model.modules[1:], 1) if m.device == t.device('cuda:1')), None)
        require(split_idx is not None and 28 <= split_idx <= 39,
                f'expected GPU0->GPU1 split with K in [26..37] (split_idx 28..39), got {split_idx}')
        self.split_idx = split_idx
        for i, m in enumerate(model.modules[1:], 1):
            expected = 0 if i < self.split_idx else 1
            require(m.device == t.device('cuda', expected) and 'forward' not in m.__dict__,
                    f'target module {i} not a static layer on GPU {expected}')
            if 2 <= i < 54:
                require(m.layer_idx == i-2 and not getattr(m.attn, 'qsa_indexer', None), 'target block order')
        require(all(m.device == t.device('cuda:1') for m in draft.modules), 'entire draft must be on GPU 1')
        require(not any(getattr(child, 'lora_a_tensors', None) for m in model.modules+draft.modules for child in m),
                'LoRA not allowed during a native graph lease')
        require(len(self.cache.layers) == 13 and len(self.cache.recurrent_layers) == 39 and
                not self.dcache.layers and len(self.dcache.recurrent_layers) == 5, 'cache layout mismatch')

    def _describe(self):
        t = self.t
        rows = [[], []]
        def add(x, kind, cap, n):
            require(x is not None and x.is_cuda and x.device.index in (0,1) and x.is_contiguous()
                    and x.shape[:2] == (n,cap) and x.data_ptr() % 16 == 0, 'invalid physical KV plane')
            stride = x.stride(1) * x.element_size()
            require(stride > 0 and stride % 16 == 0, 'KV stride must be vector aligned')
            i = x.device.index
            rows[i].append((x.data_ptr(), stride, kind))
            self.storage[i].append((x, kind))
        for layer in self.cache.layers.values():
            require(type(layer).__name__ in ('CacheLayer_quant','CacheLayer_fp16'), 'unsupported global cache')
            for x in layer.get_tensors():
                add(x, 0, PAGE, self.cache.max_num_tokens // PAGE)
        for kind, cache, cap, slots in ((1,self.cache,self.cap,self.slots),(2,self.dcache,self.dcap,self.dslots)):
            for layer in cache.get_all_recurrent_layers().values():
                for x in layer.get_state_tensors():
                    require(x.dtype == t.half and (kind != 2 or x.device.index == 1), 'SWA dtype or placement')
                    add(x, kind, cap, slots)
        return [t.tensor(row, dtype=t.int64, device=f'cuda:{i}') for i,row in enumerate(rows)]

    def _params(self, i, draft=False):
        s = self.state[i]
        if draft:
            self.dlength.copy_(s[3:4])
            return dict(attn_mode='flash_attn', cache=self.dcache, block_table=self.pages[1],
                        cache_seqlens=s[:1], positions=s[:1], causal=False, use_lora=False,
                        recurrent_states=[self.pair.draft], _native_swa=(self.draft_bt,self.dlength),
                        dflash2_anchor_ids=s[160:162].view(self.t.int64).view(1,1), **self.draft_opts)
        self.lengths[i].copy_(s[2:3])
        return dict(attn_mode='flash_attn', cache=self.cache, block_table=self.pages[i],
                    cache_seqlens=s[:1], positions=None, position_ids=s[96:112].view(1,M),
                    causal=True, recurrent_history=True, recurrent_states=[self.pair.target],
                    _native_swa=(self.target_bt[i], self.lengths[i]), use_lora=False,
                    export_state_layers=TAPS, export_states=[])

    def _draft(self):
        self.dll.nd_draft(self.handle)
        p, x = self._params(1, True), self.x[1]
        for m in self.draft.modules[1:]:
            x = m.forward(x,p)
        ids = self.draft.sample_from_state(x,p)
        self.dll.nd_publish(self.handle, ptr_of(ids,1,self.t.int64,(1,M)),
                            ptr_of(p['dflash2_tree_parent'],1,self.t.int32,(M,)),
                            ptr_of(p['dflash2_tree_meta'],1,self.t.int32,(2*M,)))

    def _target(self, i, x, p):
        t = self.t
        for m in self.model.modules[1:self.split_idx] if i == 0 else self.model.modules[self.split_idx:]:
            x = m.forward(x,p)
            if getattr(m, 'layer_idx', None) in TAPS:
                taps = p['export_states']
                slot = len(taps)-1
                ptr = ptr_of(taps[slot], i, t.half, (1,M,H))
                if i == 0:
                    self.dll.nd_tap(self.handle, slot, ptr)
        require(len(p['export_states']) == (3 if i == 0 else 2), 'missing target taps')
        return x

    def _init_shadow(self, g, job):
        import sys
        t = self.t
        gen_dir = str(Path(__file__).resolve().parent)
        if gen_dir not in sys.path:
            sys.path.insert(0, gen_dir)
        from shadow_lookahead_runtime import (
            CShadowBinding, Hybrid32MultiRootPredictor, ScratchPagePool, bind_shadow_dll_functions,
        )
        bind_shadow_dll_functions(self.dll)
        self.shadow_pool = ScratchPagePool()
        g0, g1, sh_slot = self.shadow_pool.acquire(g, job, self.slots)
        self.shadow_stream = t.cuda.Stream(device=0)
        self.shadow_state = t.empty((164,), device='cuda:0', dtype=t.int32)
        self.shadow_pages = t.zeros((1, TABLE), device='cuda:0', dtype=t.int32)
        self.shadow_target_bt = t.zeros((1, self.cap // PAGE), device='cuda:0', dtype=t.int32)
        self.shadow_length = t.zeros((1,), device='cuda:0', dtype=t.int32)
        self.shadow_x = t.empty((1, M, H), device='cuda:0', dtype=t.float32)
        self.shadow_mid = t.empty((1, M, H), device='cuda:0', dtype=t.float32)
        self.shadow_taps = [t.empty((1, M, H), device='cuda:0', dtype=t.half) for _ in range(3)]
        self.shadow_split = t.empty((1, M, H), device='cuda:0', dtype=t.float32)
        self.rebase_taps = [t.empty((1, M, H), device='cuda:0', dtype=t.half) for _ in range(3)]
        self.rebase_split = t.empty((1, M, H), device='cuda:0', dtype=t.float32)
        self.shadow_s2_idx = min(27, self.split_idx - 1)  # module idx 27 = L25 (S01=L0..24, S2=L25..30)
        sb = CShadowBinding(
            self.shadow_stream.cuda_stream, self.shadow_state.data_ptr(),
            self.shadow_pages.data_ptr(), self.shadow_target_bt.data_ptr(),
            self.shadow_length.data_ptr(), self.shadow_x.data_ptr(), self.shadow_mid.data_ptr(),
            (V * 3)(*(x.data_ptr() for x in self.shadow_taps)), self.shadow_split.data_ptr(),
            (V * 3)(*(x.data_ptr() for x in self.rebase_taps)), self.rebase_split.data_ptr(),
            g0, g1, sh_slot, self.cache.max_num_tokens // PAGE,
        )
        self.dll.nd_shadow_init(self.handle, ct.byref(sb), ct.sizeof(sb))
        self.shadow_predictor = Hybrid32MultiRootPredictor()
        self.shadow_enabled = True

    def _shadow_params(self):
        s = self.shadow_state
        return dict(attn_mode='flash_attn', cache=self.cache, block_table=self.shadow_pages,
                    cache_seqlens=s[:1], positions=None, position_ids=s[96:112].view(1, M),
                    causal=True, recurrent_history=True, recurrent_states=[self.pair.target],
                    _native_swa=(self.shadow_target_bt, self.shadow_length), use_lora=False,
                    export_state_layers=TAPS, export_states=[])

    def _shadow_s01(self):
        t = self.t
        self.dll.nd_shadow_begin_s01(self.handle)
        p = self._shadow_params()
        x = self.shadow_x
        for m in self.model.modules[1:self.shadow_s2_idx]:
            x = m.forward(x, p)
            if getattr(m, 'layer_idx', None) in TAPS:
                taps = p['export_states']
                slot = len(taps) - 1
                self.dll.nd_shadow_tap(self.handle, slot, ptr_of(taps[slot], 0, t.half, (1, M, H)))
        self.shadow_mid.copy_(x)

    def _shadow_s2(self):
        t = self.t
        p = self._shadow_params()
        x = self.shadow_mid
        for m in self.model.modules[self.shadow_s2_idx:self.split_idx]:
            x = m.forward(x, p)
            if getattr(m, 'layer_idx', None) in TAPS:
                taps = p['export_states']
                self.dll.nd_shadow_tap(self.handle, 2, ptr_of(taps[-1], 0, t.half, (1, M, H)))
        self.dll.nd_shadow_end_s2(self.handle, ptr_of(x, 0, t.float32, (1, M, H)))

    def _first(self):
        self.dll.nd_first(self.handle)
        p = self._params(0)
        x = self._target(0, self.x[0], p)
        # p owns the source tap tensors through the copy-stream join.
        self.dll.nd_split(self.handle, ptr_of(x,0,self.t.float32,(1,M,H)))

    def _append(self, local):
        t, s, h = self.t, self.state[1], self.draft.input_layer
        self.start.copy_(s[1:2])
        fc_in = getattr(h.proj, "inner", None)
        if (
            os.environ.get("EXL3_DFLASH2_SOL", "0") != "0"
            and hasattr(self.ext, "vn2_fc_5tap_indexed_rmsnorm_sol")
            and fc_in is not None
            and getattr(fc_in, "trellis", None) is not None
            and tuple(fc_in.trellis.shape) == (2080, 416, 80)
        ):
            all5 = self.taps + local
            fc_xh = t.empty((M, 5 * H), dtype=t.half, device=all5[0].device)
            hidden = t.empty((1, M, H), dtype=t.half, device=all5[0].device)
            self.ext.vn2_fc_5tap_indexed_rmsnorm_sol(
                all5[0], all5[1], all5[2], all5[3], all5[4], s[112:128],
                fc_in.trellis, fc_in.suh, fc_in.svh, h.norm.weight.data,
                fc_xh, hidden, float(h.norm.rms_norm_eps),
            )
        else:
            taps = t.cat(self.taps + local, dim=-1).index_select(1, s[112:128])
            hidden = h.norm.forward(h.proj.forward(taps, {}, out_dtype=t.half), {}, out_dtype=t.half)
        for layer in self.draft.attn_modules:
            shape = (1,M,layer.num_kv_heads,layer.head_dim)
            k = layer.k_proj.forward(hidden, {}).view(shape)
            v = layer.v_proj.forward(hidden, {}).view(shape)
            k, _ = layer.rope.apply(k, None, 0, self.start, None, True, layer.k_norm_tensor,
                                    None, layer.norm_eps, layer.norm_constant_bias, None)
            ks, vs = self.dcache.get_recurrent_layer((layer.layer_idx, 0)).get_state_tensors()
            require(ks.shape[2:] == vs.shape[2:] == shape[2:], 'draft KV width mismatch')
            self.dll.nd_append(self.handle, ptr_of(k,1,t.half,shape), ptr_of(v,1,t.half,shape),
                               ks.data_ptr(), vs.data_ptr(), k.stride(1)*k.element_size())

    def _second(self):
        self.dll.nd_second(self.handle)
        p = self._params(1)
        logits = self._target(1, self.split, p)
        require(logits.dtype in (self.t.half,self.t.float32), 'unsupported head dtype')
        width = logits.shape[-1]
        ptr = ptr_of(logits, 1, logits.dtype, (1,M,width))
        self.dll.nd_verify(self.handle, ptr, width, logits.dtype == self.t.float32)
        self._append(p['export_states'])
        self.dll.nd_end(self.handle)

    def _capture(self, job):
        t = self.t
        self.pair = job.recurrent_state
        ta, dr = self.pair.target, self.pair.draft
        seq = job.sequences[0]
        page_idx = seq.allocated_pages[seq.kv_position // PAGE].page_index
        slots = (page_idx, ta.slot, dr.slot)
        # Borrow exactly 16 rows per plane. Even an exclusive append page may
        # already contain a valid prefix. Never warm on uninitialized page 0.
        saved = []
        stages = ((1,self._draft),(0,self._first),(1,self._second))
        for i in (0,1):
            self.pages[i].fill_(page_idx)
            for x, kind in self.storage[i]:
                view = x[slots[kind],:M]
                saved.append((view,view.clone()))
            self.streams[i].wait_stream(t.cuda.current_stream(i))
        args = (I*8)(0,0,0,ta.slot,dr.slot,0,1,0)
        seeds = (U*(1+M))()
        self.ext.set_outer_graph_capture(True)
        try:
            for _ in range(2):
                self.dll.nd_prime(self.handle, args, seeds)
                for d, body in stages:
                    with t.cuda.device(d), t.cuda.stream(self.streams[d]):
                        body()
                self.streams[1].synchronize()
            self.dll.nd_capture(self.handle)
            for d, body in stages:
                with t.cuda.device(d):
                    graph = t.cuda.CUDAGraph()
                    with t.cuda.graph(graph, stream=self.streams[d]):
                        body()
                    self.graphs.append(graph)
            self.dll.nd_bind(self.handle, *(graph.raw_cuda_graph_exec() for graph in self.graphs))
            if self.shadow_enabled:
                self.shadow_pages.fill_(self.shadow_pool.scratch_g0)
                sh_base = self.shadow_pool.shadow_slot * (self.cap // PAGE)
                for j in range(self.cap // PAGE):
                    self.shadow_target_bt[0, j] = sh_base + j
                self.shadow_state.zero_()
                self.shadow_length.zero_()
                for body in (self._shadow_s01, self._shadow_s2):
                    with t.cuda.device(0), t.cuda.stream(self.shadow_stream):
                        body()
                self.shadow_stream.synchronize()
                for body in (self._shadow_s01, self._shadow_s2):
                    with t.cuda.device(0):
                        sg = t.cuda.CUDAGraph()
                        with t.cuda.graph(sg, stream=self.shadow_stream):
                            body()
                        self.shadow_graphs.append(sg)
                self.dll.nd_shadow_bind(self.handle, *(g_.raw_cuda_graph_exec() for g_ in self.shadow_graphs))
        finally:
            self.ext.set_outer_graph_capture(False)
            for stream in self.streams:
                stream.synchronize()
            for original, snapshot in saved:
                original.copy_(snapshot)
            self.pair = None

    def run(self, job, limit):
        require(self.epoch.value == self.captured_epoch, 'adapter change invalidated graph pointers')
        seq = job.sequences[0]
        t = self.t
        pair = job.recurrent_state
        target, draft = pair.target, pair.draft
        pos = seq.kv_position
        require(target.cache is self.cache and draft.cache is self.dcache and
                target.position == draft.position == pos,
                'prefill must leave both recurrent states committed at the input cursor')
        table = seq.block_index_tensor
        # Physical page ownership is CPU allocator policy, not a captured device branch.
        # Keep a strong reference so Python object-id reuse cannot skip a new table.
        if self.table_ref is not table:
            require(table.device.type == 'cpu' and table.dtype == t.int32 and
                    table.shape == (1,len(seq.allocated_pages)) and table.shape[1] <= TABLE,
                    'unexpected page-table geometry')
            ids = table[0].tolist()
            require(all(0 <= q < self.cache.max_num_tokens // PAGE and q == p.page_index
                        for q,p in zip(ids,seq.allocated_pages)), 'stale physical page map')
            for dest in self.pages:
                dest.zero_()
                dest[:,:len(ids)].copy_(table)
            self.table_ref = table
        for i, stream in enumerate(self.streams):
            stream.wait_stream(t.cuda.current_stream(i))
        stops = sorted(job.stop_tokens)
        anchor = seq.sequence_ids.torch_slice(pos, None).item()
        args = (I*(8+len(stops)))(pos,target.window_beg,draft.window_beg,target.slot,draft.slot,
                                  anchor,limit,len(stops),*stops)
        output = Output()
        pool = self.shadow_pool
        if self.shadow_enabled and pool is not None and pool.active and int(target.slot) != pool.shadow_slot:
            self._run_shadow_loop(job, args, _draws(job.rng, limit), limit, len(seq.allocated_pages), output)
        else:
            self.dll.nd_run(self.handle, args, _draws(job.rng, limit), ct.byref(output))
        # B joins GPU0 compaction. A's final local causal-mask reset must also
        # precede a subsequent Python forward on a different stream.
        for i, stream in enumerate(self.streams):
            t.cuda.current_stream(i).wait_stream(stream)
        return output

    def _run_shadow_loop(self, job, args, draws, limit, alloc_pages, out):
        from shadow_lookahead_runtime import (
            CShadowContextGuard, CShadowDecision, CState, ShadowOutcome, dominant_spine_path,
        )
        self.dll.nd_prime(self.handle, args, draws)
        seq = job.sequences[0]
        # The predictor's index holds the committed history: sync() re-indexes only past the common prefix
        # (the tokens committed since the last flush, or the new prompt's tail on a job switch)
        sam = self.shadow_predictor.sam
        sam.sync(seq.sequence_ids.torch_slice(0, seq.kv_position + 1)[0].numpy())
        out.count = out.rounds = out.done = 0
        out.pos = args[0]
        out.window = args[1]
        out.draft_window = args[2]
        cur_pos, cur_win = int(args[0]), int(args[1])
        slot = int(args[3])
        promoted_prev = False
        promoted_ids = None
        promoted_parent = None
        promoted_source = None

        while out.count < limit:
            ca_launched = False
            if not promoted_prev:
                prop_st = CState()
                self.dll.nd_shadow_launch_ca(self.handle, ct.byref(prop_st))
                ca_launched = True
                block_ids = [int(prop_st.ids[i]) for i in range(M)]
                block_parent = [int(prop_st.parent[i]) for i in range(M)]
                cur_pos, cur_win = int(prop_st.start), int(prop_st.window)
            else:
                block_ids = promoted_ids
                block_parent = promoted_parent

            pred_path = dominant_spine_path(block_parent, M)
            self.shadow_epoch += 1
            sprop = None
            if out.count + len(pred_path) < limit:
                sprop = self.shadow_predictor.predict(
                    committed_tokens=None,
                    committed_len=len(sam) - 1,
                    block_n_ids=block_ids,
                    block_n_pred_path=pred_path,
                    epoch=self.shadow_epoch,
                    job_id=id(job),
                    adapter_epoch=int(self.epoch.value),
                    seq_origin=int(args[0]),
                    base_pos=cur_pos,
                    base_window=cur_win,
                    slot=slot,
                    shadow_slot=self.shadow_pool.shadow_slot,
                    scratch_g0=self.shadow_pool.scratch_g0,
                    scratch_g1=self.shadow_pool.scratch_g1,
                    target_cap=self.cap,
                    vocab=self.model.config.vocab_size,
                )

            c_prop = sprop.to_ctypes() if sprop is not None else None
            c_guard = CShadowContextGuard(
                expected_epoch=self.shadow_epoch,
                expected_job_id=id(job),
                expected_adapter_epoch=int(self.epoch.value),
                expected_seq_origin=int(args[0]),
                cancelled=0,
                allocated_pages=alloc_pages,
            )
            res_st = CState()
            dec = CShadowDecision()
            self.dll.nd_shadow_run_step(
                self.handle,
                1 if promoted_prev else 0,
                1 if ca_launched else 0,
                1 if c_prop is not None else 0,
                ct.byref(c_prop) if c_prop is not None else None,
                ct.byref(c_guard),
                alloc_pages,
                ct.byref(res_st),
                ct.byref(dec),
            )
            acc = int(res_st.accepted)
            require(res_st.error == 0 and 1 <= acc <= M and res_st.total == out.count + acc,
                    'invalid shadow verification packet')
            if promoted_prev and promoted_source is not None:
                self.shadow_predictor.gate.observe(promoted_source, True, tau_ratio=min(1.2, acc / 10.0))
            for k in range(acc):
                tok = int(res_st.tokens[k])
                out.tokens[out.count + k] = tok
                sam.append(tok)
            out.lengths[out.rounds] = acc
            out.rounds += 1
            out.count = int(res_st.total)
            out.done = int(res_st.done)
            out.pos = int(res_st.pos)
            out.window = int(res_st.window)
            out.draft_window = int(res_st.draft_window)

            if c_prop is not None and dec.outcome != int(ShadowOutcome.SHADOW_MISS):
                promoted_prev = True
                promoted_ids = [int(dec.rebased_ids[i]) for i in range(M)]
                promoted_parent = [int(dec.rebased_parent[i]) for i in range(M)]
                promoted_source = sprop.source
                cur_pos = int(dec.next_pos)
                cur_win = int(dec.next_window)
            else:
                if sprop is not None:
                    self.shadow_predictor.gate.observe(sprop.source, False)
                promoted_prev = False
                promoted_ids = promoted_parent = promoted_source = None

            if out.done != 0:
                break

    def close(self):
        if not self.closed:
            self.closed = True
            if self.handle.value:
                self.dll.nd_destroy(self.handle)
                self.handle = V()
            self.graphs.clear()
            self.shadow_graphs.clear()
            if self.shadow_pool is not None:
                self.shadow_pool.release()
                self.shadow_pool = None

    def _release_pool(self):
        pool = self.shadow_pool
        if pool is not None and pool.active:
            # The last proposal's staging may still be queued on the shadow stream
            self.shadow_stream.synchronize()
            pool.release()

    def park(self):
        """Idle without dropping the graphs: give the borrowed shadow pages back to the page table, which other
        paths and PageTable.defrag() own meanwhile, and re-upload the block table on the next run. The page
        indices travel in every proposal, so no graph has to be re-captured for new ones."""
        self._release_pool()
        self.table_ref = None

    def ensure_scratch(self, g, job):
        """Borrow shadow pages again after park(). Without two free pages this flush runs plain nd_run."""
        pool = self.shadow_pool
        if pool is None:
            return
        if pool.active and pool.shadow_slot == int(job.recurrent_state.target.slot):
            self._release_pool()
        if not pool.active:
            try:
                pool.acquire(g, job, self.slots)
            except RuntimeError:
                pass

    def stale(self):
        """The graphs may point at freed or no longer shared memory: rebuild instead of replaying."""
        from exllamav3.util.tensor import g_tensor_cache
        return (self.topk_epoch != _topk['epoch'] or self.pins[0] != g_tensor_cache.gen
                or self.epoch.value != self.captured_epoch)


def close(g):
    with _lease_lock:
        engine = getattr(g, '_native_tree_engine', None)
        if engine is not None:
            engine.close()
            g._native_tree_engine = None


def park(g):
    """The queue drained (PageTable.defrag() follows, and needs every page unreferenced): keep the engine, return
    its scratch pages."""
    with _lease_lock:
        engine = getattr(g, '_native_tree_engine', None)
        if hasattr(engine, 'park'):
            engine.park()


def suspend(g):
    """Another path serves the next iteration (more than one job, or a job the native path cannot serve): park
    the engine so the next single native job replays the same graphs. EXL3_NATIVE_PARK=0 closes it instead."""
    with _lease_lock:
        engine = getattr(g, '_native_tree_engine', None)
        if hasattr(engine, 'park') and os.environ.get('EXL3_NATIVE_PARK', '1') != '0':
            engine.park()
        elif engine is not None:
            close(g)


def _commit(g, job, results, out, ids):
    # All work below runs at a stream flush, with CPU tensors. No page hashing
    # or text handling is speculatively executed inside the CUDA graphs.
    seq = job.sequences[0]
    pair = job.recurrent_state
    require(out.pos == seq.kv_position + out.count and sum(out.lengths[:out.rounds]) == out.count,
            'malformed output record')
    eos = requeue = False
    cursor = 0
    for n in out.lengths[:out.rounds]:
        require(1 <= n <= M, 'invalid accepted length')
        used = 0
        for _ in range(n):
            position = seq.kv_position
            page = seq.allocated_pages[position // PAGE]
            require(page.ref_count == 1 and page.kv_position == position % PAGE,
                    'write cursor changed during native execution')
            # Publish the consumed INPUT token, then let receive_sample append
            # the OUTPUT and hash any completed page, exactly in this order.
            page.sequence[0,page.kv_position] = seq.sequence_ids.torch_slice(position,position+1)[0,0]
            page.kv_position += 1
            page.can_revert = False
            if used:
                job.accepted_draft_tokens += 1
            job.rng.randint(0,0xffffffff)
            eos, _, requeue = job.receive_sample(None, ids[:,cursor:cursor+1], None, None, None, results)
            used += 1
            cursor += 1
            if eos or requeue:
                break
        job.rejected_draft_tokens += M-used
        if g.record_draft_stats:
            job.draft_stats.append((job.new_tokens, M-1, used-1))
        if eos or requeue:
            break
    # Host-only stop strings/loop detection may have ended the job early. The
    # uncommitted tail is neither hashed nor made visible; the 2-page SWA guard
    # preserves rollback within this one-page flush.
    for state, window in ((pair.target,out.window),(pair.draft,out.draft_window)):
        state.position, state.window_beg = seq.kv_position, window
        state.last_history = state.wshift = 0
    if eos:
        for record in reversed(results):
            if record.get('eos') and record.get('job') is job:
                record['rejected_draft_tokens'] = job.rejected_draft_tokens
                break
    g._native_finish_jobs([job] if eos else [], [job] if requeue and not eos else [])


def try_iterate(g, results, width):
    with _lease_lock:
        require(not getattr(g, '_native_tree_failed', False),
                'previous replay or publication failed; discard this generator and cache')
        return _iterate_locked(g, results, width)


def _iterate_locked(g, results, width):
    import torch
    # Keep the lease single-owner. While other paths run (concurrent jobs, a job the
    # native path cannot serve) the engine is parked: its scratch pages go back to
    # the page table and its graphs stay; stale() rebuilds it if anything they
    # point into may have been freed meanwhile (see _guard_topk / _graph_pins).
    if len(g.active_jobs) != 1:
        suspend(g)
        return False
    job = g.active_jobs[0]
    key = _key(g,job,width)
    if key is None:
        suspend(g)
        return False
    seq = job.sequences[0]
    pos = seq.kv_position
    limit = _limit(pos,len(seq.allocated_pages),job.max_new_tokens-job.new_tokens,
                   job.max_rq_tokens-job.rq_margin+1-job.new_tokens,
                   int(os.environ.get('EXL3_NATIVE_FLUSH','32')))
    require(limit > 0, 'missing guard space for the final 16-row write')
    first = pos // PAGE
    last = (pos + limit - 1 + M - 1) // PAGE
    touched = seq.allocated_pages[first:last+1]
    require(all(p.ref_count == 1 and p.kv_position == (pos % PAGE if i == 0 else 0)
                for i,p in enumerate(touched)), 'append pages not private')
    if job.time_first_token is None:
        job.time_first_token = time.time()
    engine = getattr(g, '_native_tree_engine', None)
    with torch.inference_mode():
        if (engine is None or engine.key != key or engine.model is not g.model
                or engine.draft is not g.draft_model or engine.cache is not g.cache
                or engine.dcache is not g.draft_cache or (hasattr(engine, 'stale') and engine.stale())):
            close(g)
            engine = g._native_tree_engine = Engine(g,job,key)
        elif hasattr(engine, 'ensure_scratch'):
            engine.ensure_scratch(g, job)
        for p in touched:
            p.can_revert = False
        # Once a GPU may have shifted an SWA bank, retrying the old input is
        # unsafe. Leave this guard armed even on cancellation or a failed emit.
        g._native_tree_failed = True
        out = engine.run(job,limit)
        ids = torch.tensor(out.tokens[:out.count],dtype=torch.long,device='cpu').view(1,-1)
        _commit(g,job,results,out,ids)
        g._native_tree_failed = False
    return True
