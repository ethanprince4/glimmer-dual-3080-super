"""Glimmer-only packed verifier. See packed_tree.patch for the call sites.

Logical storage for attention and speculative KV is [batch, max_width].
Only real nodes run through target projections, MLPs, residuals and the head.
No torch/CUDA imports on the CPU planner or acceptance path.
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import accumulate
import os


def widths(batch, budget=16, turn=0, uniform=False):
    if not 1 <= batch <= 10 or budget not in (15, 16, 30, 32, 48, 60, 64):
        raise ValueError('expected 1..10 slots and a 15/16/30/32/48/60/64 row budget')
    if batch == 1:
        return (min(16, budget),)
    if budget < batch * 2:
        raise ValueError(f'budget {budget} too small for {batch} slots (need >= {batch * 2})')
    # Uniform mode keeps every slot identical so BC_Attention CUDA graphs stay 100% active
    # (never falling back to eager ragged unpack across all 52 layers!).
    if uniform:
        w = min(16, budget // batch)
        return (w,) * batch
    # Preserve exact 30-row cap for 5x6 on budget=32 so 5-way single-lane stays non-ragged;
    # similarly 10x6=60 on budget=64 stays non-ragged!
    total = min(budget, 30 if (batch == 5 and budget == 32) else (60 if (batch == 10 and budget == 64) else batch * 16))
    q, r = divmod(total, batch)
    return tuple(q + ((b - turn) % batch >= batch - r) for b in range(batch))


def ancestry(parents):
    if not 1 <= len(parents) <= 16 or parents[0] != -1:
        raise ValueError('bad root')
    masks, depths = [1], [0]
    for node, p in enumerate(parents[1:], 1):
        if not 0 <= p < node:
            raise ValueError('parents must be local and strictly topological')
        masks.append(masks[p] | (1 << node))
        depths.append(depths[p] + 1)
    return masks, depths


def child_index(ids, parents):
    if len(ids) != len(parents):
        raise ValueError('ID/parent mismatch')
    children = {}
    for i in range(1, len(ids)):
        edge = (parents[i], ids[i])
        if edge in children:
            raise ValueError('duplicate siblings')
        children[edge] = i
    return children


def physical_moves(path, base, page_index, window_beg, page_size=256, ring_size=2560):
    """Emit ascending-destination moves. A later source can never be an earlier destination."""
    def phys(i):
        page, off = divmod(base + i, page_size)
        return page_index(page) * page_size + off

    if not path or path[0] != 0 or any(b <= a for a, b in zip(path, path[1:])):
        raise ValueError('invalid accepted path')
    ring = base - window_beg if window_beg is not None else 0
    if window_beg is not None and not (0 <= ring <= ring_size - 1 - path[-1]):
        raise ValueError('window shift has not been applied')
    paged, local = [], []
    for dst, src in enumerate(path):
        if dst != src:
            paged.append((phys(src), phys(dst)))
            local.append((ring + src, ring + dst))
    return paged, local


@dataclass(frozen=True)
class Layout:
    sizes: tuple[int, ...]

    def __post_init__(self):
        if not self.sizes or len(self.sizes) > 10 or min(self.sizes) < 2 or max(self.sizes) > 16 or sum(self.sizes) > 64:
            raise ValueError('invalid packed batch')

    @property
    def offsets(self):
        return tuple(accumulate(self.sizes, initial=0))

    @property
    def width(self):
        return max(self.sizes)

    @property
    def ragged(self):
        return self.width != min(self.sizes)

    def indices(self):
        # Ragged attention padding reads the same slot's anchor. No valid mask can see it.
        pack = [b * self.width + i for b, w in enumerate(self.sizes) for i in range(w)]
        expand = [off + (i if i < w else 0) for w, off in zip(self.sizes, self.offsets) for i in range(self.width)]
        return pack, expand

    def tap_indices(self, paths):
        if len(paths) != len(self.sizes) or not all(paths):
            raise ValueError('missing root')
        n = max(map(len, paths))
        return [[off + i for i in row] + [off] * (n - len(row)) for off, row in zip(self.offsets, paths)]


def _packed_row_seeds(rng, depths):
    # C8 / SY2: depth-indexed RNG seeds so packed KV compaction never reuses a draw.
    seeds = [rng.randint(0, (1 << 32) - 1) for _ in range(max(depths) + 1)]
    return [seeds[d] for d in depths]


def _job_accepts_sampler_seed(job):
    fn = getattr(job, 'receive_logits', None)
    if fn is None or getattr(job, 'rng', None) is None:
        return False
    import inspect
    try:
        params = list(inspect.signature(fn).parameters.values())
    except (TypeError, ValueError):
        return False
    return len(params) >= 2 or any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in params)


def choose(generator, jobs, window):
    mode = os.getenv('EXL3_PACKED_TREE_ROWS', '0')
    tree_on = (
        os.getenv('EXL3_DFLASH2_TREE') in ('16', '32')
        or os.getenv('EXL3_OPT_TREE', '0') not in ('0', '', 'false', 'False')
        or os.getenv('EXL3_DFLASH2_OPT_TREE', '0') not in ('0', '', 'false', 'False')
    )
    if mode == '0' or not tree_on:
        return None
    if mode not in ('15', '16', '30', '32', '48', '60', '64'):
        raise ValueError('EXL3_PACKED_TREE_ROWS must be 0, 15, 16, 30, 32, 48, 60 or 64')
    # Preserve the dedicated singleton Tree-16/32 path unless explicitly requested for A/B testing.
    min_batch = 1 if os.getenv('EXL3_PACKED_TREE_SINGLETON', '0') == '1' else 2
    g = generator
    if (not min_batch <= len(jobs) <= 10 or len(jobs) * 2 > int(mode) or window != 15 or g.dynamic_draft or g.hybrid_draft_tokens
            or g.prev_ids or g.sparse_head is not None or g.draft_calibrator is not None
            or g.model.loaded_tp or type(g.model).__name__ != 'MuseGlimmerTextModel'
            or type(g.draft_model).__name__ != 'DFlash2Model' or g.draft_model.config.block_size != 16
            or not g.target_recurrent or not g.draft_recurrent):
        return None
    for job in jobs:
        if (len(job.sequences) != 1 or job.banned_strings or job.checkpoint or job.embeddings
                or job.new_tokens < 0 or job.recurrent_state is None):
            return None
        seq = job.sequences[0]
        if (len(seq.sequence_ids) - seq.kv_position != 1 or not job.recurrent_state.settled_at(seq.kv_position)
                or any(type(rs).__name__ != 'SWAState' for rs in job.recurrent_state.components)):
            return None
    turn = getattr(g, '_packed_turn', 0)
    g._packed_turn = turn + 1
    uniform = os.getenv('EXL3_PACKED_UNIFORM', '1') != '0'
    return Layout(widths(len(jobs), int(mode), turn, uniform=uniform))


class Round:
    """Per-round CPU metadata, with stable per-generator device buffers for BC graphs."""
    def __init__(self, layout, parents, ids, bases):
        self.layout = layout
        self.edges = []
        self.depths = []
        self.meta, self.positions = [], []
        self.maps = {}
        w = layout.width
        if not len(bases) == len(ids) == len(parents) == len(layout.sizes):
            raise ValueError('ready batch changed after drafting')
        for n, par, tok, base in zip(layout.sizes, parents, ids, bases):
            if len(par) != w or len(tok) != w:
                raise ValueError('invalid selector stride')
            masks, depths = ancestry(par[:n])
            self.depths.append(depths)
            self.edges.append(child_index(tok[:n], par[:n]))
            # Inactive scratch rows always see a valid root, never all -inf softmax.
            self.meta.extend(masks + [1] * (w - n) + depths + [0] * (w - n))
            self.positions.extend(base + d for d in depths)

    def prepare(self, generator, params, devices, lane_bank=None, device_streams=None):
        import torch
        layout = self.layout
        if not devices:
            raise RuntimeError('packed verifier requires CUDA cache layers')
        has_cuda = any(getattr(dev, 'type', None) == 'cuda' for dev in devices)
        if layout.ragged:
            p, e = layout.indices()
            self.host_pack = torch.tensor(p, dtype=torch.long)
            unpack = torch.tensor(e, dtype=torch.long)
        shape = (1, -1) if layout.ragged else (len(layout.sizes), layout.width)
        params['positions'] = None
        params['packed_tree'] = self
        dev_cache = params.get('dev_cache')
        if dev_cache is None:
            dev_cache = {}
            params['dev_cache'] = dev_cache
        # One foreground stream per device; when lane_bank is supplied (Stage-5 ping-pong),
        # each lane owns distinct device buffers so bc_attn graph keys & uploads never alias.
        if lane_bank is not None:
            self.buffers = lane_bank.packed_buffers
            maps_store = lane_bank.packed_maps
            meta_host = lane_bank.packed_meta_host
            pos_host_buf = getattr(lane_bank, 'packed_pos_host', None)
            pos_dev_store = getattr(lane_bank, 'packed_pos_buffers', None)
            if pos_dev_store is None:
                pos_dev_store = lane_bank.packed_pos_buffers = {}
        else:
            if not hasattr(generator, '_packed_buffers'):
                generator._packed_buffers = {}
            if not hasattr(generator, '_packed_maps'):
                generator._packed_maps = {}
            if not hasattr(generator, '_packed_pos_buffers'):
                generator._packed_pos_buffers = {}
            self.buffers = generator._packed_buffers
            maps_store = generator._packed_maps
            meta_host = getattr(generator, '_packed_meta_host', None)
            pos_host_buf = getattr(generator, '_packed_pos_host', None)
            pos_dev_store = generator._packed_pos_buffers

        pos_len = len(self.positions)
        if pos_host_buf is None or pos_host_buf.numel() < pos_len:
            pos_host_buf = torch.empty(max(64, pos_len), dtype=torch.int32)
            if has_cuda:
                try:
                    pos_host_buf = pos_host_buf.pin_memory()
                except Exception:
                    pass
            if lane_bank is not None:
                lane_bank.packed_pos_host = pos_host_buf
            else:
                generator._packed_pos_host = pos_host_buf
        pos_view = pos_host_buf[:pos_len]
        pos_view.copy_(torch.tensor(self.positions, dtype=torch.int32))
        pos_host = pos_view.view(*shape)
        params['position_ids'] = pos_host

        meta_len = len(self.meta)
        if meta_host is None or meta_host.numel() < meta_len:
            meta_host = torch.empty(max(2 * 10 * 16, meta_len), dtype=torch.int32)
            if has_cuda:
                try:
                    meta_host = meta_host.pin_memory()
                except Exception:
                    pass
            if lane_bank is not None:
                lane_bank.packed_meta_host = meta_host
            else:
                generator._packed_meta_host = meta_host
        meta_view = meta_host[:meta_len]
        meta_view.copy_(torch.tensor(self.meta, dtype=torch.int32))
        for dev in devices:
            stream = device_streams.get(dev) if device_streams else None
            use_stream = stream is not None and hasattr(stream, 'cuda_stream')
            def _upload_dev():
                if dev not in self.buffers or self.buffers[dev].numel() < meta_len:
                    self.buffers[dev] = torch.empty(max(2 * 10 * 16, meta_len), device=dev, dtype=torch.int32)
                self.buffers[dev][:meta_len].copy_(meta_view, non_blocking=True)
                pd = pos_dev_store.get(dev)
                if pd is None or pd.numel() < pos_len:
                    pd = torch.empty(max(64, pos_len), device=dev, dtype=torch.int32)
                    pos_dev_store[dev] = pd
                pd_view = pd[:pos_len]
                pd_view.copy_(pos_view, non_blocking=True)
                dev_cache[(id(pos_host), dev)] = (pos_host, pd_view.view(*shape))
                if layout.ragged:
                    mkey = (dev, layout.sizes)
                    cached = maps_store.get(mkey)
                    if cached is None:
                        cached = (self.host_pack.to(dev, non_blocking=True), unpack.to(dev, non_blocking=True))
                        maps_store[mkey] = cached
                    self.maps[dev] = cached
            if use_stream:
                with torch.cuda.device(dev), torch.cuda.stream(stream):
                    _upload_dev()
            else:
                _upload_dev()

    def inputs(self, ids):
        if not self.layout.ragged:
            return ids
        return ids.flatten().index_select(0, self.host_pack).view(1, -1)

    def gather_taps(self, taps, paths, skip_global_wait=False):
        import torch
        from ..ext import exllamav3_ext as ext
        if len(taps) != 5:
            raise RuntimeError('Glimmer requires five target taps')
        rows = self.layout.tap_indices(paths)
        idx = torch.tensor(rows, dtype=torch.long)
        indices = {}
        result = []
        for t in taps:
            if t.device not in indices:
                if not skip_global_wait and t.is_cuda and hasattr(ext, 'async_bridge_wait_all'):
                    ext.async_bridge_wait_all(7, t.device.index)
                indices[t.device] = idx.flatten().to(t.device, non_blocking=True)
            # Taps may be [1,sum(widths),H] or [batch,width,H].
            result.append(t.flatten(0, 1).index_select(0, indices[t.device]).view(*idx.shape, -1))
        return result

    def finish(
        self, g, jobs, logits, states, table, bases, results, PAGE_SIZE=256,
        lane_bank=None, compact_fn=None, cancelled_jobs=None, sync_fn=None,
    ):
        paths, done, requeue = [], [], []
        flat = logits.flatten(0, 1)
        if flat.shape[0] != sum(self.layout.sizes):
            raise RuntimeError('packed logits width differs from plan')

        # Pre-stage GPU sampling across all batchable unseeded/greedy jobs into ONE pinned
        # buffer and pay ONE synchronize instead of 10-18 WDDM round trips per fleet step.
        # Seeded non-greedy jobs stay strictly serial so unvisited siblings never shift RNG.
        staged_map = {}
        rng_states = {}
        batch_readback = os.getenv('EXL3_PACKED_BATCH_READBACK', '1') != '0'
        if batch_readback and getattr(flat, 'is_cuda', False):
            import torch
            max_w = self.layout.width
            pinned = lane_bank.packed_sample_pinned if lane_bank is not None else getattr(g, '_packed_sample_pinned', None)
            if pinned is None or pinned.shape[0] < len(jobs) or pinned.shape[1] < max_w:
                pinned = torch.empty((max(len(jobs), 8), max(max_w, 16)), dtype=torch.long, pin_memory=True)
                if lane_bank is not None:
                    lane_bank.packed_sample_pinned = pinned
                else:
                    g._packed_sample_pinned = pinned
            for b, (job, off, n) in enumerate(zip(jobs, self.layout.offsets, self.layout.sizes)):
                if cancelled_jobs and id(job) in cancelled_jobs:
                    continue
                sampler = getattr(job, 'sampler', None)
                use_depth_seeds = _job_accepts_sampler_seed(job)
                batchable = (
                    job.checkpoint is None
                    and getattr(job, 'forced_ids', None) is None
                    and job.new_tokens >= max(1, getattr(job, 'min_new_tokens', 0))
                    and not any(f.is_active or getattr(f, 'trigger_token', None) is not None for f in job.filters)
                    and not getattr(sampler, 'reqs_past_ids', False)
                    and (use_depth_seeds or getattr(job, 'seed', None) is None or type(sampler).__name__ == 'GreedySampler')
                )
                if not batchable:
                    continue
                seeds = None
                if use_depth_seeds:
                    rng_states[b] = job.rng.getstate()
                    seeds = _packed_row_seeds(job.rng, self.depths[b])
                row_staged = []
                for i in range(n):
                    tok_logits = flat[off + i:off + i + 1].unsqueeze(0)
                    sampled = job.receive_logits(tok_logits, seeds[i]) if seeds is not None else job.receive_logits(tok_logits)
                    next_tok = sampled[0]
                    if getattr(next_tok, 'is_cuda', False) and next_tok.numel() == 1:
                        pinned[b:b + 1, i:i + 1].copy_(next_tok.view(1, 1), non_blocking=True)
                        sampled = (pinned[b:b + 1, i:i + 1],) + sampled[1:]
                    row_staged.append(sampled)
                staged_map[b] = row_staged

        if sync_fn is not None:
            sync_fn(getattr(logits, 'device', None))
        elif hasattr(g, '_sync_verify_pass') and hasattr(logits, 'device'):
            g._sync_verify_pass(logits.device)

        for b, (job, base, off, n) in enumerate(zip(jobs, bases, self.layout.offsets, self.layout.sizes)):
            seq, rs = job.sequences[0], states[b]
            if cancelled_jobs and id(job) in cancelled_jobs:
                # Cancelled job emits ZERO output; rewind full speculative reservation cleanly.
                restore_suffix(rs, seq, base, self.layout.width, 0, PAGE_SIZE, allow_zero=True)
                paths.append([0])
                continue
            path = [0]
            # Commit before a completed page is hashed/deduplicated by receive_sample.
            # End the walk there: it is no longer legal to write that page.
            def compact(page_boundary=False):
                if path[-1] != len(path) - 1:
                    if compact_fn is not None:
                        compact_fn([rs], table[b:b + 1], base, path, page_boundary)
                    else:
                        g._compact_tree_kv([rs], table[b:b + 1], base, path)

            row_staged = staged_map.get(b)
            while True:
                cur = path[-1]
                token_logits = flat[off + cur:off + cur + 1].unsqueeze(0)
                sampled = row_staged[cur] if row_staged is not None else job.receive_logits(token_logits)
                boundary = (seq.kv_position + 1) % PAGE_SIZE == 0
                if boundary:
                    compact(True)
                eos, token, rq = job.receive_sample(token_logits, *sampled, results)
                if job.checkpoint_rewound:
                    raise RuntimeError('unexpected rewind in a checkpoint-free packed job')
                tid = token.item()
                child = self.edges[b].get((cur, tid))
                if eos or rq or boundary or child is None or job.is_stash_boundary():
                    if not boundary:
                        compact(False)
                    break
                # The token just sampled is the next verified input, not an extra emitted token.
                page, pos = divmod(seq.kv_position, PAGE_SIZE)
                seq.allocated_pages[page].sequence[0, pos] = tid
                path.append(child)
                job.accepted_draft_tokens += 1
                for f in job.filters:
                    if not f.is_active:
                        continue
                    if f.use_background_worker():
                        job.filter_futures.append(g.filter_pool.submit(f.get_next_logit_mask))
                        job.logit_masks.append(None)
                    else:
                        job.logit_masks.append(f.get_next_logit_mask())
                        job.filter_futures.append(None)
                job.prepare_logit_mask()
                job.prepare_sampling_past_ids()
            # C8 / SY2: Rewind job RNG to exact serial consumption (positions_used == len(path)).
            if b in rng_states:
                job.rng.setstate(rng_states[b])
                for _ in range(len(path)):
                    job.rng.randint(0, (1 << 32) - 1)
            # Physical reservations include ragged padding; draft statistics never do.
            restore_suffix(rs, seq, base, self.layout.width, len(path), PAGE_SIZE)
            job.rejected_draft_tokens += n - len(path)
            if rq:
                requeue.append(job)
            elif eos:
                done.append(job)
                for event in reversed(results):
                    if event.get('job') is job and event.get('eos'):
                        if 'rejected_draft_tokens' in event:
                            event['rejected_draft_tokens'] = job.rejected_draft_tokens
                        break
            if g.record_draft_stats:
                job.draft_stats.append((job.new_tokens, n - 1, len(path) - 1))
            paths.append(path)
            g.model.prefetch_tokens([tid])
        return paths, done, requeue


def restore_suffix(rs, seq, base, reserved, accepted, page_size=256, allow_zero=False):
    min_acc = 0 if allow_zero else 1
    if not min_acc <= accepted <= reserved or seq.kv_position != base + accepted or rs.position != base + reserved:
        raise RuntimeError('incorrect accepted length or recurrent position')
    rs.rewind(reserved - accepted)
    stop, cursor = base + accepted, base + reserved
    while cursor > stop:
        i, last = divmod(cursor - 1, page_size)
        page = seq.allocated_pages[i]
        count = min(last + 1, cursor - stop)
        if page.ref_count != 1 or page.kv_position != last + 1:
            raise RuntimeError('cannot truncate a shared or misaligned speculative suffix')
        page.kv_position -= count
        cursor -= count


def attention(m, x, p, sliding):
    """Preserve the normal projection, gate, QK norm, RoPE and quantized page conventions."""
    import torch
    from ..ext import exllamav3_ext as ext
    from ..modules.attention_fn.bc_attn import bc_attn_enable
    from ..modules.attention_fn.triton_paged import paged_attn_triton_decode
    from ..util.tensor import get_for_device

    step = p['packed_tree']
    layout = step.layout
    dev = x.device
    meta = step.buffers[dev]
    states = p['recurrent_states']
    cache = p['cache']
    if not sliding:
        table = get_for_device(p, 'block_table', dev)
        lengths = get_for_device(p, 'cache_seqlens', dev)
    if not layout.ragged and bc_attn_enable and (m._lora_bc or not p.get('use_lora', True)):
        if sliding:
            out = m.bc_swa_step(x, states, p, layout.width, causal=True)
        else:
            out = m.bc_attn_step(x, cache, p, table, lengths, p['cache_seqlens'])
        if out is not None:
            return out
    bsz, seqlen = x.shape[:2]
    q, k, v, gate = m.project_qkv(x, p)
    if m.q_norm and (not m.rope or m.q_norm_tensor is None):
        q = m.q_norm.forward(q, p, out_dtype=torch.half)
        k = m.k_norm.forward(k, p, out_dtype=torch.half)
    if m.rope:
        q, k = m.rope.apply(q, k, 0, None, get_for_device(p, 'position_ids', dev), True,
                            m.q_norm_tensor, m.k_norm_tensor, m.norm_eps, m.norm_constant_bias,
                            get_for_device(p, 'inv_freq', dev, None))
    if layout.ragged:
        pack, expand = step.maps[dev]
        def rectangle(t):
            return t.flatten(0, 1).index_select(0, expand).view(len(states), layout.width, *t.shape[2:])
        q, k, v = map(rectangle, (q, k, v))
    key = (m.layer_idx, p.get('layer_instance') or 0)
    kwargs = {}
    if sliding:
        ks, vs = cache.get_recurrent_layer(key).get_state_tensors()
        # BC may decline after _decode_state_prep shifted the ring. Never shift twice.
        prepared = p.pop('_packed_swa_prepared', None)
        table, lengths = prepared if prepared is not None else m._decode_state_prep(states, ks, vs, layout.width, p)
        kc, vc = (t.view(-1, 256, m.num_kv_heads, m.head_dim) for t in (ks, vs))
        kwargs.update(window_size=(m.sliding_window, m.window_right), max_kv_len=m.kv_state_size)
    else:
        layer = cache.layers[key]
        cs_host = p.get('cache_seqlens')
        if isinstance(cs_host, torch.Tensor) and cs_host.device.type == 'cpu' and cs_host.numel():
            kwargs['max_kv_len'] = int(cs_host.max())
        if hasattr(layer, 'get_qkv'):
            layer.update_kv_direct(lengths, table, k, v, layout.width)
            kc, sk, vc, sv, kb, vb = layer.get_qkv()
            kwargs.update(qc=(sk, sv, kb, vb), pre_appended_len=layout.width, n_kv_heads_override=m.num_kv_heads)
            k = v = None
        else:
            kc, vc = layer.get_tensors()
    if k is not None:
        k, v = k.contiguous(), v.contiguous()
    o = paged_attn_triton_decode(q.contiguous(), k, v, kc, vc, table, lengths, causal=True,
                                 softmax_scale=m.sm_scale, softcap=m.logit_softcapping,
                                 tree_meta=meta, **kwargs)
    if layout.ragged:
        o = o.flatten(0, 1).index_select(0, pack)
    o = o.view(bsz, seqlen, m.num_q_heads * m.head_dim)
    ext.mul_sigmoid_(o, gate)
    return m.project_o(o, bsz, seqlen, p)
