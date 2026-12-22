"""Opt-in full-page prompt replay for the pinned Muse + recurrent DFlash-2 layout.
No import-time CUDA initialization. The existing job still owns hashing and checkpoints.
"""
from contextlib import contextmanager
import ctypes as ct
import os
from pathlib import Path

PAGE, WIDTH, H = 256, 256, 6656
TAPS = (1, 13, 25, 37, 49)
V, I = ct.c_void_p, ct.c_int
_M_GUARD = 16


def reusable_cursor(old, new, resident_pages, target_checkpoints, draft_checkpoints, *, same_identity):
    """CPU admission oracle, not a substitute for the job's physical page/checkpoint lease.
    Inputs are token arrays, counts of contiguous resident pages, and usable token offsets.
    """
    if not same_identity or not len(new):
        return 0
    bound = min(len(old), len(new)-1, max(0, resident_pages)*PAGE, WIDTH*PAGE)
    for i in range(bound):
        if old[i] != new[i]:
            bound = i
            break
    return max((p for p in target_checkpoints if 0 < p <= bound and p % PAGE == 0
                and p in draft_checkpoints), default=0)


def full_span(start, end, token_count):
    if 0 <= start < end <= min(token_count-1, WIDTH*PAGE) and start%PAGE == end%PAGE == 0:
        return (end-start)//PAGE
    return 0


def _require(ok, why):
    if not ok:
        raise RuntimeError('prefill graph: '+why)


def _resolve_dll_path():
    env_dll = os.environ.get('EXL3_TILES_PREFILL_DLL')
    if env_dll:
        p = Path(env_dll).resolve()
        _require(p.is_file(), f'EXL3_TILES_PREFILL_DLL not found: {p}')
        return p
    here = Path(__file__).resolve().parent
    for name in (('tiles_prefill.dll' if __import__('os').name == 'nt' else 'tiles_prefill.so'), 'frontier.dll'):
        cand = here / name
        if cand.is_file():
            return cand
    raise RuntimeError(f'prefill graph: neither tiles_prefill.dll nor frontier.dll found beside {here}')


def _library():
    dll = ct.CDLL(str(_resolve_dll_path()))
    err_fn = getattr(dll, 'pg_error', None) or getattr(dll, 'bf_error')
    err_fn.restype = ct.c_char_p
    err_fn.argtypes = []
    def check(rc, f, args):
        if rc:
            raise RuntimeError(f'{f.__name__}: {err_fn().decode("utf8", "replace")}')
    for name, types in {'prepare':[V,V,I,I,I,V,V], 'pair':[V,V,V,ct.POINTER(V)], 'batch':[V,I]}.items():
        fn = getattr(dll,'pg_'+name)
        fn.argtypes, fn.restype, fn.errcheck = types, I, check
    dll.pg_destroy.argtypes, dll.pg_destroy.restype = [V], None
    return dll


def _cache_geometry(cache):
    layers = list(cache.get_all_recurrent_layers().values())
    caps = {(r.module.kv_state_size, r.max_batch_size) for r in layers}
    _require(len(caps) == 1 and all(not r.tails and r.module.kv_state_size >= r.module.sliding_window + PAGE + _M_GUARD
                                    for r in layers), 'requires uniform overprovisioned, tail-free SWA')
    return caps.pop()


def pin_embedding_for_page_graph(model):
    """Pin dense CPU embed_tokens in host RAM once (0 MiB VRAM) and return its CUDA:0 mapped view."""
    import torch as t
    from exllamav3.ext import exllamav3_ext as ext
    e = model.modules[0]
    w = e.embedding.weight
    _require(w.device.type == 'cpu' and w.is_contiguous(), 'expected contiguous CPU embedding weight')
    if not w.is_pinned():
        w_pin = w.detach().pin_memory()
        e.embedding.weight = t.nn.Parameter(w_pin, requires_grad=False)
        w = e.embedding.weight
    return ext.pinned_cuda_view(w, 0)


@contextmanager
def bind(generator, embedding0=None, *, auto_pin=False):
    """Own the prefill hook only while the model, its cache allocations and embedding alias are fixed.
    Accepts either a Generator or an AsyncGenerator wrapper (binds the inner Generator).
    For unpinned CPU embeddings pass the owning integration's mapped CUDA:0 alias or set auto_pin=True.
    """
    gen = getattr(generator, 'generator', generator) if not hasattr(generator, 'active_jobs') else generator
    _require(getattr(gen,'_page_replay',None) is None, 'hook already active')
    if embedding0 is None and auto_pin:
        embedding0 = pin_embedding_for_page_graph(gen.model)
    owner = _Pages(gen, embedding0)
    gen._page_replay = owner
    try:
        yield owner
    finally:
        gen._page_replay = None
        owner.close()


class _Pages:
    def __init__(self, g, weight):
        import torch as t
        from exllamav3.ext import exllamav3_ext as ext
        from exllamav3.modules.linear import lora_epoch
        from exllamav3.modules.attention_fn import triton_paged as tr
        self.t, self.ext, self.dll, self.g = t, ext, _library(), g
        self.epoch, self.generation = lora_epoch, lora_epoch.value
        self.model, self.draft = g.model, g.draft_model
        self.cache, self.dc = g.cache, g.draft_cache
        self.handle, self.graphs, self.poison = V(), [], False
        self.page_count = 0
        _require(g.pipeline is None and not self.model.loaded_tp and not g.prev_ids and
                 g.recurrent_cache is not None and type(self.model).__name__ == 'MuseGlimmerTextModel' and
                 type(self.draft).__name__ == 'DFlash2Model' and self.draft.attached_model() is self.model and
                 not self.model.swa_full and not self.draft.swa_full and len(self.model.modules)==56 and
                 tuple(self.draft.config.target_layer_ids)==TAPS and not self.dc.layers and
                 getattr(self.draft,'layer_context',None) is None, 'unsupported prefill topology')
        _require(all(m.device == t.device('cuda',0 if i<33 else 1) for i,m in enumerate(self.model.modules) if i)
                 and all(m.device == t.device('cuda:1') for m in self.draft.modules) and
                 not any(getattr(m,'lora_a_tensors',None) or getattr(m,'qsa_indexer',None)
                         for top in self.model.modules+self.draft.modules for m in top),
                 'wrong device split, QSA or LoRA')
        _require(not tr._qc_staging or tr._qc_staging_pages >= WIDTH,
                 'avoid host-planned sliced dequantization: disable QC staging or use at least 256 pages')
        e = self.model.modules[0]
        w = e.embedding.weight
        _require(not e.normalize and e.multiplier==1 and e.out_dtype==t.float32 and w.shape[1]==H,
                 'target embedding transform mismatch')
        if weight is None:
            _require(w.device.type=='cpu' and w.is_pinned() and w.is_contiguous(), 'provide the mapped CUDA:0 embedding alias')
            weight = ext.pinned_cuda_view(w,0)
        _require(weight.device==t.device('cuda:0') and weight.is_contiguous() and
                 weight.shape==w.shape and weight.dtype==w.dtype, 'wrong embedding alias')
        self.weight = weight
        self.tc,self.ns = _cache_geometry(self.cache)
        self.dcsize,self.nd = _cache_geometry(self.dc)
        self.storage=[[],[]]
        records=[[],[]]
        for kind, cache, size, slots in ((1,self.cache,self.tc,self.ns),(2,self.dc,self.dcsize,self.nd)):
            for r in cache.get_all_recurrent_layers().values():
                for x in r.get_state_tensors():
                    stride = x.stride(1)*x.element_size()
                    d = x.device.index
                    _require(x.is_cuda and d in (0,1) and (kind==1 or d==1) and x.dtype==t.half and
                             x.is_contiguous() and x.shape[:2]==(slots,size) and not stride%16 and
                             not x.data_ptr()%16, 'bad recurrent storage')
                    self.storage[d].append((x,kind))
                    records[d].append((x.data_ptr(),stride,kind))
        self.planes=[t.tensor(a,dtype=t.int64,device=f'cuda:{i}') for i,a in enumerate(records)]
        self.streams=[t.cuda.Stream(device=d) for d in (0,1)]
        def pair(shape, dtype=t.int32):
            return [t.empty(shape,device=f'cuda:{d}',dtype=dtype) for d in (0,1)]
        self.state=pair((164,))
        self.table=pair((1,WIDTH))
        self.bt=pair((1,self.tc//PAGE))
        self.rows=[t.arange(PAGE,device=f'cuda:{i}',dtype=t.long) for i in (0,1)]
        self.ids=t.zeros(WIDTH*PAGE,device='cuda:0',dtype=t.long)
        types=[t.half]*3+[t.float32]
        self.bounce=[t.empty((1,PAGE,H),dtype=ty,device='cpu',pin_memory=True) for ty in types]
        self.incoming=[t.empty_like(x,device='cuda:1') for x in self.bounce]

    def _start(self,d,pair):
        s = self.state[d]
        self.dll.pg_prepare(s.data_ptr(),self.planes[d].data_ptr(),len(self.storage[d]),
                            self.tc,self.dcsize,self.bt[d].data_ptr(),self.streams[d].cuda_stream)
        return dict(attn_mode='flash_attn',cache=self.cache,block_table=self.table[d],
                    positions=s[:1],cache_seqlens=s[:1],causal=True,use_lora=False,
                    recurrent_states=[pair.target],_page_swa=(self.bt[d],s[2:3]),
                    export_state_layers=TAPS,export_states=[])

    def _a(self,pair):
        p = self._start(0,pair)
        index = self.ids.index_select(0,self.rows[0]+self.state[0][:1])
        x = self.weight.index_select(0,index).float().view(1,PAGE,H)
        for m in self.model.modules[1:33]:
            x=m.forward(x,p)
        values=p['export_states']+[x]
        _require(len(values)==4,'missing GPU0 prefill taps')
        for dst,src in zip(self.bounce,values):
            _require(dst.shape==src.shape and dst.dtype==src.dtype,'unexpected tap or residual precision')
            dst.copy_(src,non_blocking=True)
        self.state[0][:1].add_(PAGE)

    def _b(self,pair):
        t=self.t
        p = self._start(1,pair)
        for dst,src in zip(self.incoming,self.bounce):
            dst.copy_(src,non_blocking=True)
        x=self.incoming[3]
        for i,m in enumerate(self.model.modules[33:54],33):
            if i==53:
                p['prefill']=True  # only the final KV writer; no head or token sampling
            x=m.forward(x,p)
        _require(len(p['export_states'])==2,'missing GPU1 prefill taps')
        h=self.draft.input_layer
        taps=t.cat(self.incoming[:3]+p['export_states'],dim=-1)
        y=h.norm.forward(h.proj.forward(taps,{},out_dtype=t.half),{},out_dtype=t.half)
        s=self.state[1]
        rows=self.rows[1]+s[5:6]*self.dcsize+s[3:4]
        for m in self.draft.attn_modules:
            shape=(1,PAGE,m.num_kv_heads,m.head_dim)
            k=(getattr(m,'k_proj_ctx',None) or m.k_proj).forward(y,{}).view(shape)
            v=(getattr(m,'v_proj_ctx',None) or m.v_proj).forward(y,{}).view(shape)
            norm=getattr(m,'k_norm_ctx',None)
            k,_=m.rope.apply(k,None,0,s[:1],None,True,m.k_norm_tensor if norm is None else norm.weight.data,
                             None,m.norm_eps,m.norm_constant_bias,None)
            ks,vs=self.dc.get_recurrent_layer((m.layer_idx,0)).get_state_tensors()
            for dst,src in ((ks,k),(vs,v)):
                _require(dst.shape[2:]==shape[2:] and dst.dtype==src.dtype,'draft cache layout')
                dst.flatten(0,1).index_copy_(0,rows,src[0])
        s[:1].add_(PAGE)

    def _init_inputs(self,pair,start,windows,table):
        t=self.t
        header=t.tensor([start,0,0,0,pair.target.slot,pair.draft.slot,*windows],dtype=t.int32,device='cpu')
        for i in (0,1):
            self.state[i][:8].copy_(header)
            self.table[i].zero_()
            self.table[i][:,:table.shape[1]].copy_(table)
            self.streams[i].wait_stream(t.cuda.current_stream(i))

    def _capture(self,pair,private_idx):
        t=self.t
        saved=[]
        for planes in self.storage:
            for x,kind in planes:
                slot=pair.target.slot if kind==1 else pair.draft.slot
                view=x[slot,:PAGE]
                saved.append((view,view.clone()))
        # Dummy logical page 0 maps only to the first privately leased, empty page.
        # It will be completely overwritten by the first real tile.
        dummy=t.tensor([[private_idx]],device='cpu',dtype=t.int32)
        stages=(self._a,self._b)
        self.ext.set_outer_graph_capture(True)
        try:
            for _ in range(2):
                self._init_inputs(pair,0,(0,0),dummy)
                for d,step in enumerate(stages):
                    with t.cuda.device(d),t.cuda.stream(self.streams[d]):
                        step(pair)
                    self.streams[d].synchronize()
            for d,step in enumerate(stages):
                with t.cuda.device(d):
                    graph=t.cuda.CUDAGraph(keep_graph=True)
                    with t.cuda.graph(graph,stream=self.streams[d]):
                        step(pair)
                    self.graphs.append(graph)
            self.dll.pg_pair(*(g.raw_cuda_graph() for g in self.graphs),
                             self.streams[1].cuda_stream,ct.byref(self.handle))
        finally:
            self.ext.set_outer_graph_capture(False)
            for stream in self.streams:
                stream.synchronize()
            for original,snapshot in saved:
                original.copy_(snapshot)

    def __call__(self,job,seq,ids,start,end,params):
        _require(not self.poison and self.epoch.value==self.generation and self.g.model is self.model
                 and self.g.draft_model is self.draft and self.g.cache is self.cache
                 and self.g.draft_cache is self.dc,'invalidated graph lease; recreate the worker')
        pages=full_span(start,end,len(seq.sequence_ids))
        if (not pages or len(self.g.active_jobs)!=1 or len(job.sequences)!=1 or job.embeddings or
            params.get('inv_freq') is not None or params.get('mm_span_prefix',0) or
            ids.shape!=(1,end-start) or ids.device.type!='cpu' or job.recurrent_state is None):
            return False
        pair=job.recurrent_state
        a,b=pair.target,pair.draft
        if (a is None or b is None or not (a.position==b.position==seq.kv_position==start) or
            a.cache is not self.cache or b.cache is not self.dc or a.window_beg%PAGE or b.window_beg%PAGE):
            return False
        for rs,cap,slots in ((a,self.tc,self.ns),(b,self.dcsize,self.nd)):
            _require(0<=rs.slot<slots and 0<=rs.window_beg<=start and start-rs.window_beg<=cap,
                     'invalid recurrent cursor')
        touched=seq.allocated_pages[start//PAGE:end//PAGE]
        if len(touched)!=pages or any(p.ref_count!=1 or p.kv_position for p in touched):
            return False
        table=seq.block_index_tensor[:,:end//PAGE]
        indices=table[0].tolist()
        _require(len(indices)==end//PAGE and table.device.type=='cpu' and table.dtype==self.t.int32 and
                 len(set(indices))==len(indices) and all(0<=p<self.cache.max_num_tokens//PAGE and
                 seq.allocated_pages[j].page_index==p for j,p in enumerate(indices)),'invalid block table')
        _require(ids.dtype==self.t.long and int(ids.min())>=0 and int(ids.max())<self.weight.shape[0],
                 'non-text or out-of-vocabulary prompt')
        self.poison=True
        for page in touched:
            page.can_revert=False
        with self.t.inference_mode():
            if not self.handle.value:
                self._capture(pair,touched[0].page_index)
            self.ids[start:end].copy_(ids[0])
            self._init_inputs(pair,start,(a.window_beg,b.window_beg),table)
            # Both devices' initial writes must precede the parent on stream 1.
            self.streams[1].wait_stream(self.streams[0])
            self.dll.pg_batch(self.handle,pages)
            state=self.state[1][:8].cpu().tolist()
            _require(state[0]==end and state[1]==end-PAGE,'wrong graph cursor')
            for rs,window in ((a,state[6]),(b,state[7])):
                rs.position,rs.window_beg=end,window
                rs.wshift=rs.last_history=0
            self.page_count+=pages
        self.poison=False
        return True

    def close(self):
        if self.handle.value:
            self.dll.pg_destroy(self.handle)
            self.handle=V()
        self.graphs.clear()
