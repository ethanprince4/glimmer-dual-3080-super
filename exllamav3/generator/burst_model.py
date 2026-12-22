"""Experimental eventless C/A0..3/V/Z/T capture for the one-submit dual graph.
Requires the matching native_tree module and both DLLs. Not a drop-in for other ExL builds.
"""
from __future__ import annotations
import ctypes as ct
import os
from pathlib import Path
try:
    from . import native_tree as nt
    from .native_tree import V, I, M, H, PAGE, TABLE, require
except ImportError:
    import native_tree as nt
    from native_tree import V, I, M, H, PAGE, TABLE, require

tensor = getattr(nt, 'ptr_of', getattr(nt, 'tensor', None))


class _Ops(ct.Structure):
    _fields_=[('state',V*2),('c',V),('a',V*4),('verify',V),('commit0',V),('append1',V),
              ('from0',V*4),('to1',V*4)]


def _library():
    override=os.environ.get('EXL3_BURST_DRIVER_DLL')
    if override:
        dll_path=Path(override)
    else:
        here=Path(__file__).resolve().parent
        dll_path=here/('burst_driver.dll' if __import__('os').name == 'nt' else 'burst_driver.so')
        if not dll_path.is_file() and (here/'frontier.dll').is_file():
            dll_path=here/'frontier.dll'
    dll=ct.CDLL(str(dll_path))
    dll.bf_error.restype,dll.bf_error.argtypes=ct.c_char_p,[]
    dll.bf_destroy.restype,dll.bf_destroy.argtypes=None,[V]
    for fn in (dll.bf_scratch_bytes,dll.bf_hint_bytes):
        fn.restype,fn.argtypes=ct.c_size_t,[]
    def check(rc,f,args):
        if rc:
            raise RuntimeError(f'{f.__name__}: {dll.bf_error().decode("utf8", "replace")}')
    for name,sig in {'dual':[ct.POINTER(_Ops),I,V,ct.POINTER(V)],
                     'serve':[V,ct.POINTER(nt.Output),V,V],
                     'hint_seed':[V,V,V,I,V],'hint_step':[V,V,V,V],'weight':[V,ct.POINTER(V)],
                     'propose':[V,V,V,V,I,V],'enter0':[V,V,I,I,V,V,V,I,V,V],'enter1':[V,V,V],
                     'verify':[V,V,I,I,V,ct.POINTER(nt.Sampling),V],'commit':[V,V,V,I,I,V]}.items():
        f=getattr(dll,'bf_'+name)
        f.argtypes,f.restype,f.errcheck=sig,I,check
    return dll


class Burst(nt.Engine):
    """Same single-owner admission/flush contract as native_tree.Engine; no edits to it."""
    def __init__(self,g,job,key):
        self.steps=int(os.environ.get('EXL3_BURST_STEPS','4'))
        require(1<=self.steps<=8,'EXL3_BURST_STEPS must be 1..8')
        self.hybrid=os.environ.get('EXL3_BURST_HYBRID','1')=='1'
        self.plan,self.bf=V(),_library()
        self.history_seq,self.history_end=None,-1
        super().__init__(g,job,key)

    def _c(self):
        self.dll.nd_draft(self.handle)
        p,x=self._params(1,True),self.x[1]
        if self.hybrid:
            p.update(dflash2_hint_tokens=self.hints,dflash2_hint_match_len=-1)
        for m in self.draft.modules[1:]:
            x=m.forward(x,p)
        ids=self.draft.sample_from_state(x,p)
        self.bf.bf_propose(self.state[1].data_ptr(),tensor(ids,1,self.t.int64,(1,M)),
                           tensor(p['dflash2_tree_parent'],1,self.t.int32,(M,)),
                           tensor(p['dflash2_tree_meta'],1,self.t.int32,(2*M,)),
                           self.model.config.vocab_size,self.streams[1].cuda_stream)

    def _a(self,i):
        if not i:
            self.bf.bf_enter0(self.state[0].data_ptr(),self.planes[0].data_ptr(),len(self.storage[0]),
                              self.cap,self.tree[0].data_ptr(),self.target_bt[0].data_ptr(),
                              self.alias,self.weight_type,self.x[0].data_ptr(),self.streams[0].cuda_stream)
        p=self._params(0)
        x=self.x[0] if not i else self.residual[i-1]
        # Embedding norm + blocks 0..1, 2..13, 14..25, 26..(K-1).
        cuts=(1,4,16,28,self.split_idx)
        for block in self.model.modules[cuts[i]:cuts[i+1]]:
            x=block.forward(x,p)
        tensor(x,0,self.t.float32,(1,M,H))
        require(len(p['export_states'])==int(i<3),'unexpected segment tap count')
        if i<3:
            tap=p['export_states'][0]
            tensor(tap,0,self.t.half,(1,M,H))
            self.tx[i].copy_(tap)
            self.residual[i].copy_(x)
        else:
            self.tx[3].copy_(x)

    def _verify(self):
        t=self.t
        self.bf.bf_enter1(self.state[1].data_ptr(),self.tree[1].data_ptr(),self.streams[1].cuda_stream)
        p=self._params(1)
        logits=self._target(1,self.split,p)
        require(logits.dtype in (t.half,t.float32),'unsupported target logits')
        width=logits.shape[-1]
        self.bf.bf_verify(self.state[1].data_ptr(),tensor(logits,1,logits.dtype,(1,M,width)),width,
                          logits.dtype==t.float32,self.scratch.data_ptr(),ct.byref(self.sampling),
                          self.streams[1].cuda_stream)
        for dst,src in zip(self.local,p['export_states']):
            dst.copy_(src)

    def _z(self,d):
        self.bf.bf_commit(self.state[d].data_ptr(),self.tree[d].data_ptr(),self.planes[d].data_ptr(),
                          len(self.storage[d]),self.cap,self.streams[d].cuda_stream)
        if d:
            self._append(self.local)
            if self.hybrid:
                self.bf.bf_hint_step(self.work.data_ptr(),self.hints.data_ptr(),self.state[1].data_ptr(),
                                     self.streams[1].cuda_stream)

    def _seed(self,ids):
        require(ids.device.type=='cpu' and ids.dtype==self.t.long and ids.is_contiguous(),'CPU history required')
        with self.t.cuda.device(1):
            self.bf.bf_hint_seed(self.work.data_ptr(),self.hints.data_ptr(),ids.data_ptr(),ids.numel(),
                                 self.streams[1].cuda_stream)

    def _prime(self,args,draws):
        # Reuse only the public ABI. The eventless sampler has its own seed table
        # at scratch offset zero; no cross-DLL layout assumption about Driver.
        self.dll.nd_prime(self.handle,args,draws)
        b=self.t.frombuffer(draws,dtype=self.t.uint8)
        with self.t.cuda.device(1), self.t.cuda.stream(self.streams[1]):
            self.scratch[:b.numel()].copy_(b)

    def _capture(self,job):
        t=self.t
        require(hasattr(t.cuda.CUDAGraph,'raw_cuda_graph'),
                'PyTorch CUDAGraph(keep_graph=True) / raw_cuda_graph() required for burst mode')
        require(not self.hybrid or getattr(self.ext,'HAS_BURST_HINTS',False),
                'rebuild the ExL extension with hybrid.patch or explicitly disable burst hints')
        self.sampling=nt.Sampling(*self.key)
        self.scratch=t.empty(self.bf.bf_scratch_bytes(),device='cuda:1',dtype=t.uint8)
        self.weight_type=(t.half,t.bfloat16,t.float32).index(self.weight.dtype)
        self.alias=V()
        self.bf.bf_weight(self.weight.data_ptr(),ct.byref(self.alias))
        if self.hybrid:
            self.work=t.empty(self.bf.bf_hint_bytes(),device='cuda:1',dtype=t.uint8)
            self.hints=t.empty(M,device='cuda:1',dtype=t.long)
        self.local=[t.empty_like(self.taps[0]) for _ in range(2)]
        self.residual=[t.empty_like(self.x[0]) for _ in range(3)]
        self.tx=[t.empty_like(x,device='cuda:0') for x in self.taps+[self.split]]
        self.pair=job.recurrent_state
        a,b=self.pair.target,self.pair.draft
        seq=job.sequences[0]
        page=seq.allocated_pages[seq.kv_position//PAGE]
        require(page.ref_count==1 and page.kv_position==seq.kv_position%PAGE,'private warmup page required')
        slots=(page.page_index,a.slot,b.slot)
        saved=[]
        for d in (0,1):
            self.pages[d].fill_(page.page_index)
            for x,kind in self.storage[d]:
                view=x[slots[kind],:M]
                saved.append((view,view.clone()))
            self.streams[d].wait_stream(t.cuda.current_stream(d))
        stages=[(1,self._c,()),*((0,self._a,(i,)) for i in range(4)),(1,self._verify,()),
                (0,self._z,(0,)),(1,self._z,(1,))]
        self.ext.set_outer_graph_capture(True)
        try:
            # Only warmup runs through the host; no event nodes end up in any raw graph.
            for _ in range(2):
                self._prime((I*8)(0,0,0,a.slot,b.slot,0,1,0),(nt.U*(M+1))())
                if self.hybrid:
                    self._seed(t.zeros(1,device='cpu',dtype=t.long))
                for index,(d,body,args) in enumerate(stages):
                    with t.cuda.device(d),t.cuda.stream(self.streams[d]):
                        if index in (1,6):
                            self.state[0].copy_(self.state[1].cpu())
                        if index==5:
                            for dst,src in zip(self.taps+[self.split],self.tx):
                                dst.copy_(src.cpu())
                        body(*args)
                    self.streams[d].synchronize()
            for d,body,args in stages:
                with t.cuda.device(d):
                    graph=t.cuda.CUDAGraph(keep_graph=True)
                    with t.cuda.graph(graph,stream=self.streams[d]):
                        body(*args)
                    self.graphs.append(graph)
            raw=[g.raw_cuda_graph() for g in self.graphs]
            def ptrs(xs):
                return (V*len(xs))(*(x.data_ptr() for x in xs))
            ops=_Ops(ptrs(self.state),raw[0],(V*4)(*raw[1:5]),*raw[5:],ptrs(self.tx),ptrs(self.taps+[self.split]))
            self.bf.bf_dual(ct.byref(ops),self.steps,self.streams[1].cuda_stream,ct.byref(self.plan))
        finally:
            self.ext.set_outer_graph_capture(False)
            for stream in self.streams:
                stream.synchronize()
            for view,snapshot in saved:
                view.copy_(snapshot)
            self.pair=None

    def run(self,job,limit):
        t=self.t
        require(self.epoch.value==self.captured_epoch,'adapter changed with a live graph')
        seq=job.sequences[0]
        pair=job.recurrent_state
        a,b=pair.target,pair.draft
        pos=seq.kv_position
        require(a.cache is self.cache and b.cache is self.dcache and a.position==b.position==pos,
                'target and draft must agree with the committed cursor')
        table=seq.block_index_tensor
        if self.table_ref is not table:
            require(table.device.type=='cpu' and table.dtype==t.int32 and
                    table.shape==(1,len(seq.allocated_pages)) and table.shape[1]<=TABLE,'page map shape')
            ids=table[0].tolist()
            require(all(0<=q<self.cache.max_num_tokens//PAGE and q==p.page_index
                        for q,p in zip(ids,seq.allocated_pages)), 'stale physical page map')
            for target in self.pages:
                target.zero_()
                target[:,:len(ids)].copy_(table)
            self.table_ref=table
        for d,s in enumerate(self.streams):
            s.wait_stream(t.cuda.current_stream(d))
        self.streams[1].wait_stream(self.streams[0])
        if self.hybrid and (self.history_seq is not seq or self.history_end!=pos):
            self._seed(seq.sequence_ids.torch_slice(0,pos+1))
        limit=min(limit,M*self.steps)
        stops=sorted(job.stop_tokens)
        anchor=seq.sequence_ids.torch_slice(pos,None).item()
        args=(I*(8+len(stops)))(pos,a.window_beg,b.window_beg,a.slot,b.slot,anchor,limit,len(stops),*stops)
        self._prime(args,nt._draws(job.rng,limit))
        out=nt.Output()
        # A trusted native consumer can ingest raw IDs before return. It may NOT
        # publish user text without the request's stop/string and UTF-8 policy.
        sink,context=getattr(job,'burst_native_sink',(None,None))
        require(sink is None or type(sink) is int,'sink must be an address owned by a native extension')
        self.bf.bf_serve(self.plan,ct.byref(out),sink,context)
        for i, s in enumerate(self.streams):
            t.cuda.current_stream(i).wait_stream(s)
        require(1<=out.rounds<=self.steps and 1<=out.count<=limit and out.pos==pos+out.count,
                'unexpected burst result')
        self.history_seq,self.history_end=seq,out.pos
        return out

    def close(self):
        if self.plan.value:
            self.bf.bf_destroy(self.plan)
            self.plan=V()
        super().close()


def try_iterate(g,results,width):
    # Alternative Generator import, not an in-place modification to the stage-4 files.
    # Use exactly the original adapter's admission logic, budget and host publication.
    import torch
    with nt._lease_lock,torch.inference_mode():
        require(not getattr(g,'_native_tree_failed',False),'discard generator after failed replay')
        if len(g.active_jobs)!=1:
            nt.close(g)
            return False
        job=g.active_jobs[0]
        key=nt._key(g,job,width)
        if key is None:
            nt.close(g)
            return False
        current=getattr(g,'_native_tree_engine',None)
        steps=int(os.environ.get('EXL3_BURST_STEPS','4'))
        hybrid=os.environ.get('EXL3_BURST_HYBRID','1')=='1'
        if (not isinstance(current,Burst) or current.key!=key or current.steps!=steps
                or current.hybrid!=hybrid or current.model is not g.model
                or current.draft is not g.draft_model or current.cache is not g.cache
                or current.dcache is not g.draft_cache):
            nt.close(g)
            g._native_tree_engine=Burst(g,job,key)
        return nt.try_iterate(g,results,width)
