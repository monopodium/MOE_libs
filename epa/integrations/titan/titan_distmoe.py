"""TorchTitan training of DeepSeek-V3 (real weights, first layers only) with DistMOE experts.

    PKG=baseline|epa|native torchrun --nproc-per-node 8 titan_distmoe.py [torchtitan args]

The package is picked by PKG: ``baseline`` is Meta's dist_moe (MOE_libs/dist_moe), ``epa`` the EPArena
fork, ``native`` TorchTitan's own all-to-all MoE (no DistMOE). TorchTitan's own Dist-MoE integration (DistMoeTransform, DistMoeRuntime) is used unchanged; for
EPA this file only adds ``dist_moe.Config.epa`` to the context the runtime builds.

Settings (environment):
  TT_LAYERS     model layers kept (default 8: the 3 dense layers and 5 MoE layers)
  TT_SEQ        sequence length (default 4096)      TT_STEPS  training steps (default 20)
  TT_DATA       torchtitan dataset name (default c4_test, local)
  TT_HF         DeepSeek-V3 snapshot (FP8 HF weights, dequantized on load); TT_HF=none: random init
  TT_AC         activation checkpointing: none (default) | attn | full
  TT_GRAPH=1    capture forward + backward in one CUDA graph (default: eager)
  TT_MAXDOC     documents per microbatch bound (CUDA graphs need one; default 32 with TT_GRAPH=1,
                as torchtitan's 671B Dist-MoE recipe, else unbounded)
  TT_PROF=1     per-step GPU time by phase (eager, DistMOE only; PROF lines, see _phase_timer)
  TT_LPROF=1    per-layer attention / FFN time, forward and backward (eager; LPROF lines, see _layer_timer)
  TT_KPROF=F    GPU kernels (name, start, duration) of steps 16-18 (CUDA graphs included), rank 0 -> JSON file F
  TT_ALLOC=1    print PyTorch allocator retries per step (ALLOC lines)
  TT_DIAG=1     count the MoE layer calls that recompute in backward (eager only), printed at exit
  TT_SLOTF      baseline's activation_slot_capacity_factor (default 1.0; 0: minimum slot, every layer recomputes)
  TT_SLOT_GIB   baseline's activation_slot_bytes in GiB (replaces TT_SLOTF)
  TT_SCRATCH    scratch_capacity_factor (default 4.0, as torchtitan's 671B Dist-MoE recipe)
  EPA_WINDOW, EPA_POOL_GIB, EPA_HOST=1   EpaConfig(window_factor, pool_bytes, host_fallback)
"""
import dataclasses
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_PKG = os.environ.get('PKG', 'baseline')
_ROOTS = {'baseline': os.path.join(_HERE, '../../../dist_moe'),
          'epa': os.path.join(_HERE, '../dist_moe/dist_moe-epa')}
if _PKG in _ROOTS:   # PKG=native: torchtitan's own all-to-all MoE, no DistMOE
    sys.path.insert(0, os.path.abspath(_ROOTS[_PKG]))
sys.path.insert(0, os.path.join(_HERE, 'src'))
sys.path.insert(0, _HERE)

_V3 = '/model/huggingface/hub/models--deepseek-ai--DeepSeek-V3/snapshots/e815299b0bcbac849fa540c768ef21845365c9eb'


def _torch_compat():
    """TorchTitan 0.4.0 imports two pipeline-parallel names that torch 2.13 does not have. They are
    used only with pipeline parallelism, which these runs do not use."""
    import torch.distributed.pipelining as pp
    if not hasattr(pp, 'PipelineStageInfo'):
        class PipelineStageInfo:  # noqa: D401
            pass
        pp.PipelineStageInfo = PipelineStageInfo
    if not hasattr(pp, 'analyze_pipeline_activation_liveness'):
        def analyze_pipeline_activation_liveness(*a, **k):
            raise NotImplementedError('pipeline parallelism needs a newer torch')
        pp.analyze_pipeline_activation_liveness = analyze_pipeline_activation_liveness


def _install_epa():
    """Give the context TorchTitan's DistMoeRuntime builds an EPArena pool (EPA package only)."""
    import dist_moe
    from torchtitan.models.common.dist_moe.runtime import DistMoeRuntime
    pool = os.environ.get('EPA_POOL_GIB')
    epa = dist_moe.api.EpaConfig(
        window_factor=float(os.environ.get('EPA_WINDOW', '2.0')),
        pool_bytes=int(float(pool) * 2**30) if pool else None,
        host_fallback=os.environ.get('EPA_HOST') == '1')
    orig = DistMoeRuntime._resolve_context_config

    def resolve(self, module, **kw):
        cfg = orig(self, module, **kw)
        # EpaConfig replaces the activation-slot controls (pool_bytes sizes the whole buffer)
        drop = dict(activation_slot_bytes=None, activation_slot_capacity_factor=None) if pool else {}
        return dataclasses.replace(cfg, epa=epa, **drop)

    DistMoeRuntime._resolve_context_config = resolve


def _device_memory_sampler():
    """Peak device memory of this rank's GPU from NVML, sampled every 20 ms. TorchTitan's own 'memory'
    is PyTorch's allocator only; DistMOE's buffers (and EPA's pool) are allocated outside it, so the
    comparison between MoE implementations needs the device-level number. Printed at exit as
    'DEVMEM rank=<r> peak_GiB=<x>'."""
    import atexit
    import threading
    import time
    import torch
    rank = int(os.environ['LOCAL_RANK'])
    peak = [0]

    def sample():
        try:
            while True:
                peak[0] = max(peak[0], torch.cuda.device_memory_used(rank))
                time.sleep(0.02)
        except Exception as e:   # a dead sampler must not pass for 0 GiB
            peak[0] = -2**30
            print(f'DEVMEM sampler failed on rank {rank}: {e!r}', flush=True)

    threading.Thread(target=sample, daemon=True).start()
    atexit.register(lambda: print(f'DEVMEM rank={rank} peak_GiB={peak[0] / 2**30:.2f}', flush=True))


def _recompute_counter():
    """Record each DistMOE forward's recompute decision (a device flag the planner sets) and print
    'RECOMP rank=<r> calls=<n> recompute=<k>' at exit. Eager only: under capture there is one call."""
    import atexit
    import torch
    import dist_moe._activation_buffer as ab
    rank = int(os.environ['LOCAL_RANK'])
    flags = []
    orig = ab.get_forward_plan

    def plan(*a, **k):
        p = orig(*a, **k)
        if not torch.cuda.is_current_stream_capturing():
            flags.append(p.need_recompute.clone())
        return p
    ab.get_forward_plan = plan

    def report():
        n = len(flags)
        k = int(torch.cat(flags).sum()) if flags else 0
        print(f'RECOMP rank={rank} calls={n} recompute={k}', flush=True)
    atexit.register(report)


def _alloc_retry_counter():
    """PyTorch caching-allocator retries per training step: a retry is an allocation that found no
    free cached block, so the allocator freed its cache and asked CUDA again (slow, synchronizing).
    Printed per step as 'ALLOC rank=<r> step=<s> retries=<n> ooms=<n>' (counts within that step)."""
    import torch
    from torchtitan.trainer import Trainer
    rank = int(os.environ['LOCAL_RANK'])
    orig = Trainer.train_step
    state = dict(step=0)

    def train_step(self, *a, **k):
        s0 = torch.cuda.memory_stats()
        out = orig(self, *a, **k)
        s1 = torch.cuda.memory_stats()
        state['step'] += 1
        print(f"ALLOC rank={rank} step={state['step']} "
              f"retries={s1.get('num_alloc_retries', 0) - s0.get('num_alloc_retries', 0)} "
              f"ooms={s1.get('num_ooms', 0) - s0.get('num_ooms', 0)}", flush=True)
        return out
    Trainer.train_step = train_step


def _phase_timer():
    """Where a step's GPU time goes (eager only), from CUDA events, printed per step as
    'PROF rank=<r> step=<s> total=<ms> fwd=<ms> ac=<ms> moe_bwd_rec=<ms>/<n> moe_bwd_keep=<ms>/<n> opt=<ms>':
      fwd           transformer blocks called outside backward (the forward pass)
      ac            transformer blocks called inside backward: torchtitan's activation checkpointing
                    recomputing them
      moe_bwd_rec   DistMOE backward calls of layers that recompute (their own forward redone), time/count
      moe_bwd_keep  DistMOE backward calls of layers whose checkpoint was kept, time/count
      opt           the optimizer step
    A MoE layer's recompute cost = mean(moe_bwd_rec) - mean(moe_bwd_keep). Needs TT_DIAG=1 (the per-call
    recompute flags, in forward order; backward visits the layers in reverse)."""
    import torch
    import dist_moe.api as api
    from torchtitan.trainer import Trainer
    from torchtitan.models.common.decoder import TransformerBlock
    from torchtitan.components.optim import OptimizersContainer
    import dist_moe._activation_buffer as ab
    rank = int(os.environ['LOCAL_RANK'])
    ev = []                       # (kind, start event, end event)
    moe_bwd = []                  # (start, end) per DistMOE backward call, in call order
    step = dict(n=0)
    inside = dict(moe=False)

    def timed(kind, fn):
        def run(*a, **k):
            s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            s.record()
            out = fn(*a, **k)
            e.record()
            ev.append((kind, s, e))
            return out
        return run

    from torchtitan.models.deepseek_v3.model import DeepSeekV3TransformerBlock
    for cls in {TransformerBlock, DeepSeekV3TransformerBlock}:   # the subclass overrides forward
        if 'forward' not in cls.__dict__:
            continue

        def block_forward(self, *a, _blk=cls.__dict__['forward'], **k):
            kind = 'ac' if torch._C._current_graph_task_id() != -1 else 'fwd'
            return timed(kind, _blk)(self, *a, **k)
        cls.forward = block_forward

    for cls in (api._Bf16Autograd, api._RegisteredBf16Autograd):
        orig = cls.backward

        def backward(ctx, *g, _orig=orig):
            if inside['moe']:                       # nested call: counted by the outer one
                return _orig(ctx, *g)
            inside['moe'] = True
            s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            s.record()
            try:
                out = _orig(ctx, *g)
            finally:
                inside['moe'] = False
            e.record()
            moe_bwd.append((s, e))
            return out
        cls.backward = staticmethod(backward)

    opt = OptimizersContainer.step
    OptimizersContainer.step = lambda self, *a, **k: timed('opt', opt)(self, *a, **k)

    flags = []
    plan_orig = ab.get_forward_plan

    def plan(*a, **k):
        p = plan_orig(*a, **k)
        flags.append(p.need_recompute)
        return p
    ab.get_forward_plan = plan

    train = Trainer.train_step

    def train_step(self, *a, **k):
        ev.clear(); moe_bwd.clear(); flags.clear()
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record()
        out = train(self, *a, **k)
        e.record()
        torch.cuda.synchronize()
        step['n'] += 1
        tot = {'fwd': 0.0, 'ac': 0.0, 'opt': 0.0}
        for kind, a0, a1 in ev:
            tot[kind] += a0.elapsed_time(a1)
        rec = [bool(f.item()) for f in flags][::-1]   # backward order
        r_ms = k_ms = 0.0; r_n = k_n = 0
        for i, (a0, a1) in enumerate(moe_bwd):
            t = a0.elapsed_time(a1)
            if i < len(rec) and rec[i]:
                r_ms += t; r_n += 1
            else:
                k_ms += t; k_n += 1
        print(f"PROF rank={rank} step={step['n']} total={s.elapsed_time(e):.2f} fwd={tot['fwd']:.2f} "
              f"ac={tot['ac']:.2f} moe_bwd_rec={r_ms:.2f}/{r_n} moe_bwd_keep={k_ms:.2f}/{k_n} "
              f"opt={tot['opt']:.2f}", flush=True)
        return out
    Trainer.train_step = train_step


def _layer_timer():
    """GPU time of each transformer layer's attention and FFN (dense MLP or MoE), forward and backward
    (eager only), from CUDA events. Forward: events around the module call. Backward: a gradient hook on
    the module's output (its backward starts when that gradient is complete) and one on its input (ends
    when that gradient is complete). A call inside backward is activation-checkpointing recompute.
    Rank 0 prints per step 'LPROF step=<s> total=<ms> <json>', json = per layer [is_moe, fwd_attn, fwd_ffn,
    bwd_attn, bwd_ffn, rec_attn, rec_ffn] in ms, layers in forward order."""
    import json
    import threading
    import torch
    from torchtitan.trainer import Trainer
    from torchtitan.models.deepseek_v3.model import DeepSeekV3TransformerBlock
    from torchtitan.models.common.moe import MoE
    rank = int(os.environ['LOCAL_RANK'])
    tl = threading.local()
    ids, moe = {}, {}
    rec = []                              # (layer, key, start event, end event)
    pending = {}                          # (layer, part) -> backward start event

    def ev():
        e = torch.cuda.Event(enable_timing=True)
        e.record()
        return e

    def in_bwd():
        return torch._C._current_graph_task_id() != -1

    def wrap_part(mod, part):
        """Wrap this module instance's forward (torchtitan's sharded Modules replace forward with an
        instance attribute, so a class-level patch would be bypassed)."""
        orig = mod.forward

        def forward(x, *a, **k):
            layer = getattr(tl, 'layer', None)
            if layer is None:
                return orig(x, *a, **k)
            if in_bwd():
                s = ev(); out = orig(x, *a, **k); rec.append((layer, 'rec_' + part, s, ev()))
                return out
            s = ev(); out = orig(x, *a, **k); rec.append((layer, 'fwd_' + part, s, ev()))
            if torch.is_tensor(out) and out.requires_grad and torch.is_tensor(x) and x.requires_grad:
                def start(g, layer=layer):
                    pending[(layer, part)] = ev()
                def end(g, layer=layer):
                    s0 = pending.pop((layer, part), None)
                    if s0 is not None:
                        rec.append((layer, 'bwd_' + part, s0, ev()))
                out.register_hook(start)
                x.register_hook(end)
            return out
        forward._lprof = True
        mod.forward = forward

    blk = DeepSeekV3TransformerBlock.forward

    def block_forward(self, *a, **k):
        if id(self) not in ids:
            ids[id(self)] = len(ids)
            moe[ids[id(self)]] = isinstance(self.feed_forward, MoE)
        for mod, part in ((self.attention, 'attn'), (self.feed_forward, 'ffn')):
            if not getattr(mod.forward, '_lprof', False):   # sharding may replace forward after a first call
                wrap_part(mod, part)
        prev, tl.layer = getattr(tl, 'layer', None), ids[id(self)]
        try:
            return blk(self, *a, **k)
        finally:
            tl.layer = prev
    DeepSeekV3TransformerBlock.forward = block_forward

    train = Trainer.train_step
    step = dict(n=0)
    keys = ['fwd_attn', 'fwd_ffn', 'bwd_attn', 'bwd_ffn', 'rec_attn', 'rec_ffn']

    def train_step(self, *a, **k):
        rec.clear(); pending.clear()
        s = ev()
        out = train(self, *a, **k)
        e = ev()
        torch.cuda.synchronize()
        step['n'] += 1
        per = {i: dict.fromkeys(keys, 0.0) for i in range(len(ids))}
        for layer, key, a0, a1 in rec:
            per[layer][key] += a0.elapsed_time(a1)
        if rank == 0:
            rows = [[int(moe[i])] + [round(per[i][kk], 3) for kk in keys] for i in range(len(ids))]
            print(f"LPROF step={step['n']} total={s.elapsed_time(e):.2f} {json.dumps(rows)}", flush=True)
        return out
    Trainer.train_step = train_step


def _kernel_profile(path):
    """GPU kernels of 3 training steps (steps 16-18 by default; CUDA graphs included: the profiler records
    the kernels of each graph replay), one profiler session per step. Rank 0 writes {"steps": [[[name,
    start_us, dur_us], ...] per step]} to `path`, kernels in start order, so a step can be split into
    forward, backward and optimizer by position (see results/kprof_classify.py)."""
    import json
    import torch
    from torch.profiler import ProfilerActivity, profile
    from torchtitan.trainer import Trainer
    rank = int(os.environ['LOCAL_RANK'])
    first, n = int(os.environ.get('TT_KPROF_STEP', '16')), 3
    orig = Trainer.train_step
    st = dict(step=0, steps=[])

    def train_step(self, *a, **k):
        st['step'] += 1
        if not first <= st['step'] < first + n:
            return orig(self, *a, **k)
        torch.cuda.synchronize()
        with profile(activities=[ProfilerActivity.CUDA]) as p:
            out = orig(self, *a, **k)
            torch.cuda.synchronize()
        ev = [(e.name[:160], e.time_range.start, e.time_range.elapsed_us()) for e in p.events()
              if e.device_type == torch.autograd.DeviceType.CUDA]
        st['steps'].append(sorted(ev, key=lambda x: x[1]))
        if st['step'] == first + n - 1 and rank == 0:
            with open(path, 'w') as f:
                json.dump(dict(steps=st['steps']), f)
        return out
    Trainer.train_step = train_step


_torch_compat()
if 'LOCAL_RANK' in os.environ and __name__ == '__main__' and os.environ.get('TT_KPROF'):
    _kernel_profile(os.environ['TT_KPROF'])
if 'LOCAL_RANK' in os.environ and __name__ == '__main__':
    _device_memory_sampler()
    if os.environ.get('TT_ALLOC') == '1':
        _alloc_retry_counter()
    if _PKG != 'native' and os.environ.get('TT_DIAG') == '1':
        _recompute_counter()
if _PKG == 'epa':
    _install_epa()
if 'LOCAL_RANK' in os.environ and __name__ == '__main__' and _PKG != 'native' and os.environ.get('TT_PROF') == '1':
    _phase_timer()
if 'LOCAL_RANK' in os.environ and __name__ == '__main__' and os.environ.get('TT_LPROF') == '1':
    _layer_timer()


def _remat(policy):
    """Activation checkpointing for every transformer block (torchtitan has no per-block policy).
    none: save everything; attn: recompute the attention core (inner_attention), save the linears;
    full: recompute everything except the regions model code always keeps (DistMOE itself, routing)."""
    from torchtitan.distributed.activation_remat import ActivationRematConfig, FullActivationRematConfig
    if policy == 'none':
        return None
    if policy == 'attn':
        return ActivationRematConfig(save_regions=['*'], recompute_regions=['*inner_attention*'])
    if policy == 'full':
        return FullActivationRematConfig()
    raise ValueError(f'TT_AC must be none, attn or full, got {policy!r}')


def dsv3_dist_moe():
    """DeepSeek-V3 671B architecture cut to TT_LAYERS layers, EP 8 + FSDP 8 on one node, BF16 DistMOE."""
    from torchtitan.components.data import ConcatThenSplitPackingConfig, GrainDataLoader
    from torchtitan.components.data.text_datasets import DATASETS
    from torchtitan.components.loss import CrossEntropyLoss
    from torchtitan.components.optim import AdamW, LRSchedulersContainer, Optim, OptimizersContainer
    from torchtitan.config import TrainingConfig
    from torchtitan.config.parallelism import ParallelismConfig
    from torchtitan.config.transform import apply_transforms
    from torchtitan.config.transform.dist_moe import DistMoeTransform
    from torchtitan.components.checkpointer import CheckpointManager
    from torchtitan.models.common.config_utils import decoder_vocab_size
    from torchtitan.models.common.dist_moe.runtime import DistMoeRuntime
    from torchtitan.models.deepseek_v3 import build_model_config
    from torchtitan.trainer import Trainer

    seq = int(os.environ.get('TT_SEQ', '4096'))
    n_layers = int(os.environ.get('TT_LAYERS', '8'))
    hf = os.environ.get('TT_HF', _V3)
    graph = os.environ.get('TT_GRAPH') == '1'
    maxdoc = os.environ.get('TT_MAXDOC', '32' if graph else '')
    par = ParallelismConfig(expert_parallel_degree=8, data_parallel_shard_degree=8)
    model = build_model_config('671B', seq_len=seq, parallelism=par)
    model.layers = model.layers[:n_layers]
    config = Trainer.Config(
        loss=CrossEntropyLoss.Config(global_vocab_size=decoder_vocab_size(model)),
        hf_assets_path=_V3,
        model=model,
        dataloader=GrainDataLoader.Config(
            dataset=ConcatThenSplitPackingConfig(dataset=DATASETS[os.environ.get('TT_DATA', 'c4_test')]),
            max_num_documents=int(maxdoc) if maxdoc else None),
        optim=Optim.Config(
            optimizer=OptimizersContainer.Config(
                optimizers=[AdamW.Config(pattern=r'.*', lr=2.2e-5, moment_dtype='bfloat16')]),
            lr_scheduler=LRSchedulersContainer.Config(warmup_steps=2)),
        training=TrainingConfig(
            num_tokens_per_microbatch_per_dp_rank=seq,
            max_context_length=seq,
            steps=int(os.environ.get('TT_STEPS', '20')),
            dtype='float32', mixed_precision_param='bfloat16', mixed_precision_reduce='bfloat16',
            disable_cuda_graphs=True),   # validated here, before DistMOE replaces the dispatcher
        parallelism=par,
        checkpointer=None if hf == 'none' else CheckpointManager.Config(
            initial_load_path=hf, initial_load_in_hf=True, initial_load_in_hf_quantized=True, initial_load_model_only=True,
            load_only=True),   # never save: 8 layers in FP32 are ~220 GB
        activation_remat=_remat(os.environ.get('TT_AC', 'none')),
    )
    config.metrics.log_freq = 1
    config.metrics.disable_color_printing = True
    if _PKG == 'native':
        if graph:
            raise ValueError('TT_GRAPH=1 needs DistMOE: the native all-to-all dispatcher syncs with the CPU')
        return config
    slot = os.environ.get('TT_SLOT_GIB')
    config.dist_moe_runtime = DistMoeRuntime.Config(
        activation_slot_bytes=int(float(slot) * 2**30) if slot else None,
        activation_slot_capacity_factor=None if slot else float(os.environ.get('TT_SLOTF', '1.0')),
        scratch_capacity_factor=float(os.environ.get('TT_SCRATCH', '4.0')))
    config.training.disable_cuda_graphs = not graph   # as torchtitan's 671B Dist-MoE recipe
    return apply_transforms(config, [DistMoeTransform()])


if __name__ == '__main__':
    from torchtitan.train import main
    os.chdir(os.path.join(_HERE, 'src'))   # torchtitan's local datasets (c4_test) use repo-relative paths
    sys.argv = [sys.argv[0], '--module', 'titan_distmoe', '--config', 'dsv3_dist_moe'] + sys.argv[1:]
    main()
