"""SGLang server with DistMOE (upstream or the EPA fork) as the MoE of Qwen3-MoE models.

    SGLANG_DISTMOE=epa python sglang_distmoe.py --model-path ... --tp 8 --dp 8 --enable-dp-attention \
        --ep 8 --moe-a2a-backend megamoe [other sglang args]

SGLANG_DISTMOE selects the package: ``upstream`` (Meta's dist_moe) or ``epa`` (the EPArena fork); unset
runs plain SGLang. ``--moe-a2a-backend megamoe`` is borrowed for its data flow only: SGLang gives the MoE
each DP rank's own tokens, keeps a pass-through dispatcher, and makes every DP rank replay the same CUDA
graph bucket (DistMOE needs the same token count on every rank). This file replaces the Qwen3-MoE
block's forward with ``dist_moe.routed_experts`` on the local expert weights (FusedMoE's w13 [E_local, 2I,
H], gate then up, and w2 [E_local, H, I]; rank r holds experts [r E_local, (r + 1) E_local)).

The DistMOE context is created right after the weights load, so its memory is taken before SGLang sizes
the KV cache from what is left: memory DistMOE saves becomes KV tokens.

Settings (environment): SGLANG_DISTMOE_TMAX (max tokens per GPU per call, default 16384),
SGLANG_DISTMOE_FACTOR (routing guarantee, default 8 = any routing), SGLANG_DISTMOE_WINDOW (EPA frame
window, default 1.25).

Spawned SGLang workers import this file again as __mp_main__, so the patches below run in every process.
"""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_MODE = os.environ.get('SGLANG_DISTMOE', '')
_ROOTS = {'upstream': os.path.join(_HERE, '../../../dist_moe'),
          'epa': os.path.join(_HERE, '../dist_moe/dist_moe-epa')}
_STATE = {'ctx': None, 'calls': 0}


def _log(msg):
    print(f'[sglang_distmoe pid {os.getpid()}] {msg}', flush=True)


def _create_context(model):
    import torch
    import dist_moe
    from sglang.srt.distributed.parallel_state import get_moe_ep_group

    cfg = model.config
    group = get_moe_ep_group().device_group
    tmax = int(os.environ.get('SGLANG_DISTMOE_TMAX', '16384'))
    kw = dict(max_num_local_input_tokens=tmax, hidden_dim=cfg.hidden_size,
              intermediate_dim=cfg.moe_intermediate_size, top_k=cfg.num_experts_per_tok,
              num_experts=cfg.num_experts, max_moe_layers_per_activation_slot=1,
              device_scratch_capacity_factor=float(os.environ.get('SGLANG_DISTMOE_FACTOR', '8')),
              inference=True, num_activation_slots=0)
    if _MODE == 'epa':
        kw['epa'] = dist_moe.api.EpaConfig(window_factor=float(os.environ.get('SGLANG_DISTMOE_WINDOW', '1.25')))
    device = torch.device('cuda', torch.cuda.current_device())
    torch.cuda.synchronize()
    free0 = torch.cuda.mem_get_info()[0]
    ctx = dist_moe.create_context(group=group, config=dist_moe.Config(**kw), device=device)
    torch.cuda.synchronize()
    used = free0 - torch.cuda.mem_get_info()[0]
    _STATE['ctx'] = ctx
    _log(f'{_MODE} DistMOE context: Tmax {tmax}, EP {group.size()}, {used / 2**30:.2f} GiB of device memory')


def _install():
    sys.path.insert(0, os.path.abspath(_ROOTS[_MODE]))
    os.environ.setdefault('DISTMOE_EPA_ALIGN', '0')
    import torch
    import triton
    # SGLang (utils/common.py) replaces triton.next_power_of_2 with a plain function, which Triton's
    # dependency check rejects inside a @triton.jit kernel; DistMOE's routing kernels call it there.
    # Triton's own version works on host ints too, so it is put back once SGLang has loaded.
    orig_npow2 = triton.next_power_of_2
    import sglang.srt.utils.common  # noqa: F401  (performs the replacement)
    triton.next_power_of_2 = orig_npow2
    import sglang.srt.layers.moe.fused_moe_triton.layer as fl
    import sglang.srt.models.qwen3_moe as q
    from sglang.srt.layers.moe.token_dispatcher.standard import StandardDispatcher
    from sglang.srt.layers.moe.utils import get_moe_a2a_backend

    orig_dispatcher = fl.create_moe_dispatcher

    def create_moe_dispatcher(moe_runner_config, quant_method):
        if get_moe_a2a_backend().is_customized() or get_moe_a2a_backend().is_megamoe():
            return StandardDispatcher(moe_runner_config)   # never called: DistMOE dispatches itself
        return orig_dispatcher(moe_runner_config, quant_method)

    fl.create_moe_dispatcher = create_moe_dispatcher

    # MegaMoE lets DP ranks replay prefill graphs of different sizes (per-rank SUM_LEN buckets); DistMOE
    # needs one token count on every rank, so every rank uses the same (MAX_LEN) bucket
    import sglang.srt.model_executor.forward_batch_info as fbi
    import sglang.srt.model_executor.runner.prefill_cuda_graph_runner as pgr
    fbi.prefill_graph_tolerates_sum_len = lambda: False
    pgr.prefill_graph_tolerates_sum_len = lambda: False

    def forward(self, hidden_states, forward_batch=None):
        import dist_moe
        ctx = _STATE['ctx']
        T, H = hidden_states.shape
        # every EP rank must pass the same T (>= 1): pad to the largest DP rank's count
        g = getattr(forward_batch, 'global_num_tokens_cpu', None) if forward_batch is not None else None
        Ts = max([T, 1] + (list(g) if g else []))
        K = self.topk.topk_config.top_k
        ids = torch.full((Ts, K), -1, dtype=torch.int32, device=hidden_states.device)
        scores = torch.zeros((Ts, K), dtype=torch.float32, device=hidden_states.device)
        if T > 0:
            router_logits, _ = self.gate(hidden_states)
            out = self.topk(hidden_states, router_logits)
            ids[:T] = out.topk_ids.to(torch.int32)
            scores[:T] = out.topk_weights.to(torch.float32)
        x = hidden_states
        if Ts != T:
            x = torch.zeros((Ts, H), dtype=hidden_states.dtype, device=hidden_states.device)
            x[:T] = hidden_states
        y = dist_moe.routed_experts(x.contiguous(), ids, scores, self.experts.w13_weight, self.experts.w2_weight, ctx)
        _STATE['calls'] += 1
        if os.environ.get('SGLANG_DISTMOE_DEBUG') and not torch.cuda.is_current_stream_capturing() \
                and self.layer_id == 0 and (_STATE.setdefault('dbg', 0) < 10 or T != Ts) and _STATE['dbg'] < 200:
            _STATE['dbg'] += 1
            mode = getattr(getattr(forward_batch, 'forward_mode', None), 'name', None)
            _log(f'L0 call: mode {mode} T {T} global {g} padded {Ts}')
        if _STATE['calls'] == 1:
            _log(f'first DistMOE call: T {T}, padded {Ts}, w13 {tuple(self.experts.w13_weight.shape)}')
        return y[:T]

    q.Qwen3MoeSparseMoeBlock.forward = forward

    orig_load = q.Qwen3MoeForCausalLM.load_weights

    def load_weights(self, weights):
        r = orig_load(self, weights)
        _create_context(self)
        return r

    q.Qwen3MoeForCausalLM.load_weights = load_weights
    _log(f'patched SGLang for DistMOE ({_MODE})')


if _MODE:
    _install()


if __name__ == '__main__' and sys.argv[1:2] == ['offline']:
    # SGLang's offline throughput benchmark (Engine, no HTTP): sglang_distmoe.py offline [its args]
    sys.argv = [sys.argv[0]] + sys.argv[2:]
    from sglang.benchmark.offline_throughput import cli_main
    cli_main()
    os._exit(0)

if __name__ == '__main__':
    from sglang.launch_server import run_server
    from sglang.srt.plugins import load_plugins
    from sglang.srt.server_args import prepare_server_args
    from sglang.srt.utils import kill_process_tree

    load_plugins()
    server_args = prepare_server_args(sys.argv[1:])
    try:
        run_server(server_args)
    finally:
        kill_process_tree(os.getpid(), include_parent=False)
