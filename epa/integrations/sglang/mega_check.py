"""SGLang + DeepGEMM Mega MoE: baseline ring vs EPArena ring, in one Engine run.

    MEGA=base|epa [EPA_BETA=2.0] python mega_check.py OUT.json MODEL [sglang Engine args as k=v ...]

MEGA=base uses SGLang's own DeepGEMM (sgl-deep-gemm 0.2.2): the ring holds the whole token pool
(R*T*k routed rows) once the per-rank token cap is >= 6144. MEGA=epa puts the patched copy
(../deepgemm/sgl-DeepGEMM-epa, the same version) first on the path and sets DG_EPA_RING_LOAD=EPA_BETA:
the ring holds the live blocks of beta*T*k routed rows and wraps (its empty counters flow-control it).

The run records:
  buffer   the Mega MoE symmetric buffer's bytes for this model at the cap, under this MODE
  greedy   token ids of a fixed set of prompts, greedy, for comparison between MODEs
  prefill  wall time of long prompts with one output token (prefill-bound)
  decode   wall time of short prompts with long outputs (decode-bound)
"""
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
MODE = os.environ.get('MEGA', 'base')
if MODE == 'epa':
    DG = os.path.abspath(os.path.join(HERE, '../deepgemm/sgl-DeepGEMM-epa/build'))
    os.environ['PYTHONPATH'] = DG + os.pathsep + os.environ.get('PYTHONPATH', '')   # spawned workers
    if os.environ.get('EPA_BETA') == 'off':   # control: the rebuilt package with the baseline ring
        os.environ.pop('DG_EPA_RING_LOAD', None)
    else:
        os.environ['DG_EPA_RING_LOAD'] = os.environ.get('EPA_BETA', '2.0')
    sys.path.insert(0, DG)
else:
    os.environ.pop('DG_EPA_RING_LOAD', None)


def buffer_bytes(cfg, cap):
    import deep_gemm
    from deep_gemm import _C
    assert MODE != 'epa' or 'sgl-DeepGEMM-epa' in deep_gemm.__file__, deep_gemm.__file__
    a = _C.get_token_alignment_for_mega_moe()
    t = -(-cap // a) * a
    n, _ = _C.get_symm_buffer_size_for_mega_moe(8, cfg['experts'], t, cfg['topk'], cfg['hidden'], cfg['inter'],
                                                 'fp8xfp4', cfg['act'], cfg['shared'])
    return n, deep_gemm.__file__


def main():
    out, model = sys.argv[1], sys.argv[2]
    extra = dict(a.split('=', 1) for a in sys.argv[3:])
    for k, v in list(extra.items()):
        extra[k] = (v == 'True') if v in ('True', 'False') else (
            int(v) if v.isdigit() else (float(v) if v.replace('.', '', 1).isdigit() else v))
    cap = int(os.environ.get('SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK', '8192'))
    tcfg = json.load(open(os.path.join(model, 'config.json')))
    tcfg = tcfg.get('text_config', tcfg)
    cfg = dict(experts=tcfg.get('n_routed_experts') or tcfg['num_experts'],
               topk=tcfg.get('num_experts_per_tok') or tcfg['num_experts_per_token'],
               hidden=tcfg.get('routed_expert_hidden_size') or tcfg['hidden_size'],
               inter=tcfg['moe_intermediate_size'],
               # the shared experts the model fuses into the Mega MoE call (Kimi-K3 runs them outside it)
               shared=int(os.environ.get('MEGA_SHARED', tcfg.get('n_shared_experts') or 0)),
               act='situ' if tcfg.get('hidden_act') == 'situ' else 'swiglu')
    import sglang as sgl
    rec = dict(mode=MODE, beta=os.environ.get('DG_EPA_RING_LOAD'), cap=cap, model=model, args=extra, cfg=cfg)
    # MEGA_PAR=dp: DP attention 8 (V4.1-Flash); tp: attention TP 8 (Kimi-K3, whose non-expert weights do not
    # fit 8 times on a GPU)
    par = dict(dp_size=8, enable_dp_attention=True) if os.environ.get('MEGA_PAR', 'dp') == 'dp' else {}
    eng = sgl.Engine(model_path=model, tp_size=8, ep_size=8, moe_a2a_backend='megamoe', **par, **extra)
    try:
        rec['buffer_bytes'], rec['deep_gemm'] = buffer_bytes(cfg, cap)
        info = eng.get_server_info()
        rec['max_total_num_tokens'] = info.get('max_total_num_tokens')
        rec['max_running_requests'] = info.get('max_running_requests')
        rec['avail_mem_GB'] = [s.get('memory_usage', {}) for s in info.get('internal_states', [])][:1]

        import random
        rng = random.Random(1)
        vocab = 100000
        greedy = [[rng.randrange(1000, vocab) for _ in range(rng.randrange(64, 512))] for _ in range(64)]
        sp = dict(temperature=0, max_new_tokens=64, ignore_eos=True)
        res = eng.generate(input_ids=greedy, sampling_params=sp)
        rec['greedy'] = [r['output_ids'] for r in res]

        def timed(name, n, lin, lout):
            ids = [[rng.randrange(1000, vocab) for _ in range(lin)] for _ in range(n)]
            p = dict(temperature=0, max_new_tokens=lout, ignore_eos=True)
            eng.generate(input_ids=ids[:8 * 4], sampling_params=p)   # warm
            t0 = time.time()
            eng.generate(input_ids=ids, sampling_params=p)
            dt = time.time() - t0
            rec[name] = dict(n=n, input=lin, output=lout, seconds=round(dt, 3),
                             tok_per_s=round(n * (lin + lout) / dt, 1), out_tok_per_s=round(n * lout / dt, 1),
                             req_per_s=round(n / dt, 3))
            print(f'MEGA {MODE} {name}: {rec[name]}', flush=True)
        wl = os.environ.get('WORKLOADS')   # 'name:n:input:output;...' (all n requests submitted at once)
        if wl:
            rec['workloads'] = []
            for w in wl.split(';'):
                name, n, lin, lout = w.split(':')
                timed(name, int(n), int(lin), int(lout))
                rec['workloads'].append(name)
        else:
            timed('prefill', int(os.environ.get('PF_N', '512')), int(os.environ.get('PF_IN', '8192')), 1)
            timed('decode', int(os.environ.get('DC_N', '1024')), 1024, int(os.environ.get('DC_OUT', '512')))
    finally:
        json.dump(rec, open(out, 'w'))
        eng.shutdown()


if __name__ == '__main__':
    main()
