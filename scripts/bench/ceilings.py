"""What this GPU can do at best, measured here: the ceilings every efficiency figure
of the report is a fraction of.

    python scripts/bench/ceilings.py OUT_DIR

  bandwidth  copy, triad (a = b + s c), read-only sum and fill, fp32 and fp64,
             on 1 GiB arrays; and copy bandwidth against array size (caches)
  compute    fused multiply-add throughput, fp32 and fp64 (a Triton kernel with
             independent FMA chains in registers: no memory traffic); and
             matrix multiply as the library ceiling (TF32 off, as in the solver)
  overheads  CPU cost of launching a kernel, back-to-back kernel time on the GPU,
             launch of a Triton kernel from Python, a GPU->CPU round trip
             (.item()), and a kernel replayed inside a CUDA graph

Each test records its unix start and end so the report can quote the SM clock
and the power it ran at (telemetry.py must be sampling). Writes ceilings.json.
"""
import json
import math
import os
import statistics
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import metadata                                  # noqa: E402

torch.backends.cuda.matmul.allow_tf32 = False
DEV = 'cuda'


def gpu_time(fn, reps=30, warm=5):
    """Median GPU time of fn in seconds, from CUDA events."""
    for _ in range(warm):
        fn()
    ts = []
    for _ in range(reps):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        fn()
        b.record()
        b.synchronize()
        ts.append(a.elapsed_time(b) / 1e3)
    return statistics.median(ts)


def timed(results, name, fn):
    t0 = time.time()
    r = fn()
    r.update(unix_start=t0, unix_end=time.time())
    results[name] = r
    print(f'  {name:28s} ' + '  '.join(f'{k}={v:.4g}' for k, v in r.items()
                                         if isinstance(v, float) and not k.startswith('unix')),
          flush=True)
    return r


# -- bandwidth ------------------------------------------------------------------

def bandwidth(dtype, nbytes=1 << 30):
    n = nbytes // torch.tensor([], dtype=dtype).element_size()
    a, b, c = (torch.rand(n, device=DEV, dtype=dtype) for _ in range(3))
    s = 0.5
    out = {}
    t = gpu_time(lambda: a.copy_(b))
    out['copy_GBs'] = 2 * nbytes / t / 1e9
    t = gpu_time(lambda: torch.add(b, c, alpha=s, out=a))
    out['triad_GBs'] = 3 * nbytes / t / 1e9
    t = gpu_time(lambda: b.sum())
    out['read_GBs'] = nbytes / t / 1e9
    t = gpu_time(lambda: a.fill_(1.0))
    out['write_GBs'] = nbytes / t / 1e9
    del a, b, c
    torch.cuda.empty_cache()
    return out


def bandwidth_vs_size(dtype=torch.float32):
    rows = []
    for e in range(16, 31):                          # 64 KiB .. 1 GiB per array
        nbytes = 1 << e
        n = nbytes // 4
        a, b = torch.empty(n, device=DEV, dtype=dtype), torch.rand(n, device=DEV, dtype=dtype)
        t = gpu_time(lambda: a.copy_(b), reps=50)
        rows.append({'bytes': nbytes, 'copy_GBs': 2 * nbytes / t / 1e9, 'time_s': t})
        del a, b
    torch.cuda.empty_cache()
    return {'rows': rows}


# -- compute --------------------------------------------------------------------

def fma_rate(dtype, n=1 << 22, iters=4096):
    import triton
    import triton.language as tl

    @triton.jit
    def fma_kernel(x_ptr, y_ptr, n, iters, BLOCK: tl.constexpr):
        offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        m = offs < n
        x = tl.load(x_ptr + offs, mask=m, other=0.5)
        a, b = x * 0.5, x * 0.25
        y0, y1, y2, y3 = x, x + 1.0, x + 2.0, x + 3.0       # independent chains (ILP)
        for _ in range(iters):
            y0 = y0 * a + b
            y1 = y1 * a + b
            y2 = y2 * a + b
            y3 = y3 * a + b
        tl.store(y_ptr + offs, y0 + y1 + y2 + y3, mask=m)

    x = torch.rand(n, device=DEV, dtype=dtype)
    y = torch.empty_like(x)
    grid = (triton.cdiv(n, 256),)
    t = gpu_time(lambda: fma_kernel[grid](x, y, n, iters, BLOCK=256), reps=10, warm=2)
    return {'fma_GFLOPs': 2 * 4 * iters * n / t / 1e9}


def matmul_rate(dtype, m=4096):
    a, b = torch.rand(m, m, device=DEV, dtype=dtype), torch.rand(m, m, device=DEV, dtype=dtype)
    t = gpu_time(lambda: a @ b, reps=10 if dtype == torch.float32 else 3, warm=2)
    return {'matmul_GFLOPs': 2 * m ** 3 / t / 1e9}


# -- overheads ------------------------------------------------------------------

def overheads():
    import triton
    import triton.language as tl

    @triton.jit
    def tiny(x_ptr):
        tl.store(x_ptr, tl.load(x_ptr) + 1.0)

    x = torch.zeros(1, device=DEV)
    out, k = {}, 2000
    for _ in range(100):
        x.add_(1.0)
    torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(k):
        x.add_(1.0)
    cpu = time.perf_counter() - t
    torch.cuda.synchronize()
    out['torch_launch_cpu_us'] = 1e6 * cpu / k
    out['torch_kernel_back_to_back_us'] = 1e6 * (time.perf_counter() - t) / k
    tiny[(1,)](x)
    torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(k):
        tiny[(1,)](x)
    out['triton_launch_cpu_us'] = 1e6 * (time.perf_counter() - t) / k
    torch.cuda.synchronize()
    rt = []
    for _ in range(500):
        t = time.perf_counter()
        x.add_(1.0)
        x.item()
        rt.append(time.perf_counter() - t)
    out['round_trip_us'] = 1e6 * statistics.median(rt)
    # 100 tiny kernels captured in one CUDA graph
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            x.add_(1.0)
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(100):
            x.add_(1.0)
    g.replay()
    torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(50):
        g.replay()
    torch.cuda.synchronize()
    out['graph_kernel_us'] = 1e6 * (time.perf_counter() - t) / (50 * 100)
    return out


def main(out_dir):
    os.makedirs(out_dir, exist_ok=True)
    res = {'metadata': metadata()}
    print('ceilings on', res['metadata'].get('gpu'), flush=True)
    for name, dt in (('fp32', torch.float32), ('fp64', torch.float64)):
        timed(res, f'bandwidth_{name}', lambda: bandwidth(dt))
    timed(res, 'bandwidth_vs_size_fp32', bandwidth_vs_size)
    for name, dt in (('fp32', torch.float32), ('fp64', torch.float64)):
        timed(res, f'fma_{name}', lambda: fma_rate(dt))
        timed(res, f'matmul_{name}', lambda: matmul_rate(dt))
    timed(res, 'overheads', overheads)
    # the ceilings the report uses
    res['summary'] = {
        'bw_GBs': max(res['bandwidth_fp32']['triad_GBs'], res['bandwidth_fp32']['copy_GBs']),
        'fp32_GFLOPs': res['fma_fp32']['fma_GFLOPs'],
        'fp64_GFLOPs': res['fma_fp64']['fma_GFLOPs'],
    }
    res['summary']['fp32_over_fp64'] = res['summary']['fp32_GFLOPs'] / res['summary']['fp64_GFLOPs']
    with open(os.path.join(out_dir, 'ceilings.json'), 'w') as f:
        json.dump(res, f, indent=1)
    print('summary', res['summary'], flush=True)


if __name__ == '__main__':
    main(sys.argv[1])
