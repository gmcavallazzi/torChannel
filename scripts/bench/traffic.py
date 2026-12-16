"""Bytes and flops of every stage of a time step, counted from the operations it runs.

Two byte counts per stage:

  compulsory  what a perfectly fused implementation of the stage must still move:
              every array that existed before the stage and is read in it (once),
              every pre-existing array it writes (once), and the arrays it returns.
              Temporaries born and consumed inside the stage cost nothing.
  eager       what the unfused operations actually read and write, one by one.

Achieved bandwidth = compulsory bytes / measured stage time; as a fraction of the
measured copy/triad bandwidth it says how close the stage is to its limit.

Flops are estimated per operation: one per output element for elementwise
arithmetic (two for fused multiply-adds, four for complex products), one per input
element for reductions, 2.5 n log2 n per real FFT of length n (5 for complex), and
5 per unknown for a Thomas solve.

Counting needs eager mode (no torch.compile, no CUDA graph): compiled kernels and
graph replays are invisible to the dispatcher. The Triton Thomas kernels bypass the
dispatcher too and are accounted from their arguments. Counts are per grid point,
so one grid size per case is enough.
"""
import math
from collections import defaultdict

import torch
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_flatten

import stages
from torchannel import tridiag

ONE = {'add', 'sub', 'rsub', 'mul', 'div', 'neg', 'reciprocal', 'abs', 'maximum', 'minimum',
       'clamp', 'clamp_min', 'clamp_max', 'where', 'sqrt', 'rsqrt', 'pow', 'exp', 'log',
       'sign', 'gt', 'lt', 'ge', 'le', 'eq', 'ne', 'square', 'masked_fill', 'logical_not',
       'bitwise_not', 'logical_and', 'logical_or'}
TWO = {'addcmul', 'addcdiv', 'lerp'}
REDUCE = {'sum', 'mean', 'amax', 'amin', 'max', 'min', 'norm', 'linalg_vector_norm', 'any', 'all'}
NO_TRAFFIC = {'empty', 'empty_like', 'empty_strided', 'new_empty', 'new_empty_strided',
              'detach', 'alias', 'lift_fresh', 'resize_', 'set_', 'record_stream'}


def _phys_bytes(t):
    """Bytes a kernel must touch to read t: broadcast (stride-0) dims count once."""
    n = 1
    for s, st in zip(t.shape, t.stride()):
        if st != 0:
            n *= s
    return n * t.element_size()


def _key(t):
    return t.untyped_storage().data_ptr()


class _Ctx:
    def __init__(self):
        self.born, self.read, self.written = set(), {}, {}
        self.eager = 0
        self.flops = 0.0

    def read_t(self, t):
        k = _key(t)
        if k not in self.born:
            self.read[k] = max(self.read.get(k, 0), _phys_bytes(t))

    def write_t(self, t):
        k = _key(t)
        if k not in self.born:
            self.written[k] = max(self.written.get(k, 0), _phys_bytes(t))

    def close(self, result=None):
        if result is not None:
            for t in tree_flatten(result)[0]:
                if torch.is_tensor(t) and t.is_cuda and _key(t) in self.born:
                    self.written[_key(t)] = max(self.written.get(_key(t), 0), _phys_bytes(t))
        return sum(self.read.values()) + sum(self.written.values()), self.eager, self.flops


def _flops(name, args, ins, outs):
    base = name.split('::')[-1].split('.')[0].rstrip('_')
    o = next((t for t in outs if torch.is_tensor(t)), None)
    if base in ONE or base in TWO:
        ref = o if o is not None else (ins[0] if ins else None)
        if ref is None:
            return 0.0
        f = ref.numel() * (2 if base in TWO else 1)
        return f * (4 if ref.is_complex() and base in ('mul', 'div') else 1)
    if base in REDUCE and ins:
        return float(ins[0].numel())
    if base in ('_fft_r2c', '_fft_c2r', '_fft_c2c') and ins:
        x = o if base == '_fft_c2r' else ins[0]          # the real side of a real FFT
        dims = args[1] if len(args) > 1 else range(x.dim())
        length = math.prod(x.shape[d] for d in dims)
        return (5.0 if base == '_fft_c2c' else 2.5) * x.numel() * math.log2(max(2, length))
    if base in ('mm', 'bmm', 'matmul', 'addmm') and len(ins) >= 2:
        a, b = ins[-2], ins[-1]
        return 2.0 * a.numel() * b.shape[-1]
    return 0.0


class Counter(TorchDispatchMode):
    def __init__(self):
        super().__init__()
        self.ctx = _Ctx()

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        out = func(*args, **kwargs)
        name = func.name()
        base = name.split('::')[-1].split('.')[0]
        ins = [t for t in tree_flatten((args, kwargs))[0] if torch.is_tensor(t) and t.is_cuda]
        outs = [t for t in tree_flatten(out)[0] if torch.is_tensor(t) and t.is_cuda]
        if base in NO_TRAFFIC or (not ins and not outs):
            return out
        in_keys = {_key(t) for t in ins}
        # mutated arguments from the schema (in-place ops, out=)
        mutated = []
        for i, a in enumerate(func._schema.arguments):
            if a.alias_info is not None and a.alias_info.is_write:
                v = args[i] if i < len(args) else kwargs.get(a.name)
                if torch.is_tensor(v) and v.is_cuda:
                    mutated.append(v)
        new = [t for t in outs if _key(t) not in in_keys]
        if not new and not mutated:                      # a view: no data moves
            return out
        c = self.ctx
        writes_only = base in ('copy_', 'fill_', 'zero_', 'zeros_like', 'ones_like', 'full_like')
        mut_keys = {_key(t) for t in mutated}
        for t in ins:
            if _key(t) in mut_keys and writes_only:
                continue
            c.read_t(t)
            c.eager += _phys_bytes(t)
        for t in mutated:
            c.write_t(t)
            c.eager += _phys_bytes(t)
        for t in new:
            c.born.add(_key(t))
            c.eager += _phys_bytes(t)
        c.flops += _flops(name, args, ins, outs)
        return out


def count(sim, dt, steps=3, warm=1):
    """Per-stage {'compulsory', 'eager', 'flops'} per step (bytes, flops)."""
    for _ in range(warm):
        stages.step(sim, dt)
    torch.cuda.synchronize()
    mode = Counter()
    totals = defaultdict(lambda: {'compulsory': 0.0, 'eager': 0.0, 'flops': 0.0})
    other = [None]

    def add(label, triple):
        comp, eag, fl = triple
        totals[label]['compulsory'] += comp / steps
        totals[label]['eager'] += eag / steps
        totals[label]['flops'] += fl / steps

    def enter(label):
        other[0] = mode.ctx
        mode.ctx = _Ctx()

    def leave(label, result):
        add(label, mode.ctx.close(result))
        mode.ctx = other[0]

    original_launch = tridiag._launch

    def launch(kernel, grid, *a, **k):
        ok = original_launch(kernel, grid, *a, **k)
        c = mode.ctx
        if kernel is getattr(tridiag, '_solve_kernel', None):
            d3, o3, fa, fu, fip = a[:5]
            for t in (d3, fa, fu, fip):
                c.read_t(t)
            c.write_t(o3)
            c.eager += sum(_phys_bytes(t) for t in (d3, fa, fu, fip)) + 3 * _phys_bytes(o3)
            c.flops += 5.0 * d3.numel()
        elif kernel is getattr(tridiag, '_factor_kernel', None):
            for t in a[:3]:
                c.read_t(t)
            for t in a[3:5]:
                c.born.add(_key(t))
            c.eager += sum(_phys_bytes(t) for t in a[:5])
            c.flops += 5.0 * a[1].numel()
        return ok

    remove = stages.install(sim, enter, leave)
    tridiag._launch = launch
    try:
        with mode:
            for _ in range(steps):
                mode.ctx = _Ctx()
                stages.step(sim, dt)
                add('everything else', mode.ctx.close())
    finally:
        tridiag._launch = original_launch
        remove()
    return dict(totals)
