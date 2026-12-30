"""Several GPUs, one process each: the domain cut into slabs of z-pencils.

The domain is cut along ONE horizontal axis, x (slabs in y-z) or y (slabs in x-z),
and every process holds one slab on its own GPU. z is never cut, so all the
wall-normal solves stay as they are. What is left to do across processes:

    halo           the ghost layers at the two cut faces of a slab, from the
                   neighbours' interior layers: the periodic ghost fill
    redistribute   the same array on slabs cut along the other axis, which is what
                   a Fourier transform along the cut axis needs
    total, largest a sum or a maximum over all processes

`Slabs` does these three, the same for every way of moving the data. How the data
moves is a transport, an object with

    rank, size
    exchange(sends, recvs)   sends, recvs: lists of (process, contiguous real tensor).
                             All of them at once; between the same two processes they
                             pair in list order.
    reduce(x, op)            in place over all processes, op 'sum' or 'max'

`Serial` is the transport of a single process and `NCCL` the one over
torch.distributed. Another one (MPI through mpi4py, say) is a class with these two
methods and nothing else to change.
"""
import os

import torch


def split(n, parts):
    """range(n) in `parts` consecutive pieces, as equal as possible (the first ones
    one longer), as slices."""
    q, r = divmod(n, parts)
    edges = [p * q + min(p, r) for p in range(parts + 1)]
    return [slice(edges[p], edges[p + 1]) for p in range(parts)]


class Serial:
    """One process: nothing to move."""
    rank, size = 0, 1

    def exchange(self, sends, recvs):
        assert not sends and not recvs, "a single process has nobody to exchange with"

    def reduce(self, x, op='sum'):
        return x


class NCCL:
    """torch.distributed on NCCL, which comes with PyTorch. The processes meet at
    `rendezvous`, a tcp://host:port that the process of rank 0 opens."""

    def __init__(self, rank, size, rendezvous='tcp://127.0.0.1:29517'):
        import torch.distributed as dist
        self._dist = dist
        dist.init_process_group('nccl', init_method=rendezvous, rank=rank, world_size=size)
        self.rank, self.size = rank, size
        self._ops = {'sum': dist.ReduceOp.SUM, 'max': dist.ReduceOp.MAX}

    def exchange(self, sends, recvs):
        dist = self._dist
        ops = ([dist.P2POp(dist.isend, t, p) for p, t in sends]
               + [dist.P2POp(dist.irecv, t, p) for p, t in recvs])
        if ops:
            for work in dist.batch_isend_irecv(ops):
                work.wait()

    def reduce(self, x, op='sum'):
        self._dist.all_reduce(x, op=self._ops[op])
        return x

    def close(self):
        self._dist.destroy_process_group()


def _real(t):
    return torch.view_as_real(t) if t.is_complex() else t


class Slabs:
    """The slab of this process and its three operations. axis: the horizontal axis
    that is cut, 0 (x) or 1 (y); arrays are (x, y, z)."""

    def __init__(self, transport, axis):
        if axis not in (0, 1):
            raise ValueError("the domain is cut along x (axis 0) or y (axis 1), never z")
        self.transport, self.axis = transport, axis
        self.rank, self.size = transport.rank, transport.size
        self.lower, self.upper = (self.rank - 1) % self.size, (self.rank + 1) % self.size
        self._buffers = {}

    def part(self, n):
        """This process's piece of n points along an axis."""
        return split(n, self.size)[self.rank]

    def of_field(self, f, n):
        """This process's slab of f, a field over the whole domain with n points
        along the cut axis and a ghost layer at each end: its points and the two
        layers next to them, as they are in f."""
        if self.size == 1:
            return f
        mine = self.part(n)
        return f.narrow(self.axis, mine.start, mine.stop - mine.start + 2).contiguous()

    def of_cells(self, x, n, pad=0):
        """This process's slab of x, an array over the cells of the whole domain (n
        along the cut axis, no ghosts), with `pad` more cells at each end taken
        periodically. With one process too: the pad is then the periodic image."""
        mine = self.part(n)
        if self.size == 1 and pad == 0:
            return x
        index = torch.arange(mine.start - pad, mine.stop + pad, device=x.device) % n
        return x.index_select(self.axis, index)

    def over_all(self, x, op='sum'):
        """The sum or the maximum over all processes of a number each of them has:
        a 0-D tensor gives a 0-D tensor, a Python number a float."""
        if self.size == 1:
            return x
        if torch.is_tensor(x):
            return self.transport.reduce(x.detach().to(torch.float64).reshape(1).clone(), op)[0].to(x.dtype)
        device = 'cuda' if isinstance(self.transport, NCCL) else 'cpu'
        return float(self.transport.reduce(torch.full((1,), float(x), dtype=torch.float64, device=device), op)[0])

    def halo(self, *fields, width=1):
        """Fill the `width` ghost layers at both ends of the cut axis of each field
        with the neighbours' interior layers next to them, periodically. The fields
        may differ in shape but not in dtype; they travel in one message per side."""
        a, w = self.axis, width
        layers = lambda start: [f.narrow(a, start if start >= 0 else f.shape[a] + start, w)
                                for f in fields]
        first, last = layers(w), layers(-2 * w)             # interior, to the neighbours
        below, above = layers(0), layers(-w)                # ghosts
        if self.size == 1:
            for b, t, f, l in zip(below, above, first, last):
                b.copy_(l)
                t.copy_(f)
            return
        key = (w,) + tuple((tuple(f.shape), f.dtype, f.device) for f in fields)
        if key not in self._buffers:
            n = sum(t.numel() for t in first)
            self._buffers[key] = [torch.empty(n, dtype=fields[0].dtype, device=fields[0].device)
                                  for _ in range(4)]
        to_lower, to_upper, from_lower, from_upper = self._buffers[key]
        for buffer, pieces in ((to_lower, first), (to_upper, last)):
            at = 0
            for t in pieces:
                buffer[at:at + t.numel()].view(t.shape).copy_(t)
                at += t.numel()
        # what goes down arrives from above: with two processes both messages are for
        # the same one, and this order pairs them
        self.transport.exchange([(self.lower, to_lower), (self.upper, to_upper)],
                                [(self.upper, from_upper), (self.lower, from_lower)])
        for buffer, pieces in ((from_lower, below), (from_upper, above)):
            at = 0
            for t in pieces:
                t.copy_(buffer[at:at + t.numel()].view(t.shape))
                at += t.numel()

    def beyond(self, f, out):
        """The neighbours' layers that lie one further than the ghosts of f, for the
        stencils that reach two cells: into `out`, shaped like f with two layers along
        the cut axis, what is below this slab and then what is above it. With one
        process those are its own layers, periodically."""
        a, n = self.axis, f.shape[self.axis]
        second, before_last = f.narrow(a, 2, 1), f.narrow(a, n - 3, 1)
        below, above = out.narrow(a, 0, 1), out.narrow(a, 1, 1)
        if self.size == 1:
            below.copy_(before_last)
            above.copy_(second)
            return out
        key = ('beyond', tuple(f.shape), f.dtype, f.device)
        if key not in self._buffers:
            self._buffers[key] = [torch.empty(second.numel(), dtype=f.dtype, device=f.device)
                                  for _ in range(4)]
        to_lower, to_upper, from_lower, from_upper = self._buffers[key]
        to_lower.view(second.shape).copy_(second)
        to_upper.view(second.shape).copy_(before_last)
        self.transport.exchange([(self.lower, to_lower), (self.upper, to_upper)],
                                [(self.upper, from_upper), (self.lower, from_lower)])
        below.copy_(from_lower.view(second.shape))
        above.copy_(from_upper.view(second.shape))
        return out

    def redistribute(self, x, held, n, z_first=False):
        """x, held in pieces along the axis `held` (of n points in all) and whole
        along the other horizontal axis, as an array whole along `held` and in
        pieces along the other (x itself with one process). Real or complex; its
        inverse is the same call with the two axes exchanged. held is 0 (x) or 1
        (y) also for an array laid out (z, x, y), which z_first says."""
        if self.size == 1:
            return x
        other, me = 1 - held + z_first, self.rank
        held = held + z_first
        theirs, mine = split(x.shape[other], self.size), split(n, self.size)
        if x.shape[held] != mine[me].stop - mine[me].start:
            raise ValueError(f"{x.shape[held]} points along axis {held}: this process holds "
                             f"{mine[me].stop - mine[me].start} of {n}")
        shape = list(x.shape)
        shape[held], shape[other] = n, theirs[me].stop - theirs[me].start
        out = x.new_empty(shape)
        piece_of = lambda t, axis, s: t.narrow(axis, s.start, s.stop - s.start)
        sends, recvs, copies = [], [], []
        for q in range(self.size):
            going, coming = piece_of(x, other, theirs[q]), piece_of(out, held, mine[q])
            if q == me:
                coming.copy_(going)
                continue
            if going.numel():
                sends.append((q, _real(going.contiguous())))
            if coming.numel() and coming.is_contiguous():
                recvs.append((q, _real(coming)))
            elif coming.numel():
                buffer = torch.empty_like(coming)
                recvs.append((q, _real(buffer)))
                copies.append((coming, buffer))
        self.transport.exchange(sends, recvs)
        for coming, buffer in copies:
            coming.copy_(buffer)
        return out

    def total(self, x):
        """x summed over all processes, in place."""
        return self.transport.reduce(x, 'sum')

    def largest(self, x):
        """The largest x over all processes, in place."""
        return self.transport.reduce(x, 'max')


def fill_periodic(slabs, *fields):
    """The ghost planes of x and y of each field: the periodic images, and along the
    cut axis the neighbours' planes when `slabs` is on several processes. The fields
    of one call must have the same dtype."""
    cut = None if slabs is None or slabs.size == 1 else slabs.axis
    if cut is not None:
        slabs.halo(*fields)
    for f in fields:        # the uncut axis last and over whole planes: that fills the corners
        if cut != 0:
            f[0] = f[-2]
            f[-1] = f[1]
        if cut != 1:
            f[:, 0] = f[:, -2]
            f[:, -1] = f[:, 1]


def from_environment(rendezvous=None):
    """The transport of this process: NCCL if a launcher gave it a rank and a number
    of processes (TORCHANNEL_RANK and TORCHANNEL_PROCESSES, or those of Slurm or
    Open MPI), Serial otherwise."""
    for rank, size in (('TORCHANNEL_RANK', 'TORCHANNEL_PROCESSES'),
                       ('SLURM_PROCID', 'SLURM_NTASKS'),
                       ('OMPI_COMM_WORLD_RANK', 'OMPI_COMM_WORLD_SIZE')):
        if rank in os.environ and size in os.environ and int(os.environ[size]) > 1:
            return NCCL(int(os.environ[rank]), int(os.environ[size]),
                        rendezvous or os.environ.get('TORCHANNEL_RENDEZVOUS',
                                                     'tcp://127.0.0.1:29517'))
    return Serial()
