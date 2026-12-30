"""What every transport of torchannel.parallel must get right. Each check is run by
all the processes at once, each with its own transport; they build the same global
array from a seed, keep their slab of it, and compare with the global one."""
import torch

from torchannel.parallel import Slabs, split


def whole(shape, seed, dtype, device):
    g = torch.Generator().manual_seed(seed)
    if dtype.is_complex:
        x = torch.complex(torch.randn(shape, generator=g, dtype=torch.float64),
                          torch.randn(shape, generator=g, dtype=torch.float64))
    else:
        x = torch.randn(shape, generator=g, dtype=torch.float64)
    return x.to(dtype=dtype, device=device)


def check_halo(transport, axis, device, dtype=torch.float64):
    """Ghost layers equal the periodic neighbours, for two fields of different shape
    in one call, one and two layers deep."""
    slabs = Slabs(transport, axis)
    for width in (1, 2):
        fields, expected = [], []
        for seed, shape in ((1, (11, 9, 5)), (2, (11, 9, 6))):
            g = whole(shape, seed, dtype, device)
            n, mine = shape[axis], slabs.part(shape[axis])
            with_ghosts = torch.arange(mine.start - width, mine.stop + width, device=device) % n
            expected.append(g.index_select(axis, with_ghosts))
            local = torch.full_like(expected[-1], float('nan'))
            local.narrow(axis, width, mine.stop - mine.start).copy_(
                g.narrow(axis, mine.start, mine.stop - mine.start))
            fields.append(local)
        slabs.halo(*fields, width=width)
        slabs.halo(*fields, width=width)                    # the buffers are reused
        for f, e in zip(fields, expected):
            assert torch.equal(f, e), f"halo, axis {axis}, width {width}, rank {slabs.rank}"


def check_redistribute(transport, axis, device):
    """There and back, real and complex, sizes that do not divide evenly."""
    slabs, other = Slabs(transport, axis), 1 - axis
    for dtype in (torch.float32, torch.complex128):
        shape = (11, 7, 4)
        g = whole(shape, 3, dtype, device)
        mine, theirs = slabs.part(shape[axis]), slabs.part(shape[other])
        local = g.narrow(axis, mine.start, mine.stop - mine.start).clone()
        moved = slabs.redistribute(local, axis, shape[axis])
        assert torch.equal(moved, g.narrow(other, theirs.start, theirs.stop - theirs.start)), \
            f"redistribute, axis {axis}, rank {slabs.rank}"
        back = slabs.redistribute(moved, other, shape[other])
        assert torch.equal(back, local), f"redistribute back, axis {axis}, rank {slabs.rank}"


def check_transform(transport, axis, device):
    """The use it is for: a Fourier transform over x and y of an array held in slabs."""
    slabs, other = Slabs(transport, axis), 1 - axis
    shape = (12, 10, 3)
    g = whole(shape, 4, torch.float64, device)
    reference = torch.fft.fft(torch.fft.rfft(g, dim=other), dim=axis)
    mine = slabs.part(shape[axis])
    local = g.narrow(axis, mine.start, mine.stop - mine.start)
    modes = torch.fft.fft(slabs.redistribute(torch.fft.rfft(local, dim=other), axis, shape[axis]),
                          dim=axis)
    theirs = slabs.part(reference.shape[other])
    expected = reference.narrow(other, theirs.start, theirs.stop - theirs.start)
    assert (modes - expected).abs().max() < 1e-12 * expected.abs().max()
    back = torch.fft.irfft(slabs.redistribute(torch.fft.ifft(modes, dim=axis), other,
                                              reference.shape[other]), n=shape[other], dim=other)
    assert (back - local).abs().max() < 1e-12


def check_reduce(transport, device):
    slabs = Slabs(transport, 0)
    n = slabs.size
    x = torch.tensor([slabs.rank + 1.0, 1.0], dtype=torch.float64, device=device)
    assert slabs.total(x.clone()).tolist() == [n * (n + 1) / 2, n]
    assert slabs.largest(x.clone()).tolist() == [n, 1.0]


def check_all(transport, device):
    for axis in (0, 1):
        check_halo(transport, axis, device)
        check_halo(transport, axis, device, torch.float32)
        check_redistribute(transport, axis, device)
        check_transform(transport, axis, device)
    check_reduce(transport, device)
    assert sum(s.stop - s.start for s in split(11, transport.size)) == 11
