"""torchannel.parallel: the slabs' three operations, over each transport.

On the CPU the processes are threads of this one, with queues between them: a second
transport next to NCCL, which is what shows that `Slabs` does not depend on how the
data moves. The NCCL test starts one process on each of two GPUs.
"""
import os
import queue
import socket
import subprocess
import sys
import threading

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

torch.set_default_dtype(torch.float64)

import parallel_checks as checks
from torchannel.parallel import Serial, Slabs, split


class Threads:
    """The transport of one of `size` threads that stand for processes."""

    def __init__(self, rank, size, mail, table, gate):
        self.rank, self.size = rank, size
        self._mail, self._table, self._gate = mail, table, gate

    def exchange(self, sends, recvs):
        for to, t in sends:
            assert t.is_contiguous() and not t.is_complex()
            self._mail[self.rank, to].put(t.clone())
        for source, t in recvs:
            assert t.is_contiguous() and not t.is_complex()
            t.copy_(self._mail[source, self.rank].get(timeout=30))

    def reduce(self, x, op='sum'):
        self._table[self.rank] = x.clone()
        self._gate.wait(timeout=30)                 # everybody has written
        stack = torch.stack(self._table)
        result = stack.sum(0) if op == 'sum' else stack.max(0).values
        self._gate.wait(timeout=30)                 # everybody has read
        return x.copy_(result)


def together(size, work):
    """work(transport) in `size` threads at once; the first failure is raised."""
    mail = {(a, b): queue.Queue() for a in range(size) for b in range(size)}
    table, gate, failures = [None] * size, threading.Barrier(size), []

    def run(rank):
        try:
            work(Threads(rank, size, mail, table, gate))
        except BaseException as e:                  # noqa: BLE001 - reported below
            failures.append(e)
            gate.abort()

    threads = [threading.Thread(target=run, args=(r,)) for r in range(size)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    real = [e for e in failures if not isinstance(e, threading.BrokenBarrierError)]
    if real or failures:
        raise (real or failures)[0]


def test_split_covers_the_range_in_order():
    for n, parts in ((11, 4), (8, 2), (3, 3), (5, 1)):
        pieces = split(n, parts)
        assert [i for s in pieces for i in range(s.start, s.stop)] == list(range(n))
        sizes = [s.stop - s.start for s in pieces]
        assert max(sizes) - min(sizes) <= 1 and sizes == sorted(sizes, reverse=True)


def test_one_process_fills_its_own_ghosts():
    checks.check_all(Serial(), torch.device("cpu"))


@pytest.mark.parametrize("size", [2, 3, 4])
def test_processes_as_threads(size):
    together(size, lambda transport: checks.check_all(transport, torch.device("cpu")))


def test_a_failing_check_is_seen():
    """The harness must not swallow what one of the threads finds."""
    def work(transport):
        checks.check_reduce(transport, torch.device("cpu"))
        assert transport.rank != 1, "found by rank 1"
    with pytest.raises(AssertionError, match="found by rank 1"):
        together(3, work)


def test_only_x_or_y_can_be_cut():
    with pytest.raises(ValueError, match="never z"):
        Slabs(Serial(), 2)


@pytest.mark.gpu
@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="needs two GPUs")
def test_two_gpus_over_nccl():
    with socket.socket() as s:                      # a free port to meet at
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    worker = os.path.join(os.path.dirname(os.path.abspath(__file__)), "parallel_worker.py")
    processes = []
    for rank in range(2):
        env = dict(os.environ, TORCHANNEL_RANK=str(rank), TORCHANNEL_PROCESSES="2",
                   TORCHANNEL_RENDEZVOUS=f"tcp://127.0.0.1:{port}", CUDA_VISIBLE_DEVICES=str(rank))
        processes.append(subprocess.Popen([sys.executable, worker], env=env, text=True,
                                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT))
    for rank, p in enumerate(processes):
        out, _ = p.communicate(timeout=300)
        assert p.returncode == 0 and f"rank {rank} of 2: ok" in out, out[-2000:]
