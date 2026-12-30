"""One process of the NCCL test: python parallel_worker.py, with TORCHANNEL_RANK,
TORCHANNEL_PROCESSES, TORCHANNEL_RENDEZVOUS and its own CUDA_VISIBLE_DEVICES."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch

torch.set_default_dtype(torch.float64)

from parallel_checks import check_all
from torchannel.parallel import NCCL, from_environment

transport = from_environment()
assert isinstance(transport, NCCL), "launched without a rank and a number of processes"
check_all(transport, torch.device("cuda:0"))
transport.close()
print(f"rank {transport.rank} of {transport.size}: ok")
