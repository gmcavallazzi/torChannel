"""TorchScript decorators, where PyTorch still has them.

PyTorch 2.16 removed torch.jit.script. Without it the functions run as plain Python,
as they already do with PYTORCH_JIT=0; torch.compile is the speed layer either way.
"""
import torch

script = getattr(torch.jit, 'script', lambda fn: fn)
ignore = getattr(torch.jit, 'ignore', lambda fn: fn)
