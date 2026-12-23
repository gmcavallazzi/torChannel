# GB10 size-scaling benchmark

Measures the cost of a TorChannel time step against grid size on one GPU, how
long simulations take, and how well the GPU is used; then writes a self-contained
report (`report/report.md` + figures) from the raw data.

| file | what it does |
|---|---|
| `common.py` | the three cases (Channel DNS, Channel LES, Urban LES), solver construction, metadata |
| `ceilings.py` | what the machine can do, measured: bandwidth, fp32/fp64 FMA rate, launch and sync overheads |
| `telemetry.py` | SM clock, power, temperature every 100 ms through the whole job |
| `scaling.py` | the test matrix, one process per configuration, shuffled, resumable |
| `stages.py` | GPU time of every part of a step |
| `traffic.py` | compulsory and eager bytes, and flops, of every part of a step |
| `report.py` | figures, CSV tables, `report.md` |
| `cans/` | the Channel DNS case in CaNS on the same GPU (same grid, grid stretching, dt, fp64); run separately |

## Running

```bash
# with nothing else on the GPU
export PYTORCH_JIT=0 CC=gcc CXX=g++
python scripts/bench/telemetry.py start <data dir>
python scripts/bench/ceilings.py <data dir>
python scripts/bench/scaling.py run <data dir>    # resumes where it stopped
python scripts/bench/telemetry.py stop <data dir>
python scripts/bench/report.py <data dir>         # figures use LaTeX

python scripts/bench/scaling.py plan              # the matrix
python scripts/bench/scaling.py run <data dir> --quick --sizes 32    # smoke test
```

The matrix: 3 cases x {fp64, mixed, fp32} x N^3 for N = 32 ... 768 with
torch.compile and the CUDA-graphed pressure solve (fp64 up to 640); the speed
layers (eager, torch.compile, + CUDA graph) at 64^3, 128^3 and 256^3 in mixed
precision; fp64 eager at 64^3 and 128^3 as the reference of the correctness
check; stage times at 64^3, 128^3, 256^3; the periodic tasks of the real loop
at 128^3; byte/flop counts at 128^3 in eager mode. Grids above 384^3 run last, in
increasing size, and only when the memory measured on smaller grids says they
fit under `BENCH_MEM_LIMIT_GB` (default 80 of the 121 GB): the GB10's memory is shared with
the CPU, and overshooting it can take the node down.

## CaNS

```bash
BENCH_DIR=<data dir> PYTHON=<python> bash scripts/bench/cans/run_cans_scaling.sh
python scripts/bench/report.py <data dir>     # adds the comparison section
```

Same closed channel, same N^3 grid (CaNS `gtype=1, gr=4.8` is TorChannel's
symmetric grid with gamma 2.4, point for point), same fixed time step (taken from
TorChannel's results), fp64, implicit wall-normal diffusion, all I/O off. CaNS
uses RK3 (three pressure solves per step), TorChannel AB2 (one): compare cost per
unit of simulated time as well as per step.
