"""A CaNS run folder for the Channel DNS case of the scaling benchmark.

    python scripts/bench/cans/make_case.py N OUT_DIR --dt DT [--steps 220]
    python scripts/bench/cans/make_case.py N OUT_DIR --results BENCH_DIR   # dt from TorChannel

Same problem as TorChannel's 'channel-dns': closed channel 2 pi x pi x 2, walls at
z = 0 and 2, bulk velocity held at 1 (constant flow rate), Re_b = 6881.75, N^3 cells,
grid clustered at both walls. CaNS's two-sided clustering
    z = 0.5 (1 + tanh((z0 - 1/2) a) / tanh(a / 2))
is TorChannel's 'symmetric' grid with gamma = a / 2, so gr = 2 * 2.4 = 4.8 gives the
SAME grid. The time step is fixed (dt_f) to the one TorChannel used for that grid
(its CFL-0.4 step), so both codes advance the same physical time per step.
Wall-normal diffusion implicit (is_impdiff_1d), as in TorChannel. All output and
checks are pushed past the end of the run: only the stepping is timed.
"""
import argparse
import json
import math
import os

TEMPLATE = """&dns
ng(1:3) = {n}, {n}, {n}
l(1:3) = {lx!r}, {ly!r}, 2.
gtype = 1, gr = 4.8
cfl = 0.4, dtmax = 1.e5, dt_f = {dt!r}
visci = 6881.75
inivel = 'poi'
is_wallturb = T
nstep = {steps}, time_max = 1.e9, tw_max = 1.e9
stop_type(1:3) = T, F, F
restart = F, is_overwrite_save = T, nsaves_max = 0
icheck = 100000000, iout0d = 100000000, iout1d = 100000000, iout2d = 100000000, iout3d = 100000000, isave = 100000000
cbcvel(0:1,1:3,1) = 'P','P',  'P','P',  'D','D'
cbcvel(0:1,1:3,2) = 'P','P',  'P','P',  'D','D'
cbcvel(0:1,1:3,3) = 'P','P',  'P','P',  'D','D'
cbcpre(0:1,1:3)   = 'P','P',  'P','P',  'N','N'
bcvel(0:1,1:3,1) =  0.,0.,   0.,0.,   0.,0.
bcvel(0:1,1:3,2) =  0.,0.,   0.,0.,   0.,0.
bcvel(0:1,1:3,3) =  0.,0.,   0.,0.,   0.,0.
bcpre(0:1,1:3)   =  0.,0.,   0.,0.,   0.,0.
bforce(1:3) = 0., 0., 0.
is_forced(1:3) = T, F, F
velf(1:3) = 1., 0., 0.
dims(1:2) = 1, 1, ipencil_axis = 1
/

&cudecomp
cudecomp_t_comm_backend = 0, cudecomp_is_t_enable_nccl = T, cudecomp_is_t_enable_nvshmem = T
cudecomp_h_comm_backend = 0, cudecomp_is_h_enable_nccl = T, cudecomp_is_h_enable_nvshmem = T
/

&numerics
is_impdiff = T, is_impdiff_1d = T
{poisson_option} = F
/

&other_options
is_debug = F, is_timing = T
/

&io
io_backend = 'mpiio'
/
"""


def dt_from_results(bench_dir, n):
    """The time step TorChannel used for channel-dns at n^3 (fp64, production layer)."""
    rows = [json.loads(l) for l in open(os.path.join(bench_dir, 'results.jsonl')) if l.strip()]
    for r in rows:
        if (r.get('mode') == 'time' and r.get('case') == 'channel-dns' and r.get('n') == n
                and r.get('precision') == 'float64' and r.get('status') == 'ok'
                and r.get('layer') == 'compile+graph'):
            return r['dt']                  # the fixed step TorChannel's timing used
    raise SystemExit(f'no channel-dns fp64 row for {n}^3 in {bench_dir}/results.jsonl')


def poisson_option(cans):
    """The switch of the distributed tridiagonal solve, renamed in newer versions of CaNS."""
    try:
        with open(os.path.join(cans, 'src', 'param.f90')) as f:
            old = 'is_poisson_pcr_tdma' in f.read()
    except OSError:
        old = False
    return 'is_poisson_pcr_tdma' if old else 'is_poisson_dtdma'


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('n', type=int)
    ap.add_argument('out')
    ap.add_argument('--dt', type=float)
    ap.add_argument('--results', help='benchmark folder: take dt from TorChannel')
    ap.add_argument('--steps', type=int, default=220)
    ap.add_argument('--cans', default=os.path.expanduser('~/CaNS'), help='CaNS source tree (run/cans)')
    a = ap.parse_args()
    dt = a.dt if a.dt else dt_from_results(a.results, a.n)
    os.makedirs(os.path.join(a.out, 'data'), exist_ok=True)
    with open(os.path.join(a.out, 'input.nml'), 'w') as f:
        f.write(TEMPLATE.format(n=a.n, lx=2 * math.pi, ly=math.pi, dt=dt, steps=a.steps,
                                poisson_option=poisson_option(a.cans)))
    exe = os.path.join(a.out, 'cans')
    if not os.path.exists(exe):
        os.symlink(os.path.join(a.cans, 'run', 'cans'), exe)
    with open(os.path.join(a.out, 'case.json'), 'w') as f:
        json.dump({'n': a.n, 'dt': dt, 'steps': a.steps, 'cans': a.cans}, f)
    print(f'{a.out}: {a.n}^3, dt = {dt}, {a.steps} steps')


if __name__ == '__main__':
    main()
