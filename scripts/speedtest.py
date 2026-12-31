#!/usr/bin/env python
"""How long a time step takes on this machine's GPU.

    pip install -e .
    python scripts/speedtest.py                 # shows what fits in the GPU memory, and asks
    python scripts/speedtest.py re180 cubes     # runs these
    python scripts/speedtest.py re180 --scheme AB2 RK3 --stages

Downloads the developed fields it starts from (scripts/fetch_seeds.py), sets the speed
options, and times steps of the real solver, without output or statistics. Prints a table
and adds the results to speedtest.jsonl, one line per run, to compare GPUs.

--stages adds the time of each part of a step, --kernels the most expensive GPU kernels
(torch.profiler). Choose the GPU with CUDA_VISIBLE_DEVICES, and leave it free of other work.
"""
import argparse
import contextlib
import gc
import io
import json
import os
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
import urllib.error
from concurrent.futures import ThreadPoolExecutor

# Read when torch and torchannel are imported.
for key, value in (("PYTORCH_JIT", "0"), ("TORCHANNEL_COMPILE", "1"),
                   ("TORCHANNEL_POISSON_CUDAGRAPH", "1")):
    os.environ.setdefault(key, value)
if shutil.which("gcc") and not os.environ.get("CC", "").endswith("gcc"):
    os.environ["CC"] = "gcc"                  # Triton needs a C compiler; nvc does not work

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "scripts")]

import torch
import yaml

torch.set_default_dtype(torch.float64)

import fetch_seeds
import torchannel.solver as S

PI = 3.141592653589793
# case: (what it is, grid, seed, configuration, changes to it,
#        GPU memory in GB that float64 and mixed need, loading included)
CASES = {
    "re180": ("closed channel, DNS", (192, 192, 256), "re180", "re180_closed/config.yaml", {},
              (1.8, 1.1)),
    "cubes": ("urban cubes, LES", (256, 256, 256), "cubes", "urban_cubes/config_h64.yaml", {},
              (5.9, 3.4)),
    "canopy": ("rigid canopy, LES", (576, 432, 230), "canopy", "canopy_monti/config_paper.yaml", {},
               (23.3, 23.1)),
    "re912": ("closed channel, DNS", (768, 640, 320), "re912", "re180_closed/config.yaml",
              {"grid": {"nx": 768, "ny": 640, "nz": 320},
               "domain": {"Lx": 2 * PI, "Ly": PI, "gamma": 2.6},
               "flow": {"Re": 18000.0, "Re_tau": 912.0}},
              (28.4, 17.1)),
}
MARGIN_GB = 1.0                                # CUDA context, FFT work areas, fragmentation
S.save_flow_fields = lambda *args, **kwargs: None      # no copy of the start field on disk


def fits(case, precision, free):
    need = CASES[case][5][0 if precision == "float64" else 1]
    return need + MARGIN_GB <= free


def choose(precisions, free):
    """Ask which cases to run; without a terminal, all that fit."""
    names = list(CASES)
    print(f"\n      {'case':8s}{'flow':21s}{'grid':17s}"
          + "".join(f"{p:>16s}" for p in precisions) + f"{'download':>12s}")
    for i, name in enumerate(names, 1):
        what, grid, seed, _, _, need = CASES[name]
        file, mb = fetch_seeds.SEEDS[seed][:2]
        there = os.path.exists(os.path.join(ROOT, "seeds", file))
        cells = "".join(f"{need[0 if p == 'float64' else 1]:6.1f} GB "
                        f"{'fits' if fits(name, p, free) else 'no':>6s}" for p in precisions)
        print(f"  {i}   {name:8s}{what:21s}{' x '.join(map(str, grid)):17s}{cells}"
              f"{'-' if there else f'{mb / 1000:.1f} GB':>12s}")
    good = [n for n in names if any(fits(n, p, free) for p in precisions)]
    if not good:
        sys.exit("\nNo case fits in the free GPU memory")
    print(f"\nRecommended, everything that fits: {' '.join(good)}")
    if not sys.stdin.isatty():
        return good
    while True:
        answer = input("Cases to run, by number or name (Enter: recommended, q: quit): ")
        words = answer.replace(",", " ").split()
        if words in (["q"], ["quit"]):
            sys.exit()
        chosen = [names[int(w) - 1] if w.isdigit() and 0 < int(w) <= len(names) else w
                  for w in words] or good
        unknown = [c for c in chosen if c not in CASES]
        if not unknown:
            return list(dict.fromkeys(chosen))
        print(f"  not a case: {' '.join(unknown)}")


def nvidia_smi(query, what="gpu"):
    """Values of an nvidia-smi query for the GPU in use, or None."""
    try:
        uuid = str(torch.cuda.get_device_properties(0).uuid)
        out = subprocess.run(["nvidia-smi", "-i", uuid if uuid.startswith("GPU-") else "GPU-" + uuid,
                              f"--query-{what}={query}", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=20, check=True).stdout
        return [x.strip() for x in out.replace("\n", ",").split(",") if x.strip()]
    except (AttributeError, OSError, subprocess.SubprocessError):
        return None


def bandwidth():
    """GPU memory bandwidth in GB/s: a = b + s c on arrays far larger than any cache."""
    n = 1 << 26
    a, b, c = (torch.ones(n, dtype=torch.float32, device="cuda") for _ in range(3))
    best = 1e9
    for _ in range(5):
        torch.cuda.synchronize()
        t = time.perf_counter()
        for _ in range(10):
            torch.add(b, c, alpha=2.0, out=a)
        torch.cuda.synchronize()
        best = min(best, time.perf_counter() - t)
    return 10 * 3 * 4 * n / best / 1e9


def build(case, precision, scheme):
    _, _, seed, config, changes, _ = CASES[case]
    with open(os.path.join(ROOT, "examples", config)) as f:
        c = yaml.safe_load(f)
    for section, values in changes.items():
        c[section].update(values)
    c["initialization"] = {"type": "interpolate",
                           "field_file": os.path.join(ROOT, "seeds", fetch_seeds.SEEDS[seed][0])}
    c["time"]["scheme"] = scheme
    c["compute"] = {"device": "cuda", "precision": precision}
    c["statistics"] = {"n_stats": 0}
    with tempfile.TemporaryDirectory(prefix="speedtest_") as folder:
        c["output"] = {"results_folder": os.path.join(folder, "results"),
                       "n_out": 10 ** 9, "n_save": 10 ** 9}
        path = os.path.join(folder, "config.yaml")
        with open(path, "w") as f:
            yaml.safe_dump(c, f)
        with contextlib.redirect_stdout(io.StringIO()):
            sim = S.ChannelFlow(path)
    sim.current_step = 1                      # 0 would run the checks of a first step
    return sim


def run_steps(sim, dt, n):
    """Seconds for n steps."""
    advance = {"AB2": sim.step_imex, "RK3": sim.step_rk3}[sim.time_scheme]
    torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(n):
        advance(dt)
    torch.cuda.synchronize()
    return time.perf_counter() - t


def clock_and_power(sim, dt, steps):
    """Clock (MHz) and power (W) read while the GPU is running steps."""
    with ThreadPoolExecutor(1) as pool:
        reading = pool.submit(nvidia_smi, "clocks.sm,power.draw")
        while not reading.done():
            run_steps(sim, dt, min(steps, 5))
    values = reading.result() or [None, None]
    return [v if v and v[0].isdigit() else None for v in values]


def stages(sim, dt, steps):
    """Milliseconds per step in each part of a step. Waiting for the GPU around each part
    makes the total slightly longer than a free step."""
    total, busy, undo = {}, [False], []

    def wrap(owner, name, label):
        original = getattr(owner, name, None)
        if original is None:
            return

        def timed(*args, **kwargs):
            if busy[0]:                       # inside another part: counted there
                return original(*args, **kwargs)
            busy[0] = True
            torch.cuda.synchronize()
            t = time.perf_counter()
            try:
                return original(*args, **kwargs)
            finally:
                torch.cuda.synchronize()
                total[label] = total.get(label, 0.0) + time.perf_counter() - t
                busy[0] = False
        setattr(owner, name, timed)
        undo.append((owner, name, original))

    for owner, names, label in (
            (S.stencils, ["momentum_rhs_imex_"], "advection, xy diffusion"),
            (sim, ["_explicit_rhs"], "advection, xy diffusion"),
            (sim.sgs, ["add_rhs"], "LES model"),
            (S, ["diffuse_z_"], "implicit z diffusion"),
            (sim, ["_diffuse_z"], "implicit z diffusion"),
            (sim.obstacles, ["explicit_diffusion"], "implicit z diffusion"),
            (sim, ["_force_canopy"], "canopy"),
            (sim, ["_solve_pressure"], "pressure solve"),
            (S.stencils, ["divergence_", "project_update_"], "divergence, projection"),
            (sim, ["_divergence", "_subtract_gradient", "_subtract_gradient_from"],
             "divergence, projection"),
            (sim, ["apply_bc_uvw", "_bulk_velocity"], "boundary conditions, flow rate")):
        for name in names:
            wrap(owner, name, label)
    try:
        run_steps(sim, dt, 2)
        total.clear()
        whole = run_steps(sim, dt, steps)
    finally:
        for owner, name, original in reversed(undo):
            setattr(owner, name, original)
    total["everything else"] = whole - sum(total.values())
    return {k: 1e3 * v / steps for k, v in sorted(total.items(), key=lambda kv: -kv[1])}


def kernels(sim, dt, steps, rows=15):
    """The most expensive GPU kernels, by torch.profiler."""
    from torch.profiler import ProfilerActivity, profile
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        run_steps(sim, dt, steps)
    found = [(e.self_device_time_total / 1e3 / steps, e.count / steps, e.key)
             for e in prof.key_averages() if getattr(e, "self_device_time_total", 0) > 0]
    if not found:
        print("    torch.profiler records nothing on this GPU")
    for ms, count, name in sorted(found, reverse=True)[:rows]:
        print(f"    {ms:9.3f} ms  {count:5.1f} x  {name[:90]}")


def measure(case, precision, scheme, args):
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    row = {"case": case, "precision": precision, "scheme": scheme}
    sim = build(case, precision, scheme)
    dt = float(sim.compute_cfl_dt())
    points = sim.nx * sim.ny * sim.nz
    first = run_steps(sim, dt, 1)             # compiles the kernels
    run_steps(sim, dt, 10)
    one = run_steps(sim, dt, 5) / 5
    row["peak_loading_gb"] = torch.cuda.max_memory_allocated() / 1e9
    gc.collect()
    torch.cuda.reset_peak_memory_stats()
    block = args.steps // 5 if args.steps else int(args.seconds / 5 / one)
    block = max(2, min(block, 400))
    times = [run_steps(sim, dt, block) / block for _ in range(3)]
    smi = clock_and_power(sim, dt, block)
    times += [run_steps(sim, dt, block) / block for _ in range(2)]
    ms = 1e3 * statistics.median(times)
    row.update(grid=[sim.nx, sim.ny, sim.nz], dt=dt, steps=5 * block, ms_per_step=ms,
               spread_percent=100 * (max(times) - min(times)) / statistics.median(times),
               ns_per_point=1e6 * ms / points, first_step_s=first,
               peak_memory_gb=torch.cuda.max_memory_allocated() / 1e9,
               fused=S.stencils.available(sim.u, sim.v, sim.w), clock_mhz=smi[0], power_w=smi[1])
    if not torch.isfinite(sim.u).all():
        raise RuntimeError("the velocity is not finite after the timed steps")
    print(f"{case:8s}{scheme:5s}{precision:9s}{sim.nx:>5d} x {sim.ny} x {sim.nz}"
          f"{ms:10.2f}{row['spread_percent']:7.1f}%{row['ns_per_point']:10.2f}"
          f"{row['peak_memory_gb']:9.2f}{smi[0] or '-':>8s}{smi[1] or '-':>8s}", flush=True)
    if args.stages:
        row["stages_ms"] = stages(sim, dt, max(5, min(block, 30)))
        whole = sum(row["stages_ms"].values())
        for name, t in row["stages_ms"].items():
            print(f"    {name:32s}{t:9.2f} ms {100 * t / whole:5.1f}%")
    if args.kernels:
        kernels(sim, dt, 5)
    return row


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cases", nargs="*", metavar="CASE", help=", ".join(CASES))
    p.add_argument("--precision", nargs="+", default=["float64", "mixed"],
                   choices=["float64", "mixed", "float32"])
    p.add_argument("--scheme", nargs="+", default=["AB2"], choices=["AB2", "RK3"],
                   help="RK3 only for the plain channels")
    p.add_argument("--steps", type=int, help="timed steps (default: as many as fit in --seconds)")
    p.add_argument("--seconds", type=float, default=15.0, help="length of each timing")
    p.add_argument("--stages", action="store_true", help="time of each part of a step")
    p.add_argument("--kernels", action="store_true", help="most expensive GPU kernels")
    p.add_argument("--out", default="speedtest.jsonl")
    args = p.parse_args()
    for c in args.cases:
        if c not in CASES:
            p.error(f"unknown case {c!r}: choose from {', '.join(CASES)}")
    if not torch.cuda.is_available():
        sys.exit("PyTorch finds no CUDA GPU")

    gpu = torch.cuda.get_device_properties(0)
    free = torch.cuda.mem_get_info()[0] / 1e9
    print(f"\n{gpu.name}: {free:.1f} GB free of {gpu.total_memory / 1e9:.1f} GB")
    others = set(nvidia_smi("pid", "compute-apps") or []) - {str(os.getpid())}
    if others:
        print(f"WARNING: {len(others)} other process(es) on this GPU, the times may be too long")
    cases = args.cases or choose(args.precision, free)
    for case in list(cases):
        if any(fits(case, q, free) for q in args.precision):
            try:
                fetch_seeds.fetch(CASES[case][2], os.path.join(ROOT, "seeds"))
            except urllib.error.URLError as e:
                print(f"{case}: skipped, its start field could not be downloaded ({e})")
                cases.remove(case)
    if not cases:
        sys.exit("Nothing to run")

    info = {"gpu": gpu.name, "gpu_uuid": str(getattr(gpu, "uuid", "")) or None,
            "memory_gb": gpu.total_memory / 1e9, "torch": torch.__version__,
            "cuda": torch.version.cuda, "driver": (nvidia_smi("driver_version") or [None])[0],
            "bandwidth_gb_s": bandwidth(), "date": time.strftime("%Y-%m-%d %H:%M")}
    print(f"\n{info['gpu']}, {info['bandwidth_gb_s']:.0f} GB/s measured, "
          f"driver {info['driver']}, torch {info['torch']}, CUDA {info['cuda']}")
    print(f"\n{'case':8s}{'':5s}{'':9s}{'grid':^17s}{'ms/step':>8s}{'spread':>8s}{'ns/point':>10s}"
          f"{'peak GB':>9s}{'MHz':>8s}{'W':>8s}")
    for case in cases:
        for scheme in args.scheme:
            if scheme == "RK3" and case in ("cubes", "canopy"):
                continue
            for precision in args.precision:
                if not fits(case, precision, free):
                    print(f"{case:8s}{scheme:5s}{precision:9s}  does not fit in the GPU memory")
                    continue
                try:
                    row = measure(case, precision, scheme, args)
                except torch.cuda.OutOfMemoryError:
                    print(f"{case:8s}{scheme:5s}{precision:9s}  ran out of GPU memory")
                    continue
                with open(args.out, "a") as f:
                    f.write(json.dumps({**info, **row}) + "\n")
                if not row["fused"]:
                    print("    slow PyTorch path: the Triton kernels did not build (is gcc there?)")
    print(f"\nAdded to {args.out}")


if __name__ == "__main__":
    main()
