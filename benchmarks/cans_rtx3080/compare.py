#!/usr/bin/env python
"""Time per RK3 step of torChannel and CaNS on the same problem.

    python benchmarks/cans_rtx3080/compare.py --cans64 ~/CaNS                    # first case
    python benchmarks/cans_rtx3080/compare.py --all --cans64 ~/CaNS --cans32 ~/CaNS_single
    python benchmarks/cans_rtx3080/compare.py re180_384x384x256 --precision mixed

--cans64 and --cans32 are CaNS folders, built for one GPU in double and in single precision
(SINGLE_PRECISION=1 in build.conf); without them only torChannel runs. mpirun and the
libraries of CaNS must be available, usually by loading the NVIDIA HPC SDK module.

For each case and precision, one program at a time: torChannel interpolates the start field
onto the grid, writes it as CaNS restart files, advances --steps steps and is timed; CaNS
starts from those files, advances the same number of steps, and is timed over them without
the first 20 and the last. The velocities of the two after --steps steps are then compared.
Adds one line per run to --out. Choose the GPU with CUDA_VISIBLE_DEVICES, and leave it free.
"""
import argparse
import json
import os
import re
import shutil
import statistics
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(HERE)), "scripts"))
import fetch_seeds

SKIP = 20                                           # first steps of CaNS, not timed


def input_nml(template, case, steps):
    """CaNS's own example input with this case's values."""
    never = 10 ** 8
    values = {
        "ng(1:3)": ", ".join(map(str, case["grid"])),
        "l(1:3)": ", ".join(map(repr, case["box"])),
        "gtype": f"1, gr = {2 * case['gamma']!r}",  # the grid of torChannel's gamma
        "cfl": f"0.95, dtmax = 1.e9, dt_f = {case['dt']!r}",
        "visci": repr(case["Re"]),
        "nstep": f"{steps}, time_max = 1.e9, tw_max = 1.e9",
        "restart": "T, is_overwrite_save = T, nsaves_max = 0",
        "icheck": f"{steps}, iout0d = {steps}, iout1d = {never}, iout2d = {never}, "
                  f"iout3d = {never}, isave = {never}",
        "dims(1:2)": "1, 1, ipencil_axis = 1",
        "is_impdiff": "T, is_impdiff_1d = T",
        "is_debug": "F, is_timing = T",
    }
    for key, value in values.items():
        template, n = re.subn(rf"(?m)^{re.escape(key)}\s*=.*$", lambda _: f"{key} = {value}", template)
        if n != 1:
            sys.exit(f"CaNS's src/input.nml has no line for {key}: a different version?")
    return template


def run_torchannel(name, precision, args, folder):
    # not the libraries and compilers of the HPC SDK, which CaNS needs
    env = {k: v for k, v in os.environ.items()
           if k not in ("LD_LIBRARY_PATH", "CC", "CXX", "FC", "CPP")}
    r = subprocess.run([sys.executable, os.path.join(HERE, "torchannel_case.py"), name, precision,
                        str(args.steps), str(args.seconds), folder],
                       env=env, capture_output=True, text=True)
    if r.returncode:
        print(f"{name} torChannel {precision} failed:\n{r.stderr[-1500:]}")
        return None
    return json.loads(r.stdout.splitlines()[-1])


def run_cans(name, precision, case, args, folder):
    cans = os.path.abspath(os.path.expanduser({"float64": args.cans64, "float32": args.cans32}[precision]))
    dtype = {"float64": "f8", "float32": "f4"}[precision]
    run = os.path.join(folder, "cans")
    shutil.copytree(os.path.join(folder, "start"), os.path.join(run, "data"))
    with open(os.path.join(cans, "src", "input.nml")) as f:
        text = input_nml(f.read(), case, args.steps)
    with open(os.path.join(run, "input.nml"), "w") as f:
        f.write(text)
    r = subprocess.run(["mpirun", "-n", "1", os.path.join(cans, "run", "cans")], cwd=run,
                       capture_output=True, text=True)
    # after every step, a line with the average, minimum and maximum time in seconds
    ms = [1e3 * float(x.split()[0]) for x in r.stdout.split("elapsed time:")[1:]][SKIP:-1]
    if r.returncode or not ms:
        print(f"{name} CaNS {precision} failed:\n{(r.stdout + r.stderr)[-1500:]}")
        return None

    def field(where, q):
        return np.fromfile(os.path.join(folder, where, f"fld_{q}.bin"), dtype)[:-2].astype("f8")
    rms = lambda a, b: float(np.sqrt(((a - b) ** 2).mean()))
    difference, change = {}, {}
    for q in "uvw":
        end = field(os.path.join("cans", "data"), q)
        difference[q], change[q] = rms(end, field("torchannel", q)), rms(end, field("start", q))
    ms.sort()
    return {"code": "CaNS", "ms_per_step": statistics.median(ms), "steps": len(ms),
            "p5_ms": ms[len(ms) // 20], "p95_ms": ms[-len(ms) // 20],
            "rms_difference_from_torchannel": difference, "rms_change_from_start": change}


def main():
    with open(os.path.join(HERE, "cases.json")) as f:
        cases = json.load(f)
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cases", nargs="*", metavar="CASE", help=", ".join(cases))
    p.add_argument("--all", action="store_true", help="every case")
    p.add_argument("--precision", nargs="+", default=["float64", "float32", "mixed"],
                   choices=["float64", "float32", "mixed"])
    p.add_argument("--cans64", metavar="DIR", help="CaNS built in double precision")
    p.add_argument("--cans32", metavar="DIR", help="CaNS built in single precision")
    p.add_argument("--steps", type=int, default=70, help="steps from the start field (default 70)")
    p.add_argument("--seconds", type=float, default=15.0, help="length of torChannel's timing")
    p.add_argument("--out", default="compare.jsonl", help="results, one line per run")
    p.add_argument("--work", help="folder for the fields, up to 7 GB (default: a temporary one)")
    args = p.parse_args()
    names = list(cases) if args.all else args.cases or list(cases)[:1]
    for name in names:
        if name not in cases:
            p.error(f"unknown case {name!r}: choose from {', '.join(cases)}")
    if args.steps < SKIP + 5:
        p.error(f"--steps: at least {SKIP + 5}")
    for seed in sorted({cases[name]["seed"] for name in names}):
        fetch_seeds.fetch(seed, os.path.join(os.path.dirname(os.path.dirname(HERE)), "seeds"))

    for name in names:
        case = cases[name]
        for precision in args.precision:
            with tempfile.TemporaryDirectory(dir=args.work, prefix="compare_") as folder:
                rows = [run_torchannel(name, precision, args, folder)]
                if rows[0] and {"float64": args.cans64, "float32": args.cans32}.get(precision):
                    rows.append(run_cans(name, precision, case, args, folder))
            for row in filter(None, rows):
                row = {"case": name, "precision": precision, "scheme": "RK3", "grid": case["grid"],
                       "dt": case["dt"], **row}
                with open(args.out, "a") as f:
                    f.write(json.dumps(row) + "\n")
                print(f"{name:20s}{precision:9s}{row['code']:12s}{row['ms_per_step']:9.2f} ms/step", flush=True)
            if len(rows) == 2 and all(rows):
                d, c = rows[1]["rms_difference_from_torchannel"], rows[1]["rms_change_from_start"]
                print(f"{'':20s}{rows[1]['ms_per_step'] / rows[0]['ms_per_step']:.2f} times faster; after "
                      f"{args.steps} steps the codes differ by {max(d.values()):.1e} rms at most, "
                      f"while the flow changed by {max(c.values()):.1e}")


if __name__ == "__main__":
    main()
