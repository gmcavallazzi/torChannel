"""torChannel on one case; compare.py runs it, in a process of its own.

    python torchannel_case.py CASE PRECISION STEPS SECONDS FOLDER

Writes the start field to FOLDER/start and the field after STEPS steps to FOLDER/torchannel,
both as CaNS restart files, then times steps and prints the result as one line of JSON.
"""
import contextlib
import io
import json
import os
import statistics
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import speedtest                                    # sets the speed options before torch loads

import numpy as np
import torch
import yaml


def build(case, precision):
    with open(os.path.join(ROOT, "examples", "re180_closed", "config.yaml")) as f:
        c = yaml.safe_load(f)
    c["grid"].update(zip(("nx", "ny", "nz"), case["grid"]))
    c["domain"].update(zip(("Lx", "Ly", "Lz"), case["box"]))
    c["flow"].update(Re=case["Re"], Re_tau=case["Re_tau"])
    c["flow"].pop("gamma", None)                    # where it used to be
    c["domain"]["gamma"] = case["gamma"]
    seed = speedtest.fetch_seeds.SEEDS[case["seed"]][0]
    c["initialization"] = {"type": "interpolate", "field_file": os.path.join(ROOT, "seeds", seed)}
    c["time"]["scheme"] = "RK3"
    c["compute"] = {"device": "cuda", "precision": precision}
    c["statistics"] = {"n_stats": 0}
    with tempfile.TemporaryDirectory() as folder:
        c["output"] = {"results_folder": os.path.join(folder, "results"),
                       "n_out": 10 ** 9, "n_save": 10 ** 9}
        path = os.path.join(folder, "config.yaml")
        with open(path, "w") as f:
            yaml.safe_dump(c, f)
        with contextlib.redirect_stdout(io.StringIO()):
            sim = speedtest.S.ChannelFlow(path)
    sim.current_step = 1                            # 0 would run the checks of a first step
    return sim


def write_restart(sim, folder):
    """The interior [1:n+1] of every field is CaNS's (i, j, k); x runs fastest on disk."""
    os.makedirs(folder, exist_ok=True)
    for name in "uvwp":
        a = getattr(sim, name)[1:sim.nx + 1, 1:sim.ny + 1, 1:sim.nz + 1]
        a = a.cpu().permute(2, 1, 0).contiguous().numpy()
        with open(os.path.join(folder, f"fld_{name}.bin"), "wb") as f:
            a.tofile(f)
            np.zeros(2, a.dtype).tofile(f)          # time and step number


def main():
    name, precision, steps, seconds, folder = sys.argv[1:]
    with open(os.path.join(HERE, "cases.json")) as f:
        case = json.load(f)[name]
    sim, dt = build(case, precision), case["dt"]
    write_restart(sim, os.path.join(folder, "start"))
    speedtest.run_steps(sim, dt, int(steps))
    force = float(sim.forcing)
    write_restart(sim, os.path.join(folder, "torchannel"))

    one = speedtest.run_steps(sim, dt, 5) / 5
    block = max(3, min(400, int(float(seconds) / 5 / one)))
    torch.cuda.reset_peak_memory_stats()
    ms = [1e3 * speedtest.run_steps(sim, dt, block) / block for _ in range(5)]
    if not torch.isfinite(sim.u).all():
        sys.exit("the velocity is not finite after the timed steps")
    print(json.dumps({
        "code": "torChannel", "ms_per_step": statistics.median(ms), "steps": 5 * block,
        "spread_percent": 100 * (max(ms) - min(ms)) / statistics.median(ms),
        "peak_memory_gb": torch.cuda.max_memory_allocated() / 1e9, "body_force": force,
        "fused": bool(speedtest.S.stencils.available(sim.u, sim.v, sim.w))}))


if __name__ == "__main__":
    main()
