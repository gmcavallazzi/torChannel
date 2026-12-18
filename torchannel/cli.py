"""Console entry points: ``torchannel-run`` and ``torchannel-stats``.

These are thin wrappers so that an installed copy is usable from any directory,
without the historical requirement of running from the repository root.
"""

import argparse
import os
import sys


def _prepare(args):
    """Turn the run options into an effective config file; returns its path.

    The intended sequence is to decide about the transient AFTER seeing it:

        torchannel-run case.yaml --no-stats --t-max 50     # spin up
        python scripts/check_stationarity.py results_case  # look, decide
        torchannel-run case.yaml --continue --t-max 150    # sample
        torchannel-run case.yaml --continue --t-max 300    # sample more

    Statistics are running sums, so every --continue adds to the ones before.
    """
    import yaml

    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    if not (args.cont or args.no_stats or args.reset_stats or args.t_max is not None):
        return args.config

    folder = cfg.get("output", {}).get("results_folder", "results")
    stats = cfg.setdefault("statistics", {})
    if args.t_max is not None:
        cfg["time"]["t_max"] = args.t_max
    if args.no_stats:
        stats["n_stats"] = 0
    if args.cont:
        field = os.path.join(folder, "fields.npz")
        if not os.path.exists(field):
            sys.exit(f"--continue: no checkpoint {field}")
        # 'parabolic' is a placeholder: with a field_file this is a restart.
        cfg["initialization"] = {"type": "parabolic", "field_file": field, "reset_time": False}
        if stats.get("n_stats", 0) > 0:
            stats["t_stats"] = 0.0            # the spin-up is behind us
            state = os.path.join(folder, stats.get("state_file", "turbulence_stats_state.npz"))
            stats.pop("restart_state_file", None)
            if os.path.exists(state) and not args.reset_stats:
                stats["restart_state_file"] = state
            else:
                print("--continue: starting new statistics", flush=True)
    elif args.reset_stats:
        sys.exit("--reset-stats only makes sense with --continue")
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, "config_effective.yaml")
    with open(path, "w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)
    return path


def run(argv=None):
    """Run a simulation from a YAML config (``torchannel-run``)."""
    p = argparse.ArgumentParser(
        prog="torchannel-run",
        description="Run a torChannel DNS from a YAML configuration file.",
    )
    p.add_argument("config", help="path to the YAML configuration file")
    p.add_argument("--no-stats", action="store_true",
                   help="do not sample statistics (spin-up)")
    p.add_argument("--continue", action="store_true", dest="cont",
                   help="resume from <results_folder>/fields.npz and add to its statistics")
    p.add_argument("--reset-stats", action="store_true",
                   help="with --continue: discard existing statistics and start afresh")
    p.add_argument("--t-max", type=float, help="override time.t_max")
    args = p.parse_args(argv)

    if not os.path.exists(args.config):
        p.error(f"config file not found: {args.config}")

    import torch

    # Double precision is the default everywhere; see docs/NUMERICAL_METHODS.md.
    torch.set_default_dtype(torch.float64)

    from torchannel.solver import ChannelFlow

    # Non-zero after a blow-up, so that a job script can stop there.
    return 0 if ChannelFlow(config_file=_prepare(args)).run_simulation() else 1


def stats(argv=None):
    """Plot turbulence statistics (``torchannel-stats``).

    Delegates to the repository's ``plot_statistics.py``, which owns the CLI.
    """
    try:
        import plot_statistics
    except ImportError:
        sys.exit(
            "torchannel-stats requires plot_statistics.py, which ships with the "
            "repository rather than the installed package. Run it from a clone:\n"
            "    python plot_statistics.py <stats.npz> --config <config.yaml>"
        )
    return plot_statistics.main()


if __name__ == "__main__":
    sys.exit(run())
