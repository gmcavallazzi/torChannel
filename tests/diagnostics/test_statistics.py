#!/usr/bin/env python
"""
Test script for computing turbulence statistics from a single snapshot.

Usage:
    python test_statistics.py <field_file> [options]

Arguments:
    field_file: Path to .npz field file (required)

Options:
    --config CONFIG_FILE     Path to config.yaml (default: config.yaml)
    --output OUTPUT_FILE     Path to save statistics (default: <field_file>_stats.npz in same directory)
    --Re REYNOLDS_NUMBER     Reynolds number (overrides config, 1/nu)
    --nu VISCOSITY           Kinematic viscosity (overrides config, alternative to --Re)
    --Re_tau RE_TAU          Friction Reynolds number (overrides config)

Examples:
    python test_statistics.py results/fields_final.npz --Re 10000
    python test_statistics.py results/fields_final.npz --Re 5000 --Re_tau 180
    python test_statistics.py results/fields_final.npz --nu 0.0001 --output custom_stats.npz

Note:
    By default, statistics are saved in the same directory as the field file with the name
    <field_filename>_stats.npz (e.g., results/fields_final_stats.npz)
"""

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))

import argparse
import numpy as np
import torch

from torchannel.turbstats import TurbulenceStats


def compute_statistics_from_snapshot(field_file, config_file, output_file, overrides=None):
    """
    Compute turbulence statistics from a single snapshot (for testing).

    Args:
        field_file: Path to field snapshot (.npz file)
        config_file: Path to configuration file (.yaml)
        output_file: Path to save computed statistics (.npz)
        overrides: Optional dictionary of parameter overrides (e.g., {'Re': 5000, 'Re_tau': 180})

    Returns:
        Dictionary of computed statistics
    """
    import yaml

    from torchannel.utils import compute_u_tau, load_flow_fields

    print("="*80)
    print("Computing statistics from single snapshot")
    print("="*80)

    # Load configuration
    with open(config_file, 'r') as f:
        config = yaml.safe_load(f)

    # Apply overrides if provided
    if overrides is not None:
        if 'Re' in overrides:
            config['flow']['Re'] = overrides['Re']
            print(f"  Override: Re = {overrides['Re']:.1f} (nu = {1.0/overrides['Re']:.6e})")
        if 'Re_tau' in overrides:
            config['flow']['Re_tau'] = overrides['Re_tau']
            print(f"  Override: Re_tau = {overrides['Re_tau']:.1f}")

    # Extract flow parameters
    nu = 1.0 / config['flow']['Re']
    Re_tau_target = config['flow']['Re_tau']

    # Device setup
    device_config = config.get('compute', {}).get('device', 'auto')
    if device_config == 'auto':
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    elif device_config == 'cuda':
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but not available")
        device = torch.device('cuda')
    else:
        device = torch.device('cpu')

    print(f"\nDevice: {device}")

    # Load flow fields (includes grid information)
    print(f"\nLoading flow fields from: {field_file}")
    fields = load_flow_fields(field_file, device=device)

    u = fields['u']
    v = fields['v']
    w = fields['w']

    # Extract grid from field file (contains the actual stretched grid used)
    z_c = fields['z_c']
    z_f = fields['z_f']
    Lx = fields['Lx']
    Ly = fields['Ly']

    # Infer grid dimensions from field shapes
    # u: (nx+1, ny+2, nz+2), v: (nx+2, ny+1, nz+2), w: (nx+2, ny+2, nz+1)
    nx = u.shape[0] - 2            # the loader returns u with ghosts at 0 and nx+1
    ny = u.shape[1] - 2
    nz = w.shape[2] - 1

    print("  Inferred grid dimensions from field shapes:")
    print(f"    u.shape = {u.shape} -> nx = {nx}")
    print(f"    v.shape = {v.shape} -> ny = {ny}")
    print(f"    w.shape = {w.shape} -> nz = {nz}")

    # Compute grid spacings (dz_c, dz_f)
    # z_c includes ghost cells, so interior is z_c[1:nz+1]
    # z_f has nz+1 face locations
    dz_f = z_f[1:] - z_f[:-1]  # Length nz
    dz_c = z_c[1:] - z_c[:-1]  # Length nz+1

    # Compute dx, dy
    dx = Lx / nx
    dy = Ly / ny

    # Update Lz from grid
    Lz = z_f[-1].item()

    print(f"  Loaded from step {fields['step']}, time = {fields['time']:.6f}")
    print(f"  Grid: nx={nx}, ny={ny}, nz={nz}")
    print(f"  Domain: Lx={Lx:.4f}, Ly={Ly:.4f}, Lz={Lz:.4f}")
    print(f"  z-grid: stretched, z_min={z_f[0]:.6f}, z_max={z_f[-1]:.6f}")
    print(f"  Grid spacings: dx={dx:.6f}, dy={dy:.6f}, dz_min={dz_f.min():.6f}, dz_max={dz_f.max():.6f}")

    # Compute u_tau
    u_tau = compute_u_tau(u, z_c, nu)
    print(f"  u_tau = {u_tau:.6e}")

    # Initialize statistics accumulator
    z_plus_target = config.get('statistics', {}).get('z_plus_target', 15.0)

    stats_computer = TurbulenceStats(
        nx, ny, nz, Lx, Ly, Lz, z_c, z_f, dz_c, dz_f, dx, dy, nu,
        Re_tau_target, z_plus_target=z_plus_target, device=device
    )

    # Accumulate statistics from this single snapshot
    print("\nComputing statistics...")
    stats_computer.accumulate_statistics(u, v, w, u_tau)

    # Finalize and save
    stats = stats_computer.finalize_statistics()

    np.savez_compressed(output_file, **stats)
    print(f"\nStatistics saved to: {output_file}")

    # Print summary
    print("\n" + "="*80)
    print("SUMMARY")
    print("="*80)
    print("Mean velocity profile U(z):")
    print(f"  min = {stats['U_mean'].min():.6e}, max = {stats['U_mean'].max():.6e}")
    print("\nReynolds stresses:")
    print(f"  u'u': min = {stats['uu_mean'].min():.6e}, max = {stats['uu_mean'].max():.6e}")
    print(f"  v'v': min = {stats['vv_mean'].min():.6e}, max = {stats['vv_mean'].max():.6e}")
    print(f"  w'w': min = {stats['ww_mean'].min():.6e}, max = {stats['ww_mean'].max():.6e}")
    print(f"  u'w': min = {stats['uw_mean'].min():.6e}, max = {stats['uw_mean'].max():.6e}")
    print(f"\n2D Energy spectra at z+ ≈ {z_plus_target}:")
    print(f"  E_uu: min = {stats['E_uu_2d'].min():.6e}, max = {stats['E_uu_2d'].max():.6e}")
    print(f"  E_vv: min = {stats['E_vv_2d'].min():.6e}, max = {stats['E_vv_2d'].max():.6e}")
    print(f"  E_ww: min = {stats['E_ww_2d'].min():.6e}, max = {stats['E_ww_2d'].max():.6e}")
    print(f"  E_uw: min = {stats['E_uw_2d'].min():.6e}, max = {stats['E_uw_2d'].max():.6e}")
    print("="*80)

    return stats


# Set double precision for consistency
torch.set_default_dtype(torch.float64)

def main():
    # Parse command line arguments
    parser = argparse.ArgumentParser(
        description='Compute turbulence statistics from a single snapshot',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__
    )

    parser.add_argument('field_file', help='Path to .npz field file')
    parser.add_argument('--config', default='config.yaml', help='Path to config.yaml (default: config.yaml)')
    parser.add_argument('--output', default=None, help='Path to save statistics (default: derived from field_file)')
    parser.add_argument('--Re', type=float, help='Reynolds number (1/nu, overrides config)')
    parser.add_argument('--nu', type=float, help='Kinematic viscosity (overrides config, alternative to --Re)')
    parser.add_argument('--Re_tau', type=float, help='Friction Reynolds number (overrides config)')

    args = parser.parse_args()

    # Determine output file path
    if args.output is None:
        # Default: save in same directory as field file
        field_dir = os.path.dirname(args.field_file)
        field_base = os.path.splitext(os.path.basename(args.field_file))[0]

        if field_dir:
            output_file = os.path.join(field_dir, f"{field_base}_stats.npz")
        else:
            output_file = f"{field_base}_stats.npz"
    else:
        output_file = args.output

    # Validate Re/nu options
    if args.Re is not None and args.nu is not None:
        print("Error: Cannot specify both --Re and --nu")
        return 1

    # Prepare override dictionary
    overrides = {}
    if args.Re is not None:
        overrides['Re'] = args.Re
    elif args.nu is not None:
        overrides['Re'] = 1.0 / args.nu

    if args.Re_tau is not None:
        overrides['Re_tau'] = args.Re_tau

    # Compute statistics
    try:
        stats = compute_statistics_from_snapshot(
            args.field_file,
            args.config,
            output_file,
            overrides=overrides
        )
        print("\nTest completed successfully!")
        return 0
    except Exception as e:
        print(f"\nError during computation: {e}")
        import traceback
        traceback.print_exc()
        return 1

if __name__ == "__main__":
    sys.exit(main())
