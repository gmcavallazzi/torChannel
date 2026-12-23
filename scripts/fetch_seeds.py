"""Download developed turbulent fields to start a simulation from.

    python scripts/fetch_seeds.py --list
    python scripts/fetch_seeds.py re180 cubes        # into seeds/

The fields are on Zenodo under CC-BY-4.0, https://doi.org/10.5281/zenodo.22099568.
Each download is checked against its SHA-256. Use one with

    initialization: {type: interpolate, field_file: seeds/<file>}

which accepts any grid and box and starts at t = 0.
"""

import argparse
import hashlib
import os
import sys
import urllib.request

# name: (file, size in MB, SHA-256, description)
SEEDS = {
    "re180": ("tor180c256_seed.npz", 548,
              "9630c6fec810920aaf838486dfdbf1ab39be8b9437a6ae341305be4603e769f8",
              "closed channel, Re_tau = 180, 256 x 256 x 256, 4pi x 2pi x 2"),
    "re395": ("re395full_seed_384x256x200_g26.npz", 642,
              "c7cfe0f35ad2b418f9880d18b3d32a498d2b39936d34497f0c4712a97d3f7577",
              "closed channel, Re_tau = 395, 384 x 256 x 200, 7.78 x 3.24 x 2"),
    "re912": ("m950_seed_768x640x320.npz", 5086,
              "63039e8189fad3fc349782073b9f24d555abbd1fdab8ecc3d720d5dd09514df9",
              "closed channel, Re_tau = 912, 768 x 640 x 320, 2pi x pi x 2"),
    "canopy": ("canopy_monti_576x432x300.npz", 2420,
               "f76266e521db8351566783feee4d65ca6ca613716f2c3a1becf04b916ab0c15f",
               "rigid canopy of Monti et al. (2022), 576 x 432 x 300, 2pi x 3pi/2 x 1"),
    "cubes": ("cubes_staggered_256x256x256.npz", 274,
              "a7b677cbcdb5763d72aa7331c7d503c6e5010f6e821fa21e6bb004478fbac345",
              "staggered cubes of Coceal et al. (2006), 64 cells per cube edge, 4 x 4 x 4"),
}
# the Zenodo version that holds each file
RECORDS = {"re180": 22099569, "re395": 22142424, "re912": 22142424,
           "canopy": 25556376, "cubes": 25556376}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def fetch(name, folder):
    file, _, digest, _ = SEEDS[name]
    dest = os.path.join(folder, file)
    if os.path.exists(dest):
        if sha256(dest) == digest:
            print(f"{dest}: already there")
            return
        sys.exit(f"{dest} exists but is not the published file: move it away first")
    os.makedirs(folder, exist_ok=True)
    part = dest + ".part"
    url = f"https://zenodo.org/records/{RECORDS[name]}/files/{file}?download=1"
    with urllib.request.urlopen(url, timeout=300) as r, open(part, "wb") as f:
        total, got = int(r.headers.get("Content-Length") or 0), 0
        for block in iter(lambda: r.read(1 << 20), b""):
            f.write(block)
            got += len(block)
            if total and sys.stdout.isatty():
                print(f"\r{file}: {100 * got // total}%", end="", flush=True)
    if sha256(part) != digest:
        os.remove(part)
        sys.exit(f"\n{file}: wrong checksum, try again")
    os.replace(part, dest)
    print(f"\r{dest}: downloaded, checksum verified")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("names", nargs="*", metavar="NAME", help=", ".join(SEEDS))
    p.add_argument("--list", action="store_true", help="show the seeds and stop")
    p.add_argument("--outdir", default="seeds")
    a = p.parse_args()
    if a.list or not a.names:
        for name, (file, mb, _, what) in SEEDS.items():
            print(f"{name:7s} {mb:5d} MB  {what}\n{'':17s}{file}")
        return
    for name in a.names:
        if name not in SEEDS:
            p.error(f"unknown seed {name!r}: choose from {', '.join(SEEDS)}")
    for name in a.names:
        fetch(name, a.outdir)


if __name__ == "__main__":
    main()
