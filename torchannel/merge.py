"""Put the field files of a run on several processes back together.

    python -m torchannel.merge <results_folder> [fields_final.npz ...]

Each process writes its slab in <results_folder>/slab<rank>of<size>/. This writes the
same files for the whole domain in <results_folder>, as a run on one process would
have: for plotting, and to start another run from (on any number of processes). With
no names, every field file that all the slabs have. On the CPU, in host memory.
"""
import glob
import os
import sys

import numpy as np


def merge(folder, names=None):
    slabs = sorted(glob.glob(os.path.join(folder, 'slab*of*')),
                   key=lambda s: int(os.path.basename(s)[4:].split('of')[0]))
    if not slabs:
        raise FileNotFoundError(f"no slab*of* folders in {folder}")
    cuts = [np.load(os.path.join(s, 'slab.npz')) for s in slabs]
    axis, size = int(cuts[0]['axis']), int(cuts[0]['size'])
    if len(slabs) != size:
        raise ValueError(f"{folder}: {len(slabs)} slab folders of a run on {size} processes")
    if names is None:
        has = lambda s: {os.path.basename(f) for f in glob.glob(os.path.join(s, 'fields*.npz'))}
        names = sorted(set.intersection(*(has(s) for s in slabs)))
    written = []
    for name in names:
        parts = [np.load(os.path.join(s, name)) for s in slabs]
        out = {}
        for key in parts[0].files:
            first = parts[0][key]
            if first.ndim != 3:                     # the grid, the time and the like
                out[key] = first
                continue
            # the points of each slab without its ghosts, then the ghosts of the whole:
            # the lower one always, the upper one unless the file leaves it out (u
            # along x and v along y, see save_flow_fields)
            both = first.shape[axis] == int(cuts[0]['stop']) - int(cuts[0]['start']) + 2
            inner = [np.take(p[key], range(1, int(c['stop']) - int(c['start']) + 1), axis=axis)
                     for p, c in zip(parts, cuts)]
            whole = np.concatenate(inner, axis=axis)
            ends = [np.take(whole, [-1], axis=axis), whole] + ([np.take(whole, [0], axis=axis)] if both else [])
            out[key] = np.concatenate(ends, axis=axis)
        path = os.path.join(folder, name)
        np.savez(path, **out)
        written.append(path)
    return written


if __name__ == '__main__':
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    for path in merge(sys.argv[1], sys.argv[2:] or None):
        print(path)
