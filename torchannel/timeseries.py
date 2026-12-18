"""The scalar history of a run, timeseries.npz."""

import os

import numpy as np


class TimeSeries:
    """Buffers one row per printed step; flush() appends them to the file."""

    COLUMNS = ('step', 'time', 'u_bulk', 'u_tau', 'forcing', 'canopy_drag_x', 'u_tau_tip')

    def __init__(self, path, extra=()):
        self.path = path
        self.columns = self.COLUMNS + tuple(extra)
        self.rows = []

    def append(self, **values):
        """Columns not given are zero; names that are not columns are ignored."""
        self.rows.append([values.get(c, 0.0) for c in self.columns])

    def flush(self):
        if not self.rows:
            return
        data = {c: np.array(v, dtype=np.int32 if c == 'step' else np.float64)
                for c, v in zip(self.columns, zip(*self.rows))}
        if os.path.exists(self.path):
            with np.load(self.path) as old:
                missing = np.zeros(len(old['step']))    # columns added since
                data = {c: np.concatenate([old[c] if c in old else missing, v])
                        for c, v in data.items()}
        np.savez_compressed(self.path, **data)
        self.rows = []
