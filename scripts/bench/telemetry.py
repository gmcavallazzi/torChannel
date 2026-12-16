"""GPU telemetry for the whole benchmark: SM clock, power, temperature, utilisation
and the active clock-limit reasons, sampled every 100 ms by nvidia-smi.

    python scripts/bench/telemetry.py start OUT_DIR     # background sampler
    python scripts/bench/telemetry.py stop OUT_DIR

Writes OUT_DIR/telemetry.csv with a unix timestamp in the first column. Every
benchmark row carries the unix times of its timed section, so the report can
give the clock and power each measurement actually ran at.
"""
import csv
import os
import signal
import subprocess
import sys
import time

FIELDS = ('clocks.sm', 'clocks.max.sm', 'power.draw', 'temperature.gpu',
          'utilization.gpu', 'clocks_throttle_reasons.active')


def run(out_dir, period_ms=100):
    path = os.path.join(out_dir, 'telemetry.csv')
    cmd = ['nvidia-smi', f'--query-gpu={",".join(FIELDS)}',
           '--format=csv,noheader,nounits', f'-lms={period_ms}']
    with open(path, 'a', newline='') as f:
        w = csv.writer(f)
        if f.tell() == 0:
            w.writerow(('unix',) + FIELDS)
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, text=True, bufsize=1)
        stop = lambda *_: (proc.terminate(), sys.exit(0))
        signal.signal(signal.SIGTERM, stop)
        signal.signal(signal.SIGINT, stop)
        for line in proc.stdout:
            w.writerow([f'{time.time():.3f}'] + [x.strip() for x in line.split(',')])
            f.flush()


def start(out_dir):
    os.makedirs(out_dir, exist_ok=True)
    p = subprocess.Popen([sys.executable, os.path.abspath(__file__), 'run', out_dir],
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                         start_new_session=True)
    with open(os.path.join(out_dir, 'telemetry.pid'), 'w') as f:
        f.write(str(p.pid))
    print(f'telemetry: pid {p.pid} -> {out_dir}/telemetry.csv')


def stop(out_dir):
    pidf = os.path.join(out_dir, 'telemetry.pid')
    try:
        os.kill(int(open(pidf).read()), signal.SIGTERM)
        os.remove(pidf)
    except (OSError, ValueError):
        pass


def load(out_dir):
    """Telemetry as a dict of numpy arrays (missing values as NaN)."""
    import numpy as np
    path = os.path.join(out_dir, 'telemetry.csv')
    if not os.path.exists(path):
        return None
    rows = list(csv.reader(open(path)))[1:]

    def num(x):
        try:
            return float(x)
        except ValueError:
            return float('nan')
    cols = list(zip(*rows)) if rows else [[] for _ in range(len(FIELDS) + 1)]
    out = {'unix': np.array([num(x) for x in cols[0]])}
    for name, col in zip(FIELDS, cols[1:]):
        out[name] = (np.array([num(x) for x in col]) if name != 'clocks_throttle_reasons.active'
                     else np.array([int(x, 16) if x.startswith('0x') else 0 for x in col]))
    return out


def window(tel, t0, t1):
    """Median SM clock, mean power and max temperature between two unix times."""
    import numpy as np
    if tel is None:
        return {}
    m = (tel['unix'] >= t0) & (tel['unix'] <= t1)
    if not m.any():
        return {}
    pw = tel['power.draw'][m]
    return {'sm_clock_mhz': float(np.nanmedian(tel['clocks.sm'][m])),
            'power_w': float(np.nanmean(pw)) if np.isfinite(pw).any() else None,
            'temp_c': float(np.nanmax(tel['temperature.gpu'][m])),
            'util_pct': float(np.nanmedian(tel['utilization.gpu'][m])),
            'limit_reasons': int(np.bitwise_or.reduce(tel['clocks_throttle_reasons.active'][m]))}


if __name__ == '__main__':
    cmd, out = sys.argv[1], sys.argv[2]
    {'run': run, 'start': start, 'stop': stop}[cmd](out)
