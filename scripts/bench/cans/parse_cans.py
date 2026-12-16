"""Time per step of a CaNS run (is_timing = T), as one row of BENCH_DIR/cans.jsonl.

    python scripts/bench/cans/parse_cans.py CASE_DIR LOG BENCH_DIR [--skip 20]

CaNS prints, after every step, 'Average, minimum & maximum elapsed time:' and on
the next line the three times in seconds. The first --skip steps (setup, FFT
plans, first touches) are dropped; the row holds the median of the rest, in the
same fields the TorChannel rows use, so report.py can plot both.
"""
import argparse
import json
import os
import statistics
import time


def step_times(log):
    lines = open(log).read().splitlines()
    out = []
    for i, l in enumerate(lines):
        if 'Average, minimum & maximum elapsed time' in l and i + 1 < len(lines):
            try:
                out.append(float(lines[i + 1].split()[0]))
            except (ValueError, IndexError):
                pass
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('case_dir')
    ap.add_argument('log')
    ap.add_argument('bench_dir')
    ap.add_argument('--skip', type=int, default=20)
    ap.add_argument('--peak-gb', type=float, help='peak GPU memory, if measured')
    a = ap.parse_args()
    case = json.load(open(os.path.join(a.case_dir, 'case.json')))
    ts = step_times(a.log)[a.skip:]
    if not ts:
        raise SystemExit(f'no step times in {a.log}')
    n = case['n']
    ms = 1e3 * statistics.median(ts)
    row = {'code': 'CaNS', 'case': 'channel-dns', 'n': n, 'precision': 'float64',
           'points': n ** 3, 'dt': case['dt'], 'steps_timed': len(ts), 'ms_per_step': ms,
           'ms_per_step_min': 1e3 * min(ts), 'ns_per_point_step': 1e6 * ms / n ** 3,
           'wall_s_per_unit': ms / 1e3 / case['dt'], 'peak_gb': a.peak_gb,
           'parsed': time.strftime('%Y-%m-%d %H:%M:%S')}
    with open(os.path.join(a.bench_dir, 'cans.jsonl'), 'a') as f:
        f.write(json.dumps(row) + '\n')
    print(f"CaNS {n}^3: {ms:.2f} ms/step, {row['ns_per_point_step']:.2f} ns/pt "
          f'(median of {len(ts)} steps)')


if __name__ == '__main__':
    main()
