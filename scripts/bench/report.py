"""Figures, tables and a Markdown report from a benchmark folder.

    module load texlive
    python scripts/bench/report.py OUT_DIR

Reads OUT_DIR/results.jsonl, ceilings.json, telemetry.csv and, if present,
cans.jsonl (scripts/bench/cans). Writes OUT_DIR/report/: report.md, the figures
(PNG and PDF) and every table as CSV. The text is written to be read without any
other document; edit it freely afterwards, the numbers come from the files.
"""
import csv
import json
import math
import os
import statistics
import sys
from collections import defaultdict

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import CASES, CASE_LABEL, TIME_UNIT, LAYERS, PRODUCTION_LAYER, read_jsonl, CFL  # noqa
import telemetry  # noqa: E402

PREC_LABEL = {'float64': 'fp64', 'mixed': 'mixed', 'float32': 'fp32'}
PREC_STYLE = {'float64': ('#D55E00', 'o'), 'mixed': ('#0072B2', 's'), 'float32': ('#009E73', '^')}
CASE_COLOR = {'channel-dns': '#999999', 'channel-les': '#0072B2', 'urban-les': '#D55E00'}
LAYER_LABEL = {'eager': 'eager', 'compile': 'torch.compile',
               'compile+graph': r'torch.compile + CUDA graph'}


def setup_tex():
    plt.rcParams.update({'text.usetex': True, 'font.family': 'serif', 'font.size': 11,
                         'axes.grid': True, 'grid.alpha': 0.3, 'savefig.dpi': 170})
    try:                                     # fail early if LaTeX is missing
        fig = plt.figure()
        fig.text(0.5, 0.5, r'$x^2$')
        fig.savefig(os.devnull, format='png')
        plt.close(fig)
    except Exception as e:
        print(f'WARNING: usetex failed ({type(e).__name__}); figures without LaTeX. '
              'Run `module load texlive` first.', flush=True)
        plt.rcParams['text.usetex'] = False


def tex(s):
    return s.replace('%', r'\%').replace('_', r'\_').replace('&', r'\&') \
        if plt.rcParams['text.usetex'] else s


def save(fig, out, name):
    fig.savefig(os.path.join(out, name + '.png'))
    fig.savefig(os.path.join(out, name + '.pdf'))
    plt.close(fig)
    return name + '.png'


def write_csv(out, name, header, rows):
    with open(os.path.join(out, name + '.csv'), 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def md_table(header, rows):
    s = '| ' + ' | '.join(header) + ' |\n|' + '|'.join('---' for _ in header) + '|\n'
    for r in rows:
        s += '| ' + ' | '.join(str(x) for x in r) + ' |\n'
    return s


def fmt(x, d=2):
    if x is None or (isinstance(x, float) and not math.isfinite(x)):
        return '--'
    if isinstance(x, float):
        if abs(x) >= 1000:
            return f'{x:,.0f}'
        return f'{x:.{d}f}'
    return str(x)


def sizes_label(n):
    return f'{n}^3'


# -- data -----------------------------------------------------------------------

class Data:
    def __init__(self, d):
        self.dir = d
        self.rows = read_jsonl(os.path.join(d, 'results.jsonl'))
        self.ok = [r for r in self.rows if r.get('status') == 'ok' and r.get('mode') == 'time'
                   and not r.get('tag')]
        self.sentinel = [r for r in self.rows if r.get('tag') and r.get('status') == 'ok']
        self.traffic = {(r['case'], r['precision']): r for r in self.rows
                        if r.get('mode') == 'traffic' and r.get('status') == 'ok'}
        self.failed = [r for r in self.rows if r.get('status') not in ('ok',)]
        p = os.path.join(d, 'ceilings.json')
        self.ceil = json.load(open(p)) if os.path.exists(p) else None
        self.tel = telemetry.load(d)
        self.cans = read_jsonl(os.path.join(d, 'cans.jsonl'))
        for r in self.ok:
            w = telemetry.window(self.tel, r.get('unix_timed_start', 0), r.get('unix_timed_end', 0))
            r.update(w)
            if r.get('power_w'):
                r['energy_j_per_step'] = r['power_w'] * r['ms_per_step'] / 1e3
            if r.get('dt_cfl_end'):
                r['wall_s_per_unit'] = r['ms_per_step'] / 1e3 / r['dt_cfl_end']

    def get(self, case, precision, layer=PRODUCTION_LAYER):
        return sorted((r for r in self.ok if r['case'] == case and r['precision'] == precision
                       and r['layer'] == layer), key=lambda r: r['n'])

    def one(self, case, n, precision='mixed', layer=PRODUCTION_LAYER):
        return next((r for r in self.ok if r['case'] == case and r['n'] == n
                     and r['precision'] == precision and r['layer'] == layer), None)

    @property
    def bw(self):
        return self.ceil['summary']['bw_GBs'] if self.ceil else None


# -- figures ----------------------------------------------------------------------

def fig_ceilings(D, out):
    c = D.ceil
    if not c:
        return None
    rows = c['bandwidth_vs_size_fp32']['rows']
    fig, ax = plt.subplots(figsize=(6.2, 3.8), constrained_layout=True)
    ax.semilogx([r['bytes'] for r in rows], [r['copy_GBs'] for r in rows], 'o-', color='#0072B2',
                label='copy, fp32')
    for key, ls, lab in (('triad_GBs', '--', 'triad, 1 GiB'), ('read_GBs', ':', 'read, 1 GiB')):
        ax.axhline(c['bandwidth_fp32'][key], color='k', ls=ls, lw=1, label=lab)
    ax.set(xlabel='bytes per array', ylabel='GB/s', title='Memory bandwidth')
    ax.legend(frameon=False, fontsize=9)
    return save(fig, out, 'ceilings_bandwidth')


def fig_cost_per_point(D, out):
    fig, axs = plt.subplots(1, 3, figsize=(12, 3.8), sharey=True, constrained_layout=True)
    for ax, case in zip(axs, CASES):
        for p in PREC_LABEL:
            rs = D.get(case, p)
            if rs:
                col, m = PREC_STYLE[p]
                ax.plot([r['n'] for r in rs], [r['ns_per_point_step'] for r in rs], m + '-',
                        color=col, label=PREC_LABEL[p])
        ax.set(xscale='log', xlabel=r'$N$ (grid $N^3$)', title=CASE_LABEL[case])
        ax.set_xticks([32, 64, 128, 256, 512])
        ax.set_xticklabels(['32', '64', '128', '256', '512'])
        ax.minorticks_off()
    axs[0].set_ylabel('ns per grid point per step')
    axs[0].legend(frameon=False)
    top = max((r['ns_per_point_step'] for r in D.ok if r['layer'] == PRODUCTION_LAYER), default=1)
    axs[0].set_ylim(0, 1.05 * min(top, 4 * statistics.median(
        [r['ns_per_point_step'] for r in D.ok if r['layer'] == PRODUCTION_LAYER] or [1])))
    return save(fig, out, 'cost_per_point')


def fig_step_and_memory(D, out):
    fig, axs = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
    for case in CASES:
        for p, ls in (('mixed', '-'), ('float64', '--')):
            rs = D.get(case, p)
            if not rs:
                continue
            x = [r['points'] for r in rs]
            axs[0].loglog(x, [r['ms_per_step'] for r in rs], ls, marker='o', ms=3,
                          color=CASE_COLOR[case], label=f'{CASE_LABEL[case]}, {PREC_LABEL[p]}')
            axs[1].loglog(x, [max(r['peak_setup_gb'], r['peak_step_gb']) for r in rs], ls,
                          marker='o', ms=3, color=CASE_COLOR[case])
    xs = np.array([1e4, 1e9])
    axs[0].loglog(xs, xs * 1e-5, color='0.7', lw=1, ls=':', label=r'$\propto N^3$')
    axs[0].set(xlabel='grid points', ylabel='ms per step', title='Time per step')
    axs[0].legend(frameon=False, fontsize=8)
    if D.ceil:
        axs[1].axhline(D.ceil['metadata'].get('gpu_memory_gb', float('nan')), color='k', lw=1,
                       ls=':', label='device memory')
        axs[1].legend(frameon=False, fontsize=8)
    axs[1].set(xlabel='grid points', ylabel='peak GB', title='Memory')
    return save(fig, out, 'step_and_memory')


def fig_launch(D, out):
    fig, ax = plt.subplots(figsize=(6.2, 3.8), constrained_layout=True)
    for case in CASES:
        rs = D.get(case, 'mixed')
        if rs:
            ax.plot([r['n'] for r in rs], [r['launch_ms'] / r['complete_ms'] for r in rs], 'o-',
                    color=CASE_COLOR[case], label=CASE_LABEL[case])
    ax.axhline(1, color='k', lw=0.8, ls=':')
    ax.set(xscale='log', xlabel=r'$N$ (grid $N^3$)', ylim=(0, 1.1),
           ylabel='CPU launch time / GPU time', title='CPU or GPU bound (mixed)')
    ax.set_xticks([32, 64, 128, 256, 512])
    ax.set_xticklabels(['32', '64', '128', '256', '512'])
    ax.minorticks_off()
    ax.legend(frameon=False)
    return save(fig, out, 'launch_ratio')


def stage_order(D):
    tot = defaultdict(float)
    for r in D.ok:
        for k, v in (r.get('stages_ms') or {}).items():
            if k != 'total':
                tot[k] += v
    return sorted(tot, key=tot.get, reverse=True)


def fig_stages(D, out):
    keys = stage_order(D)
    bars = [(case, n, D.one(case, n)) for case in CASES for n in (64, 128, 256)]
    bars = [(c, n, r) for c, n, r in bars if r and r.get('stages_ms')]
    if not bars:
        return None
    cmap = plt.get_cmap('tab20')
    fig, ax = plt.subplots(figsize=(10, 0.42 * len(bars) + 1.6), constrained_layout=True)
    for i, (case, n, r) in enumerate(bars):
        left = 0.0
        tot = r['stages_ms']['total']
        for j, k in enumerate(keys):
            v = 100 * r['stages_ms'].get(k, 0.0) / tot
            ax.barh(i, v, left=left, color=cmap(j % 20), label=tex(k) if i == 0 else None)
            left += v
    ax.set_yticks(range(len(bars)))
    ax.set_yticklabels([f'{CASE_LABEL[c]}, ${n}^3$' for c, n, _ in bars])
    ax.invert_yaxis()
    ax.set(xlabel=tex('% of the step (GPU time, mixed precision)'), xlim=(0, 100),
           title='Where a step spends its time')
    ax.legend(frameon=False, fontsize=8, ncol=3, loc='upper center', bbox_to_anchor=(0.5, -0.12))
    return save(fig, out, 'stages')


def stage_efficiency(D, case, n, precision='mixed'):
    """Per stage: GB/s achieved (compulsory bytes / time), % of the ceiling, GFLOP/s."""
    r = D.one(case, n, precision)
    t = D.traffic.get((case, precision))
    if not (r and t and r.get('stages_ms') and D.bw):
        return []
    pts = t['points']
    out = []
    for k, ms in r['stages_ms'].items():
        if k == 'total' or k not in t['traffic'] or ms <= 0:
            continue
        tr = t['traffic'][k]
        bpp, fpp = tr['compulsory'] / pts, tr['flops'] / pts
        gbs = bpp * r['points'] / (ms / 1e3) / 1e9
        out.append({'stage': k, 'ms': ms, 'bytes_per_point': bpp, 'eager_bytes_per_point':
                    tr['eager'] / pts, 'flops_per_point': fpp, 'GBs': gbs,
                    'pct_bw': 100 * gbs / D.bw,
                    'GFLOPs': fpp * r['points'] / (ms / 1e3) / 1e9,
                    'intensity': fpp / bpp if bpp else float('nan')})
    return sorted(out, key=lambda e: -e['ms'])


def fig_efficiency(D, out, n=256):
    data = {c: stage_efficiency(D, c, n) for c in CASES}
    data = {c: e for c, e in data.items() if e}
    if not data:
        return None, None
    fig, axs = plt.subplots(1, len(data), figsize=(4.2 * len(data), 4.2), constrained_layout=True,
                            squeeze=False)
    for ax, (case, es) in zip(axs[0], data.items()):
        y = np.arange(len(es))
        ax.barh(y, [e['pct_bw'] for e in es], color=CASE_COLOR[case])
        ax.set_yticks(y)
        ax.set_yticklabels([tex(e['stage']) for e in es], fontsize=8)
        ax.invert_yaxis()
        ax.set(xlim=(0, 100), xlabel=tex('% of measured bandwidth'),
               title=f'{CASE_LABEL[case]}, ${n}^3$')
    f1 = save(fig, out, 'efficiency_bandwidth')
    # roofline
    fig, ax = plt.subplots(figsize=(6.4, 4.4), constrained_layout=True)
    c = D.ceil['summary']
    x = np.logspace(-2, 3, 200)
    for peak, lab, ls in ((c['fp32_GFLOPs'], 'fp32 peak', '-'), (c['fp64_GFLOPs'], 'fp64 peak', '--')):
        ax.loglog(x, np.minimum(peak, D.bw * x), color='k', ls=ls, lw=1, label=lab)
    for case, es in data.items():
        ax.loglog([e['intensity'] for e in es], [e['GFLOPs'] for e in es], 'o',
                  color=CASE_COLOR[case], label=CASE_LABEL[case])
    ax.set(xlabel='flops per compulsory byte', ylabel='GFLOP/s',
           title=f'Roofline, stages at ${n}^3$ (mixed)')
    ax.legend(frameon=False, fontsize=8)
    f2 = save(fig, out, 'roofline')
    return f1, f2


def fig_layers(D, out):
    sizes = (64, 128, 256)
    fig, axs = plt.subplots(1, 3, figsize=(12, 3.6), sharey=False, constrained_layout=True)
    any_ = False
    for ax, case in zip(axs, CASES):
        w = 0.26
        for j, layer in enumerate(LAYERS):
            vals = [(D.one(case, n, 'mixed', layer) or {}).get('ms_per_step', np.nan) for n in sizes]
            any_ |= any(np.isfinite(vals))
            ax.bar(np.arange(3) + (j - 1) * w, vals, w, label=tex(LAYER_LABEL[layer]))
        ax.set_xticks(range(3))
        ax.set_xticklabels([f'${n}^3$' for n in sizes])
        ax.set(yscale='log', title=CASE_LABEL[case], ylabel='ms per step')
    axs[0].legend(frameon=False, fontsize=8)
    return save(fig, out, 'speed_layers') if any_ else None


def fig_telemetry(D, out):
    T = D.tel
    if T is None or not len(T['unix']):
        return None
    t0 = T['unix'][0]
    h = (T['unix'] - t0) / 3600
    fig, axs = plt.subplots(2, 1, figsize=(11, 4.8), sharex=True, constrained_layout=True)
    axs[0].plot(h, T['clocks.sm'], lw=0.5, color='#0072B2')
    axs[0].set(ylabel='SM clock (MHz)', title='GPU during the benchmark')
    axs[1].plot(h, T['power.draw'], lw=0.5, color='#D55E00')
    axs[1].set(ylabel='power (W)', xlabel='hours')
    for r in D.ok:
        if r.get('unix_timed_start'):
            for a in axs:
                a.axvspan((r['unix_timed_start'] - t0) / 3600, (r['unix_timed_end'] - t0) / 3600,
                          color='0.85', lw=0, zorder=0)
    return save(fig, out, 'telemetry')


def fig_cans(D, out):
    if not D.cans:
        return None
    fig, ax = plt.subplots(figsize=(6.2, 3.8), constrained_layout=True)
    rs = D.get('channel-dns', 'float64')
    ax.plot([r['n'] for r in rs], [r['ns_per_point_step'] for r in rs], 'o-', color='#0072B2',
            label=r'TorChannel, fp64')
    cs = sorted(D.cans, key=lambda r: r['n'])
    ax.plot([r['n'] for r in cs], [r['ns_per_point_step'] for r in cs], 's--', color='k',
            label='CaNS, fp64')
    ax.set(xscale='log', xlabel=r'$N$ (grid $N^3$)', ylabel='ns per grid point per step',
           title='Channel DNS: same grid and time step')
    ax.legend(frameon=False)
    return save(fig, out, 'cans_comparison')


# -- tables ------------------------------------------------------------------------

def table_main(D, out):
    header = ['case', 'precision', 'grid', 'ms/step', 'ns/pt/step', 'peak GB', 'B/pt',
              'launch/GPU', 'dt (CFL 0.4)', 'wall s per unit', 'h per 100 units', 'SM MHz', 'J/step']
    rows = []
    for case in CASES:
        for p in PREC_LABEL:
            for r in D.get(case, p):
                gb = max(r['peak_setup_gb'], r['peak_step_gb'])
                rows.append([CASE_LABEL[case], PREC_LABEL[p], f"{r['n']}^3", fmt(r['ms_per_step']),
                             fmt(r['ns_per_point_step']), fmt(gb), fmt(gb * 1e9 / r['points'], 0),
                             fmt(r['launch_ms'] / r['complete_ms']), f"{r.get('dt_cfl_end', 0):.2e}",
                             fmt(r.get('wall_s_per_unit')),
                             fmt(r['wall_s_per_unit'] * 100 / 3600 if r.get('wall_s_per_unit') else None),
                             fmt(r.get('sm_clock_mhz'), 0), fmt(r.get('energy_j_per_step'), 3)])
    write_csv(out, 'main', header, rows)
    return header, rows


def table_correctness(D, out):
    """rms of the fields after 20 steps, against fp64 eager at the same case, size and dt."""
    header = ['case', 'grid', 'precision', 'layer', 'max rel. diff of rms(u,v,w)', 'rel. diff rms(p)',
              'max |div u|']
    rows = []
    for case in CASES:
        for n in sorted({r['n'] for r in D.ok if r['case'] == case}):
            ref = D.one(case, n, 'float64', 'eager')
            if not ref:
                continue
            for r in D.ok:
                if r['case'] != case or r['n'] != n or r is ref or r.get('dt_check') != ref.get('dt_check'):
                    continue
                du = max(abs(r['check'][k] / ref['check'][k] - 1) for k in 'uvw')
                dp = abs(r['check']['p'] / ref['check']['p'] - 1)
                rows.append([CASE_LABEL[case], f'{n}^3', PREC_LABEL[r['precision']], r['layer'],
                             f'{du:.1e}', f'{dp:.1e}', f"{r['check']['max_div']:.1e}"])
    write_csv(out, 'correctness', header, rows)
    return header, rows


def table_traffic(D, out):
    header = ['case', 'stage', 'compulsory B/pt', 'eager B/pt', 'flops/pt', 'flops/B']
    rows = []
    for case in CASES:
        t = D.traffic.get((case, 'mixed'))
        if not t:
            continue
        for k, v in sorted(t['traffic'].items(), key=lambda kv: -kv[1]['compulsory']):
            p = t['points']
            rows.append([CASE_LABEL[case], k, fmt(v['compulsory'] / p, 0), fmt(v['eager'] / p, 0),
                         fmt(v['flops'] / p, 0),
                         fmt(v['flops'] / v['compulsory'] if v['compulsory'] else float('nan'))])
    write_csv(out, 'traffic', header, rows)
    return header, rows


def table_efficiency(D, out, n=256):
    header = ['case', 'stage', 'ms', 'GB/s', '% of bandwidth', 'GFLOP/s']
    rows = []
    for case in CASES:
        for e in stage_efficiency(D, case, n):
            rows.append([CASE_LABEL[case], e['stage'], fmt(e['ms']), fmt(e['GBs'], 0),
                         fmt(e['pct_bw'], 0), fmt(e['GFLOPs'], 0)])
    write_csv(out, 'efficiency', header, rows)
    return header, rows


# -- report --------------------------------------------------------------------------

def main(d):
    setup_tex()
    D = Data(d)
    out = os.path.join(d, 'report')
    os.makedirs(out, exist_ok=True)
    figs = {'ceil': fig_ceilings(D, out), 'cpp': fig_cost_per_point(D, out),
            'mem': fig_step_and_memory(D, out), 'launch': fig_launch(D, out),
            'stages': fig_stages(D, out), 'layers': fig_layers(D, out),
            'tel': fig_telemetry(D, out), 'cans': fig_cans(D, out)}
    figs['eff'], figs['roof'] = fig_efficiency(D, out)
    tm = table_main(D, out)
    tc = table_correctness(D, out)
    tt = table_traffic(D, out)
    te = table_efficiency(D, out)
    md = render(D, figs, tm, tc, tt, te)
    with open(os.path.join(out, 'report.md'), 'w') as f:
        f.write(md)
    print('wrote', os.path.join(out, 'report.md'))


def img(f, caption):
    return f'![{caption}]({f})\n\n*{caption}*\n\n' if f else ''


def render(D, figs, tm, tc, tt, te):
    m = (D.ceil or {}).get('metadata') or (read_jsonl(os.path.join(D.dir, 'results.jsonl')) and {})
    c = (D.ceil or {}).get('summary', {})
    ov = (D.ceil or {}).get('overheads', {})
    s = '# TorChannel on one GPU: cost, size scaling and GPU usage\n\n'
    s += ('This report measures how the cost of a time step of TorChannel grows with the grid, '
          'how long a simulation takes, and how well the GPU is used. Every number in it was '
          'measured on the machine described below, with the code at the commit given there.\n\n')
    s += '## 1. Solver, cases and machine\n\n'
    s += ('TorChannel solves the incompressible Navier-Stokes equations on a staggered grid, '
          'periodic in x and y and bounded by walls in z. Advection and the wall-parallel '
          'diffusion are explicit (Adams-Bashforth 2); the wall-normal diffusion is implicit '
          '(Crank-Nicolson, a tridiagonal solve per grid column); the pressure is found with FFTs '
          'in x and y and a direct solve in z. It is written in Python with PyTorch and runs '
          'entirely on the GPU; the hot kernels are generated by torch.compile, and the pressure '
          'solve is replayed from a CUDA graph.\n\n')
    s += ('Three cases, each adding one component to the previous, so that the cost of each '
          'component can be read off:\n\n'
          '- **Channel DNS**: a closed channel at bulk Reynolds number 6882 (friction Reynolds '
          'number about 395), grid stretched towards both walls, no subgrid model.\n'
          '- **Channel LES**: the same with the WALE subgrid model.\n'
          '- **Urban LES**: WALE over a staggered array of cubes (plan density 0.25, height h) '
          'aligned with the grid, free-slip lid at 4h, friction Reynolds number 500 based on h.\n\n'
          'Each case runs on N x N x N grids from a developed turbulent field, with the time step '
          f'set by a CFL number of {CFL}. Three precisions: fp64 throughout; *mixed* (fp32 fields, '
          'fp64 for the pressure solve where its conditioning needs it, fp64 for every '
          'accumulated statistic); and fp32.\n\n')
    if m:
        s += md_table(['', ''], [
            ['GPU', f"{m.get('gpu')} ({m.get('sm_count')} SMs, compute capability {m.get('capability')})"],
            ['memory', f"{fmt(m.get('gpu_memory_gb'), 0)} GB, shared by CPU and GPU"],
            ['CPU', m.get('cpu')], ['driver / CUDA', f"{m.get('driver')} / {m.get('cuda_runtime')}"],
            ['PyTorch / Triton / Python', f"{m.get('torch')} / {m.get('triton')} / {m.get('python')}"],
            ['code', f"commit {m.get('git_commit', '')[:12]}"], ['date', m.get('time')]])
    s += '\n## 2. What the machine can do\n\n'
    if c:
        s += ('Each efficiency figure below is a fraction of a ceiling measured on this machine, '
              'not of a datasheet value.\n\n')
        s += md_table(['ceiling', 'measured'], [
            ['memory bandwidth (best of copy and triad, 1 GiB arrays)', f"{fmt(c['bw_GBs'], 0)} GB/s"],
            ['fp32 fused multiply-add', f"{fmt(c['fp32_GFLOPs'], 0)} GFLOP/s"],
            ['fp64 fused multiply-add', f"{fmt(c['fp64_GFLOPs'], 0)} GFLOP/s"],
            ['fp32 / fp64 ratio', fmt(c['fp32_over_fp64'], 0)],
            ['CPU cost of launching a kernel (PyTorch)', f"{fmt(ov.get('torch_launch_cpu_us'), 1)} us"],
            ['CPU cost of launching a Triton kernel', f"{fmt(ov.get('triton_launch_cpu_us'), 1)} us"],
            ['kernel inside a CUDA graph', f"{fmt(ov.get('graph_kernel_us'), 1)} us"],
            ['GPU to CPU round trip (.item())', f"{fmt(ov.get('round_trip_us'), 1)} us"]])
        s += ('\nA time step of this solver is a sequence of stencils, FFTs and tridiagonal sweeps '
              'that do few operations per value they read, so memory bandwidth, not arithmetic, '
              'is expected to be the ceiling that matters (section 5 checks this stage by stage).')
        ratios = [a['ms_per_step'] / b['ms_per_step'] for a in D.ok for b in D.ok
                  if a['precision'] == 'float64' and b['precision'] == 'float32'
                  and a['layer'] == b['layer'] == PRODUCTION_LAYER
                  and a['case'] == b['case'] and a['n'] == b['n']]
        if ratios:
            s += (f' Measured over every case and grid, an fp64 step costs '
                  f'{fmt(statistics.median(ratios))} times an fp32 one (median; range '
                  f'{fmt(min(ratios))} to {fmt(max(ratios))}), against a '
                  f"{fmt(c['fp32_over_fp64'], 0)}-fold gap in arithmetic rate and a 2-fold gap in "
                  'bytes per value.')
        s += '\n\n'
        s += img(figs['ceil'], 'Copy bandwidth against array size: small arrays live in the cache.')
    s += '## 3. How the measurements were made\n\n'
    s += ('- One configuration (case, grid, precision, speed layer) per process, nothing else '
          'running on the machine, in shuffled order; one fixed configuration repeated at the '
          'start, the middle and the end measures any drift of the machine.\n'
          '- Statistics, output and the adaptive time step are off during the timing; their '
          'cost in the real time loop is measured separately (section 7).\n'
          '- Time per step: the median of 5 blocks of back-to-back steps (10 to 200 steps a '
          'block, about one second each), after the compilation and 40 warm-up steps.\n'
          '- CPU launch time against GPU time: 20 single steps, each synchronised.\n'
          '- Memory: the peak allocated by PyTorch.\n'
          '- Time per stage: each part of a step bracketed by synchronisations (their total is '
          'slightly above the free-running step).\n'
          '- Bytes and flops per stage: counted from the operations of three steps, run unfused. '
          '*Compulsory* bytes are what a perfectly fused stage must still move: every array that '
          'existed before the stage and is read in it, once, and every array it leaves behind.\n'
          '- GPU clock, power and temperature: sampled every 100 ms throughout.\n\n')
    s += '## 4. Cost of a step and size scaling\n\n'
    s += img(figs['cpp'], 'Cost per grid point per step against grid size.')
    s += img(figs['mem'], 'Time per step and peak memory against the number of grid points.')
    s += md_table(*tm) + '\n'
    s += ('*Wall s per unit*: wall-clock seconds per unit of simulated time, at the CFL time step '
          'of the developed flow (channel: delta/U_b; urban: h/u_tau). *h per 100 units*: hours for '
          '100 such units, a typical averaging window for converged statistics.\n\n')
    s += '## 5. How well the GPU is used\n\n'
    s += img(figs['launch'], 'CPU time to launch a step against GPU time to run it. Near 1, the '
                             'CPU is the limit; well below 1, the GPU is busy all the time.')
    s += img(figs['stages'], 'Share of each part of a step.')
    if te[1]:
        s += md_table(*te) + '\n'
    s += img(figs['eff'], 'Achieved bandwidth of each stage (compulsory bytes / time) as a '
                          'fraction of the measured bandwidth.')
    s += img(figs['roof'], 'Roofline: achieved arithmetic rate of each stage against its '
                           'flops per compulsory byte. Left of the ridge point a stage is '
                           'bound by memory bandwidth, right of it by arithmetic.')
    if tt[1]:
        s += md_table(*tt) + '\n'
    s += ('*Compulsory* against *eager* bytes per point shows how much traffic fusion can remove; '
          'the % of bandwidth shows how close each stage already is to its limit.\n\n')
    s += ('A note on "GPU utilisation": the figure reported by nvidia-smi is the fraction of time '
          'any kernel is running. It reads close to 100% for a well-fed but inefficient code just '
          'as for an efficient one, so this report uses achieved bandwidth instead.\n\n')
    s += img(figs['tel'], 'SM clock and power through the benchmark; grey: timed sections.')
    if D.sentinel:
        s += md_table(['sentinel run', 'ms/step', 'SM MHz'],
                      [[r['tag'], fmt(r.get('ms_per_step')), fmt(telemetry.window(
                          D.tel, r.get('unix_timed_start', 0), r.get('unix_timed_end', 0)).get(
                          'sm_clock_mhz'), 0)] for r in D.sentinel])
    s += '\n## 6. What compilation and CUDA graphs buy\n\n'
    s += img(figs['layers'], 'Time per step without and with each speed layer (mixed precision).')
    s += '## 7. Cost of the periodic tasks of a real run\n\n'
    lp = [(r['case'], r['loop']) for r in D.ok if r.get('loop')]
    if lp:
        s += md_table(['case', 'loop alone', '+ time-step update every 10', '+ statistics every 20',
                       '+ diagnostics every 200'],
                      [[CASE_LABEL[cs], *(fmt(l[k]) + ' ms' for k in (
                          'loop_alone_ms', 'dt_update_every_10_ms', 'statistics_every_20_ms',
                          'diagnostics_every_200_ms'))] for cs, l in lp])
    s += '\n## 8. Do the fast settings change the answer?\n\n'
    s += ('Every configuration of a case and grid starts from the same field and takes 20 steps '
          'at the same time step; the rms of each velocity component and of the pressure is '
          'compared with fp64 without compilation.\n\n')
    if tc[1]:
        s += md_table(*tc) + '\n'
    if figs['cans']:
        s += '## 9. The same channel in CaNS on the same machine\n\n'
        s += ('CaNS (a Fortran/OpenACC DNS code for the same class of flows) run on the same GPU '
              'with the same grid, the same grid stretching and the same time step, in fp64. CaNS '
              'advances with a three-stage Runge-Kutta scheme (three pressure solves per step) '
              'and TorChannel with Adams-Bashforth 2 (one), so the cost per step also reflects '
              'the different schemes.\n\n')
        s += img(figs['cans'], 'Channel DNS, fp64: TorChannel and CaNS.')
    if D.failed:
        s += '\n## Configurations that did not run\n\n'
        s += md_table(['configuration', 'status', 'reason'],
                      [[r.get('id'), r.get('status'), (r.get('error') or '')[:100]] for r in D.failed])
    s += '\n## Reproducing\n\n'
    s += ('```\nsbatch slurm/bench_scaling_gb10.sh   # ceilings, scaling matrix, traffic, report\n'
          'python scripts/bench/report.py OUT_DIR   # this report from the raw files\n```\n'
          'Raw data: results.jsonl (one row per configuration), ceilings.json, telemetry.csv.\n')
    return s


if __name__ == '__main__':
    main(sys.argv[1])
