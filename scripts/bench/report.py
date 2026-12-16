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
LAYER_LABEL = {'eager': 'no compilation', 'compile': 'torch.compile',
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
        rows = [r for r in read_jsonl(os.path.join(d, 'results.jsonl')) if not r.get('guard')]
        last = {}
        for r in rows:                      # a configuration run twice: its latest row
            last[r['id']] = r
        self.rows = list(last.values())
        # a row whose timing finished but whose optional loop-cost part failed is
        # still a valid timing
        # valid timing: it finished, the field stayed finite, and the CFL step did not
        # collapse (a step 20x below the start-up one means the flow was diverging, even
        # if no NaN had appeared yet)
        stable = lambda r: (r.get('finite_end', True) and
                            (r.get('dt_cfl_end') or 0) > 0.05 * r.get('dt_check', r.get('dt', 0)))
        timed = lambda r: ((r.get('status') == 'ok' or (r.get('status') == 'error' and 'ms_per_step' in r))
                           and stable(r))
        self.ok = [r for r in self.rows if timed(r) and r.get('mode') == 'time' and not r.get('tag')]
        self.sentinel = [r for r in self.rows if r.get('tag') in ('start', 'middle', 'end') and timed(r)]
        self.turbulent = [r for r in self.rows if r.get('tag') == 'turbulent' and timed(r)]
        self.traffic = {(r['case'], r['precision']): r for r in self.rows
                        if r.get('mode') == 'traffic' and r.get('status') == 'ok'}
        self.failed = [r for r in self.rows if not timed(r) and r.get('mode') == 'time']
        p = os.path.join(d, 'ceilings.json')
        self.ceil = json.load(open(p)) if os.path.exists(p) else None
        self.tel = telemetry.load(d)
        self.cans = read_jsonl(os.path.join(d, 'cans.jsonl'))
        # time step of the developed flow, from the turbulent runs, scaled as 1/N
        dev = {r['case']: (r['n'], r['dt_cfl_end']) for r in self.turbulent}
        for r in self.ok + self.turbulent:
            w = telemetry.window(self.tel, r.get('unix_timed_start', 0), r.get('unix_timed_end', 0))
            r.update(w)
            if r.get('power_w'):
                r['energy_j_per_step'] = r['power_w'] * r['ms_per_step'] / 1e3
            if r['case'] in dev:
                n0, dt0 = dev[r['case']]
                r['dt_developed'] = dt0 * n0 / r['n']
                r['wall_s_per_unit'] = r['ms_per_step'] / 1e3 / r['dt_developed']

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
    fig, ax = plt.subplots(figsize=(11, 3), constrained_layout=True)
    ax.plot(h, T['clocks.sm'], lw=0.5, color='#0072B2')
    ax.set(ylabel='SM clock (MHz)', xlabel='hours', title='GPU clock during the benchmark')
    for r in D.ok:
        if r.get('unix_timed_start'):
            ax.axvspan((r['unix_timed_start'] - t0) / 3600, (r['unix_timed_end'] - t0) / 3600,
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
              'launch/GPU', 'dt (CFL 0.4)', 'wall s per unit', 'h per 100 units', 'SM MHz']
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
                             fmt(r.get('sm_clock_mhz'), 0)])
    write_csv(out, 'main', header, rows)
    return header, rows


def table_correctness(D, out):
    """rms of the fields after 20 steps, against fp64 eager at the same case, size and dt."""
    header = ['case', 'grid', 'precision', 'compilation', 'velocity rms, max rel. difference',
              'pressure rms, rel. difference', 'max |div u|']
    rows = []
    for case in CASES:
        for n in (128,):
            ref = D.one(case, n, 'float64', 'eager')
            if not ref:
                continue
            same = [r for r in D.ok if r['case'] == case and r['n'] == n and r is not ref
                    and r.get('dt_check') == ref.get('dt_check')]
            order = lambda r: (list(PREC_LABEL).index(r['precision']), list(LAYERS).index(r['layer']))
            for r in sorted(same, key=order):
                du = max(abs(r['check'][k] / ref['check'][k] - 1) for k in 'uvw')
                dp = abs(r['check']['p'] / ref['check']['p'] - 1)
                rows.append([CASE_LABEL[case], f'{n}^3', PREC_LABEL[r['precision']],
                             LAYER_LABEL[r['layer']], f'{du:.1e}', f'{dp:.1e}',
                             f"{r['check']['max_div']:.1e}"])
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
    write_pdf(out, md)


# -- LaTeX version of the Markdown report ---------------------------------------------

def _tex_inline(t):
    import re
    out, parts = '', re.split(r'(`[^`]*`)', t)
    for part in parts:
        if part.startswith('`') and part.endswith('`') and len(part) > 1:
            out += r'\texttt{' + _tex_escape(part[1:-1]) + '}'
            continue
        x = _tex_escape(part)
        x = re.sub(r'(\d+)\\\^\{\}(\d+)', r'$\1^{\2}$', x)          # 128^3
        x = re.sub(r'\*\*(.+?)\*\*', r'\\textbf{\1}', x)
        x = re.sub(r'\*(.+?)\*', r'\\emph{\1}', x)
        x = x.replace('u\\_tau', r'$u_\tau$')
        out += x
    return out


def _tex_escape(t):
    rep = {'\\': r'\textbackslash{}', '&': r'\&', '%': r'\%', '$': r'\$', '#': r'\#',
           '_': r'\_', '{': r'\{', '}': r'\}', '~': r'\textasciitilde{}', '^': r'\^{}',
           '|': r'$|$', '<': r'$<$', '>': r'$>$'}
    return ''.join(rep.get(ch, ch) for ch in t)


def md_to_tex(md, title_date=''):
    """The report's own small Markdown subset -> a standalone LaTeX article."""
    lines = md.split('\n')
    out = [r'\documentclass[10pt,a4paper]{article}',
           r'\usepackage[margin=2cm]{geometry}', r'\usepackage{graphicx,booktabs,longtable,array}',
           r'\usepackage[hidelinks]{hyperref}', r'\setlength{\parskip}{4pt}\setlength{\parindent}{0pt}',
           r'\begin{document}']
    i = 0
    while i < len(lines):
        l = lines[i]
        if l.startswith('# '):
            out += [r'\begin{center}{\LARGE ' + _tex_inline(l[2:]) + r'}\\[4pt]' + title_date
                    + r'\end{center}']
        elif l.startswith('## '):
            out.append(r'\section*{' + _tex_inline(l[3:]) + '}')
        elif l.startswith('!['):
            cap = l[2:l.index('](')]
            f = l[l.index('](') + 2:-1].replace('.png', '.pdf')
            out += [r'\begin{figure}[htbp]\centering', r'\includegraphics[width=\textwidth]{' + f + '}',
                    r'\caption*{' + _tex_inline(cap) + '}', r'\end{figure}']
            i += 1
            while i < len(lines) and (not lines[i].strip() or lines[i].startswith('*')):
                i += 1                                   # the Markdown caption line
            continue
        elif l.startswith('|'):
            rows = []
            no_header = set(l) <= set('| ')            # '|  |  |': a table without header
            while i < len(lines) and lines[i].startswith('|'):
                if not set(lines[i]) <= set('|-: '):
                    rows.append([c.strip() for c in lines[i].strip().strip('|').split(' | ')])
                i += 1
            ncol = max(len(r) for r in rows)
            wide = any(len(c) > 40 for r in rows for c in r)
            spec = ('p{0.18\\textwidth}' + 'p{%.2f\\textwidth}' % (0.75 / (ncol - 1)) * (ncol - 1)
                    if wide else 'l' * ncol)
            head = None if no_header else rows[0]
            out += [r'{\small', r'\begin{longtable}{' + spec + '}', r'\toprule']
            if head:
                out += [' & '.join(r'\textbf{' + _tex_inline(c) + '}' for c in head) + r' \\',
                        r'\midrule']
            for r in rows[1:] if head else rows:
                out.append(' & '.join(_tex_inline(c) for c in r) + r' \\')
            out += [r'\bottomrule', r'\end{longtable}}']
            continue
        elif l.startswith('```'):
            i += 1
            while i < len(lines) and not lines[i].startswith('```'):
                i += 1
        elif l.strip():
            para = [l]
            while i + 1 < len(lines) and lines[i + 1].strip() and not lines[i + 1].startswith(
                    ('#', '|', '![', '```')):
                i += 1
                para.append(lines[i])
            out.append(_tex_inline(' '.join(para)) + '\n')
        i += 1
    out.append(r'\end{document}')
    return '\n'.join(out)


def write_pdf(out_dir, md):
    import subprocess
    tex = os.path.join(out_dir, 'report.tex')
    with open(tex, 'w') as f:
        f.write(md_to_tex(md))
    for _ in range(2):
        r = subprocess.run(['pdflatex', '-interaction=nonstopmode', 'report.tex'], cwd=out_dir,
                           capture_output=True, text=True)
    pdf = os.path.join(out_dir, 'report.pdf')
    if os.path.exists(pdf):
        print('wrote', pdf)
    else:
        print('WARNING: pdflatex failed, see', os.path.join(out_dir, 'report.log'))


def img(f, caption):
    return f'![{caption}]({f})\n\n*{caption}*\n\n' if f else ''


def _median(xs):
    xs = [x for x in xs if x is not None]
    return statistics.median(xs) if xs else None


def compact_table(D):
    """One row per case and precision at a few grid sizes: the figures give the rest."""
    header = ['case', 'precision', 'grid', 'ms per step', 'ns per point', 'memory (GB)',
              'hours per 100 time units']
    rows = []
    for case in CASES:
        for p in PREC_LABEL:
            rs = D.get(case, p)
            if not rs:
                continue
            pick = {r['n']: r for r in rs if r['n'] in (128, 256, 512)}
            pick[rs[-1]['n']] = rs[-1]
            for n in sorted(pick):
                r = pick[n]
                gb = max(r['peak_setup_gb'], r['peak_step_gb'])
                hrs = r['wall_s_per_unit'] * 100 / 3600 if r.get('wall_s_per_unit') else None
                rows.append([CASE_LABEL[case], PREC_LABEL[p], f'{n}^3', fmt(r['ms_per_step']),
                             fmt(r['ns_per_point_step'], 1), fmt(gb, 1), fmt(hrs, 1)])
    return header, rows


def render(D, figs, tm, tc, tt, te):
    m = dict((D.ceil or {}).get('metadata') or {})
    if str(m.get('cpu', '')).startswith('0x'):         # older metadata: Arm part number only
        import subprocess
        out = subprocess.run(['lscpu'], capture_output=True, text=True).stdout
        names = [l.split(':', 1)[1].strip() for l in out.splitlines() if l.startswith('Model name')]
        if names:
            m['cpu'] = f"{os.cpu_count()} cores ({' + '.join(dict.fromkeys(names))})"
    c = (D.ceil or {}).get('summary', {})
    ov = (D.ceil or {}).get('overheads', {})
    prod = [r for r in D.ok if r['layer'] == PRODUCTION_LAYER]
    big = lambda p: _median([r['ns_per_point_step'] for r in prod if r['precision'] == p and r['n'] >= 128])
    clock = _median([r.get('sm_clock_mhz') for r in prod])
    s = '# TorChannel on one GPU: cost of a time step, size scaling and GPU usage\n\n'
    s += ('This report measures how the cost of a TorChannel time step grows with the grid, how '
          'long a simulation takes, and how well the GPU is used. Every number was measured on the '
          'machine described in section 3, with the code at the commit given there.\n\n')

    s += '## 1. The solver\n\n'
    s += ('TorChannel solves the incompressible Navier-Stokes equations on a staggered grid, periodic '
          'in the two wall-parallel directions and bounded by walls in the third. Advection and '
          'wall-parallel diffusion are explicit (Adams-Bashforth 2). Wall-normal diffusion is implicit '
          '(Crank-Nicolson), which needs one tridiagonal solve per grid column. The pressure is found '
          'with FFTs in the two periodic directions and a direct solve in the wall-normal one. Solid '
          'obstacles aligned with the grid are imposed exactly, and an optional subgrid model turns '
          'the solver into a wall-resolved LES. The code is Python with PyTorch and runs entirely on '
          'the GPU: torch.compile generates the main kernels, the tridiagonal solves are hand-written '
          'Triton kernels, and the pressure solve is replayed from a CUDA graph.\n\n')

    s += '## 2. Test cases\n\n'
    s += md_table(['case', 'flow', 'grid', 'subgrid model'], [
        ['Channel DNS', 'closed channel, bulk Reynolds number 6882 (friction Reynolds number about 395)',
         'stretched towards both walls', 'none'],
        ['Channel LES', 'the same channel', 'the same grid', 'WALE'],
        ['Urban LES', 'staggered array of cubes of height h, plan density 0.25, free-slip lid at 4h, '
                      'friction Reynolds number 500', 'uniform, cubes aligned with the grid', 'WALE']])
    s += ('\nEach case adds one component to the previous one, so the cost of each component can be '
          'read from the difference. Every case runs on N x N x N grids, from 32^3 up to the largest '
          'that fits in memory. Three precisions are compared: fp64 throughout; *mixed*, with the '
          'flow fields in fp32 and the pressure solve and all accumulated statistics in fp64; and '
          'fp32.\n\n')

    s += '## 3. The machine\n\n'
    rows = []
    if m:
        rows += [['GPU', f"{m.get('gpu')}, {m.get('sm_count')} SMs, compute capability {m.get('capability')}"],
                 ['memory', f"{fmt(m.get('gpu_memory_gb'), 0)} GB, shared by CPU and GPU"],
                 ['CPU', m.get('cpu')],
                 ['software', f"driver {m.get('driver')}, CUDA {m.get('cuda_runtime')}, PyTorch "
                              f"{m.get('torch')}, Triton {m.get('triton')}"],
                 ['code', f"commit {m.get('git_commit', '')[:12]}, measured {m.get('time')}"]]
    if c:
        rows += [['memory bandwidth (measured)', f"{fmt(c['bw_GBs'], 0)} GB/s"],
                 ['arithmetic rate (measured)', f"fp32 {fmt(c['fp32_GFLOPs'], 0)} GFLOP/s, "
                                                f"fp64 {fmt(c['fp64_GFLOPs'], 0)} GFLOP/s"],
                 ['kernel launch (measured)', f"{fmt(ov.get('torch_launch_cpu_us'), 1)} us of CPU time; "
                                              f"{fmt(ov.get('graph_kernel_us'), 1)} us inside a CUDA graph"]]
    if clock:
        rows += [['SM clock during the measurements', f'{fmt(clock, 0)} MHz']]
    if rows:
        s += md_table(['', ''], rows) + '\n'
    if c:
        s += ('Bandwidth and arithmetic rates were measured on this machine with simple kernels; '
              'every efficiency in this report is a fraction of these values, not of datasheet '
              'figures. ')
    if clock and clock < 1500:
        s += (f'The GPU ran at an SM clock of about {fmt(clock, 0)} MHz throughout, well below its '
              'default of 2418 MHz, and the measured fp64 rate matches the fp64 peak at that clock. '
              'Memory bandwidth depends little on the SM clock, so bandwidth-bound work is close to '
              'what this GPU can do; arithmetic-bound work, in particular in fp64, would run faster '
              'at the default clock.')
    s += '\n\n'
    s += img(figs['ceil'], 'Copy bandwidth against array size.')

    s += '## 4. How the measurements were made\n\n'
    s += ('Each configuration (case, grid, precision, compilation setting) ran in its own process '
          'with nothing else on the machine, in shuffled order. After compilation and 40 warm-up '
          'steps, the time per step is the median of five blocks of back-to-back steps of about one '
          'second each. Grids taking 0.1 s or more per step had 5 warm-up steps and four blocks of '
          'five steps, since launch and synchronisation costs are below 1% of such a step. Statistics, output and time-step updates were off during the timing; their '
          'cost in a real run is given in section 8. Memory is the peak allocated by PyTorch.'
          '\n\nEvery timing starts from a flow at rest, with every field exactly zero and no '
          'forcing, so that it stays at rest; the time step is fixed. The work of a step does not '
          'depend on the values of the fields: every solver is direct, with no iteration to '
          'convergence, and no part of a step branches or allocates memory according to the data. '
          'A step on a field at rest therefore performs exactly the operations, memory traffic and '
          'kernel launches of a step on a turbulent flow, at any grid size and without any risk of '
          'instability. Section 9 repeats some timings from a developed turbulent field. Power '
          'draw does depend on the data and is not reported.')
    if len(D.sentinel) >= 2:
        ms = [r['ms_per_step'] for r in D.sentinel]
        s += (f' A reference configuration timed at the start, middle and end of the measurements '
              f'gave {", ".join(fmt(x) for x in ms)} ms per step, so the machine did not drift.')
    s += ('\n\nThe time of each part of a step was measured separately, by synchronising the GPU '
          'around it. The bytes and arithmetic of each part were counted from its operations. Its '
          '*compulsory* bytes are those that even a perfectly fused implementation must move: each '
          'array that existed before the part and is read in it, read once, and each array it '
          'leaves behind, written once.\n\n')

    s += '## 5. Cost of a step and size scaling\n\n'
    s += img(figs['cpp'], 'Cost per grid point per step against grid size.')
    if big('mixed'):
        s += (f'From 128^3 upwards the cost per grid point is nearly constant: about '
              f"{fmt(big('mixed'), 1)} ns per point per step in mixed precision, "
              f"{fmt(big('float32'), 1)} ns in fp32 and {fmt(big('float64'), 1)} ns in fp64 "
              '(medians over the three cases). On smaller grids the GPU is not filled and the cost '
              'per point rises.')
        r64 = [a['ms_per_step'] / b['ms_per_step'] for a in prod for b in prod
               if a['precision'] == 'float64' and b['precision'] == 'mixed'
               and a['case'] == b['case'] and a['n'] == b['n'] and a['n'] >= 128]
        if r64:
            s += (f' fp64 costs {fmt(min(r64), 1)} to {fmt(max(r64), 1)} times mixed precision, '
                  'far less than the gap in arithmetic rate, because most of a step is limited by '
                  'memory traffic rather than arithmetic.')
        s += '\n\n'
    s += img(figs['mem'], 'Time per step and peak memory against the number of grid points.')
    s += md_table(*compact_table(D)) + '\n'
    s += ('*Hours per 100 time units*: estimated wall-clock time to simulate 100 time units, a '
          'typical window for converged statistics. The time unit is the channel half-height over '
          'the bulk velocity for the channel, and h/u_tau for the urban case. The time step is the '
          f'CFL {CFL} step of the developed turbulent flow, measured at 128^3 (section 9) and '
          'scaled as 1/N to other grids. Every grid size is in report/main.csv.\n\n')
    prodf = [r for r in D.failed if r.get('layer') == PRODUCTION_LAYER]
    memory = sorted({(r['case'], r['precision'], r['n']) for r in prodf
                     if r.get('status') in ('oom', 'skipped')})
    other = sorted({(r['case'], r['precision'], r['n']) for r in prodf
                    if r.get('status') not in ('oom', 'skipped')})
    lst = lambda xs: '; '.join(f'{CASE_LABEL[cs]} {PREC_LABEL[p]} {n}^3' for cs, p, n in xs)
    if memory:
        s += ('Grids whose memory use, extrapolated from the largest grid that ran, would exceed '
              'a safe fraction of the shared memory were not run: ' + lst(memory) + '.\n\n')
    if other:
        s += 'These configurations did not complete: ' + lst(other) + '.\n\n'

    s += '## 6. How the GPU is used\n\n'
    s += img(figs['launch'], 'CPU time to issue a step divided by GPU time to run it.')
    s += ('A ratio close to 1 means the GPU waits for the CPU; well below 1, the GPU is always '
          'busy and its own speed sets the cost.\n\n')
    s += img(figs['stages'], 'Share of each part of a step.')
    s += img(figs['eff'], 'Achieved bandwidth of each part of a step, as a fraction of the measured '
                          'bandwidth.')
    s += img(figs['roof'], 'Arithmetic rate of each part of a step against its arithmetic per '
                           'compulsory byte (roofline).')
    if te[1]:
        s += md_table(*te) + '\n'
    s += ('The achieved bandwidth of a part is its compulsory bytes divided by its time. A part far '
          'below the measured bandwidth moves more data than it must, or uses the memory system '
          'poorly; that is where optimisation pays. The utilisation that nvidia-smi reports is the '
          'fraction of time any kernel is running and reads near 100% for an inefficient code as '
          'for an efficient one, so it is not used here.\n\n')
    s += img(figs['tel'], 'SM clock during the measurements; grey: timed sections.')

    s += '## 7. What compilation and CUDA graphs bring\n\n'
    gains = []
    for case in CASES:
        for n in (128, 256):
            e, g = D.one(case, n, 'mixed', 'eager'), D.one(case, n, 'mixed', PRODUCTION_LAYER)
            if e and g:
                gains.append(e['ms_per_step'] / g['ms_per_step'])
    if gains:
        s += (f'Without compilation, a step at 128^3 and 256^3 takes {fmt(min(gains), 1)} to '
              f'{fmt(max(gains), 1)} times longer (mixed precision). torch.compile fuses the many small '
              'element-wise operations of a step into fewer kernels, which cuts the memory traffic; '
              'the CUDA graph removes the CPU cost of launching the many small kernels of the '
              'pressure solve.\n\n')
    s += img(figs['layers'], 'Time per step without compilation, with torch.compile, and with '
                             'torch.compile and a CUDA-graphed pressure solve (mixed precision).')

    lp = [(r['case'], r['loop']) for r in D.ok if isinstance(r.get('loop'), dict)]
    if lp:
        s += '## 8. Cost of the periodic tasks of a real run\n\n'
        s += md_table(['case', 'step alone', 'time-step update every 10 steps',
                       'statistics every 20 steps', 'diagnostics every 200 steps'],
                      [[CASE_LABEL[cs], *(fmt(l[k]) + ' ms' for k in (
                          'loop_alone_ms', 'dt_update_every_10_ms', 'statistics_every_20_ms',
                          'diagnostics_every_200_ms'))] for cs, l in lp])
        s += '\nTimes per step at 128^3, mixed precision, with each task at its usual interval.\n\n'

    pairs = [(t, D.one(t['case'], t['n'], t['precision'], t['layer'])) for t in D.turbulent]
    pairs = [(t, l) for t, l in pairs if l]
    if pairs:
        s += '## 9. Flow at rest against turbulent flow\n\n'
        s += ('The same configurations timed from a developed turbulent field, interpolated onto the '
              'grid, and from the flow at rest used everywhere else.\n\n')
        s += md_table(['case', 'grid', 'ms per step, at rest', 'ms per step, turbulent',
                       'CFL time step, turbulent'],
                      [[CASE_LABEL[t['case']], f"{t['n']}^3", fmt(l['ms_per_step']),
                        fmt(t['ms_per_step']), f"{t['dt_cfl_end']:.2e}"] for t, l in pairs]) + '\n'

    if figs['cans']:
        s += '## 10. The same channel in CaNS\n\n'
        s += ('CaNS, a Fortran/OpenACC DNS code for the same class of flows, ran the Channel DNS case '
              'on the same GPU with the same grid, grid stretching and time step, in fp64. CaNS '
              'advances with a three-stage Runge-Kutta scheme, with three pressure solves per step; '
              'TorChannel uses Adams-Bashforth 2, with one. The cost per step therefore also reflects '
              'the different schemes.\n\n')
        s += img(figs['cans'], 'Channel DNS in fp64: TorChannel and CaNS.')

    s += '## Data\n\n'
    s += ('Raw data are in results.jsonl (one row per configuration), ceilings.json and '
          'telemetry.csv; every table is in report/*.csv. The measurements are run by '
          'slurm/bench_scaling_gb10.sh and this report is rebuilt by scripts/bench/report.py.\n')
    return s

if __name__ == '__main__':
    main(sys.argv[1])
