"""Figures, tables and a Markdown report from a benchmark folder.

    module load texlive
    python scripts/bench/report.py OUT_DIR

Reads OUT_DIR/results.jsonl, ceilings.json, telemetry.csv and, if present,
cans.jsonl (scripts/bench/cans). Writes OUT_DIR/report/: report.tex and report.pdf, the figures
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
    present = set(stage_order(D))
    keys = [k for k in STEP_ORDER if k in present]
    bars = [(case, n, D.one(case, n)) for case in CASES for n in (64, 128, 256)]
    bars = [(c, n, r) for c, n, r in bars if r and r.get('stages_ms')]
    if not bars:
        return None
    fig, ax = plt.subplots(figsize=(10, 0.45 * len(bars) + 2.6), constrained_layout=True)
    for i, (case, n, r) in enumerate(bars):
        left = 0.0
        tot = r['stages_ms']['total']
        for j, k in enumerate(keys):
            v = 100 * r['stages_ms'].get(k, 0.0) / tot
            ax.barh(i, v, left=left, color=STAGE_COLOR[STEP_ORDER.index(k)],
                    label=tex(f'{STEP_ORDER.index(k) + 1}. {k}') if i == 0 else None)
            left += v
    ax.set_yticks(range(len(bars)))
    ax.set_yticklabels([f'{CASE_LABEL[c]}, ${n}^3$' for c, n, _ in bars], fontsize=13)
    ax.tick_params(axis='x', labelsize=13)
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel(tex('% of the GPU time of one step'), fontsize=13)
    ax.set_title('Where a step spends its time', fontsize=14)
    ax.legend(frameon=False, fontsize=12, ncol=3, loc='upper center', bbox_to_anchor=(0.5, -0.13),
              handlelength=1.2, columnspacing=1.2)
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


def fig_roofline(D, out, n=256):
    """One panel per case; each part of a step is a dot labelled with its number in STEP_ORDER."""
    data = {c: stage_efficiency(D, c, n) for c in CASES}
    data = {c: e for c, e in data.items() if e}
    if not data:
        return None
    c = D.ceil['summary']
    x = np.logspace(-2, 2.5, 200)
    fig, axs = plt.subplots(1, len(data), figsize=(3.0 * len(data), 3.2), sharey=True,
                            constrained_layout=True, squeeze=False)
    for ax, (case, es) in zip(axs[0], data.items()):
        ax.loglog(x, np.minimum(c['fp32_GFLOPs'], D.bw * x), color='k', lw=1,
                  label='bandwidth / fp32 peak')
        ax.loglog(x, np.minimum(c['fp64_GFLOPs'], D.bw * x), color='k', lw=1, ls='--',
                  label='fp64 peak')
        for e in es:
            if e['stage'] not in STEP_ORDER:
                continue
            k = STEP_ORDER.index(e['stage'])
            ax.plot(e['intensity'], e['GFLOPs'], 'o', ms=5, color=STAGE_COLOR[k], mec='k', mew=0.4)
            ax.annotate(str(k + 1), (e['intensity'], e['GFLOPs']), xytext=(4, 3),
                        textcoords='offset points', fontsize=9)
        ax.set(xlabel='flops per compulsory byte', title=CASE_LABEL[case], ylim=(0.3, 1e4),
               xlim=(1e-2, 3e2))
    axs[0][0].set_ylabel('GFLOP/s')
    axs[0][0].legend(frameon=False, fontsize=8, loc='upper left')
    return save(fig, out, 'roofline')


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
    figs = {'cpp': fig_cost_per_point(D, out),
            'mem': fig_step_and_memory(D, out), 'launch': fig_launch(D, out),
            'stages': fig_stages(D, out), 'layers': fig_layers(D, out),
            'cans': fig_cans(D, out)}
    figs['roof'] = fig_roofline(D, out)
    table_main(D, out)                  # every configuration, as CSV
    table_traffic(D, out)
    table_efficiency(D, out)
    write_pdf(out, render_tex(D, figs))


# -- the report: LaTeX, written directly ------------------------------------------------

# the parts of a step, in the order they run
STEP_ORDER = ['boundary conditions', 'explicit half of z diffusion', 'advection, xy diffusion',
              'LES model', 'obstacles: body force', 'implicit z diffusion',
              'obstacles: zero velocity inside', 'bulk velocity', 'divergence', 'pressure solve',
              'pressure gradient', 'everything else']
# one distinct colour per part (Tableau 10 + two), 'everything else' in grey
STAGE_COLOR = ['#4E79A7', '#A0CBE8', '#F28E2B', '#E15759', '#9C755F', '#59A14F', '#B07AA1',
               '#EDC948', '#76B7B2', '#1F3A5F', '#FF9DA7', '#BAB0AC']
SHORT = {'channel-dns': 'DNS', 'channel-les': 'LES', 'urban-les': 'Urban'}


def _e(t):
    """Escape plain text for LaTeX."""
    rep = {'\\': r'\textbackslash{}', '&': r'\&', '%': r'\%', '$': r'\$', '#': r'\#',
           '_': r'\_', '{': r'\{', '}': r'\}', '~': r'\textasciitilde{}', '^': r'\^{}'}
    return ''.join(rep.get(ch, ch) for ch in str(t))


def _fig(f, caption, width=r'\textwidth'):
    if not f:
        return ''
    return ('\\begin{figure}[H]\\centering\n'
            f'\\includegraphics[width={width}]{{{f.replace(".png", ".pdf")}}}\n'
            f'\\caption{{{caption}}}\n\\end{{figure}}\n\n')


def _table(spec, head, rows, caption):
    """A booktabs table in a float pinned in place (never split across pages); head=None: no header."""
    if head and not head.rstrip().endswith('\\\\'):
        head += ' \\\\'
    top = f'{head}\n\\midrule\n' if head else ''
    body = '\n'.join(rows)
    return ('\\begin{table}[H]\\centering\\small\n'
            f'\\caption{{{caption}}}\n\\begin{{tabular}}{{{spec}}}\n\\toprule\n{top}'
            f'{body}\n\\bottomrule\n\\end{{tabular}}\n\\end{{table}}\n\n')


def _median(xs):
    xs = [x for x in xs if x is not None]
    return statistics.median(xs) if xs else None


def _machine(D):
    m = dict((D.ceil or {}).get('metadata') or {})
    if str(m.get('cpu', '')).startswith('0x'):         # older metadata: Arm part number only
        import subprocess
        out = subprocess.run(['lscpu'], capture_output=True, text=True).stdout
        names = [l.split(':', 1)[1].strip() for l in out.splitlines() if l.startswith('Model name')]
        if names:
            m['cpu'] = f"{os.cpu_count()} cores ({' + '.join(dict.fromkeys(names))})"
    return m


def tab_scaling(D):
    """Per case: time per step in the three precisions, memory and hours, at a few grids."""
    rows = []
    for k, case in enumerate(CASES):
        largest = {D.get(case, p)[-1]['n'] for p in PREC_LABEL if D.get(case, p)}
        ns = sorted({r['n'] for p in PREC_LABEL for r in D.get(case, p)
                     if r['n'] in (128, 256, 512) or r['n'] in largest})
        if not ns:
            continue
        if k:
            rows.append('\\midrule')
        rows.append(f'\\multicolumn{{6}}{{l}}{{\\textit{{{CASE_LABEL[case]}}}}} \\\\')
        for n in ns:
            ms = [D.one(case, n, p) for p in PREC_LABEL]
            mx = D.one(case, n, 'mixed')
            gb = max(mx['peak_setup_gb'], mx['peak_step_gb']) if mx else None
            hrs = mx['wall_s_per_unit'] * 100 / 3600 if mx and mx.get('wall_s_per_unit') else None
            cells = [fmt(r['ms_per_step'], 1) if r else '--' for r in ms]
            rows.append(f'${n}^3$ & ' + ' & '.join(cells) + f' & {fmt(gb, 1)} & {fmt(hrs, 1)} \\\\')
    head = (r' & \multicolumn{3}{c}{ms per step} & GB & hours \\ \cmidrule(lr){2-4}'
            '\n$N^3$ & fp64 & mixed & fp32 & mixed & mixed \\\\')
    return _table('lrrrrr', head, rows, 'Time per step, peak memory and hours per 100 time units.')


def tab_stages(D, n=256):
    data = {c: {e['stage']: e for e in stage_efficiency(D, c, n)} for c in CASES}
    data = {c: v for c, v in data.items() if v}
    if not data:
        return ''
    cs = list(data)
    rows = []
    for k, st in enumerate(STEP_ORDER):
        if not any(st in data[c] for c in cs):
            continue
        ms = [fmt(data[c][st]['ms'], 1) if st in data[c] else '--' for c in cs]
        bw = [fmt(data[c][st]['pct_bw'], 0) if st in data[c] else '--' for c in cs]
        rows.append(f'{k + 1} & {_e(st)} & ' + ' & '.join(ms + bw) + ' \\\\')
    tot = [fmt(D.one(c, n)['stages_ms']['total'], 1) for c in cs]
    rows += ['\\midrule', ' & step & ' + ' & '.join(tot + ['--'] * len(cs)) + ' \\\\']
    k = len(cs)
    head = (f' & & \\multicolumn{{{k}}}{{c}}{{ms}} & \\multicolumn{{{k}}}{{c}}{{\\% of bandwidth}} \\\\ '
            f'\\cmidrule(lr){{3-{k + 2}}}\\cmidrule(lr){{{k + 3}-{2 * k + 2}}}\n'
            '\\# & part of the step & ' + ' & '.join([SHORT[c] for c in cs] * 2) + ' \\\\')
    return _table('rl' + 'r' * 2 * k, head, rows,
                  f'Parts of a step in the order they run, ${n}^3$, mixed precision.')


TASK_ORDER = ['dt update', 'diagnostics', 'statistics', 'checkpoint']     # order in the loop
TASK_LABEL = {'dt update': r'$\Delta t$ update', 'diagnostics': 'diagnostics',
              'statistics': 'statistics sample', 'checkpoint': 'checkpoint to disk'}


def tab_tasks(D):
    """Extra time per step, in % of the step without tasks, of each task at each interval."""
    path = os.path.join(D.dir, 'tasks.jsonl')
    if not os.path.exists(path):
        return '', None
    rows_in = [r for r in read_jsonl(path) if r.get('finite_end')]
    by = defaultdict(list)
    for r in rows_in:
        by[(r['case'], r['n'], r['task'], r['every'])].append(r['ms_per_step'])
    ns = sorted({r['n'] for r in rows_in})
    cs = [c for c in CASES if any(r['case'] == c for r in rows_in)]
    ev = sorted({r['every'] for r in rows_in if r['task'] != 'none'})
    rows, noise = [], defaultdict(list)
    for g, n in enumerate(ns):
        base = {c: by.get((c, n, 'none', 0)) for c in cs}
        if g:
            rows.append('\\midrule')
        rows.append(f'\\multicolumn{{2}}{{l}}{{\\textit{{${n}^3$}}}} ' + ''.join(
            f'& \\multicolumn{{{len(ev)}}}{{c}}{{{fmt(statistics.mean(base[c]), 1) if base[c] else "--"} ms}} '
            for c in cs) + '\\\\')
        for c in cs:
            if base[c] and len(base[c]) > 1:
                noise[n].append(100 * (max(base[c]) - min(base[c])) / min(base[c]))
        for t in TASK_ORDER:
            cells = []
            for c in cs:
                b = statistics.mean(base[c]) if base[c] else None
                for e in ev:
                    v = by.get((c, n, t, e))
                    pct = round(100 * (statistics.mean(v) - b) / b) if v and b else None
                    cells.append('--' if pct is None else f'{pct:+d}' if pct else '0')
                # noise: a run with the task every 100 steps against what the every-step
                # run predicts for it (1/100 of its extra cost)
                v1, v100 = by.get((c, n, t, 1)), by.get((c, n, t, 100))
                if b and v1 and v100:
                    noise[n].append(100 * abs(v100[0] - b - (v1[0] - b) / 100) / b)
            rows.append(f' & {TASK_LABEL[t]} & ' + ' & '.join(cells) + ' \\\\')
    m = len(ev)
    head = (' & & ' + ' & '.join(f'\\multicolumn{{{m}}}{{c}}{{{CASE_LABEL[c]}}}' for c in cs) + ' \\\\ '
            + ''.join(f'\\cmidrule(lr){{{3 + q * m}-{2 + (q + 1) * m}}}' for q in range(len(cs)))
            + '\n & every & ' + ' & '.join([str(e) for e in ev] * len(cs)) + ' \\\\')
    cap = ('Extra time per step, in \\% of the step without periodic tasks, with one task run every '
           '1, 20 or 100 steps; 1000 steps of the time loop from a developed turbulent field, mixed '
           'precision. Under each grid: time per step without tasks.')
    return _table('ll' + 'r' * m * len(cs), head, rows, cap), {n: max(v) for n, v in noise.items()}


def render_tex(D, figs):
    m, c = _machine(D), (D.ceil or {}).get('summary', {})
    ov = (D.ceil or {}).get('overheads', {})
    prod = [r for r in D.ok if r['layer'] == PRODUCTION_LAYER]
    big = lambda p: _median([r['ns_per_point_step'] for r in prod if r['precision'] == p and r['n'] >= 128])
    s = [r'''\documentclass[10pt,a4paper]{article}
\usepackage[margin=2.2cm]{geometry}
\usepackage{amsmath,graphicx,booktabs,float}
\usepackage[font=small,labelfont=bf]{caption}
\usepackage[hidelinks]{hyperref}
\setlength{\parskip}{4pt}\setlength{\parindent}{0pt}
\begin{document}
\begin{center}{\LARGE TorChannel on the GB10}\\[4pt]''' +
         _e(str(m.get('time', ''))[:10])
         + r'\end{center}' + '\n']

    s.append(r'''\section{Solver}
Incompressible Navier--Stokes on a staggered grid, periodic in $x,y$, walls in $z$. A step from
$t^n$ to $t^{n+1}$:
\begin{align}
\frac{\hat{\boldsymbol u}-\boldsymbol u^n}{\Delta t} &= \tfrac32\boldsymbol H^n-\tfrac12\boldsymbol H^{n-1}
 - G p^n + \boldsymbol f + \tfrac{\nu}{2} L_z\big(\hat{\boldsymbol u}+\boldsymbol u^n\big), \qquad
\boldsymbol H = -\nabla\cdot(\boldsymbol u\boldsymbol u) + \nu L_{xy}\boldsymbol u
 + \nabla\cdot(2\nu_t \mathsf S), \label{eq:mom}\\
D G\,\phi &= D\hat{\boldsymbol u}/\Delta t, \qquad
\boldsymbol u^{n+1} = \hat{\boldsymbol u} - \Delta t\, G\phi, \qquad p^{n+1} = p^n + \phi. \label{eq:proj}
\end{align}
$D$, $G$, $L$ are the second-order divergence, gradient and Laplacian; $\nu_t$ is the WALE eddy
viscosity (LES only). \eqref{eq:mom} is one tridiagonal system per grid column (Thomas algorithm).
\eqref{eq:proj} is diagonalised by FFTs in $x,y$, leaving one tridiagonal system per wavenumber
pair (on the uniform urban grid, a product with the eigenvectors of the $z$ operator instead).
Obstacles: $\hat{\boldsymbol u}=0$ inside the solids before \eqref{eq:proj}. The channel holds the
bulk velocity with a uniform shift of $\hat u$; the urban case is driven by a constant $f$.
The code is PyTorch: \texttt{torch.compile} kernels, Triton tridiagonal solvers, and a CUDA graph
for \eqref{eq:proj}.
''')

    s.append(r'''\section{Test cases}
''' + _table('lllll', 'case & Reynolds number & domain & grid & model', [
        r'Channel DNS & $Re_b=6882$ ($Re_\tau\approx395$) & $2\pi\times\pi\times2\delta$ & tanh-stretched in $z$ & -- \\',
        r'Channel LES & $Re_b=6882$ & $2\pi\times\pi\times2\delta$ & tanh-stretched in $z$ & WALE \\',
        r'Urban LES & $Re_\tau=500$ & $4h\times4h\times4h$ & uniform & WALE, cubes \\'],
        r'Test cases, each on $N^3$ grids. Urban: staggered cubes of height $h$, plan density 0.25, free-slip lid.')
        + r'''Precisions: \emph{fp64}; \emph{mixed}, fp32 fields, fp64 statistics, and an fp64 pressure solve on the stretched
channel grid (fp32 on the uniform urban grid, whose solve has no tridiagonal sweep);
\emph{fp32}.
''')

    mrows = [f"GPU & {_e(m.get('gpu'))}, {m.get('sm_count')} SMs, {fmt(m.get('gpu_memory_gb'), 0)} GB shared with the CPU \\\\",
             f"CPU & {_e(m.get('cpu'))} \\\\",
             f"software & CUDA {_e(m.get('cuda_runtime'))}, PyTorch {_e(m.get('torch'))}, Triton {_e(m.get('triton'))} \\\\"]
    if c:
        mrows += [f"bandwidth & {fmt(c['bw_GBs'], 0)} GB/s \\\\",
                  f"arithmetic & fp32 {fmt(c['fp32_GFLOPs'], 0)}, fp64 {fmt(c['fp64_GFLOPs'], 0)} GFLOP/s \\\\",
                  f"kernel launch & {fmt(ov.get('torch_launch_cpu_us'), 1)} $\\mu$s, "
                  f"{fmt(ov.get('graph_kernel_us'), 1)} $\\mu$s in a CUDA graph \\\\"]
    s.append('\\section{Machine}\n' + _table('ll', None, mrows,
             'Machine. Bandwidth, arithmetic and launch measured with simple kernels.'))
    drift = ', '.join(fmt(r['ms_per_step']) for r in D.sentinel)
    pairs = [(t, D.one(t['case'], t['n'], t['precision'], t['layer'])) for t in D.turbulent]
    diffs = [abs(t['ms_per_step'] / l['ms_per_step'] - 1) for t, l in pairs if l]
    rest = (f': from a developed turbulent field the time per step at $128^3$ differs by at most '
            f'{fmt(100 * max(diffs), 0)}\\%' if diffs else '')
    s.append(r'''\section{Method}
Each configuration runs in its own process, alone on the machine, in shuffled order. Time per
step: median of five blocks of about 1~s after 40 warm-up steps (4 blocks of 5 steps from
0.1~s per step). Statistics, output and $\Delta t$ updates are off. Every run starts from rest
($\boldsymbol u=0$, $p=0$, $f=0$, zero bulk velocity) at a fixed $\Delta t$: every solver is direct
and no part of a step depends on the data, so the work is that of a real flow, with no risk of
instability''' + rest + r'''. Power depends on the data and is not reported. A reference run at
the start, middle and end gave ''' + drift + r''' ms per step.
''')

    s.append('\\section{Scaling}\n' + _fig(figs['cpp'], 'Wall time of one step divided by the number of grid points, against '
                 'the grid size $N$ ($N^3$ points), in the three precisions; \\texttt{torch.compile} '
                 'with a CUDA-graphed pressure solve. A flat line means the cost grows linearly with '
                 'the number of points.'))
    if big('mixed'):
        s.append(f"From $128^3$ the cost is about {fmt(big('mixed'), 1)} ns per point per step in mixed "
                 f"precision, {fmt(big('float32'), 1)} in fp32 and {fmt(big('float64'), 1)} in fp64.\n")
    s.append(_fig(figs['mem'], 'Left: wall time per step against the number of grid points; solid lines '
                     'mixed precision, dashed fp64, dotted grey a line proportional to the number of '
                     'points. Right: peak GPU memory, same lines; dotted black the memory of the device, '
                     'shared with the CPU.'))
    s.append(tab_scaling(D))
    s.append(r'''Hours per 100 time units $=100\,t_\mathrm{step}/\Delta t$, with $\Delta t$ the CFL '''
             + f'{CFL}' + r''' step of the developed flow at $128^3$ scaled as $1/N$; time unit
$\delta/U_b$ (channel), $h/u_\tau$ (urban).
''')
    prodf = [r for r in D.failed if r.get('layer') == PRODUCTION_LAYER]
    memory = sorted({(r['case'], r['precision'], r['n']) for r in prodf if r.get('status') in ('oom', 'skipped')})
    other = sorted({(r['case'], r['precision'], r['n']) for r in prodf if r.get('status') not in ('oom', 'skipped')})
    lst = lambda xs: '; '.join(f'{CASE_LABEL[cs]} {PREC_LABEL[p]} ${n}^3$' for cs, p, n in xs)
    if memory:
        s.append('Not run, forecast memory above 80 GB: ' + lst(memory) + '.\n')
    if other:
        s.append('Did not complete: ' + lst(other) + '.\n')

    s.append('\\section{GPU usage}\n')
    s.append(_fig(figs['launch'], '\\label{fig:launch}CPU time spent issuing the kernels of one step, divided by the GPU time '
                        'to run them, mixed precision. At 1 the GPU waits for the CPU; near 0 the GPU '
                        'always has work queued, and its own speed sets the cost of a step.',
                 r'0.6\textwidth'))
    s.append(_fig(figs['stages'], 'Share of the GPU time of one step taken by each part, mixed precision, '
                        'at three grid sizes. Parts are in the order they run in a step, numbered as '
                        'in table~\\ref{tab:stages}; the urban case has three parts more (obstacles '
                        'and the explicit half of the $z$ diffusion).'))
    s.append(tab_stages(D).replace('\\caption{', '\\caption{\\label{tab:stages}', 1))
    s.append(r'''\% of bandwidth: compulsory bytes (each input read once, each output written once) per
second, over the measured bandwidth.
''')
    s.append(r'''From $128^3$ the GPU always has work queued (figure~\ref{fig:launch}), so the cost of a step is set by
how well each part uses it. The implicit $z$ diffusion (part 6) and the pressure solve (part 10)
together take 66\% of the step in the channel DNS, 55\% in the channel LES and 47\% in the urban
case, and run far below the roofline. Part 6 gives each GPU thread one grid column and sweeps it
along $z$, the contiguous direction in memory, so neighbouring threads read addresses $N$ values
apart; this is the likely cause of its low bandwidth. In the channel, part 10 runs in fp64 also in
mixed precision, and fp64 arithmetic on this GPU is 1/32 of fp32;
on the uniform urban grid it runs in fp32 and takes 13\% of the step.
''')
    s.append(_fig(figs['roof'], 'Roofline at $256^3$, mixed precision. Each dot is one part of a step, '
                      'numbered as in table~\\ref{tab:stages}: arithmetic per byte it must move '
                      '(horizontal) against arithmetic rate achieved (vertical). Black lines: the most '
                      'a part can reach on this GPU, limited by the measured bandwidth (sloped) and '
                      'by the measured fp32 (solid) or fp64 (dashed) peak. Distance below the line is '
                      'lost performance.'))

    gains = [D.one(cs, n, 'mixed', 'eager')['ms_per_step'] / D.one(cs, n, 'mixed', PRODUCTION_LAYER)['ms_per_step']
             for cs in CASES for n in (128, 256)
             if D.one(cs, n, 'mixed', 'eager') and D.one(cs, n, 'mixed', PRODUCTION_LAYER)]
    s.append('\\section{Compilation}\n')
    if gains:
        s.append(f'Without compilation a step takes {fmt(min(gains), 1)} to {fmt(max(gains), 1)} times '
                 'longer at $128^3$ and $256^3$.\n')
    s.append(_fig(figs['layers'], 'Wall time per step (log scale) at three grid sizes, mixed '
                                  'precision: without compilation, with \\texttt{torch.compile}, '
                                  'and with \\texttt{torch.compile} and the pressure solve replayed '
                                  'from a CUDA graph.'))

    tt, noise = tab_tasks(D)
    if tt:
        s.append('\\section{Periodic tasks}\n' + tt)
        s.append(r'''$\Delta t$ update: CFL step recomputed, with the factors of the implicit
solvers. Diagnostics: bulk velocity, $u_\tau$, divergence and forcing computed and printed.
Statistics sample: one sample of every accumulated statistic. Checkpoint: velocity, pressure
and statistics state written to disk.''' + (' Run-to-run noise: up to ' + ', '.join(
            f'{fmt(v, 0)}\\% at ${n}^3$' for n, v in sorted(noise.items())) + '.' if noise else '') + '\n')
    if figs['cans']:
        s.append('\\section{CaNS}\n' + _fig(figs['cans'], 'Channel DNS in fp64: wall time per step of TorChannel and CaNS on the '
                      'same grids and machine.'))
    s.append('\\end{document}\n')
    return '\n'.join(s)


def write_pdf(out_dir, tex_src):
    import subprocess
    with open(os.path.join(out_dir, 'report.tex'), 'w') as f:
        f.write(tex_src)
    for _ in range(2):
        subprocess.run(['pdflatex', '-interaction=nonstopmode', 'report.tex'], cwd=out_dir,
                       capture_output=True, text=True)
    pdf = os.path.join(out_dir, 'report.pdf')
    log = open(os.path.join(out_dir, 'report.log')).read()
    if os.path.exists(pdf) and '! ' not in log:
        print('wrote', pdf)
    else:
        print('WARNING: pdflatex reported errors, see', os.path.join(out_dir, 'report.log'))


if __name__ == '__main__':
    main(sys.argv[1])
