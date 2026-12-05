# -*- coding: utf-8 -*-
"""Figures for 'The Fisher information of high-dimensional multi-reference alignment'.
Reads the JSON files written by fisher_mra_checks.py (exponent_table.json, identity.json, spectrum.json,
rem_curves.json, info_profile.json) and writes phase_diagram.png, identity_check.png, fisher_spectrum.png.
Requires apply_figure_style / panel_letter from the figure-style helpers (or any equivalent rcParams)."""
import json
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, NullFormatter, FuncFormatter

C_F = '#1f6fb4'        # focal exponent (posterior-sample alignment, f and g)
C_MAP = '#d95f02'      # comparator: hard alignment (template matching)
C_GREY = '#7f7f7f'
BLUES = plt.cm.Blues(np.linspace(0.45, 0.95, 4))


def f_exp(a):
    a = np.asarray(a, float)
    return np.where(a <= 2/3, 1 - a, np.where(a < 2, (2 - a)**2/(8*a), 0.0))


def g_exp(a):
    a = np.asarray(a, float)
    return np.where(a <= 2, 0.0, np.where(a <= 8, (np.sqrt(a) - np.sqrt(2))**2/2, a/4 - 1))


def f_map(a):
    a = np.asarray(a, float)
    return np.where(a < 2, (np.sqrt(2) - np.sqrt(a))**2/2, 0.0)


def overlap_report(fig):
    r = fig.canvas.get_renderer()
    tl = set()
    for ax in fig.axes:
        tl |= set(ax.get_xticklabels(which='both') + ax.get_yticklabels(which='both'))
    tx = [(t, t.get_window_extent(r)) for t in fig.findobj(mpl.text.Text)
          if t.get_text().strip() and t.get_visible() and t not in tl]
    ov = [(a.get_text()[:25], b.get_text()[:25]) for i, (a, ba) in enumerate(tx) for b, bb in tx[i+1:] if ba.overlaps(bb)]
    out = [t.get_text()[:25] for t, b in tx if not (fig.bbox.containsx(b.x0) and fig.bbox.containsx(b.x1)
                                                     and fig.bbox.containsy(b.y0) and fig.bbox.containsy(b.y1))]
    return ov, out


def fig_phase(tab, prof, panel_letter, fname="phase_diagram.png"):
    fig, axs = plt.subplots(1, 2, figsize=(11.6, 4.3), gridspec_kw=dict(width_ratios=[1.15, 1]))
    ax = axs[0]
    a1 = np.linspace(0.02, 1.999, 400); a2 = np.linspace(2.0, 12, 400)
    ax.plot(a1, f_exp(a1), color=C_F, lw=2.4, zorder=3)
    ax.plot(a2, g_exp(a2), color=C_F, lw=2.4, ls='--', zorder=3)
    ax.plot(a1, f_map(a1), color=C_MAP, lw=1.6, zorder=2)
    ext_lo = [(r['alpha'], r['ext']) for r in tab if r['alpha'] < 2]
    ext_hi = [(r['alpha'], r['ext']) for r in tab if 2 < r['alpha'] <= 12]
    fin = [(r['alpha'], r['eff'][2]) for r in tab if r['alpha'] <= 12]
    ax.plot(*zip(*fin), 'o', ms=3.6, mfc='white', mec=C_GREY, mew=0.9, zorder=4)
    ax.plot(*zip(*(ext_lo + ext_hi)), 'o', ms=4.2, color=C_F, zorder=5)
    ax.plot([r['alpha'] for r in tab if r['alpha'] < 2], [r['extmap'] for r in tab if r['alpha'] < 2], 's',
            ms=3.4, color=C_MAP, zorder=5)
    ax.axvline(2, color=C_GREY, lw=0.9, ls=':')
    for xk in (2/3, 8):
        ax.axvline(xk, ymin=0.94, ymax=1.0, color=C_GREY, lw=0.9)
    ax.text(0.62, 0.86, r'$f(\alpha)$: $\bar P=d^{-f}$', color=C_F, fontsize=8.5)
    ax.annotate('hard alignment\n(template matching)', xy=(0.45, 0.28), xytext=(0.95, 0.50), color=C_MAP, fontsize=7.5,
                arrowprops=dict(arrowstyle='-', color=C_MAP, lw=0.8))
    ax.text(6.2, 0.62, r'$g(\alpha)$: $1-\bar P=d^{-g}$', color=C_F, fontsize=8.5)
    ax.text(2.1, 1.93, r'$\alpha=2$', color=C_GREY, fontsize=7.5)
    ax.text(0.70, 1.93, r'$\frac{2}{3}$', color=C_GREY, fontsize=8)
    ax.text(8.1, 1.93, r'$8$', color=C_GREY, fontsize=7.5)
    ax.plot([], [], 'o', ms=4.2, color=C_F, label=r'quadrature, extrapolated $d\to\infty$')
    ax.plot([], [], 'o', ms=3.6, mfc='white', mec=C_GREY, label=r'quadrature at $d=e^{100}$')
    ax.legend(frameon=False, loc='lower right', fontsize=7.5)
    ax.set_xlim(0, 12.3); ax.set_ylim(-0.03, 2.05)
    ax.set_xlabel(r'signal-to-noise $\alpha=\|\theta\|^2/(\sigma^2\log d)$')
    ax.set_ylabel('exponent')
    ax.set_title('Alignment probability has exact exponents on both sides of the threshold', loc='left')
    panel_letter(ax, 'a')

    ax = axs[1]
    cols = {0.4: '#6baed6', 1.0: C_F, 1.5: '#08306b'}
    for a, c in cols.items():
        y, dp = np.array(prof[f'{a}_100.0'][0]), np.array(prof[f'{a}_100.0'][1])
        ax.plot(y, dp/dp.max(), color=c, lw=0.9, alpha=0.8)
        y, dp = np.array(prof[f'{a}_1600.0'][0]), np.array(prof[f'{a}_1600.0'][1])
        ax.plot(y, dp/dp.max(), color=c, lw=2.0)
        ypk = np.sqrt(a) if a <= 2/3 else (1 - a/2)/np.sqrt(a)
        ax.axvline(ypk, color=c, lw=0.7, ls='--')
    ax.text(0.66, 1.03, r'$\alpha=0.4$' + '\nsoft: peak at $\\sqrt{\\alpha}$', color=cols[0.4], fontsize=7.5, va='bottom')
    ax.text(0.385, 1.08, r'$\alpha=1$' + '\nconfident: peak at $y^*$', color=cols[1.0], fontsize=7.5, ha='center')
    ax.text(0.03, 0.60, r'$\alpha=1.5$' + '\nconfident', color=cols[1.5], fontsize=7.5)
    ax.set_xlim(0.0, 1.05); ax.set_ylim(0, 1.32)
    ax.set_xlabel(r'planted score $y=V_0/\sqrt{\log d}$ of the observation')
    ax.set_ylabel(r'contribution to $\bar P=\mathbb{E}\,\pi_0$ (normalised)')
    ax.plot([], [], color=C_GREY, lw=2.0, label=r'$d=e^{1600}$'); ax.plot([], [], color=C_GREY, lw=0.9, label=r'$d=e^{100}$')
    ax.legend(frameon=False, loc='upper left', fontsize=7.5)
    ax.set_title('Correct alignments come from rare observations with a large planted score', loc='left')
    panel_letter(ax, 'b')
    fig.tight_layout()
    fig.savefig(fname, dpi=300, bbox_inches='tight')
    return fig


def fig_identity(ident, remc, panel_letter, fname="identity_check.png"):
    fig, axs = plt.subplots(1, 2, figsize=(11.6, 4.3))
    ax = axs[0]
    AG = np.array(remc['alpha'])
    for c, d in zip(BLUES, (64, 256, 1024, 2048)):
        ax.plot(AG, remc[str(d)], color=c, lw=1.6)
        for sig, mk in (('spike', 'o'), ('gauss', '^')):
            pts = sorted((v['alpha'], v['tr'][0]/v['d']) for v in ident.values() if v['d'] == d and v['sig'] == sig)
            ax.plot(*zip(*pts), mk, ms=5 if mk == 'o' else 4.5, color=c, mfc=c if mk == 'o' else 'white', mec=c, mew=1.0)
        ax.text(0.2 - 0.03, remc[str(d)][0], f'$d={d}$', color=c, fontsize=7.5, ha='right', va='center')
    ax.set_yscale('log'); ax.set_xlim(-0.75, 7.2); ax.set_ylim(1.2e-3, 1.6)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f'{v:g}'))
    ax.plot([], [], color=C_GREY, lw=1.6, label=r'planted REM $p_d(\alpha)$ (quadrature)')
    ax.plot([], [], 'o', color=C_GREY, ms=5, label=r'$\mathrm{tr}(\sigma^2\mathcal{I})/d$, flat spectrum (MC)')
    ax.plot([], [], '^', color=C_GREY, mfc='white', ms=4.5, label=r'$\mathrm{tr}(\sigma^2\mathcal{I})/d$, Gaussian signal (MC)')
    ax.legend(frameon=False, loc='lower right', fontsize=7.5)
    ax.axvline(2, color=C_GREY, lw=0.8, ls=':')
    ax.set_xlabel(r'$\alpha=\|\theta\|^2/(\sigma^2\log d)$'); ax.set_ylabel(r'Fisher information per coordinate')
    ax.set_title('Fisher information per coordinate matches the planted-REM probability', loc='left')
    panel_letter(ax, 'a')

    ax = axs[1]
    acol = {0.5: '#6baed6', 1.0: '#3182bd', 1.5: C_F, 3.0: '#08519c', 6.0: '#08306b'}
    for a, c in acol.items():
        pts = sorted((v['d'], v['p'][0]/v['rem_p'], v['p'][1]/v['rem_p']) for v in ident.values() if v['sig'] == 'gauss' and v['alpha'] == a)
        dd, rr, ee = map(np.array, zip(*pts))
        ax.errorbar(dd*(1 + 0.04*(a - 2)/4), rr, yerr=2*ee, fmt='o-', color=c, ms=4, lw=1.2, capsize=0, elinewidth=0.9)
        ax.text(2600, rr[-1], rf'$\alpha={a:g}$', color=c, fontsize=7.5, va='center')
    ax.axhline(1, color=C_GREY, lw=0.8)
    ax.set_xscale('log'); ax.set_xlim(50, 4300); ax.set_ylim(0.955, 1.02)
    ax.xaxis.set_major_locator(FixedLocator([64, 256, 1024, 2048])); ax.xaxis.set_minor_formatter(NullFormatter())
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f'{int(v)}'))
    ax.set_xlabel('dimension $d$')
    ax.set_ylabel(r'$\bar P(\theta)\,/\,p_d(\alpha)$, Gaussian $\theta$')
    ax.set_title('A Gaussian signal aligns like the planted REM', loc='left')
    panel_letter(ax, 'b')
    fig.tight_layout()
    fig.savefig(fname, dpi=300, bbox_inches='tight')
    return fig


def fig_spectrum(sp, panel_letter, fname="fisher_spectrum.png"):
    fig, axs = plt.subplots(1, 2, figsize=(11.6, 4.3))
    ax = axs[0]
    acol = {0.5: '#6baed6', 1.0: '#3182bd', 1.5: C_F, 3.0: '#08306b'}
    for a, c in acol.items():
        v = sp[f'spike_1021_{a}']; mu = np.sort(np.array(v['all']['mu']))/v['rem_p']
        ax.plot(np.linspace(0, 1, len(mu)), mu, color=c, lw=2.0)
        g = sp.get(f'gauss_256_{a}')
        if g is not None:
            ev = np.sort(np.array(g['eig']))[:-2]/g['rem_p']        # drop constant and signal directions (two largest)
            ax.plot(np.linspace(0, 1, len(ev)), ev, color=c, lw=0.9, ls='--')
    ax.axhline(1, color=C_GREY, lw=0.8)
    ax.set_yscale('log'); ax.set_xlim(0, 1.0); ax.set_ylim(0.5, 3.2)
    ax.yaxis.set_major_locator(FixedLocator([0.5, 0.7, 1, 1.5, 2, 3])); ax.yaxis.set_minor_formatter(NullFormatter())
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f'{v:g}'))
    h1 = [ax.plot([], [], color=c, lw=2.0, label=rf'$\alpha={a:g}$')[0] for a, c in acol.items()]
    l1 = ax.legend(handles=h1, frameon=False, loc='upper left', fontsize=7.5)
    ax.add_artist(l1)
    h2 = [ax.plot([], [], color=C_GREY, lw=2.0, label=r'flat spectrum, $d=1021$')[0],
          ax.plot([], [], color=C_GREY, lw=0.9, ls='--', label=r'Gaussian signal, $d=256$')[0]]
    ax.legend(handles=h2, frameon=False, loc='lower right', fontsize=7.5)
    ax.set_xlabel('eigenvalue rank (fraction)'); ax.set_ylabel(r'eigenvalue of $\sigma^2\mathcal{I}$ divided by $\bar P$')
    ax.set_title(r'The smallest eigenvalue of $\sigma^2\mathcal{I}$ stays within a factor 2 of $\bar P$', loc='left')
    panel_letter(ax, 'a')

    ax = axs[1]
    for a, c in acol.items():
        pts = []
        for d in (61, 127, 257, 1021):
            v = sp[f'spike_{d}_{a}']; ev = np.concatenate([v['all']['mu'], v['all']['block']])
            pts.append((d, np.sum(1/np.array(ev))/d*v['rem_p']))
        dd, rr = map(np.array, zip(*pts))
        ax.plot(dd, rr - 1, 'o-', color=c, ms=4.5, lw=1.4)
        ax.text(1150, rr[-1] - 1, rf'$\alpha={a:g}$', color=c, fontsize=7.5, va='center')
    ax.set_xscale('log'); ax.set_yscale('log'); ax.set_xlim(50, 2000)
    ax.xaxis.set_major_locator(FixedLocator([61, 127, 257, 1021])); ax.xaxis.set_minor_formatter(NullFormatter())
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f'{int(v)}'))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f'{v:g}'))
    ax.set_xlabel('dimension $d$ (prime)')
    ax.set_ylabel(r'$\bar P\cdot n^*_{\rm CR}/n^*_{\rm known}\;-\;1$')
    ax.set_title(r'Cramér–Rao cost approaches $n^*_{\rm known}/\bar P$', loc='left')
    panel_letter(ax, 'b')
    fig.tight_layout()
    fig.savefig(fname, dpi=300, bbox_inches='tight')
    return fig


def minimal_style():
    """Stand-alone rcParams close to the ones used for the paper figures."""
    mpl.rcParams.update({"font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "xtick.labelsize": 7,
                         "ytick.labelsize": 7, "legend.fontsize": 7, "axes.spines.top": False,
                         "axes.spines.right": False, "savefig.dpi": 300})


def panel_letter(ax, letter, dx=-0.18, dy=1.02):
    ax.text(dx, dy, letter.lower(), transform=ax.transAxes, fontweight="bold",
            fontsize=mpl.rcParams.get("font.size", 9) + 1, va="bottom", ha="left")
