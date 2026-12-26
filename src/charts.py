"""High-resolution charts for README, generated from outputs/metrics.json.
English labels only (no CJK font dependency); Chinese captions live in README.
"""
import json, os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({'figure.dpi': 200, 'savefig.dpi': 200, 'font.size': 10})

def _save(fig, path):
    fig.tight_layout(); fig.savefig(path); plt.close(fig); return path

def generate(metrics_path='outputs/metrics.json', assets_dir='assets'):
    m = json.load(open(metrics_path))
    os.makedirs(assets_dir, exist_ok=True)
    paths = []

    # 1. Masking comparison: WAPE bars + bias markers
    mk = {k: v for k, v in m['masking'].items() if not k.startswith('_')}
    labels = list(mk); wape = [mk[k]['afternoon_wape'] for k in labels]
    bias = [mk[k]['afternoon_bias_pct'] for k in labels]
    sel = m.get('restoration_selection', {}).get('method')
    colors = ['#2e7d32' if k == sel else ('#9e9e9e' if 'upper_bound' in k or 'naive' in k
              else '#1565c0') for k in labels]
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.bar(labels, wape, color=colors)
    ax.set_ylabel('Afternoon WAPE (lower is better)')
    ax.set_title('Masking experiment: censored-demand restoration\n'
                 f'(green = auto-selected downstream: {sel})')
    for i, (w, b) in enumerate(zip(wape, bias)):
        ax.text(i, w + 0.015, f'{w:.3f}\nbias {b:+.1f}%', ha='center', fontsize=8)
    ax.set_ylim(0, max(wape) * 1.22); plt.setp(ax.get_xticklabels(), rotation=18, ha='right')
    paths.append(_save(fig, os.path.join(assets_dir, 'masking_comparison.png')))

    # Paired panels keep the cost and fill scales separate.
    def panels(labels, measures, title, colors, file):
        y = np.arange(len(labels))
        fig, axes = plt.subplots(1, 2, sharey=True, figsize=(10, 4.6))
        fig.suptitle(title, fontsize=13, fontweight='bold', color='#19364a')
        for ax, (subtitle, values, fmt, limit), color in zip(axes, measures, colors):
            ax.barh(y, values, height=0.55, color=color)
            ax.set_title(subtitle, color='#44586a', fontsize=10, pad=10)
            left = min(0, min(values)) * 1.35
            ax.set_xlim(left, limit)
            if left < 0:
                ax.axvline(0, lw=0.6, color='#c2cfd4')
            ax.spines[:].set_visible(False)
            ax.set_xticks([])
            ax.tick_params(axis='y', length=0, labelsize=9, pad=8)
            for pos, v in enumerate(values):
                ax.text(v + 0.02 * (limit-left), pos, fmt.format(v), va='center',
                        fontsize=9, color='#19364a')
        axes[0].set_yticks(y, labels)
        axes[0].invert_yaxis()
        paths.append(_save(fig, os.path.join(assets_dir, file)))

    bt = m['backtest']['overall']
    n = m['backtest']['paired']['B4_full_or_vs_B2_restore_indep']['net_cost']['n_seeds']
    costs = [v['net_cost'] for v in bt.values()]
    fills = [v['fill_rate'] for v in bt.values()]
    panels(list(bt),
           [('Net cost (simulation units)', costs, '{:,.0f}', max(costs)*1.33),
            ('Unit fill rate', fills, '{:.2%}', 1.22)],
           f'Ten-day simulation averages  /  8 scenarios x {n} seeds',
           ['#29669b', '#127968'], 'ablation_cost_fill.png')

    by = m['backtest']['by_scenario']
    trips = [v['B4_full_or']['trips'] for v in by.values()]
    gains = [100*(v['B4_full_or']['fill_rate'] - v['B3_restore_joint_notransfer']['fill_rate'])
             for v in by.values()]
    palette = ['#b84636' if sc in ('local_surge_store0', 'dc_cutoff_store1')
               else '#748697' for sc in by]
    panels(list(by),
           [('B4 transfers (trips)', trips, '{:.1f}', max(max(trips),1)*1.26),
            ('B4 minus B3 fill rate (percentage points)', gains, '{:+.2f}', max(max(gains),1)*1.28)],
           'Same-city transfers  /  10 days per scenario', [palette, palette],
           'imbalance_transfer.png')

    # 4. Restoration uplift + forecast attribution (static vs rolling)
    up = m['restoration_uplift']; labels = list(up)
    fig, ax = plt.subplots(figsize=(8, 4.0))
    ax.bar(labels, [up[k] for k in labels],
           color=['#2e7d32' if k == sel else '#1565c0' for k in labels])
    ax.axhline(1.0, color='#c62828', linestyle='--', linewidth=1)
    ax.set_ylabel('Restored / observed sales')
    ax.set_title('Restoration uplift by method (green = auto-selected)')
    for i, k in enumerate(labels):
        ax.text(i, up[k] + 0.012, f'{up[k]:.3f}x', ha='center', fontsize=8)
    ax.set_ylim(0, max(up.values()) * 1.18)
    plt.setp(ax.get_xticklabels(), rotation=18, ha='right')
    paths.append(_save(fig, os.path.join(assets_dir, 'restoration_uplift.png')))
    return paths

if __name__ == '__main__':
    print(generate())
