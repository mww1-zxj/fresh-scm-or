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

    # 2. Ablation: net cost bars + fill rate line
    bt = m['backtest']['overall']; labels = list(bt)
    cost = [bt[k]['net_cost'] / 1000 for k in labels]
    fill = [bt[k]['fill_rate'] for k in labels]
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    ax.bar(labels, cost, color='#1565c0', alpha=0.85, label='Net cost (k)')
    ax.set_ylabel('Net cost (thousand, semi-physical)')
    ax2 = ax.twinx()
    ax2.plot(labels, fill, color='#2e7d32', marker='o', linewidth=2, label='Fill rate')
    ax2.set_ylabel('Fill rate'); ax2.set_ylim(0, 1.05)
    ax.set_title('Ablation backtest: net cost and fill rate (8 scenarios x 10 seeds)')
    for i, (c, f) in enumerate(zip(cost, fill)):
        ax.text(i, c + max(cost) * 0.012, f'{c:,.0f}k', ha='center', fontsize=8)
        ax2.text(i, f + 0.025, f'{f:.3f}', ha='center', fontsize=8, color='#2e7d32')
    ax.set_ylim(0, max(cost) * 1.15)
    plt.setp(ax.get_xticklabels(), rotation=18, ha='right')
    paths.append(_save(fig, os.path.join(assets_dir, 'ablation_cost_fill.png')))

    # 3. Imbalance transfer effect: trips by scenario B3 vs B4 + fill gain
    by = m['backtest']['by_scenario']; scens = list(by)
    trips_b4 = [by[s]['B4_full_or']['trips'] for s in scens]
    fill_b3 = [by[s]['B3_restore_joint_notransfer']['fill_rate'] for s in scens]
    fill_b4 = [by[s]['B4_full_or']['fill_rate'] for s in scens]
    x = np.arange(len(scens))
    fig, ax = plt.subplots(figsize=(9, 4.4))
    ax.bar(x, trips_b4, color=['#c62828' if s in ('local_surge_store0', 'dc_cutoff_store1')
                               else '#9e9e9e' for s in scens])
    ax.set_xticks(x); ax.set_xticklabels(scens, rotation=18, ha='right')
    ax.set_ylabel('B4 transfer trips per 10 days (mean)')
    ax.set_title('Same-city transfer trips by scenario\n'
                 '(grey = balanced scenarios, red = warehouse imbalance)')
    for i, (tr, f3, f4) in enumerate(zip(trips_b4, fill_b3, fill_b4)):
        ax.text(i, tr + max(max(trips_b4), 1) * 0.02,
                f'{tr:.1f} trips\nfill {f3:.3f}->{f4:.3f}', ha='center', fontsize=8)
    ax.set_ylim(0, max(max(trips_b4), 1) * 1.28)
    paths.append(_save(fig, os.path.join(assets_dir, 'imbalance_transfer.png')))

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
