"""Standalone comparison dashboard. All values come from the current run."""
import html


def render(metrics, path):
    bt = metrics['backtest']
    overall, scenarios = bt['overall'], bt['by_scenario']
    b2, b3, b4 = 'B2_restore_indep', 'B3_restore_joint_notransfer', 'B4_full_or'
    paired = bt['paired'][f'{b4}_vs_{b2}']['net_cost']
    selected = html.escape(metrics['restoration_selection']['method'])
    data = metrics['data']
    rows = ''.join(
        f"<tr><th>{html.escape(name)}</th><td>{v['fill_rate']:.2%}</td>"
        f"<td>{v['waste_rate']:.2%}</td><td>{v['net_cost']:,.0f}</td>"
        f"<td>{v['trips']:.1f}</td><td>{v['avg_inventory']:,.0f}</td></tr>"
        for name, v in overall.items())
    masks = ''.join(
        f"<tr><th>{html.escape(name)}</th><td>{v['afternoon_wape']:.3f}</td>"
        f"<td>{v['afternoon_bias_pct']:+.1f}%</td></tr>"
        for name, v in metrics['masking'].items() if not name.startswith('_'))
    comparisons = []
    for name, scope in [('全部情景等权', {s: bt['paired'][f'{b4}_vs_{s}'] for s in (b2,b3)}),
                        ('正常运营', bt['decision_slices']['normal']),
                        ('剔除单仓断供', bt['decision_slices']['excluding_cutoff'])]:
        for baseline in (b2,b3):
            cost = scope[baseline]['net_cost']
            ci = cost['bootstrap_ci95']
            interval = f'[{ci[0]:+,.0f}, {ci[1]:+,.0f}]' if ci else '不估计'
            comparisons.append(
                f"<tr><th>{name}</th><td>{baseline[:2]}</td><td>{cost['mean_diff']:+,.0f}</td>"
                f"<td>{interval}</td><td>{100*scope[baseline]['fill_rate']['mean_diff']:+.2f}</td></tr>")
    detail = ''.join(
        f"<tr><th>{html.escape(sc)}</th><td>{v[b3]['fill_rate']:.2%}</td>"
        f"<td>{v[b4]['fill_rate']:.2%}</td><td>{v[b4]['net_cost']-v[b3]['net_cost']:+,.0f}</td>"
        f"<td>{v[b4]['trips']:.1f}</td></tr>" for sc,v in scenarios.items())
    doc = f"""<!DOCTYPE html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>生鲜补货与调拨决策复盘</title>
<style>
body{{margin:3vw auto;padding:0 4vw;max-width:1000px;color:#19364a;font:16px/1.65 system-ui,sans-serif}}
h1,h2{{line-height:1.35}}h2{{margin-top:2em;font-size:1.25em}}p{{max-width:52em}}
div{{overflow:auto}}table{{width:100%;border-collapse:collapse;white-space:nowrap;font-variant-numeric:tabular-nums}}
td,th{{text-align:right;padding:.52em .8em;border-bottom:1px solid #d7e4e8}}
th:first-child{{text-align:left}}thead{{background:#134f54;color:white}}
tbody tr:nth-child(even){{background:#f1f7f7}}tbody tr:hover{{background:#def1e9}}
small{{color:#436373}}strong{{color:#086b58}}
</style></head><body>
<small>FreshRetailNet-50K · 叮咚买菜 · CC BY 4.0 · city 0 / 门店 18、235、263</small>
<h1>生鲜补货与调拨决策复盘</h1>
<p>基于 {data['series']} 条门店商品序列、{data['days']} 天真实销量和断货记录。每日取 6 时至 22 时前的记录，脱敏销量乘 10。履约、成本和压力情景均为仿真假设。</p>
<h2>开放调拨能带来多少变化？</h2>
<p><strong>B4 减对照组</strong>，负成本差表示更省。对比 B2 独立仓可看联合补货与调拨的合计影响，对比 B3 联合无调拨可单独看调拨。三者使用相同滚动预测。</p>
<div><table><thead><tr><th>情景范围</th><th>对照</th><th>净成本差</th><th>95% 区间</th><th>满足率差（百分点）</th></tr></thead>
<tbody>{''.join(comparisons)}</tbody></table></div>
<p><small>固定情景权重，按 {paired['n_seeds']} 个随机种子整组配对重抽样。区间只衡量仿真波动。情景等权不代表实际发生频率。</small></p>
<h2>单看调拨 · 各情景 10 天均值</h2>
<div><table><thead><tr><th>情景</th><th>B3 满足率</th><th>B4 满足率</th><th>B4 − B3 净成本</th><th>B4 发车趟数</th></tr></thead>
<tbody>{detail}</tbody></table></div>
<h2>全策略对照 · {len(scenarios)} 情景 × {paired['n_seeds']} 种子</h2>
<div><table><thead><tr><th>策略</th><th>满足率</th><th>报废率</th><th>净成本</th><th>发车趟数</th><th>平均库存</th></tr></thead>
<tbody>{rows}</tbody></table></div>
<p><small>B5 使用未来需求，仅作参照。净成本扣除期末在手库存残值，未抵扣在途库存。所有策略均在同一还原需求基础上仿真。</small></p>
<h2>人工遮挡实验 · 选优窗口</h2>
<p>对无断货日隐藏午后销量，按误差和偏差选择 <strong>{selected}</strong>。无断货日与真实断货日可能有系统性差异。</p>
<div><table><thead><tr><th>方法</th><th>午后 WAPE</th><th>午后偏差</th></tr></thead>
<tbody>{masks}</tbody></table></div>
</body></html>"""
    with open(path, 'w', encoding='utf-8') as out:
        out.write(doc)
