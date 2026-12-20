import json, html
def bar_svg(items, width=640, height=220, color="#2e7d32"):
    mx=max(v for _,v in items) or 1; bw=width/max(len(items),1)
    bars=""
    for i,(label,v) in enumerate(items):
        h=(height-40)*v/mx; x=i*bw+8; y=height-20-h
        bars+=f'<rect x="{x:.0f}" y="{y:.0f}" width="{bw-16:.0f}" height="{h:.0f}" fill="{color}"/>'
        bars+=f'<text x="{x+bw/2-8:.0f}" y="{height-5}" font-size="10" text-anchor="middle">{html.escape(label)}</text>'
        bars+=f'<text x="{x+bw/2-8:.0f}" y="{y-4:.0f}" font-size="10" text-anchor="middle">{v:.3g}</text>'
    return f'<svg width="{width}" height="{height}" role="img">{bars}</svg>'

def render(metrics, path):
    bt=metrics['backtest']['overall']; mk=metrics['masking']
    sel=metrics.get('restoration_selection',{})
    rows="".join(f"<tr><td>{k}</td><td>{v['fill_rate']:.3f}</td><td>{v['waste_rate']:.3f}</td>"
                 f"<td>{v['net_cost']:,.0f}</td><td>{v['trips']:.1f}</td></tr>" for k,v in bt.items())
    mkrows="".join(f"<tr><td>{k}</td><td>{v['afternoon_wape']:.3f}</td><td>{v['afternoon_bias_pct']:.1f}%</td></tr>"
                   for k,v in mk.items() if not k.startswith('_'))
    doc=f"""<!DOCTYPE html><html lang="zh"><head><meta charset="utf-8">
<title>生鲜即时零售 OR 决策系统</title>
<style>body{{font-family:system-ui,sans-serif;margin:2em;max-width:900px}}table{{border-collapse:collapse}}td,th{{border:1px solid #ccc;padding:4px 10px}}</style></head><body>
<h1>生鲜即时零售：真实断货还原 → 需求预测 → OR 多仓联合补货与同城调拨</h1>
<p>真实底座 FreshRetailNet-50K（叮咚买菜，CC BY 4.0），city 0 / 门店 18,235,263 / 40 SKU（训练期选品）/ 90天 / 核心窗6-22时。
成本与履约环境为半实物仿真假设。unit_scale=10。下游还原器由 Masking 自动选优：{html.escape(str(sel.get('method','')))}（k={sel.get('k_fitted',0):.2f} 拟合）。</p>
<h2>Masking 真值实验（选优窗午后截断）</h2><table><tr><th>方法</th><th>下午WAPE</th><th>偏差</th></tr>{mkrows}</table>
<h2>消融回测（8情景×10seed均值，含2个仓间失衡情景）</h2>
<table><tr><th>策略</th><th>fill rate*</th><th>报废率</th><th>净成本*</th><th>发车趟次</th></tr>{rows}</table>
<p>* fill rate 与成本依赖还原需求流；报废/发车/周转为可观测口径。B2/B3/B4 接入每日滚动预测，B2_static_profile 为静态对照。详见白皮书防循环论证说明。</p>
<h2>净成本对比</h2>{bar_svg([(k,v['net_cost']) for k,v in bt.items()])}
<h2>Fill rate</h2>{bar_svg([(k,v['fill_rate']) for k,v in bt.items()],color="#1565c0")}
<pre>{html.escape(json.dumps(metrics['data'],ensure_ascii=False,indent=1))}</pre>
</body></html>"""
    open(path,'w').write(doc)
