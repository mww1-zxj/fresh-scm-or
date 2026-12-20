"""Generate README/whitepaper/plan from outputs/metrics.json (numbers never hand-typed)."""
import json
def pct(x): return f"{x*100:.1f}%"
def generate(metrics_path='outputs/metrics.json'):
    m=json.load(open(metrics_path)); d=m['data']; mk=m['masking']; fc=m['forecast']
    bt=m['backtest']['overall']; paired=m['backtest']['paired']
    pat=m['masking_patterns']['patterns']
    def bt_rows():
        return "\n".join(f"| {k} | {v['fill_rate']:.3f} | {pct(v['waste_rate'])} | {v['net_cost']:,.0f} | {v['trips']:.1f} | {v['avg_inventory']:,.0f} |" for k,v in bt.items())
    def mk_rows():
        return "\n".join(f"| {k} | {v['afternoon_wape']:.3f} | {v['afternoon_bias_pct']:+.1f}% | {v['day_total_bias_pct']:+.1f}% |" for k,v in mk.items() if not k.startswith('_'))
    def pat_rows():
        lines=[]
        for pname,methods in pat.items():
            for meth,v in methods.items():
                lines.append(f"| {pname} | {meth} | {v['censored_wape']:.3f} | {v['censored_bias_pct']:+.1f}% |")
        return "\n".join(lines)
    readme=f"""# fresh-scm-or · 生鲜即时零售决策系统

**真实断货还原 → 需求预测 → 运筹优化（OR 多仓联合补货与同城调拨）**

与 [smart-scm-opt](https://github.com/mww1-zxj/smart-scm-opt) 互补：那边是常温日粒度单仓预测+安全库存+LoRA归因；这边是生鲜小时级删失需求还原+多仓联合补货/同城调拨 MILP（易腐+时效），不做 LoRA。

## 数据（真实底座 + 半实物仿真，严格区分）
- 真实：[FreshRetailNet-50K](https://huggingface.co/datasets/Dingdong-Inc/FreshRetailNet-50K)（叮咚买菜，CC BY 4.0），city_id=0、门店 18/235/263、共有满勤 SKU {d['n_common_skus']} 个中按销量与断货率选 40 个、90 天（{d['dates'][0]}~{d['dates'][1]}）、核心营业窗 6-22 时共 16 小时。核心窗断货率 {pct(d['core_stockout_rate'])}。
- 夜间 0-5/22-23 时 status 不可靠（stock_hour6_22_cnt=0 的日子夜间仍有 status=1），已排除；夜间销量占比 {pct(d['night_sales_share'])}，丢弃该时段需求是明确假设。
- hours_sale 为官方全局缩放脱敏小数，`config.json` 中 unit_scale=10 换算业务件数；MOQ/仓容按相对量级设定并做敏感性。
- 成本参数（毛利/报损/发车费/仓容/保质期）与履约环境为**真实需求流上的半实物仿真回测**，不是叮咚真实成本。

## 方法
1. **断货还原阶梯**：naive / 丢弃删失 / 小时占比 / Tobit-EM(NB条件期望) / IPW删失感知 / Oracle(仅Masking上界)。
2. **Masking真值实验**：0断货日人工截断（午后/早高峰/随机起始），按星期与销量分层。注意0断货日是选择偏差子集（需求偏低/库存偏高）。
3. **预测**：还原后小时 P50/P90，expanding window，选优(60/67日原点)/纯测试(76/83日原点)分离，特征滞后≥7天防泄漏。
4. **OR**：MPC滚动（4h决策时段， horizon 4），变量订货/调拨/仓对拼车二元开关z(u→v)（跨SKU总量，6条有向仓对）/Age库龄分层库存/缺货/过期；FIFO累积约束；最小起运仓对口径；仓容与城配供给上限；动态安全缓冲（残差分位数近似）；scipy.optimize.milp(HiGHS)，time_limit与gap已设，LP松弛兜底计数。
5. **消融**：B0(s,S) → B1不还原独立仓 → B2还原独立仓 → B3还原联合无调拨 → B4全量 → B5 oracle，单因素递增；6情景×10 seed配对，bootstrap CI（seed CI不代表业务方差）。

## 关键结果
Masking（午后截断，n={mk['_meta']['n_zero_stockout_days']}个0断货日）：
| 方法 | 下午WAPE | 下午偏差 | 全天偏差 |
|---|---|---|---|
{mk_rows()}

预测纯测试集：还原目标 WAPE(未删失小时) {fc['test_restored_target']['wape_uncensored']:.3f} vs 观测目标 {fc['test_observed_target']['wape_uncensored']:.3f}，季节朴素 {fc['seasonal_naive']['wape_uncensored']:.3f}；P90覆盖 {pct(fc['test_restored_target']['coverage90_uncensored'])}。

回测（6情景×10seed均值）：
| 策略 | fill rate* | 报废率 | 净成本* | 发车趟次 | 平均库存 |
|---|---|---|---|---|---|
{bt_rows()}

*fill rate与成本依赖还原需求流（防循环论证：报废/发车/库存为可观测口径分开汇报；不得用某还原模型生成的真值给自己算收益，B1→B2的还原收益以Masking真值实验为准）。

## 运行
```bash
pip install -r requirements.txt
python3 run_pipeline.py   # 自动下载官方parquet到data/，全量约40分钟
python3 -m unittest discover tests
```
静态看板 dashboard.html；可选 streamlit run app.py。详见 docs/项目白皮书.md。
"""
    white=f"""# 项目白皮书 · 生鲜即时零售 OR 决策系统

## 1 定位与互补关系
smart-scm-opt 解决常温品日粒度单仓「预测→安全库存→LLM归因」；本项目解决生鲜即时零售「删失需求还原→小时概率预测→多仓联合补货与同城调拨」。两者数据粒度、核心难点（删失 vs 偏差）、优化结构（单仓公式 vs 多仓MILP）均互补。

## 2 数据与暗坑处理
- 官方源 Dingdong-Inc/FreshRetailNet-50K，CC BY 4.0，parquet sha256 {d['parquet_sha256'][:16]}…。
- city0 三店共有满勤SKU {d['n_common_skus']}，选40（0.7销量分位+0.3断货分位）。
- 只切核心窗[6:22]：夜间status在cnt=0日仍出现1，属不可靠标记；夜间销量占比{pct(d['night_sales_share'])}，丢弃为显式假设。
- unit_scale=10；MOQ/仓容相对化并敏感性（见§7）。
- 成本/保质期/仓容/发车费为假设参数，履约回测是半实物仿真，不冒充真实成本。

## 3 断货还原与Masking
还原量级（相对观测销量）：{json.dumps(m['restoration_uplift'],ensure_ascii=False)}。
Masking多模式：
| 模式 | 方法 | 删失段WAPE | 偏差 |
|---|---|---|---|
{pat_rows()}
结论与局限：小时占比法在午后截断偏差最小；模型法在早高峰/随机起始更稳健（以表为准）。0断货日选择偏差已用分层与多模式界定，但不能完全消除；真实潜需求不可观测，真实数据上的还原收益只能间接验证。

## 4 预测
选优集选 max_iter={fc['chosen_max_iter']}；纯测试还原目标WAPE {fc['test_restored_target']['wape_uncensored']:.3f}（未删失小时，观测=真值），观测目标 {fc['test_observed_target']['wape_uncensored']:.3f}，季节朴素 {fc['seasonal_naive']['wape_uncensored']:.3f}。P50偏差为负属分位数预测对计数分布的正常现象（中位数<均值），库存决策使用动态缓冲而非裸P50。

## 5 OR模型
MPC horizon 4时段(16h核心窗)，每4h重规划。Age桶 r=1..6+long，FIFO累积约束成立条件：同SKU同仓内先到期先售、调拨按最旧批次出库；执行层仿真严格FIFO，违背比例0（构造保证），OR层为累积约束松弛，调入批次年龄按long近似是已知近似。仓对二元开关跨SKU拼车，最小起运{MIC if False else 20}件仓对口径。求解HiGHS，平均耗时 {m['backtest']['solve_time_mean']:.2f}s/次，LP兜底 {m['backtest']['lp_fallbacks']} 次。动态安全缓冲 z=0.8 残差分位数近似，解耦还原收益与风险厌恶收益（敏感性中单独变罚金比）。

## 6 回测与防循环论证
10天burn-in初始化年龄库存。指标分两类：可观测口径（报废率/发车/平均库存/周转）与依赖还原真值口径（fill rate/净成本）。B4相对B1净成本配对差 {paired['B4_vs_B1_no_restore_indep']['net_cost']['mean_diff']:,.0f}，bootstrap CI {paired['B4_vs_B1_no_restore_indep']['net_cost']['bootstrap_ci95']}；seed CI不代表跨期业务方差。消融单因素递增，负结果如实保留。

## 7 敏感性
罚金比/调拨成本/保质期/最小起运单因素网格见 outputs/metrics.json sensitivity 字段。unit_scale改变时MOQ与仓容应按均值日销倍数同步缩放，结论对罚金比最敏感（以网格为准）。

## 7.1 调拨为何几乎不被使用（负结果）
B4 平均发车趟次接近0，与B3几乎无差。根因：三仓需求结构相近、初始库存经burn-in后较均衡，且DC补货4h直达、成本低于调拨的机会成本，MPC理性选择不调拨；Oracle因预知需求偶有调拨。调拨价值需在仓间失衡（大促单仓爆单、单仓供应中断）时才显现，本回测情景未充分制造失衡——这是情景设计的局限，不美化为调拨收益。敏感性网格中调拨成本变化对B4影响同样很小，与此一致。

## 8 局限
真实潜需求不可观测；0断货日选择偏差；夜间需求丢弃；成本参数假设；调入批次年龄近似；90天单城三店外推有限；天气协变量为当日值作预报代理。
"""
    plan="# 总体方案\n\n"+readme.split('## 方法')[1].join(['## 方法','']) if False else readme
    open('README.md','w').write(readme)
    open('docs/项目白皮书.md','w').write(white)
    open('docs/总体方案.md','w').write("# 总体方案（与README同源生成）\n\n"+readme)
    return readme
MIC=20
if __name__=='__main__': generate()
