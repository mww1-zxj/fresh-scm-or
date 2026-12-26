"""Generate README/whitepaper/plan from outputs/metrics.json (numbers never hand-typed)."""
import json

def pct(x): return f"{x*100:.1f}%"

def generate(metrics_path='outputs/metrics.json'):
    m=json.load(open(metrics_path)); d=m['data']; mk=m['masking']; fc=m['forecast']
    bt=m['backtest']['overall']; paired=m['backtest']['paired']
    by=m['backtest']['by_scenario']; split=m['backtest']['transfer_value_split']
    pat=m['masking_patterns']['patterns']
    sel=m['restoration_selection']; method=sel['method']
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
    def scen_rows():
        lines=[]
        for scen,v in by.items():
            b3,b4=v['B3_restore_joint_notransfer'],v['B4_full_or']
            lines.append(f"| {scen} | {b3['fill_rate']:.3f} | {b4['fill_rate']:.3f} | "
                         f"{b3['net_cost']:,.0f} | {b4['net_cost']:,.0f} | {b4['trips']:.1f} |")
        return "\n".join(lines)
    bal_trips=sum(by[s]['B4_full_or']['trips'] for s in
                  ['normal','demand_up20','heatwave','supply_delay','promo','high_stockout'])/6
    surge=by['local_surge_store0']; cutoff=by['dc_cutoff_store1']
    fc_attr=paired.get('B2_restore_indep_vs_B2_static_profile',{}).get('net_cost',{})
    def paired_row(a,b,label):
        pc=paired[f'{a}_vs_{b}']['net_cost']; pf=paired[f'{a}_vs_{b}']['fill_rate']
        return (f"| {label} | {pc['mean_diff']:+,.0f} | "
                f"{pc['mean_diff']/bt[b]['net_cost']*100:+.2f}% | "
                f"[{pc['bootstrap_ci95'][0]:+,.0f}, {pc['bootstrap_ci95'][1]:+,.0f}] | "
                f"{pf['mean_diff']:+.3f} |")
    paired_rows="\n".join([
        paired_row('B4_full_or','B2_restore_indep','B4 全量OR vs B2 独立仓（联合优化+调拨增量）'),
        paired_row('B4_full_or','B3_restore_joint_notransfer','B4 全量OR vs B3 联合无调拨（调拨增量）'),
        paired_row('B4_full_or','B1_no_restore_indep','B4 全量OR vs B1 不还原独立仓（全链路）')])
    wa=fc.get('weather_ablation',{})
    def wa_wape(key,split):
        v=wa.get(key,{}).get(split,{}).get('wape_uncensored')
        return f"{v:.3f}" if v is not None else "n/a"
    readme=f"""# fresh-scm-or · 生鲜即时零售决策系统

**真实断货还原 → 需求预测 → 运筹优化（OR 多仓联合补货与同城调拨）**

与 [smart-scm-opt](https://github.com/mww1-zxj/smart-scm-opt) 互补：那边是常温日粒度单仓预测+安全库存+LoRA归因；这边是生鲜小时级删失需求还原+多仓联合补货/同城调拨 MILP（易腐+时效），不做 LoRA。

## 数据（真实底座 + 半实物仿真，严格区分）
- 真实：[FreshRetailNet-50K](https://huggingface.co/datasets/Dingdong-Inc/FreshRetailNet-50K)（叮咚买菜，CC BY 4.0），city_id=0、门店 18/235/263、训练期（前60天）共有满勤 SKU {d['n_common_skus']} 个中按训练期销量与断货率选 40 个（选品不看选优/测试期，防微泄漏）、90 天（{d['dates'][0]}~{d['dates'][1]}）、核心营业窗 6-22 时共 16 小时。核心窗断货率 {pct(d['core_stockout_rate'])}。ABC 按训练期**销量贡献**帕累托分层（A=覆盖70%销量的最小SKU集，B=至90%，C=其余，见 data/sku_master.csv；sale_amount 与 hours_sale 之和恒等、为缩放销量且数据集无价格，不是销售额）。
- 夜间 0-5/22-23 时 status 不可靠（stock_hour6_22_cnt=0 的日子夜间仍有 status=1），已排除；夜间销量占比 {pct(d['night_sales_share'])}，丢弃该时段需求是明确假设。
- hours_sale 为官方全局缩放脱敏小数，`config.json` 中 unit_scale=10 换算业务件数；MOQ/仓容按相对量级设定并做敏感性。
- 成本参数（毛利/报损/发车费/仓容/保质期）与履约环境为**真实需求流上的半实物仿真回测**，不是叮咚真实成本。

## 方法
1. **断货还原阶梯**：naive / 丢弃删失 / 小时占比 / Tobit-EM(NB条件期望，离散度 k={sel['k_fitted']:.2f} 由无断货训练小时矩估计拟合，非硬编码) / IPW删失感知。Masking 另报 in_sample_model_upper_bound（在未截断真值上重拟合的样本内上界，不可部署、不参与选优）。
2. **Masking真值实验 + 自动选优**：选优窗（第60-74天）0断货日人工截断（午后/早高峰/随机起始），按星期与销量分层；下游还原器按 Masking 分数 WAPE+|BiasPct|/100 程序化自动选优，本次选中 **{method}**（分数 {json.dumps({k:round(v,3) for k,v in sel['scores'].items()},ensure_ascii=False)}）。注意0断货日是选择偏差子集（需求偏低/库存偏高）。
3. **预测**：还原后小时 P50/P90 评估（expanding window，选优60/67日原点/纯测试76/83日原点分离，需求特征滞后≥7天；天气 precpt/temp/humidity 同样滞后7天——目标日实际天气在预测时点不可知，只在标注的泄漏上界对照中出现，见下；discount/holiday/activity 按事先公布的计划量处理，为明示假设）；回测真正接入**每日滚动预测**：每个测试日以 origin 前数据重拟合 Poisson 均值 + P90 分位数模型，聚合到 4h 时段供 B2/B3/B4 使用，预测**按预测原点版本化存储**（mu_by_origin），当日决策（含跨日 horizon 外溢）只用当日原点版本，次日重训不覆盖历史决策版本；B2_static_profile 保留静态时段均值作归因对照（B1→B2_static=还原收益，B2_static→B2=预测收益）。
4. **OR**：MPC滚动（4h决策时段，horizon 4），变量订货/调拨/仓对拼车二元开关z(u→v)（跨SKU总量，6条有向仓对）/Age库龄分层库存（AGE_BUCKETS=7，r=1..6+long，仿真/OR/文档统一）/缺货/过期；库龄守恒用双向累积 FIFO 约束（下界：最旧库存须售出/报废/调出或留在年轻累积桶；上界即老化恒等式：期末年轻累积桶只能来自期初次年轻桶、同期调入的同龄批次与按保质期入桶的到货——本期到期库存不得以任何库龄存续到下期），调拨变量按库龄桶决策并由仿真器按桶精确执行，逐桶调出上限杜绝虚假循环调拨凑最小起运；最小起运仓对口径；仓容、城配总供给与单仓供给上限；管线到货按 t=0/t=1 拆分、订货提前期入模、调拨只决策当前时段滚动重规划、mip_rel_gap=2%；安全缓冲为累积口径 z·√(Σσ²) 按 sqrt 增量分摊（非逐时段线性累加）；scipy.optimize.milp(HiGHS)，time_limit与gap已设，LP松弛兜底计数。
5. **消融**：B0(s,S) → B1不还原独立仓 → B2_static静态还原对照 → B2滚动预测独立仓 → B3联合无调拨 → B4全量（含同城调拨） → B5 oracle；8情景（6均衡 + 单仓爆单/单仓城配断供2个仓间失衡）×10 seed配对，bootstrap CI（seed CI不代表业务方差）。初始库存只用 burn-in 前10天（第55-64天）历史定量、burn-in 策略画像只用 burn-in 前数据，不读测试窗；独立仓基线与 OR 同提前期信息：order-up-to 覆盖 lead+1 个时段，supply_delay（lead=2）时基线覆盖同步扩到3时段。

## 关键结果
Masking（选优窗午后截断，n={mk['_meta']['n_zero_stockout_days']}个0断货日）：
| 方法 | 下午WAPE | 下午偏差 | 全天偏差 |
|---|---|---|---|
{mk_rows()}

![Masking 对比](assets/masking_comparison.png)
*图1 Masking 还原方法对比（绿=自动选优送入下游的方法）*

![还原量级](assets/restoration_uplift.png)
*图2 各还原方法相对观测销量的量级*

预测纯测试集：还原目标 WAPE(未删失小时) {fc['test_restored_target']['wape_uncensored']:.3f} vs 观测目标 {fc['test_observed_target']['wape_uncensored']:.3f}，季节朴素 {fc['seasonal_naive']['wape_uncensored']:.3f}；P90覆盖 {pct(fc['test_restored_target']['coverage90_uncensored'])}。滚动预测相对静态对照的净成本配对差（B2-B2_static）{fc_attr.get('mean_diff',0):,.0f}，bootstrap CI {fc_attr.get('bootstrap_ci95')}。

天气对照（还原目标、未删失小时 WAPE，选优原点60/67 / 纯测试原点76/83）：生产版滞后7天 {wa_wape('lag7_production','selection')} / {wa_wape('lag7_production','test')}；无天气对照 {wa_wape('none_control','selection')} / {wa_wape('none_control','test')}；目标日实际天气（泄漏上界、不可部署、仅量化旧特征借用了多少未来信息）{wa_wape('actual_leaky_upper_bound','selection')} / {wa_wape('actual_leaky_upper_bound','test')}。

回测（8情景×10seed均值）：
| 策略 | fill rate* | 报废率 | 净成本* | 发车趟次 | 平均库存 |
|---|---|---|---|---|---|
{bt_rows()}

![消融成本与满足率](assets/ablation_cost_fill.png)
*图3 消融回测净成本与 fill rate*

分情景调拨效果（B3无调拨 vs B4全量）：
| 情景 | B3 fill | B4 fill | B3净成本 | B4净成本 | B4发车趟次 |
|---|---|---|---|---|---|
{scen_rows()}

![失衡情景调拨效果](assets/imbalance_transfer.png)
*图4 各情景 B4 发车趟次（灰=均衡情景，红=仓间失衡情景）*

均衡情景 B4 平均发车 {bal_trips:.1f} 趟/10天；单仓爆单情景发车 {surge['B4_full_or']['trips']:.1f} 趟、fill {surge['B3_restore_joint_notransfer']['fill_rate']:.3f}→{surge['B4_full_or']['fill_rate']:.3f}；单仓城配断供情景发车 {cutoff['B4_full_or']['trips']:.1f} 趟、fill {cutoff['B3_restore_joint_notransfer']['fill_rate']:.3f}→{cutoff['B4_full_or']['fill_rate']:.3f}。

配对增量（8情景×10seed同 seed/情景配对，净成本差为负=更省，%为相对基线均值）：
| 对比 | 净成本配对差 | 相对变化 | bootstrap 95% CI | fill rate配对差 |
|---|---|---|---|---|
{paired_rows}

*fill rate与成本依赖还原需求流（防循环论证：报废/发车/库存为可观测口径分开汇报；不得用某还原模型生成的真值给自己算收益，还原收益以Masking真值实验为准）。

> 口径更正（2026-12-26 审计修复后重跑）：旧版「B4 相对 B1 净成本 -13.7%」结论**已撤回**。旧回测存在跨日滚动预测覆盖泄漏、初始库存用测试窗未来10天均值、目标日实际天气特征、OR 允许到期库存满足下期需求、独立仓基线未获 supply_delay 提前期信息、ABC 误标销售额六项问题；上表为全部修复后 8情景×10seed 重跑结果，以此为准。

## 运行
```bash
pip install -r requirements.txt
python3 run_pipeline.py   # 自动下载官方parquet到data/，全量约1小时
python3 -m unittest discover tests
```
静态看板 dashboard.html；可选 streamlit run app.py。详见 docs/项目白皮书.md。
"""
    white=f"""# 项目白皮书 · 生鲜即时零售 OR 决策系统

## 1 定位与互补关系
smart-scm-opt 解决常温品日粒度单仓「预测→安全库存→LLM归因」；本项目解决生鲜即时零售「删失需求还原→小时概率预测→多仓联合补货与同城调拨」。两者数据粒度、核心难点（删失 vs 偏差）、优化结构（单仓公式 vs 多仓MILP）均互补。

## 2 数据与暗坑处理
- 官方源 Dingdong-Inc/FreshRetailNet-50K，CC BY 4.0，parquet sha256 {d['parquet_sha256'][:16]}…。
- city0 三店训练期（前60天）共有满勤SKU {d['n_common_skus']}，仅用训练期销量/断货选40（0.7销量分位+0.3断货分位），选品不看选优/测试期；ABC按训练期销量贡献帕累托分层（A覆盖70%销量、B至90%；sale_amount=sum(hours_sale)为缩放销量、无价格信息，不是销售额）。
- 只切核心窗[6:22]：夜间status在cnt=0日仍出现1，属不可靠标记；夜间销量占比{pct(d['night_sales_share'])}，丢弃为显式假设。
- unit_scale=10；MOQ/仓容相对化并敏感性（见§7）。
- 成本/保质期/仓容/发车费为假设参数，履约回测是半实物仿真，不冒充真实成本。

## 3 断货还原、Masking与自动选优
NB离散度 k={sel['k_fitted']:.3f} 由无断货训练小时矩估计拟合（{sel['k_source']}），不再固定 k=3。还原量级（相对观测销量）：{json.dumps(m['restoration_uplift'],ensure_ascii=False)}。
Masking在选优窗（第60-74天，不触碰回测测试期）多模式：
| 模式 | 方法 | 删失段WAPE | 偏差 |
|---|---|---|---|
{pat_rows()}
下游还原器按午后截断 Masking 分数 WAPE+|BiasPct|/100 自动选优：{json.dumps({k:round(v,4) for k,v in sel['scores'].items()},ensure_ascii=False)}，选中 {method}。in_sample_model_upper_bound 是在未截断 Masking 真值上重拟合的样本内上界，仅作参照、不可部署、不参与选优（原名 oracle 易误解，已改名）。结论与局限：0断货日选择偏差已用分层与多模式界定，但不能完全消除；真实潜需求不可观测，真实数据上的还原收益只能间接验证；自动选优只看午后截断一种模式，早高峰/随机起始下排序可能不同（以表为准）。

## 4 预测与回测接入
选优集选 max_iter={fc['chosen_max_iter']}；纯测试还原目标WAPE {fc['test_restored_target']['wape_uncensored']:.3f}（未删失小时，观测=真值），观测目标 {fc['test_observed_target']['wape_uncensored']:.3f}，季节朴素 {fc['seasonal_naive']['wape_uncensored']:.3f}。P50偏差为负属分位数预测对计数分布的正常现象（中位数<均值）。
天气特征滞后7天（目标日实际天气不可知）；对照实验（未删失小时WAPE，选优/纯测试）：滞后7天 {wa_wape('lag7_production','selection')}/{wa_wape('lag7_production','test')}、无天气 {wa_wape('none_control','selection')}/{wa_wape('none_control','test')}、实际天气泄漏上界 {wa_wape('actual_leaky_upper_bound','selection')}/{wa_wape('actual_leaky_upper_bound','test')}（仅量化、不可部署）。回测接入：B2/B3/B4 使用每日滚动预测（每个测试日以 origin 前还原数据重拟合 Poisson 均值+P90 分位数，小时聚合到4h时段，σ 由 P90-均值 spread 估计），预测按原点版本化存储、当日决策只用当日版本（含跨日外溢），篡改未来需求不改变当期决策（tests/test_p0_fixes.py）；B2_static_profile 保留前75天静态时段均值作对照。归因：B2_static-B1 为还原收益、B2-B2_static 为预测收益（净成本配对差 {fc_attr.get('mean_diff',0):,.0f}，bootstrap CI {fc_attr.get('bootstrap_ci95')}，以实测为准，负值=滚动预测更省）。

## 5 OR模型
MPC horizon 4时段(16h核心窗)，每4h重规划。Age桶 AGE_BUCKETS=7（r=1..6+long），仿真 age_profile、ORModel.B 与本文档统一。库龄守恒为双向累积FIFO约束：下界迫使最旧库存售出/报废/调出或留在年轻累积桶，上界（老化恒等式）限定期末年轻累积桶只能来自期初次年轻桶、同龄调入批次与按保质期入桶的到货，本期到期（r=1）库存若未售出/调出必须报废、不得存续满足下期需求（最小案例：r=1库存10、当期需求0下期10、lead=1、订货成本10缺货罚30，修复前优化器订0、修复后订10，tests/test_p0_fixes.py）。调拨按库龄桶决策、逐桶调出不超期初该桶库存（无调入抵扣，杜绝虚假循环凑最小起运），仿真器按桶精确执行；long桶（>6时段）内部年龄在OR层按一时段老化到r=6近似、仿真层保留真实剩余期，OR侧偏保守。仓对二元开关跨SKU拼车，最小起运20件仓对口径。管线到货拆分 pending_t0（本时段到）/pending_t1（下时段到），订货提前期 lead_epochs 入模（supply_delay 情景 lead=2 时订货在 t+2 入账，不再与 pending 合并成 t=0 立刻到货）。单仓城配供给上限可单独设0（断供情景）。求解HiGHS，平均耗时 {m['backtest']['solve_time_mean']:.2f}s/次，LP兜底 {m['backtest']['lp_fallbacks']} 次。
安全缓冲：规划需求 = 滚动预测均值 + z·sqrt(Σσ²) 累积缓冲按 sqrt 增量分摊到各时段（z=0.8），总缓冲为 z·σ_累积；旧版逐时段 0.8·σ 线性累加使 B4 平均库存虚高至 987（oracle 仅114），已修复，修复后 B4 平均库存 {bt['B4_full_or']['avg_inventory']:,.0f}、B5 oracle {bt['B5_oracle']['avg_inventory']:,.0f}。

## 6 回测与防循环论证
初始库存只用burn-in前10天（第55-64天）历史均值定量，10天burn-in初始化年龄库存（各策略同一静态策略、画像只用burn-in前数据，公平起点且不读测试窗）。独立仓基线order-up-to覆盖lead+1时段，与OR同提前期信息（supply_delay lead=2时覆盖3时段）。指标分两类：可观测口径（报废率/发车/平均库存/周转）与依赖还原真值口径（fill rate/净成本）。配对增量（净成本差/相对基线均值/bootstrap CI/fill差）：B4 vs B2 {paired['B4_full_or_vs_B2_restore_indep']['net_cost']['mean_diff']:+,.0f}（{paired['B4_full_or_vs_B2_restore_indep']['net_cost']['mean_diff']/bt['B2_restore_indep']['net_cost']*100:+.2f}%，CI {paired['B4_full_or_vs_B2_restore_indep']['net_cost']['bootstrap_ci95']}，fill {paired['B4_full_or_vs_B2_restore_indep']['fill_rate']['mean_diff']:+.3f}）；B4 vs B3 {paired['B4_full_or_vs_B3_restore_joint_notransfer']['net_cost']['mean_diff']:+,.0f}（{paired['B4_full_or_vs_B3_restore_joint_notransfer']['net_cost']['mean_diff']/bt['B3_restore_joint_notransfer']['net_cost']*100:+.2f}%，CI {paired['B4_full_or_vs_B3_restore_joint_notransfer']['net_cost']['bootstrap_ci95']}，fill {paired['B4_full_or_vs_B3_restore_joint_notransfer']['fill_rate']['mean_diff']:+.3f}）；B4 vs B1 {paired['B4_full_or_vs_B1_no_restore_indep']['net_cost']['mean_diff']:+,.0f}（{paired['B4_full_or_vs_B1_no_restore_indep']['net_cost']['mean_diff']/bt['B1_no_restore_indep']['net_cost']*100:+.2f}%，CI {paired['B4_full_or_vs_B1_no_restore_indep']['net_cost']['bootstrap_ci95']}）。旧版B4相对B1 -13.7%结论因2026-12-26审计六项问题（预测覆盖泄漏/初始库存读测试窗/实际天气/到期库存可用/基线提前期信息不对等/ABC误标）已撤回，以上为修复后重跑。seed CI不代表跨期业务方差。消融单因素递增，负结果如实保留。

## 7 敏感性
罚金比/调拨成本/保质期/最小起运单因素网格见 outputs/metrics.json sensitivity 字段。unit_scale改变时MOQ与仓容应按均值日销倍数同步缩放，结论对罚金比最敏感（以网格为准）。

## 7.1 同城调拨：均衡修错配、失衡拼车救急
均衡6情景 B4 平均发车 {bal_trips:.1f} 趟/10天，B4-B3 净成本配对差 {split['balanced']['net_cost']['mean_diff']:,.0f}（bootstrap CI {split['balanced']['net_cost']['bootstrap_ci95']}）、fill 配对差 {split['balanced']['fill_rate']['mean_diff']:+.3f}。注：旧版 mip_rel_gap=8% 时均衡情景发车≈0，试点证明那是求解容忍度吞掉了调拨的边际收益（单步目标差约2.2%），并非调拨无价值；现 gap 收紧至2% 且调拨只决策当前时段（滚动重规划），均衡情景下调拨主要修复 SKU 级仓间错配。
仓间失衡2情景：单仓爆单（门店0需求+80%、预测仅见+30%、事件 onset 时门店0库存已耗至15%而他仓120%、门店0城配补货限流至时段上限30%）B4 发车 {surge['B4_full_or']['trips']:.1f} 趟、fill {surge['B3_restore_joint_notransfer']['fill_rate']:.3f}→{surge['B4_full_or']['fill_rate']:.3f}、净成本 {surge['B3_restore_joint_notransfer']['net_cost']:,.0f}→{surge['B4_full_or']['net_cost']:,.0f}；单仓城配断供（门店1订货上限0）B4 发车 {cutoff['B4_full_or']['trips']:.1f} 趟、fill {cutoff['B3_restore_joint_notransfer']['fill_rate']:.3f}→{cutoff['B4_full_or']['fill_rate']:.3f}、净成本 {cutoff['B3_restore_joint_notransfer']['net_cost']:,.0f}→{cutoff['B4_full_or']['net_cost']:,.0f}。失衡合计 B4-B3 净成本配对差 {split['imbalance']['net_cost']['mean_diff']:,.0f}（bootstrap CI {split['imbalance']['net_cost']['bootstrap_ci95']}）、fill 配对差 {split['imbalance']['fill_rate']['mean_diff']:+.3f}、发车配对差 {split['imbalance']['trips']['mean_diff']:+.1f} 趟。结论以实测数字为准：调拨在均衡时修 SKU 错配、在仓间失衡时拼车救急，失衡收益量级更大。

## 8 局限
真实潜需求不可观测；0断货日选择偏差；夜间需求丢弃；成本参数假设；long桶内部年龄OR层保守近似；90天单城三店外推有限；天气滞后7天（无真实天气预报源，实际天气仅作泄漏上界对照），discount/activity按事先公布计划量假设；失衡情景为构造情景（爆单幅度/断供为假设），非真实事件回放。
"""
    open('README.md','w').write(readme)
    open('docs/项目白皮书.md','w').write(white)
    open('docs/总体方案.md','w').write("# 总体方案（与README同源生成）\n\n"+readme)
    return readme

if __name__=='__main__': generate()
