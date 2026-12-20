# fresh-scm-or · 生鲜即时零售决策系统

**真实断货还原 → 需求预测 → 运筹优化（OR 多仓联合补货与同城调拨）**

与 [smart-scm-opt](https://github.com/mww1-zxj/smart-scm-opt) 互补：那边是常温日粒度单仓预测+安全库存+LoRA归因；这边是生鲜小时级删失需求还原+多仓联合补货/同城调拨 MILP（易腐+时效），不做 LoRA。

## 数据（真实底座 + 半实物仿真，严格区分）
- 真实：[FreshRetailNet-50K](https://huggingface.co/datasets/Dingdong-Inc/FreshRetailNet-50K)（叮咚买菜，CC BY 4.0），city_id=0、门店 18/235/263、训练期（前60天）共有满勤 SKU 95 个中按训练期销量与断货率选 40 个（选品不看选优/测试期，防微泄漏）、90 天（2024-03-28~2024-06-25）、核心营业窗 6-22 时共 16 小时。核心窗断货率 21.5%。ABC 按训练期销售额帕累托分层（A=覆盖70%销售额的最小SKU集，B=至90%，C=其余，见 data/sku_master.csv）。
- 夜间 0-5/22-23 时 status 不可靠（stock_hour6_22_cnt=0 的日子夜间仍有 status=1），已排除；夜间销量占比 6.1%，丢弃该时段需求是明确假设。
- hours_sale 为官方全局缩放脱敏小数，`config.json` 中 unit_scale=10 换算业务件数；MOQ/仓容按相对量级设定并做敏感性。
- 成本参数（毛利/报损/发车费/仓容/保质期）与履约环境为**真实需求流上的半实物仿真回测**，不是叮咚真实成本。

## 方法
1. **断货还原阶梯**：naive / 丢弃删失 / 小时占比 / Tobit-EM(NB条件期望，离散度 k=3.23 由无断货训练小时矩估计拟合，非硬编码) / IPW删失感知。Masking 另报 in_sample_model_upper_bound（在未截断真值上重拟合的样本内上界，不可部署、不参与选优）。
2. **Masking真值实验 + 自动选优**：选优窗（第60-74天）0断货日人工截断（午后/早高峰/随机起始），按星期与销量分层；下游还原器按 Masking 分数 WAPE+|BiasPct|/100 程序化自动选优，本次选中 **hourshare**（分数 {"hourshare": 0.832, "discard": 0.884, "tobit_em_nb": 0.941, "ipw": 0.882}）。注意0断货日是选择偏差子集（需求偏低/库存偏高）。
3. **预测**：还原后小时 P50/P90 评估（expanding window，选优60/67日原点/纯测试76/83日原点分离，特征滞后≥7天）；回测真正接入**每日滚动预测**：每个测试日以 origin 前数据重拟合 Poisson 均值 + P90 分位数模型，聚合到 4h 时段供 B2/B3/B4 使用；B2_static_profile 保留静态时段均值作归因对照（B1→B2_static=还原收益，B2_static→B2=预测收益）。
4. **OR**：MPC滚动（4h决策时段，horizon 4），变量订货/调拨/仓对拼车二元开关z(u→v)（跨SKU总量，6条有向仓对）/Age库龄分层库存（AGE_BUCKETS=7，r=1..6+long，仿真/OR/文档统一）/缺货/过期；FIFO累积约束；最小起运仓对口径；仓容、城配总供给与单仓供给上限；管线到货按 t=0/t=1 拆分、订货提前期入模、调拨只决策当前时段滚动重规划、mip_rel_gap=2%；安全缓冲为累积口径 z·√(Σσ²) 按 sqrt 增量分摊（非逐时段线性累加）；scipy.optimize.milp(HiGHS)，time_limit与gap已设，LP松弛兜底计数。
5. **消融**：B0(s,S) → B1不还原独立仓 → B2_static静态还原对照 → B2滚动预测独立仓 → B3联合无调拨 → B4全量（含同城调拨） → B5 oracle；8情景（6均衡 + 单仓爆单/单仓城配断供2个仓间失衡）×10 seed配对，bootstrap CI（seed CI不代表业务方差）。

## 关键结果
Masking（选优窗午后截断，n=981个0断货日）：
| 方法 | 下午WAPE | 下午偏差 | 全天偏差 |
|---|---|---|---|
| naive_masked | 1.000 | -100.0% | -38.1% |
| hourshare | 0.821 | -1.1% | -0.4% |
| discard | 0.842 | +4.2% | +1.6% |
| tobit_em_nb | 0.853 | +8.7% | +3.3% |
| ipw | 0.842 | +4.0% | +1.5% |
| in_sample_model_upper_bound | 0.788 | +1.7% | +0.6% |

![Masking 对比](assets/masking_comparison.png)
*图1 Masking 还原方法对比（绿=自动选优送入下游的方法）*

![还原量级](assets/restoration_uplift.png)
*图2 各还原方法相对观测销量的量级*

预测纯测试集：还原目标 WAPE(未删失小时) 0.655 vs 观测目标 0.671，季节朴素 0.815；P90覆盖 88.3%。滚动预测相对静态对照的净成本配对差（B2-B2_static）-14,055，bootstrap CI [-15941.194707486326, -12399.54461679555]。

回测（8情景×10seed均值）：
| 策略 | fill rate* | 报废率 | 净成本* | 发车趟次 | 平均库存 |
|---|---|---|---|---|---|
| B0_sS_naive | 0.539 | 0.3% | 472,858 | 0.0 | 411 |
| B1_no_restore_indep | 0.594 | 0.3% | 452,651 | 0.0 | 445 |
| B2_static_profile | 0.679 | 0.3% | 415,637 | 0.0 | 659 |
| B2_restore_indep | 0.704 | 0.6% | 401,582 | 0.0 | 737 |
| B3_restore_joint_notransfer | 0.707 | 0.6% | 401,363 | 0.0 | 746 |
| B4_full_or | 0.742 | 0.6% | 390,463 | 89.3 | 772 |
| B5_oracle | 0.921 | 0.0% | 308,372 | 3.8 | 60 |

![消融成本与满足率](assets/ablation_cost_fill.png)
*图3 消融回测净成本与 fill rate*

分情景调拨效果（B3无调拨 vs B4全量）：
| 情景 | B3 fill | B4 fill | B3净成本 | B4净成本 | B4发车趟次 |
|---|---|---|---|---|---|
| normal | 0.769 | 0.784 | 329,388 | 325,331 | 82.1 |
| demand_up20 | 0.696 | 0.712 | 425,614 | 420,546 | 86.5 |
| heatwave | 0.713 | 0.729 | 436,669 | 431,576 | 90.6 |
| supply_delay | 0.737 | 0.754 | 341,519 | 336,342 | 96.2 |
| promo | 0.778 | 0.792 | 441,268 | 435,736 | 84.2 |
| high_stockout | 0.731 | 0.747 | 377,970 | 373,277 | 88.8 |
| local_surge_store0 | 0.704 | 0.724 | 447,545 | 440,745 | 96.8 |
| dc_cutoff_store1 | 0.530 | 0.692 | 410,928 | 360,150 | 89.4 |

![失衡情景调拨效果](assets/imbalance_transfer.png)
*图4 各情景 B4 发车趟次（灰=均衡情景，红=仓间失衡情景）*

均衡情景 B4 平均发车 88.1 趟/10天；单仓爆单情景发车 96.8 趟、fill 0.704→0.724；单仓城配断供情景发车 89.4 趟、fill 0.530→0.692。

*fill rate与成本依赖还原需求流（防循环论证：报废/发车/库存为可观测口径分开汇报；不得用某还原模型生成的真值给自己算收益，还原收益以Masking真值实验为准）。

## 运行
```bash
pip install -r requirements.txt
python3 run_pipeline.py   # 自动下载官方parquet到data/，全量约1小时
python3 -m unittest discover tests
```
静态看板 dashboard.html；可选 streamlit run app.py。详见 docs/项目白皮书.md。
