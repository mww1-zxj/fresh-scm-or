# fresh-scm-or · 生鲜即时零售决策系统

**真实断货还原 → 需求预测 → 运筹优化（OR 多仓联合补货与同城调拨）**

与 [smart-scm-opt](https://github.com/mww1-zxj/smart-scm-opt) 互补：那边是常温日粒度单仓预测+安全库存+LoRA归因；这边是生鲜小时级删失需求还原+多仓联合补货/同城调拨 MILP（易腐+时效），不做 LoRA。

## 数据（真实底座 + 半实物仿真，严格区分）
- 真实：[FreshRetailNet-50K](https://huggingface.co/datasets/Dingdong-Inc/FreshRetailNet-50K)（叮咚买菜，CC BY 4.0），city_id=0、门店 18/235/263、共有满勤 SKU 95 个中按销量与断货率选 40 个、90 天（2024-03-28~2024-06-25）、核心营业窗 6-22 时共 16 小时。核心窗断货率 22.3%。
- 夜间 0-5/22-23 时 status 不可靠（stock_hour6_22_cnt=0 的日子夜间仍有 status=1），已排除；夜间销量占比 6.1%，丢弃该时段需求是明确假设。
- hours_sale 为官方全局缩放脱敏小数，`config.json` 中 unit_scale=10 换算业务件数；MOQ/仓容按相对量级设定并做敏感性。
- 成本参数（毛利/报损/发车费/仓容/保质期）与履约环境为**真实需求流上的半实物仿真回测**，不是叮咚真实成本。

## 方法
1. **断货还原阶梯**：naive / 丢弃删失 / 小时占比 / Tobit-EM(NB条件期望) / IPW删失感知 / Oracle(仅Masking上界)。
2. **Masking真值实验**：0断货日人工截断（午后/早高峰/随机起始），按星期与销量分层。注意0断货日是选择偏差子集（需求偏低/库存偏高）。
3. **预测**：还原后小时 P50/P90，expanding window，选优(60/67日原点)/纯测试(76/83日原点)分离，特征滞后≥7天防泄漏。
4. **OR**：MPC滚动（4h决策时段， horizon 4），变量订货/调拨/仓对拼车二元开关z(u→v)（跨SKU总量，6条有向仓对）/Age库龄分层库存/缺货/过期；FIFO累积约束；最小起运仓对口径；仓容与城配供给上限；动态安全缓冲（残差分位数近似）；scipy.optimize.milp(HiGHS)，time_limit与gap已设，LP松弛兜底计数。
5. **消融**：B0(s,S) → B1不还原独立仓 → B2还原独立仓 → B3还原联合无调拨 → B4全量 → B5 oracle，单因素递增；6情景×10 seed配对，bootstrap CI（seed CI不代表业务方差）。

## 关键结果
Masking（午后截断，n=1919个0断货日）：
| 方法 | 下午WAPE | 下午偏差 | 全天偏差 |
|---|---|---|---|
| naive_masked | 1.000 | -100.0% | -37.6% |
| hourshare | 0.812 | +1.5% | +0.6% |
| discard | 0.836 | +2.4% | +0.9% |
| tobit_em_nb | 0.845 | +6.3% | +2.4% |
| ipw | 0.841 | +1.9% | +0.7% |
| oracle | 0.765 | +1.0% | +0.4% |

预测纯测试集：还原目标 WAPE(未删失小时) 0.665 vs 观测目标 0.779，季节朴素 0.790；P90覆盖 87.7%。

回测（6情景×10seed均值）：
| 策略 | fill rate* | 报废率 | 净成本* | 发车趟次 | 平均库存 |
|---|---|---|---|---|---|
| B0_sS_naive | 0.591 | 0.2% | 444,325 | 0.0 | 434 |
| B1_no_restore_indep | 0.656 | 0.1% | 420,734 | 0.0 | 466 |
| B2_restore_indep | 0.728 | 0.2% | 390,482 | 0.0 | 638 |
| B3_restore_joint_notransfer | 0.802 | 0.3% | 366,219 | 0.0 | 987 |
| B4_full_or | 0.802 | 0.3% | 366,220 | 0.0 | 987 |
| B5_oracle | 0.931 | 0.1% | 298,328 | 1.5 | 114 |

*fill rate与成本依赖还原需求流（防循环论证：报废/发车/库存为可观测口径分开汇报；不得用某还原模型生成的真值给自己算收益，B1→B2的还原收益以Masking真值实验为准）。

## 运行
```bash
pip install -r requirements.txt
python3 run_pipeline.py   # 自动下载官方parquet到data/，全量约40分钟
python3 -m unittest discover tests
```
静态看板 dashboard.html；可选 streamlit run app.py。详见 docs/项目白皮书.md。
