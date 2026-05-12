# 毕业设计工作量增强清单

这份清单对应当前项目已经完成和可以继续扩展的论文工作量。当前重点不是继续堆模型数量，而是把“为什么有效、在什么情况下有效、结果是否稳定”做扎实。

## 已完成

1. 近期 GNN baseline 更新

当前默认主线已经从早期弱 baseline 收缩为：

- `NN`：纯非图 baseline，用来证明图结构是否真的有用。
- `GeoHG`：空间异构图 baseline，适合地块、地铁、道路等空间实体混合建模。
- `HetGFD`：缺失特征补全 baseline，适合任务二。
- `SEHTGNN`：异构时序图 baseline，适合年度快照。
- `HHGT`：异构图 Transformer baseline，用来替代较旧的关系图模型。
- `HTHGN`：异构时序超图 baseline，适合高阶空间关系。
- `MARTHGNN`：本文候选模型。

2. 训练入口增强

已支持：

- 指定模型子集：`--models NN,MARTHGNN,HTHGN`
- 指定任务二遮蔽比例：`--task2-mask-ratio 0.4`
- 保留完整图、去道路、去地铁、仅地块邻接图等关系设置。

入口文件：

- `clean_baseline/run_all_baselines.py`
- `clean_baseline/baseline_suite.py`

3. MART-HGNN 组件消融

已加入以下消融模型：

- `MARTHGNN_NO_MISSING`：去掉显式缺失感知。
- `MARTHGNN_NO_HYPER`：去掉高阶超图分支。
- `MARTHGNN_NO_TEMPATTN`：去掉时序注意力。
- `MARTHGNN_SHARED_HEAD`：把形态和 POI 双解码头改成共享解码头。

目的：证明 `MARTHGNN` 的模块不是随便堆叠，而是可以逐项解释。

4. 关系消融

已跑：

- 完整异构图。
- 去掉道路关系。
- 去掉地铁关系。
- 仅地块邻接图。

目的：回答“地铁和道路到底有没有用”，避免只给出一个完整图结果。

5. 遮蔽比例鲁棒性

已跑任务二遮蔽比例：

- `10%`
- `20%`
- `30%`
- `40%`
- `50%`

对比模型：

- `NN`
- `HTHGN`
- `MARTHGNN`

目的：说明任务二不只是固定 30% 遮蔽下有效，而是在缺失程度变化时仍然可以分析模型稳定性。

## 本次增强实验输出

输出目录：

`clean_baseline/outputs/thesis_workload_20260510`

关键文件：

- `WORKLOAD_EXPERIMENTS.md`：本次实验说明。
- `mart_component_ablation.csv`：MART-HGNN 组件消融结果。
- `relation_ablation_summary.csv`：关系消融结果。
- `mask_ratio_robustness.csv`：遮蔽比例鲁棒性结果。
- `workload_summary.json`：以上结果的 JSON 汇总。

本次实验配置：

- `seed=42`
- `task2_epochs=30`
- `task2_patience=6`

说明：这是一版工作量增强实验初版，适合用于判断趋势和组织论文实验章节。正式定稿前，建议把关键表格用更多 epoch 和多个 seed 再复跑。

## 正式版组件消融与关系消融

正式版输出目录：

`clean_baseline/outputs/thesis_workload_formal_20260510`

正式版配置：

- `seed=42`
- `task2_epochs=80`
- `task2_patience=15`
- 跑了组件消融和关系消融。
- 遮蔽比例鲁棒性仍保留在初版目录，因为它主要用于展示趋势。

正式版组件消融结果：

| 模型变体 | Overall |
| --- | ---: |
| `MARTHGNN` | `0.2045` |
| `MARTHGNN_NO_MISSING` | `0.2065` |
| `MARTHGNN_NO_HYPER` | `0.2065` |
| `MARTHGNN_SHARED_HEAD` | `0.2224` |
| `MARTHGNN_NO_TEMPATTN` | `0.2552` |

解释：

- 完整 `MARTHGNN` 排名第一，说明当前结构整体是有效的。
- 去掉 `missing_mask` 后从 `0.2045` 变为 `0.2065`，说明显式缺失感知有小幅正贡献。
- 去掉高阶超图分支后从 `0.2045` 变为 `0.2065`，说明高阶空间关系有小幅正贡献。
- 共享解码头变为 `0.2224`，说明形态指标和 POI 分布分开预测更合理。
- 去掉时序注意力变为 `0.2552`，退化最明显，说明时间建模是任务二补全的重要模块。

正式版关系消融结果：

| 图结构设置 | Overall |
| --- | ---: |
| 去掉道路关系，保留地铁 | `0.2020` |
| 完整异构图 | `0.2045` |
| 仅地块邻接图 | `0.2059` |
| 去掉地铁关系，保留道路 | `0.2095` |

解释：

- 去掉道路、保留地铁时结果最好，说明当前道路关系可能带入了一些噪声。
- 完整异构图优于仅地块邻接图，说明交通类关系总体仍有价值。
- 去掉地铁、保留道路的结果最差，说明地铁关系比道路关系更稳定、更有帮助。
- 后续可以把“道路关系如何接入”作为模型改进或误差分析的一个讨论点。

## 本次初版结果的主要发现

1. 组件消融中，去掉时序注意力退化最明显。

`MARTHGNN_NO_TEMPATTN` 的任务二 `Overall` 明显变差，说明年度序列中的时间信息确实有用。

2. 缺失感知和高阶关系分支有正向趋势。

`MARTHGNN_NO_MISSING`、`MARTHGNN_NO_HYPER` 均比完整 `MARTHGNN` 略差，说明这两个模块有必要保留。

3. 关系消融中，完整图和去道路非常接近。

这说明道路关系目前可能有一定噪声，后续可以继续优化道路关系的接入方式，而不是简单认为道路一定无效。

4. 遮蔽比例越高，任务越难。

`10% -> 50%` 遮蔽时，所有模型整体误差上升，符合直觉。`MARTHGNN` 在所有遮蔽比例下都明显优于 `NN` 和 `HTHGN`，这对论文结果很有用。

## 最推荐继续正式化的工作

1. 多 seed 复跑

已完成一版 `seed=42, 123, 2026` 的任务二关键模型稳定性实验，输出见 `clean_baseline/outputs/thesis_stability_20260510`。

2. 关键实验加长训练

建议把组件消融和关系消融用正式训练配置复跑：

- `task2_epochs=80`
- `task2_patience=15`

这一项已完成，见 `clean_baseline/outputs/thesis_workload_formal_20260510`。

3. 案例分析

选 3-5 个地块，对比真实值、预测值和误差，展示模型具体在哪里预测得好或不好。

4. 复杂度分析

统计每个模型的参数量、训练时间和推理时间。这个不一定提升分数，但很能体现论文完整性。

## 常用命令

运行主训练：

```powershell
.\run_train.bat
```

只跑指定模型：

```powershell
.\run_train.bat --models NN,MARTHGNN,HTHGN
```

跑 40% 遮蔽比例：

```powershell
.\run_train.bat --task2-mask-ratio 0.4 --models NN,MARTHGNN,HTHGN
```

运行工作量增强实验：

```powershell
.\run_thesis_workload_experiments.bat
```

如果想更正式一点：

```powershell
.\run_thesis_workload_experiments.bat --task2-epochs 80 --task2-patience 15
```

运行多 seed 稳定性和参数量统计：

```powershell
.\run_thesis_stability_experiments.bat
```

## 多 seed 稳定性与复杂度分析

输出目录：

`clean_baseline/outputs/thesis_stability_20260510`

本次配置：

- `seed=42,123,2026`
- `task2_epochs=50`
- `task2_patience=10`
- `task2_mask_ratio=0.3`
- 对比模型：`NN`、`HTHGN`、`MARTHGNN`

多 seed 结果：

| 模型 | Overall 均值 | Overall 标准差 |
| --- | ---: | ---: |
| `MARTHGNN` | `0.2464` | `0.0025` |
| `HTHGN` | `0.3480` | `0.0132` |
| `NN` | `0.5578` | `0.0100` |

解释：

- `MARTHGNN` 在 3 个 seed 下都明显优于 `HTHGN` 和 `NN`。
- `MARTHGNN` 的标准差最小，说明当前任务二结果不太像偶然跑出来的单次结果。
- 这组实验使用 50 轮，是稳定性验证版；正式主结果仍以 80 轮主实验为准。

模型参数量：

| 模型 | 参数量 |
| --- | ---: |
| `NN` | `18,836` |
| `HetGFD` | `38,999` |
| `GeoHG` | `150,548` |
| `HTHGN` | `169,268` |
| `SEHTGNN` | `215,349` |
| `HHGT` | `310,485` |
| `MARTHGNN` | `1,059,669` |

解释：

- `MARTHGNN` 参数量最大，但仍是百万级参数，不属于特别重的大模型。
- 它在任务二上的提升明显大于参数量增加带来的普通收益，可以在论文中配合组件消融一起说明“结构设计有效”。
- 后续如果老师担心模型偏重，可以继续补训练时间或推理时间统计。

## 自动论文分析报告

输出目录：

`clean_baseline/outputs/thesis_analysis_20260510`

新增入口：

```powershell
.\run_thesis_analysis_report.bat
```

该脚本不会重新训练，只读取现有实验结果并生成论文可用分析表。

已生成文件：

- `THESIS_ANALYSIS_REPORT.md`：主实验、消融、关系、鲁棒性、多 seed、年度误差和复杂度的综合报告。
- `final_task_performance_long.csv`：完整图和仅地块邻接图的任务一/任务二完整结果长表。
- `component_ablation_with_delta.csv`：组件消融及相对完整模型的差值。
- `relation_ablation_with_delta.csv`：关系消融及相对完整图的差值。
- `mask_ratio_robustness_copy.csv`：遮蔽比例鲁棒性结果。
- `task2_multiseed_summary_copy.csv`：多 seed 均值和标准差。
- `complexity_efficiency.csv`：参数量、任务二结果和相对 `NN` 的提升。
- `task2_marthgnn_year_difficulty.csv`：`MARTHGNN` 在不同年份的任务二误差。
- `task2_yearly_overall_pivot.csv`：不同模型按年份的任务二误差透视表。
- `task1_indicator_error_summary.csv`：任务一各形态指标和 POI 类别误差。
- `task1_high_error_cases.csv`：任务一高误差地块案例。

当前报告中的关键发现：

- 主实验：任务一仍是 `NN` 最优，任务二是 `MARTHGNN` 最优。
- 组件消融：时序注意力退化最大，双解码头、缺失感知和高阶超图分支均有贡献。
- 关系消融：地铁关系更稳定，道路关系可能存在噪声。
- 多 seed：`MARTHGNN` 的均值最好，标准差最小。
- 年度误差：`2018` 年相对最容易，`2020` 年相对最难。
- 复杂度：`MARTHGNN` 参数量约 `1.06M`，比 baseline 更大但仍是可接受的轻量级规模。
