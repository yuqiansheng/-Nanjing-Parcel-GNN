# 南京地块多 Baseline 展示工程

这个目录是当前项目的主实验入口，用来统一完成两个任务的 baseline 训练、评估和可视化展示。

## 当前接入的模型

目前一共接入了 9 个 baseline：

- `NN`
- `GCN`
- `GraphSAGE`
- `GAT`
- `RGCN`
- `GIN`
- `SGC`
- `APPNP`
- `GATv2`

其中：

- 前 5 个模型来自 `GNN-land-use/models.py`
- 后 4 个模型在 `clean_baseline/graph_baselines.py` 中基于 `torch-geometric` 进行了统一实现

## 两个任务

### 任务一：2024 年时序预测

利用 `2015-2023` 历史地块形态、类别属性和 POI 信息，预测 `2024` 年地块的：

- 形态指标
- POI 功能分布

### 任务二：相邻地块属性与 POI 补全

对每个年份中的部分地块进行特征遮蔽，再基于：

- 相邻地块关系
- 地铁-地块关系
- 道路-地块关系

完成属性与 POI 分布补全。

## 模型来源与定位

### 已保留的原始 GitHub 模型

- `NN`：无图结构对照基线
- `GCN`：经典图卷积传播基线
- `GraphSAGE`：邻域采样与聚合基线
- `GAT`：经典注意力图模型
- `RGCN`：多关系图卷积基线

### 新增的补充 Baseline

- `GIN`：更强表达能力的经典 GNN 基线
- `SGC`：极简传播基线，用于检验图传播本身是否有效
- `APPNP`：先预测再做 Personalized PageRank 传播
- `GATv2`：相对更新的注意力基线，用于和原始 GAT 对照

## 启动方式

推荐在项目根目录运行：

```bash
run_train.bat
run_app.bat
```

## 主要输出

运行完成后，展示结果会写入：

- `clean_baseline/outputs/professional_demo/task1_leaderboard.csv`
- `clean_baseline/outputs/professional_demo/task2_leaderboard.csv`
- `clean_baseline/outputs/professional_demo/task2_yearly_metrics.csv`
- `clean_baseline/outputs/professional_demo/task1_predictions/`
- `clean_baseline/outputs/professional_demo/dashboard_summary.json`
