# IJCAI-18 Alimama CVR Prediction

一个面向搜索广告转化率（CVR）预测的时序建模项目，完整记录了从数据准备、基础模型、特征工程、跨时间失效诊断，到目标域适配的实验过程。

项目重点不是单纯提高验证集分数，而是回答：

> 当 Source 模型在未来日期明显失效时，问题来自特征不足、整体转化率变化，还是更深层的数据状态变化？在目标日早期成熟标签可用的条件下，模型能否适应新的流量状态？

[查看实验迭代记录](docs/experiment-log.md)

---

## 项目亮点

- 基于 **10,432,036** 条搜索广告样本完成数据准备、建模和诊断；
- 采用严格业务时间切分，避免随机划分掩盖跨时间泛化问题；
- 构造 Daily PIT、Same-day PIT、Strict Behavior 和 Query–Item Relevance；
- 在特征工程无法恢复 OOT 后，从 `P(Y)`、`P(X)`、`P(X|Y)`、Source score 和 PIT 稳定性进行分层诊断；
- 使用目标日早期成熟标签进行 supervised temporal target adaptation；
- Final Holdout 上，AUC 从 **0.653680** 提升至 **0.699556**，LogLoss 相对降低 **11.09%**。

---

## 实验主线

```text
00 Data Preparation
        ↓
01 Exploratory Data Analysis
        ↓
02 Baselines
        ↓
03 Feature Engineering & Ablation
        ↓
04 Drift Diagnosis
        ↓
05 Supervised Temporal Target Adaptation
```

基础时间切分：

```text
Source Train : 2018-08-31 ~ 2018-09-05
Source Valid : 2018-09-06
OOT          : 2018-09-07
```

目标域适配阶段进一步划分：

```text
Target Train : 00:00–09:00
Target Valid : 09:00–10:00
Calibration  : 10:00–11:00
Final Holdout: 11:00–12:00
```

---

## 核心结果

### 1. Source 模型出现明显跨时间失效

Basic LightGBM 在 Source Valid 上表现正常，但进入未来一天 OOT 后，排序能力和概率预测均明显下降：

| Split | True CVR | Prediction Mean | LogLoss | AUC |
|---|---:|---:|---:|---:|
| Source Valid | 0.5498% | 0.9855% | 0.031761 | 0.800100 |
| OOT | 4.6089% | 1.5513% | 0.203985 | 0.645310 |

### 2. 更丰富的 Source 特征仍无法恢复 OOT

| Model | Source Valid LogLoss | Source Valid AUC | OOT LogLoss | OOT AUC |
|---|---:|---:|---:|---:|
| Basic LightGBM | 0.031761 | 0.800100 | **0.203985** | **0.645310** |
| + All-history PIT | 0.030636 | 0.814977 | 0.227604 | 0.634077 |
| + Recent PIT | 0.030579 | 0.814997 | 0.241448 | 0.622906 |
| + Strict Behavior | **0.030202** | 0.826278 | 0.239968 | 0.632844 |
| + Query–Item Relevance | 0.030212 | **0.826793** | 0.238024 | 0.635195 |

PIT、行为和相关性特征能够改善 Source Valid，但不能恢复未来日期表现，因此 OOT failure 不能简单归因于 Basic model 缺少若干业务特征。

### 3. 目标域适配恢复了后续时间窗口表现

Target Valid 最终选择 `B5 + Query–Item Relevance`。在 Final Holdout 上：

| Model | Prediction Mean | LogLoss | AUC |
|---|---:|---:|---:|
| Source Basic | 1.7075% | 0.187248 | 0.653680 |
| Selected Target B5 | 4.2787% | **0.166474** | **0.699556** |

```text
ΔAUC                       = +0.045876
Relative LogLoss reduction = 11.09%
```

累计消融表明，**fresh Target supervision 是主要恢复来源**，Daily PIT、Same-day PIT、Strict Behavior 和 Query–Item Relevance 在此基础上继续提供增量。

---

## 漂移诊断摘要

04 没有根据一次 AUC 下降直接宣称发生完整 Concept Drift，而是分别检查不同层面的变化：

| 诊断 | 主要结果 | 说明 |
|---|---:|---|
| 小时对齐后的 CVR | 0.8731% → 4.6089% | 高 CVR 不是上午时间窗口造成的假象 |
| Oracle base-rate correction | LogLoss 0.203985 → 0.183511 | 整体转化率变化解释了部分概率误差 |
| Correction 后 AUC | 0.645310 → 0.645310 | 统一先验修正无法恢复排序能力 |
| Hour-matched no-hour Adversarial AUC | 0.846616 | 基础特征联合分布具有明显日期可分性 |
| Conditional Adversarial AUC | Y=0: 0.836479；Y=1: 0.712944 | Pure label-shift 假设缺乏支持 |
| Calibration slope | 1.0973 → 0.5783 | Source score 与真实风险的映射明显变弱 |
| Maximum PIT PSI | 0.6630 | 近期历史信号与新状态出现脱节 |

这里观测的是多个实证代理，尤其是 `P(Y | Source Score)` 的稳定性，而不是对完整高维 `P(Y | X)` 变化的数学证明。

---

## 主要方法

- **Baseline**：Global Prior → Logistic Regression → Basic LightGBM；
- **Daily PIT**：对 item、shop、brand 构造 all / 1d / 3d 历史统计，严格满足 `history date < prediction date`；
- **Same-day PIT**：当前小时只读取目标日更早完整小时的反馈；
- **Strict Behavior**：user、user-item、user-shop 的历史强度与时间间隔，同一 timestamp 内样本不能互相成为历史；
- **Query–Item Relevance**：类目/属性交集、Jaccard、Coverage、层级匹配及 IDF 加权相关性；
- **Model Selection**：以 Target Valid LogLoss 为主，AUC 和特征数作为 tie-break；
- **Calibration**：模型固定后，仅在独立窗口检查 intercept-only logit offset。

---

## Notebook 导航

| Notebook | 内容 | 主要输出 |
|---|---|---|
| [00-data-preparation.ipynb](notebooks/00-data-preparation.ipynb) | 分块读取、固定 Schema、TXT 转 Parquet | 10,432,036 行；10.27 GB → 3.26 GB |
| [01-eda.ipynb](notebooks/01-eda.ipynb) | 标签、时间趋势、实体长尾、基础字段分析 | Source Train CVR 1.2254%，明确后续建模方向 |
| [02-baselines.ipynb](notebooks/02-baselines.ipynb) | Global Prior、Logistic Regression、Basic LightGBM | 发现未来一天 OOT 明显失效 |
| [03-feature-engineering.ipynb](notebooks/03-feature-engineering.ipynb) | PIT、Behavior、Query–Item 累计消融 | 改善 Source Valid，但不能恢复 OOT |
| [04-drift-diagnosis.ipynb](notebooks/04-drift-diagnosis.ipynb) | `P(Y)`、`P(X)`、`P(X|Y)`、Source score、PIT 稳定性诊断 | 排除单纯 prior-only 解释 |
| [05-target-adaptation.ipynb](notebooks/05-target-adaptation.ipynb) | Target retraining、累计消融、Calibration、Final Holdout | AUC 0.653680 → 0.699556 |

历史实验、失败方案和方法演进见：

- [实验迭代记录](docs/experiment-log.md)

---

## 仓库结构

```text
ijcai18-alimama-cvr/
├── data/
│   ├── raw/
│   │   └── README.md
│   └── processed/
│       └── README.md
├── docs/
│   └── experiment-log.md
├── notebooks/
│   ├── 00-data-preparation.ipynb
│   ├── 01-eda.ipynb
│   ├── 02-baselines.ipynb
│   ├── 03-feature-engineering.ipynb
│   ├── 04-drift-diagnosis.ipynb
│   └── 05-target-adaptation.ipynb
├── results/
│   ├── baselines/
│   ├── feature_engineering/
│   ├── drift_diagnosis/
│   ├── target_adaptation/
│   └── figures/
├── .gitignore
├── README.md
└── requirements.txt
```

---

## 数据准备与运行

仓库不包含体积较大的原始 TXT 和处理后 Parquet。

将原始文件放置为：

```text
data/raw/ijcai_round2_train.txt
```

安装依赖：

```bash
pip install -r requirements.txt
```

然后按顺序运行：

```text
00 → 01 → 02 → 03 → 04 → 05
```

`00-data-preparation.ipynb` 将生成：

```text
data/processed/train_data.parquet
```

整个项目统一使用：

```text
Unix timestamp
→ UTC
→ Asia/Shanghai
→ business date / hour
```

后续 Notebook 会读取前序阶段生成的模型或结果文件。Kaggle 环境下可将上游 Notebook Output 挂载为 Input；本地运行时，可通过各 Notebook `Inputs` 单元列出的环境变量显式指定文件路径。

主要依赖：

```text
Python
NumPy / Pandas / SciPy
PyArrow / Parquet
scikit-learn
LightGBM
Matplotlib
Joblib
```

---

## 适用边界

- Target Adaptation 属于 **supervised temporal adaptation simulation**，不是无标签域适配；
- Same-day PIT 假设更早完整小时的转化标签已经成熟并可使用；
- 2018-09-07 已在前序 Notebook 中用于回顾性诊断，因此 11:00–12:00 的 Final Holdout 是适配流程内部的 temporal holdout，并非此前完全未观察过的独立外部测试集；
- 真实广告系统仍需要进一步处理 conversion delay、attribution window、label maturity、watermark 和 rolling retraining；
- 本项目用于展示时序建模、漂移诊断和适配思路，不是 IJCAI-18 比赛的无标签提交方案。

---

## 项目结论

```text
发现跨时间失效
→ 验证特征不足假设
→ 发现 Source 特征无法恢复 OOT
→ 拆分并诊断数据变化
→ 根据诊断改变训练策略
→ 使用严格时间边界验证目标域适配效果
```

最重要的实验结论是：

> 当流量进入新的 Target regime 后，继续优化 Source-only model 的收益有限；在目标日早期成熟标签可用的条件下，fresh Target supervision 是恢复模型的主要手段，而时间历史、用户行为和搜索相关性特征继续提供增量价值。
