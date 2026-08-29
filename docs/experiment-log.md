# 实验迭代记录：从基础模型到目标域适配

## 1. 文档说明

这份文档记录的是项目开发过程中真正影响了最终方案的几次重要迭代，而不是把所有历史 Notebook 按时间逐个罗列。

项目从 2026 年 5 月开始，经历了数据处理、探索性分析、基础模型、历史统计、Word2Vec、Query–Item 匹配、漂移诊断和目标域适配等阶段。中间有些方案取得了小幅提升，有些方案没有稳定收益，也有些版本因为内存、路径或实验设计问题没有进入最终流程。

需要提前说明：

> 不同历史版本在业务时区、时间切分、特征集合和验证规则上存在差异，因此旧版本指标不能全部直接横向比较。本文主要记录方法是怎样一步步演进的，最终结果以 `00–05` 六个 GitHub 主体 Notebook 为准。


---

## 2. 项目迭代总览

| 阶段 | 时间 | 主要工作 | 主要变化 |
|---|---|---|---|
| 数据准备与 EDA | 2026 年 5 月 | 大文件处理、数据概览、时间分析 | 从直接读 TXT 改为分块转 Parquet，并修正业务时区 |
| 基础模型 | 2026 年 5–8 月 | Global Prior、Logistic Regression、LightGBM | 建立公平的基础模型对照，并发现明显 OOT 下降 |
| 特征工程 | 2026 年 5–7 月 | 历史统计、PIT、行为特征、Word2Vec、Query–Item | 从“堆特征”逐步转向“严格时间边界 + 累计消融” |
| 漂移诊断 | 2026 年 8 月 | CVR、特征分布、对抗验证、校准分析 | 发现问题不只是整体 CVR 变化 |
| 目标域适配 | 2026 年 8 月 | Target Train / Valid / Calibration / Holdout | 使用目标日早期监督信息重新训练，并严格隔离最终评估 |
| GitHub 收版 | 最终整理 | 统一 00–05 主线 | 删除重复版本，只保留可复现、可解释的最终流程 |

---

## 3. 数据处理：从“尽量压缩”到“固定 Schema”

### 3.1 当时的问题

原始训练文件约 10 GB，共 10,432,036 行、27 个字段。如果每次实验都直接读取原始 TXT：

- 读取速度慢；
- 内存压力大；
- 后续只需要少量字段时仍要解析整份文件；
- 多次实验的等待时间很长。

因此项目最早先解决的是数据工程问题，而不是立刻训练模型。

### 3.2 早期尝试

早期版本使用分块读取和动态类型压缩：

```text
10.27 GB TXT
→ 分块读取
→ 自动缩小 dtype
→ 写入 Parquet
```

这一版将文件压缩到约 0.71 GB，空间减少约 93.1%，转换耗时约 4.4 分钟。

当时的重点是尽量节省空间，因此：

- 整数根据当前取值自动压缩；
- 浮点数可能压缩到 `float16`；
- 字符串可能转为 `category`；
- Parquet Schema 主要由前面的数据块决定。

### 3.3 后来发现的问题

进一步做实验后，我发现“压得最小”不一定等于“最适合长期实验”。

例如：

- `float16` 对部分连续评分字段过于激进；
- 每个数据块动态判断类型，不利于保证所有 chunk 的 Schema 完全一致；
- 多值类目和属性字段转成 `category` 后，不方便后续重新解析；
- 早期时间戳直接使用 `pd.to_datetime(..., unit="s")`，没有明确执行 UTC 到 `Asia/Shanghai` 的转换，导致业务日期出现偏移。

### 3.4 最终决定

最终的 `00-data-preparation.ipynb` 改为：

```text
固定字段 Schema
+ 固定 Pandas dtype
+ PyArrow 分块写入
+ UTC → Asia/Shanghai 统一时间口径
```

最终 Parquet 约 3.26 GB，虽然没有早期版本压得那么小，但保留了更稳妥的数值精度和字段结构。

### 3.5 这一阶段学到什么

我在这一阶段最大的收获是：

> 数据处理不能只追求文件越小越好，还要考虑精度、Schema 一致性、后续可用性和复现稳定性。

---

## 4. EDA：时间口径不是一个小细节

### 4.1 当时的问题

早期 EDA 主要观察：

- 标签是否严重不平衡；
- user、item、shop、brand 是否长尾；
- 基础字段与 CVR 的关系；
- 类目和属性字段能否提供搜索相关性信息；
- CVR 是否随日期变化。

### 4.2 主要发现

数据具有几个明显特征：

1. 转化是低概率事件，类别明显不平衡；
2. user 侧非常稀疏，很多用户只出现少量次数；
3. item、shop、brand 能够积累较多历史曝光；
4. 多个基础字段与 CVR 存在非线性关系；
5. 训练阶段内部的 CVR 已经随日期变化；
6. `item_category_list`、`item_property_list` 和 `predict_category_property` 具有结构化匹配价值。

### 4.3 时间问题的修正

早期版本没有显式转换业务时区，日期统计中曾出现 8 月 30 日。

后来统一改为：

```text
Unix timestamp
→ 按 UTC 解释
→ 转换到 Asia/Shanghai
→ 提取 business date / hour
```

修正后，业务日期范围为：

```text
2018-08-31
→
2018-09-07 11:59:59
```

### 4.4 最终决定

后续所有 Notebook 使用相同的 `Asia/Shanghai` 时间口径，并优先采用按时间顺序的 Train / Valid / OOT 划分，而不是随机切分。

### 4.5 这一阶段学到什么

> 对时序项目来说，时区会直接影响样本属于哪一天，也会影响历史特征能看到哪些数据，因此它属于实验设计的一部分，而不是格式处理的小问题。

---

## 5. 基础模型：先回答“模型能力”再增加复杂特征

### 5.1 当时的问题

在加入大量特征前，我先希望回答三个基础问题：

1. 只预测历史平均 CVR，模型能做到什么水平？
2. 基础业务字段是否存在可学习的信息？
3. 非线性模型是否明显优于线性模型？

因此建立了三层基线：

```text
Global Prior
→ Logistic Regression
→ Basic LightGBM
```

三组模型使用相同的时间切分和相近的基础字段信息，避免把“增加特征”和“更换模型”混在一起比较。

### 5.2 代表性结果

在当时统一的 Source Valid 上：

| 模型 | LogLoss | AUC |
|---|---:|---:|
| Global Prior | 0.036462 | 0.500000 |
| Logistic Regression | 0.035142 | 0.770261 |
| Basic LightGBM | **0.031765** | **0.799480** |

结果说明：

- Logistic Regression 明显优于 Global Prior，证明基础字段中确实存在预测信息；
- LightGBM 进一步提升，说明基础字段与转化之间不仅是简单线性关系，还存在非线性阈值和特征交互。

但是到了未来一天 OOT：

| 模型 | LogLoss | AUC |
|---|---:|---:|
| Logistic Regression | 0.201965 | 0.642268 |
| Basic LightGBM | 0.202146 | 0.648101 |

Basic LightGBM 在 Source Valid 上较好，但在 OOT 上明显下降，并且预测均值远低于真实 CVR。

### 5.3 最终决定

将 Basic LightGBM 作为 Source Baseline，但不把 OOT 下降简单归因于“模型不够复杂”。

下一步先检查：

> 是不是基础模型缺少历史、行为和搜索相关性信息？

### 5.4 这一阶段学到什么

> 更强的模型可以改善当前验证集，但“当前验证集更好”不等于“未来日期一定更稳定”。

---

## 6. 历史特征：从逐行累计到严格 Daily PIT

### 6.1 早期做法

早期历史特征主要使用：

```text
历史曝光次数
历史成交次数
历史 CVR
```

实现方式通常是按照时间排序后进行累计，并减去当前行标签。

这种方法能保证不直接使用当前行标签，但仍然隐含了一个较强假设：

> 同一天更早样本的成交标签已经及时成熟，可以立即用于后续样本。

对于广告转化任务，这个假设未必总是成立。

### 6.2 逐步改进

后来将历史统计改成 Daily PIT：

```text
对于日期 D 的样本：

允许使用的标签
=
日期 < D
```

也就是说，同一天的所有样本共享相同的跨日历史状态，不再使用当天内部的成交标签。

同时增加了反事实测试：

```text
修改日期 D 的标签
→ 日期 D 及更早日期的 PIT 特征不能变化
```

还检查：

```text
同一实体 + 同一日期
→ 必须只有一个历史 CVR
```

### 6.3 严格 PIT 的实际结果

在 V6 严格 PIT 版本中，Source Valid 指标达到：

```text
LogLoss = 0.031361
AUC     = 0.811561
```

说明严格历史统计在 Source Valid 上确实有价值。

但 OOT 上：

```text
LogLoss = 0.215989
AUC     = 0.640504
```

没有恢复跨时间性能。

### 6.4 最终决定

PIT 特征保留，但不再把它当作解决 OOT 问题的唯一方法。

最终 GitHub 版进一步区分：

```text
All-history PIT
Recent PIT
Same-day PIT
```

并通过累计消融判断每类历史信息的实际增量。

### 6.5 这一阶段学到什么

我在这一阶段真正理解了：

> “上一条记录”不一定等于“预测时真正可用的信息”。

同时也看到：

> 历史特征在原有数据状态下有效，不代表数据状态突变后仍然有效。

---

## 7. Word2Vec 与 Query–Item Matching 的取舍

### 7.1 为什么尝试 Word2Vec

商品属性是大量匿名 ID，直接输入高基数属性不方便，因此早期尝试使用 Word2Vec 学习属性共现表示，再将一组属性向量做平均池化。

最初版本使用了更广的属性语料。虽然没有读取未来标签，但利用了未来日期的无标签属性分布，严格来说更接近 transductive 设定，不是纯 Source-only 训练。

后来改为：

```text
只使用 Source Train 属性语料
→ 训练 Word2Vec
→ Valid / OOT 未见属性按 OOV 处理
```

这样方法边界更加清楚。

### 7.2 为什么又做显式 Query–Item Matching

Word2Vec 能表示属性共现，但它不直接回答：

> 当前搜索意图和候选商品到底匹不匹配？

因此又构造了 20 个可解释的静态匹配特征，包括：

```text
类目交集 / 并集
类目 Jaccard
类目覆盖率
叶子类目 Top1 / Top2 / Top3 命中
属性交集 / 并集
属性 Jaccard
属性覆盖率
类目和属性数量差
```

在 V6-A 中，相比 V6-Base：

```text
LogLoss 变化 = -0.00025
AUC 变化     = +0.00118
```

说明显式匹配有小幅正向价值，但无法解决主要 OOT 下降。

### 7.3 V8.3 中的进一步消融

在目标域模型已经加入 Same-day PIT 后：

| 模型 | Target Valid LogLoss | Target Valid AUC |
|---|---:|---:|
| B3 + Same-day PIT | **0.180089** | **0.689186** |
| B4 + Exact Query–Item | 0.180154 | 0.688630 |
| B5 + Word2Vec | 0.180187 | 0.688117 |

这说明在当时的组合中，Word2Vec 和那一版 Exact Query–Item 没有带来额外增量。

### 7.4 最终决定

最终 GitHub 主流程：

- 删除 Word2Vec；
- 保留更容易解释的结构化 Query–Item Relevance；
- 增加 IDF 加权匹配；
- 不根据“看起来高级”决定是否保留，而是根据累计消融结果判断。

需要强调：

> 这里的结论不是“Word2Vec 永远没有用”，而是在当前数据、时间切分和已有特征条件下，没有观察到稳定的额外收益。

### 7.5 这一阶段学到什么

> 特征重要性高、方法听起来复杂，都不能代替严格的增量实验。

---

## 8. 为什么停止继续堆 Feature Engineering

### 8.1 03 阶段的结果

最终整理后的 Feature Engineering Notebook 中：

| 模型 | Source Valid LogLoss | Source Valid AUC |
|---|---:|---:|
| Basic LightGBM | 0.031761 | 0.800100 |
| + All-history PIT | 0.030636 | 0.814977 |
| + Recent PIT | 0.030579 | 0.814997 |
| + Strict Behavior | **0.030202** | 0.826278 |
| + Query–Item Relevance | 0.030212 | **0.826793** |

可以看到，PIT 和行为特征确实改善了 Source Valid。

但在 OOT 上：

| 模型 | OOT LogLoss | OOT AUC |
|---|---:|---:|
| Basic LightGBM | **0.203985** | **0.645310** |
| + Strict Behavior | 0.239968 | 0.632844 |
| + Query–Item Relevance | 0.238024 | 0.635195 |

新增特征没有恢复 OOT，部分历史特征还进一步压低了预测概率。

### 8.2 最终决定

到这里我不再继续问：

> 还能再加什么特征？

而开始问：

> Source Valid 和 OOT 之间到底发生了什么变化？

这就是项目从 Feature Engineering 转向 Drift Diagnosis 的原因。

### 8.3 这一阶段学到什么

> 特征工程本身是有效的，但它只能解决“信息表达不足”的问题；如果数据进入了新的状态，只优化旧状态下的模型可能不够。

---

## 9. 漂移诊断：先拆问题，而不是直接说 Concept Drift

### 9.1 V7 的初步诊断

V7 开始系统检查：

- 时间窗口是否一致；
- CVR 是否变化；
- 单变量特征分布是否变化；
- 两个日期是否可以被对抗模型区分；
- 统一校准是否能够修复概率；
- 模型在不同分数区间是否仍然稳定。

当时得到：

```text
Raw Adversarial AUC             = 0.986900
Hour-matched Adversarial AUC    = 0.943238
Hour-matched + no-hour AUC      = 0.943805
```

即使对齐小时并删除 `hour`，模型仍然很容易区分 Source Valid 和 OOT，说明差异不只是由 OOT 只包含上午时段造成。

V7 还尝试了基于 Source Valid 的 Platt Scaling：

```text
Source Valid LogLoss
0.031357 → 0.030177
```

但 OOT 反而变差：

```text
OOT LogLoss
0.215742 → 0.239686
```

因此这套固定校准没有被保留。

### 9.2 V7 的局限

V7 是重要转折点，但仍属于中间版本：

- 对抗验证使用了较丰富的历史和表示特征；
- 还没有把不同变化拆得足够清楚；
- 不能只凭对抗验证 AUC 高或 OOT AUC 下降，就直接宣称完整的 `P(Y|X)` 已经发生 Concept Drift。

### 9.3 最终 04 的诊断框架

最终版将问题拆成：

```text
P(Y)
→ 整体 CVR 是否变化

P(X)
→ 输入特征分布是否变化

P(X | Y)
→ 在标签固定后，样本组成是否仍然变化

P(Y | Source Score)
→ Source 模型分数与真实转化之间的映射是否稳定

PIT signal stability
→ 历史信号是否已经过时
```

主要结果包括：

```text
Hour-aligned CVR
Source Valid = 0.8731%
OOT          = 4.6089%

Oracle base-rate adjustment
LogLoss 0.203985 → 0.183511
AUC     0.645310 → 0.645310

Hour-matched no-hour Adversarial AUC = 0.846616

Conditional Adversarial AUC
Y=0 = 0.836479
Y=1 = 0.712944

Calibration slope
Source Valid = 1.097
OOT          = 0.578

Maximum PIT PSI = 0.663
```

这些结果说明：

- 整体 CVR 的确大幅变化；
- 只修正整体概率水平能改善部分 LogLoss，但不能恢复排序；
- 基础特征的联合分布发生变化；
- 固定标签后，两个日期仍然可区分；
- Source 模型分数与真实风险之间的关系明显变弱；
- 近期历史仍在反映过去的下降状态，与 OOT 当天突然上升的 CVR 脱节。

### 9.4 最终决定

我没有把结果写成：

> 已经数学证明完整 `P(Y|X)` 发生 Concept Drift。

而是更谨慎地表述为：

> 多项实证结果共同表明，2018-09-07 不只是发生了整体 CVR 变化，还伴随特征空间变化、Source 分数映射退化和历史信号过时。因此单纯的 prior correction 或继续堆 Source-only 特征都不足以解决问题。

### 9.5 这一阶段学到什么

> 发现模型掉点以后，应该先拆分可能原因，再决定用什么方法修复，而不是先给问题贴一个很大的名词。

---

## 10. 目标域适配：重新接触当前数据状态

### 10.1 为什么转向 Target Adaptation

04 的诊断表明，旧 Source 模型面对的是一个明显不同的数据状态。

因此后续问题变成：

> 如果目标日早期已经有成熟标签，能否用这些 fresh Target supervision 重新训练模型，使其适应后续流量？

这里属于有监督的时间目标域适配，不是无标签迁移学习。

### 10.2 实验协议的逐步收紧

V8.2 已经开始尝试目标域模型和多个特征组合，但模型选择与最终评估的隔离还不够严格。

V8.3 进一步将目标日划分为：

```text
Target Train : 00:00–09:00
Target Valid : 09:00–10:00
Calibration  : 10:00–11:00
Final Holdout: 11:00–12:00
```

并固定规则：

```text
先在 Target Valid 选模型
→ 再拟合 Calibration
→ 最后一次性打开 Final Holdout
```

### 10.3 V8.3 的代表结果

Target Valid 上：

| 模型 | LogLoss | AUC |
|---|---:|---:|
| B0 Source-only | 0.249176 | 0.635180 |
| B1 Target Basic | 0.180693 | 0.684141 |
| B2 + Daily PIT | 0.180331 | 0.687079 |
| B3 + Same-day PIT | **0.180089** | **0.689186** |
| B4 + Exact Query–Item | 0.180154 | 0.688630 |
| B5 + Word2Vec | 0.180187 | 0.688117 |
| B6 + Source Meta | 0.180130 | 0.688162 |

按照：

```text
最低 LogLoss
→ 更高 AUC
→ 更少特征
```

选择 B3。

Final Holdout 上：

```text
Source-only
LogLoss = 0.227118
AUC     = 0.637048

Selected Target B3
LogLoss = 0.167543
AUC     = 0.691013
```

这一阶段第一次非常清楚地看到：

```text
Source-only
→ Target Basic
```

带来的提升，远大于后面单个复杂特征模块。

### 10.4 最终 GitHub 版的进一步整理

最终 `05-target-adaptation.ipynb` 又重新统一了特征组、依赖关系和选模规则，最终选择：

```text
B5 + Query–Item Relevance
```

Final temporal holdout 上：

```text
Source Basic
LogLoss = 0.187248
AUC     = 0.653680

Selected Target B5
LogLoss = 0.166474
AUC     = 0.699556
```

即：

```text
AUC 提升          = +0.045876
相对 LogLoss 降低 = 11.09%
```

最终消融表明：

- fresh Target supervision 是主要收益来源；
- Daily PIT、Same-day PIT、Strict Behavior 和 Query–Item Relevance 在此基础上继续提供不同程度的增量；
- 固定的全局校准没有在下一小时带来稳定额外收益。

### 10.5 适用边界

这个实验默认：

```text
目标日更早时段的 conversion labels
已经成熟并且可以使用
```

真实广告系统还需要处理：

- conversion delay；
- attribution window；
- label maturity；
- watermark；
- rolling retraining。

### 10.6 这一阶段学到什么

> 当模型面对新的数据状态时，最有效的办法不一定是继续给旧模型加特征，而可能是让模型重新接触当前数据和当前标签。

---

## 11. 内存与实验流程方面的调整

这个项目有超过一千万行数据，很多版本不仅是在改模型，也是在解决“实验能不能稳定跑完”的问题。

中间做过的工程调整包括：

```text
分块读取原始文件
按需读取 Parquet 列
压缩数值 dtype
只解析唯一字符串
只计算真实出现过的 Query–Item 组合
按日期分区保存中间结果
释放宽表和临时 DataFrame
LightGBM Dataset construct 后释放原表
候选模型保存到磁盘
分块进行预测
```

V8.1 主要探索了 date-partitioned Parquet 和按需加载的思路，但该版本没有完整跑通，因此它只作为工程尝试记录，不作为实验结果依据。

这一部分让我认识到：

> 大数据实验不仅要考虑模型是否有效，也要考虑数据结构、内存峰值、运行时间和中间结果能否复用。

---

## 12. 为什么 GitHub 不保留所有历史 Notebook

历史版本仍然保留在本地，但不会全部上传到主仓库，主要原因是：

- 大量版本只是同一思路的小调整；
- 早期时区和切分口径与最终版本不同；
- 有些版本的方法后来被更严格的实现替代；
- 有些 Notebook 因内存或路径问题没有完整跑通；
- 过多旧版本会让阅读者无法判断哪一版才是最终方案；
- 旧指标不能全部公平横向比较。

GitHub 主分支最终只保留：

```text
00 Data Preparation
        ↓
01 EDA
        ↓
02 Baselines
        ↓
03 Feature Engineering
        ↓
04 Drift Diagnosis
        ↓
05 Target Adaptation
```

历史实验的价值由本文档保留，最终代码和最终指标则以这六个主体 Notebook 为准。

---

## 13. 对这段项目经历的总结

回顾整个过程，我认为这段项目经历最重要的不是用了多少模型，而是我的思路发生了几次变化：

```text
先让数据能够稳定读取
        ↓
建立简单且公平的基线
        ↓
逐步增加历史、行为和搜索相关性特征
        ↓
收紧时间边界并检查泄漏
        ↓
发现特征能够改善 Source Valid，但不能恢复 OOT
        ↓
停止继续堆特征，转向漂移诊断
        ↓
根据诊断结果改用 fresh Target supervision
        ↓
通过 Target Valid 和 Final Holdout 验证适配效果
```

如果在面试中用较短的话概括，我会这样说明：

> 我先建立了 Global Prior、Logistic Regression 和 LightGBM 三层基线，发现模型在 Source Valid 上表现较好，但未来一天 OOT 明显下降。之后我尝试了严格 PIT、行为特征、Word2Vec 和 Query–Item 匹配，虽然能改善 Source Valid，但不能恢复 OOT。于是我不再继续堆特征，而是分别检查 CVR、特征分布、条件分布、Source 分数映射和历史信号稳定性。诊断结果表明问题不只是整体转化率变化，因此最后使用目标日早期成熟标签做 supervised temporal target adaptation，并在严格的 Target Valid、Calibration 和 Final Holdout 时间边界下验证了效果。

这也是最终 GitHub 项目希望呈现的完整主线：

> 发现问题、验证假设、承认失败、诊断原因，再根据证据调整方案。