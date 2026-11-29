# 数据字典 / Data Dictionary

COMP4801 / ELEC4848 · Group fyp26053 · 最后更新 2026-11-29

本文件描述项目用到的每一个数据文件：粒度、主键、字段含义、单位、缺失规则。
所有统计量都从实际文件读出，不是手工填写；改代码后应重新核对一遍。

---

## 0. 总体约定

| 约定 | 说明 |
|---|---|
| 主键 | 所有面板表用 `(permno, date)`；事件表用 `episode_id` |
| `permno` | CRSP 永久证券编号，整数。**不是** ticker，不受改名/换所影响 |
| `date` | 交易日，`datetime64`。不含周末与 NYSE 假日 |
| 收益率 | 全部为**小数**（0.012 = 1.2%），不是百分数 |
| 缺失 | 空值一律是 `NaN`；**不填 0**，除非明确说明 |
| 时点 | 任何用于预测的特征只使用 `date` 当天及之前的信息；标签另见第 5 节的窗口定义 |

---

## 1. `data/raw/social_signal_index.dta`

来源：Cookson, Lu, Mullins & Niessner (2024), *The Social Signal*, JFE 158:103870。
Mendeley `10.17632/xffyybvw4j.1`，CC BY 4.0。**外部数据，不由本项目生成。**

粒度：股票 × 日。行数 **821,534**；股票 1,500；交易日 2,518（2012-01-03 → 2021-12-31）。

| 字段 | 类型 | 单位 / 含义 | 缺失 |
|---|---|---|---|
| `permno` | int32 | CRSP 证券编号 | 0 |
| `date` | date | 交易日 | 0 |
| `zee_attn_pc` | float32 | 注意力：标准化第一主成分，**中位 −0.21，可取负** | 0 |
| `zee_sent_pc` | float32 | 情绪：标准化第一主成分 | 0 |

**关键限制**：源文件只包含当天 **≥10 条消息**的 firm-day。因此缺失代表「讨论很少」，不是随机缺失。
把 21.8% 的观测密度理解为稀疏性，不能当缺失值处理。

---

## 2. `data/interim/episodes.csv`

来源：`src/episodes.py` 由第 1 节数据切分得到。粒度：**事件**。行数 **1,751**。

| 字段 | 类型 | 单位 / 含义 |
|---|---|---|
| `episode_id` | int64 | 事件编号，0–1750，按 permno 顺序生成 |
| `permno` | int64 | 股票编号 |
| `start` | date | 事件首日（注意力首次达到基线的 3 倍） |
| `end` | date | 最后一个「活跃」日（确认退出的 5 天静默期之前） |
| `confirm` | date | 退出确认日 = 连续第 5 个静默日 |
| `n_days` | int64 | 事件跨度（交易日，含静默确认期之前的全部） |
| `n_obs` | int64 | 事件内**有指数**的天数；`n_obs < n_days` 表示中间有缺口 |
| `base0` | float64 | 事件开始时冻结的基线，单位是 `exp(z)`，**不是**原始指数 |
| `peak_date` | date | 事件内最大值的日期 |
| `peak_z` | float64 | 事件内最大注意力（原始 z 指数） |
| `peak_ratio` | float64 | 峰值 / `base0`，倍数。受基线影响，跨股票不可直接比 |
| `mean_ratio` | float64 | 事件内平均 / `base0`，倍数 |
| `peak_at_edge` | bool | 峰值是否落在首个或最后一个观测日（截断标记） |
| `status` | string | `complete` / `censored` / `long` / `open`，见下表 |
| `path` | string | 事件内的注意力路径，min-max 归一到 [0,1]，逗号分隔，最多 60 个值 |

`status` 的四个取值：

| 值 | 含义 | 条数 |
|---|---|---|
| `complete` | 起落都观测到，**可用于标注** | 745 |
| `censored` | 峰值在首/末观测日，上升或下降段不可见 | 948 |
| `long` | 超过 60 个交易日，视为水平位移而非爆发 | 46 |
| `open` | 到 `as_of` 仍未结束 | 12 |

---

## 3. `data/interim/episodes_labeled.csv`

来源：人工标注（`notebooks/label_all.html` 导出）。粒度：事件。行数 **745**，与第 2 节 `status == "complete"` 一一对应。

| 字段 | 类型 | 取值 | 含义 |
|---|---|---|---|
| `episode_id` | int64 | 1–1750 | 外键，指向第 2 节 |
| `shape_final` | string | `single` / `multi` | 单峰 / 非单峰 |

**定义**：
- `single`：注意力冲高一次后回落到基线，之后没有明显再起。
- `multi`：两次以上明显起伏，或在高位维持很久。原三分类中的 `double` 与 `plateau` 已合并至此。

一致性：随机 100 条盲标复核，与自动初标一致率 87.0%，Cohen's κ = 0.601（95% CI 0.395–0.777）。

---

## 4. `data/interim/crsp_panel.parquet`

来源：`src/returns.py` 由 CRSP 日度数据构建（`crsp.dsf` + `crsp.dsedelist`）。
粒度：股票 × 日。行数 **1,322,791**；股票 624；2011-12-01 → 2022-12-30。

| 字段 | 类型 | 单位 / 含义 |
|---|---|---|
| `permno` | int64 | 股票编号 |
| `date` | date | 交易日 |
| `ret` | float64 | 日收益（小数）。**最后一天已并入退市收益**（216 只股票） |
| `prc` | float64 | 收盘价（美元）。CRSP 约定：**负值表示买卖价均值**，取绝对值使用 |
| `vol` | float64 | 日成交量（股） |
| `shrout` | float64 | 流通股数（**千股**） |
| `r20` | float64 | 未来 20 个交易日累计收益，`t+1 … t+20` |
| `mdd20` | float64 | 未来 20 日最大回撤（≤0），起点为 `t+1` 的峰值 |
| `ret20_back` | float64 | 过去 20 个交易日累计收益 |
| `vol60` | float64 | 过去 60 日收益标准差，**年化**（×√252） |
| `turnover` | float64 | `vol / (shrout × 1000)`，日换手率 |
| `lsize` | float64 | `log(prc × shrout × 1000)`，对数市值（美元） |
| `mkt_ret` | float64 | 当日 624 只股票 `ret` 的等权均值，**市场代理，不是指数** |

**窗口定义**：`r20` / `mdd20` 对 `t` 而言使用 `t+1 … t+20`，因此每只股票最后 20 行为 `NaN`。
`ret20_back` / `vol60` 只用 `t` 及之前的数据，可直接作为特征。

---

## 5. `data/interim/news_panel.parquet`

来源：`src/news.py` 由 FNSPID 聚合，经 `crsp.dsenames` 的 ticker→permno 映射（映射在 ticker 有效期内进行）。
粒度：股票 × 日。行数 **184,281**；股票 431；2012-01-05 → 2020-06-11。

| 字段 | 类型 | 单位 / 含义 |
|---|---|---|
| `permno` | int64 | 股票编号 |
| `date` | date | 交易日 |
| `n_news` | int64 | 当日相关文章数（未去重） |
| `n_unique` | int64 | 去重后文章数（按标题 hash） |
| `n_agg` | int64 | 来自聚合站的文章数（Seeking Alpha、Zacks、Benzinga 等） |
| `n_other` | int64 | `max(0, n_unique − n_agg)`。**近似值**：`n_agg` 未去重，此列只能当上界 |
| `base60` | float64 | `n_unique` 的过去 60 日滚动均值（至少 10 个观测） |

**重要限制**：FNSPID 覆盖 2012-01 → 2020-06，93.6% 为聚合站内容，**通讯社域名文章为 0**。
因此这份数据只能度量新闻**强度**，无法区分「公司自产」与「独立报道」。

---

## 6. `data/raw/fnspid_daily_v2.csv`

来源：FNSPID `All_external.csv` 流式解析后的中间结果。粒度：ticker × 日。

| 字段 | 含义 |
|---|---|
| `date` | 日期 |
| `symbol` | FNSPID 的 ticker（**未映射到 permno**） |
| `n_news` | 文章数 |
| `n_unique` | 去重后文章数 |
| `n_wire` | 通讯社域名文章数（全样本为 0） |
| `n_aggregator` | 聚合站文章数 |

---

## 7. 已知问题（写论文时必须披露）

1. **54% 的事件被截断**，745/1751 可用；这是指数只在 ≥10 条消息的日子存在的直接后果。
2. **平台型只占 1–2%**，三分类无法训练，已合并入 `multi`。
3. **`n_other` 是近似值**，不能用于精确的来源占比。
4. **`mkt_ret` 是等权代理**，不是 CRSP 市值加权指数；做因子控制时应替换。
5. **新闻覆盖止于 2020-06**，2020H2–2021 的 166 个事件没有新闻数据。
6. **`prc` 可为负**（CRSP 的买卖价均值约定），任何用到价格的变换都要取绝对值。

---

## 8. 复现顺序

```
social_signal_index.dta ──src/episodes.py──> episodes.csv
                                  │
                                  └──人工标注──> episodes_labeled.csv

crsp_dsf/delist ──src/returns.py──> crsp_panel.parquet
                                        │
FNSPID All_external.csv ──src/news.py──> news_panel.parquet
                                        │
episodes_labeled.csv + crsp_panel ──────┴──> Model A–C 与行动窗口
```
