# data_published

追踪在仓库里的少量派生数据。`data/` 仍然整体忽略；这里只放**为了复现某个结论而必须存在**的文件。

## `fnspid_daily_v2.csv` (39.7 MB)

| | |
|---|---|
| 内容 | ticker × 日 的新闻条数，含通讯社 / 聚合站拆分与标题去重计数 |
| 行数 | 1,707,632 |
| 覆盖 | 2012-01-01 → 2020-06-11，6,615 个 ticker |
| 来源 | FNSPID（Dong, Fan & Peng, 2024），HuggingFace `Zihan1004/FNSPID` |
| 许可 | **CC BY-NC 4.0**，仅限非商业学术使用，引用须保留 |
| 生成 | `python -m src.fnspid_fetch`（流式读取 5.7 GB 原始 CSV，约 30 分钟） |

**为什么放在仓库里**：`python -m src.fnspid_audit` 需要它才能跑出「通讯社 0 篇、93.6% 聚合、新闻无增量」这组结论。原始语料 5.7 GB 不适合进版本库，但 40 MB 的聚合结果可以，这样任何人 clone 之后一条命令就能复核那个负结果。

如果你本地已有 `data/raw/fnspid_daily_v2.csv`，脚本会优先用本地的，不必复制过来。

## 引用

> Dong, Z., Fan, X., & Peng, Z. (2024). FNSPID: A Comprehensive Financial News Dataset in Time Series. arXiv:2402.06698.
