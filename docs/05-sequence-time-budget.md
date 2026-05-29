# 序列时间预算分析（per-domain budget 错配）

4 个序列域如果各自固定截断长度（per-domain budget），会与用户真实的事件时间分布严重错配。本文给出实测分布与 time-budget 改造方向。

## 实测分布（按 timestamp 取 tail-N）

Timestamp fid（值域 > 1e9）：seq_a=fid39，seq_b=fid67，seq_c=fid27，seq_d=fid26。

### 用户总事件数（4 域合计）

| | mean | median | max | min |
|---|---|---|---|---|
| 用户总 events | 2821 | 2664 | 7628 | 30 |

### Tail-1536 内按 domain 分布

| Domain | mean | median | p10 | p90 | max |
|---|---|---|---|---|---|
| seq_a | 263 | 174 | 26 | 655 | 1491 |
| seq_b | 195 | 130 | 7 | 491 | 1095 |
| seq_c | 100 | 40 | 5 | 278 | 1455 |
| **seq_d** | **851** | **956** | 40 | **1447** | 1534 |

## 固定 per-domain budget 的错配

以 a/b/c/d = 256/256/512/512 为例：

| Domain | budget | median 实际需求 | 评估 |
|---|---|---|---|
| seq_a | 256 | 174 | 32% 浪费 |
| seq_b | 256 | 130 | 49% 浪费 |
| **seq_c** | **512** | **40** | **92% 浪费** ⚠️ |
| **seq_d** | **512** | **956** | **截掉 46%** ⚠️ |

**典型用户被砍掉一半 seq_d，同时浪费大量 seq_c 槽位。**

## time-budget 改造方向

不强制 per-domain split，让活跃 domain 自动多占用：

- dataset 读取放宽：a/b/c/d = 512/512/512/1536（raw 3072）。
- model 在构建时间流（T-tokens）时，4 域 concat 后按时间排序，再统一截取最近的 1536 个 event。
- 实现：增加 `t_max = 1536`，在时间流构建末尾 truncate。

预期收益：降低 seq_d 的信息丢失，同时不浪费 seq_c 槽位。
