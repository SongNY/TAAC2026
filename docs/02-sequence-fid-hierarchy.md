# 4 个序列域的 fid 层级与依附关系

每个序列域内部有一个叶子 ID、一个 timestamp，以及若干 sideinfo（属性 / action_type）。理解叶子与 sideinfo 的依附关系是后续 Semantic ID 与 MLM 设计的基础。

> 依附关系基于样本数据前 200 user 实测；叶子 fid 的全量 unique 数来自全量训练 parquet（RQ-Kmeans 阶段统计）。

## 4 域叶子 fid 全量统计

| 域 | leaf fid | 全量 vocab | 实测 unique | sideinfo 数 | sideinfo 依附率 |
|---|---|---|---|---|---|
| seq_a | 38 | <1M | 831,189 | 7 | 96–100% |
| seq_b | 69 | 143M | 77,384,951 | 11 | 100% |
| seq_c | 47 | 278M | 109,104,122 | 9 | 100%（fid29 为父） |
| seq_d | 23 | 660K | 622,880 | 8 | 56–94%（单），组合 97.7% |

## domain_a（9 fid）

```
fid39 = timestamp（单调递减）
fid38 = 叶子 item ID（全量 831,189 unique）← Semantic ID
  ├─ fid40 (15 uniq, 99% 一致) — 粗类
  ├─ fid41 (8 uniq, 99%)       — 粗类/类型
  ├─ fid42 (293 uniq, 98%)     — 中类
  ├─ fid43 (832 uniq, 97%)     — 中类
  ├─ fid44 (1563 uniq, 96%)    — 中类
  ├─ fid45 (1190 uniq, 98%)    — 标签
  └─ fid46 (12 uniq, 100%)     — 粗类
```
无明显 action_type，sideinfo 96–100% 被叶子决定 → 典型"item + 静态属性"结构。

## domain_b（14 fid）

```
fid67 = timestamp
fid69 = 叶子 item ID（143M vocab）
  └─ 12 个 sideinfo（fid68/70-79/88），全部 100% 被叶子决定
```
最干净的"item + 完整属性"结构。父节点候选：fid72/73/76/79（严格决定叶子且存在多对一关系），最佳 fid72（2046 uniq）。

## domain_c（12 fid）

```
fid27 = timestamp
fid28 = action_type（45 uniq, 75% 一致, 行为/场景类型）
fid29 = 父类目（8.2M vocab）  ← 当前模型中 skip
   └─ 严格 N:1 ─→ fid47 = 叶子 item ID（278M vocab）
                    └─ 8 个 sideinfo（fid30-37），98–100% 被叶子决定
```
**天然双层层级**：fid29（父）⊃ fid47（叶子）。domain_c 结构最干净。

## domain_d（10 fid）

```
fid26 = timestamp
fid23 = 叶子主 ID（660K vocab）
  ├─ fid17 (4 uniq, 96%)   — action_type / 状态
  ├─ fid18 (334 uniq, 84%) — 中等依附
  ├─ fid19 (1203 uniq, 79%)
  ├─ fid20 (2814 uniq, 81%)
  ├─ fid21 (1869 uniq, 92%)
  ├─ fid22 (6006 uniq, 94%)
  ├─ fid24 (17 uniq, 57%)  — 弱
  └─ fid25 (11 uniq, 56%)  — 弱
```
**最"杂"的域**：没有任何 sideinfo 100% 被叶子决定。说明 fid23 更像"会话 / 交互"实体——同一 fid23 在不同 timestep 对应不同 sideinfo 状态（如停留时长桶、互动结果）。

## 跨域共性

1. 每个域必有一个 timestamp fid（a=39, b=67, c=27, d=26）。
2. 每个域必有一个叶子 ID（uniq 最大的 fid：a=38, b=69, c=47, d=23）。
3. domain_b/c 是干净的"item + 静态属性"结构（sideinfo 100% 被叶子决定）。
4. domain_c 有显式双层层级（fid29 → fid47）。
5. domain_a 弱 action_type，可能是单一行为类型的序列。
6. domain_d 是异常：sideinfo 与叶子依附弱，更像"动态状态"序列。

## 建模含义

### Semantic ID / RQ-Kmeans 的天然候选

- **domain_c**：fid29（8.2M）可作 RQ 第一层语义信号，砍掉 fid47（278M）的 DoubleHash。
- **domain_b**：无显式父节点，fid72（2046 uniq）可作第一层 code，砍掉 fid69（143M）的 DoubleHash。
- **domain_a**：叶子 831K，残差 K-means 99.1% 复原，参数 53M → 49K。
- **domain_d**：sideinfo 依附弱，**不建议** Semantic ID，保留普通 Embedding（660K vocab 参数可控）。

### MLM 含义

- domain_b/c 的 sideinfo 与叶子 1:1 → 预测一个 sideinfo 几乎等价于预测叶子，互相能监督。
- domain_a 的多个低基数粗类适合做 CE softmax MLM target。
- domain_d 的弱依附 → MLM 预测 sideinfo 信号弱，效果可能差。

### Embedding reset 含义

- domain_b/c：叶子是高基数 hash 重灾区，上 Semantic ID 后 100M+ vocab 直接消失，reset 影响降到 0。
- domain_d：660K 普通 emb 表，reset 后几个 step 即可学回，影响小。
