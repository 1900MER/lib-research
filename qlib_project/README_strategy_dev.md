# Qlib 自建策略与因子开发指南

## 一、Dataset 与 DataHandler 到底是什么关系？（最容易混淆）

一句话：**DataHandler 负责"造数据"，DatasetH 负责"切数据"**。DatasetH 是 DataHandler 外面包的一层壳。

```
DatasetH  =  DataHandler  +  segments(训练/验证/测试怎么切)
   ↑                 ↑
"哪段数据给训练"   "数据怎么算出来"
```

| 对比 | DataHandler | DatasetH |
|---|---|---|
| 中文角色 | **数据处理器**（造特征） | **数据集**（分数据） |
| 干什么 | 读原始字段→算因子→定义标签→标准化→去空 | 把 handler 产出的矩阵按时间切成 train/valid/test |
| 输入输出 | 输出 `_data`(全量特征/标签矩阵) | 输出 `prepare('train')` → 训练用的 X、y |
| 是否有时间概念 | 有 start/end，但不管切分 | **核心就是切分**，segments 参数 |
| 类 | `DataHandlerLP`（最常用） | `DatasetH` |
| 关系 | 被 DatasetH **持有**（`ds.handler`） | **包含** 一个 handler |

代码上的铁证（qlib 源码 `DatasetH.__init__`）：
```python
self.handler = init_instance_by_config(handler, accept_types=DataHandler)  # Dataset 内部造了一个 handler
self.segments = segments.copy()  # 然后自己只管切分
```

所以你调用链是这样的：
```python
ds.prepare("train", col_set="feature")   # ← 这是 DatasetH 在切
   ↓ 内部转给
ds.handler._data                          # ← 这是 DataHandler 造好的全量矩阵
```

## 二、DataHandler 内部三层流水线

DataHandlerLP 把"造数据"拆成三段，理解这个就会自定义了：

```
原始数据 (_data)
   │
   ├─ data_loader        → 决定"取哪些字段、算哪些因子、什么标签"  ← 自定义因子改这里
   │
   ├─ infer_processors   → 推理时预处理(标准化 RobustZScoreNorm、填充 Fillna)
   │
   └─ learn_processors   → 训练时额外处理(去空 DropnaLabel、标签排名 CSRankNorm)
```

processors 的关键参数：
- `fields_group`: "feature" 只处理特征 / "label" 只处理标签
- `RobustZScoreNorm`: 截尾标准化（去极值），需要 `fit_start_time/fit_end_time`（用 `check_transform_proc` 自动注入）
- `CSRankNorm`: 横截面排名归一化，多因子选股常用，能消除量纲

## 三、现成因子库 vs 自定义因子

### 现成因子库（开箱即用）

| Handler | 因子数 | 内容 | 频率 |
|---|---|---|---|
| **Alpha158** | 158 | K线形态(KMID/KLEN…)、价格、成交量、ROC/MA/STD/BETA/RSQR/RESI 等滚动因子 | 日频 |
| **Alpha360** | 360 | 过去60天开高低收量价（用最新价归一化），给深度学习用 | 日频/分钟 |
| **Alpha101** | 101 | 世界顶级量化论文因子（WorldQuant） | 日频 |

用现成的只需一行配置：
```python
handler = {
    "class": "Alpha158",
    "module_path": "qlib.contrib.data.handler",
    "kwargs": {"instruments": "all", "start_time": ..., "end_time": ...,
               "fit_start_time": ..., "fit_end_time": ...},
}
```
本质：Alpha158 就是一个 `DataHandlerLP`，内部用 `QlibDataLoader` 装了 158 条预定义表达式（见 `Alpha158DL.get_feature_config()`）。

### 自定义因子（自己造）——本次实测跑通

**核心：自己写 `(表达式, 因子名)` 列表，塞进 `QlibDataLoader`**。本次我定义了 9 个自创因子：

```python
CUSTOM_FIELDS = [
    "($close/Ref($close,1)-1) / ($turn/Ref($turn,1)+1e-6)",   # 量价背离
    "($close/Ref($close,20)-1) / (Std($close,10)/$close+1e-6)", # 波动率调整动量
    "Ref($close,5)/$close - 1",                                 # 5日反转
    "$close/Mean($close,20) - 1",                               # 均线偏离
    ...
]
CUSTOM_NAMES = ["VolPriceDivergence", "VolAdjMomentum", "Reversal5", ...]

data_loader = {"class": "QlibDataLoader", "kwargs": {"config": {
    "feature": (CUSTOM_FIELDS, CUSTOM_NAMES),
    "label": (["Ref($close,-3)/Ref($close,-1)-1"], ["LABEL_CUSTOM"]),  # 自定义标签:未来3日收益
}}}
handler = {"class": "DataHandlerLP", "kwargs": {
    "instruments": "all", "data_loader": data_loader,
    "infer_processors": [...], "learn_processors": [...]}}
```

**实测结果**：9 个自定义因子矩阵 `(34367, 9)` 构建成功，LightGBM 训练+回测全流程跑通（本例因子朴素、效果为年化 -7%，说明"能造"和"造得好"是两回事）。代码见 `strategy_custom_factor.py`。

### 表达式语法速查

| 写法 | 含义 |
|---|---|
| `$close` `$volume` `$turn` `$pe_ttm` | 引用原始字段 |
| `Ref($close, 5)` | 5 天前的收盘价 |
| `Ref($close, -1)` | **明天**的收盘价（负=未来，用于标签） |
| `Mean($close,20)` `Std($close,10)` | 滚动均值/标准差 |
| `Rank($x)` `CSRankNorm` | 横截面排名 |
| `Greater(a,b)` `Less(a,b)` | 两者取大/取小 |
| `Slope($close,10)` `Rsquare(...)` | 线性回归斜率/R² |

⚠️ 坑：表达式引擎**不支持一元负号** `-($x)`，要写成 `Ref($close,5)/$close-1` 这种形式。

## 四、自建策略完整流程（6 步）

```
①准备数据 → ②定义因子(data_loader) → ③包装 DataHandler → ④切分 DatasetH
     → ⑤训练模型(model.fit) → ⑥策略+回测(strategy→backtest_daily→绩效)
```

1. **数据**：baostock/akshare/Wind 拉数据 → dump_bin.py 转成 qlib 格式（已部署完成）
2. **因子**：选现成 Alpha158，或自己写表达式列表塞进 QlibDataLoader
3. **Processor**：标准化(Fillna/RobustZScoreNorm) + 标签处理(DropnaLabel/CSRankNorm)
4. **切分**：DatasetH 的 segments 定义 train/valid/test，**时间必须递增、不能重叠**（防未来函数）
5. **模型**：`model.fit(dataset)`，可换 LightGBM/Transformer/自定义模型
6. **回测**：预测分数喂给策略（TopkDropout/WeightStrategy），backtest_daily 出净值，再算绩效

## 五、三个策略效果对比（同一数据集/区间）

| 策略 | 因子来源 | 年化收益 | 夏普 | 最大回撤 | 超额年化 |
|---|---|---|---|---|---|
| 20日动量 | 纯表达式(无模型) | 10.93% | 0.94 | -27.33% | +4.72% |
| LightGBM+Alpha158 | 现成158因子库 | 6.68% | 0.72 | -31.60% | +0.47% |
| 自定义9因子 | 自创表达式 | -7.02% | -0.17 | -38.87% | -13.23% |

结论：因子库/因子质量直接决定策略成败。现成 Alpha158 是很好的 baseline；自创因子需要金融逻辑+反复验证，朴素组合往往跑不赢简单动量。
