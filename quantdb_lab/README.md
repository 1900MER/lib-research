# quantdb_lab — QuantDB 固定全流程因子回测 + 机器学习框架

**设计目标**：数据、股票池过滤、因子预处理、IC/分层评价、纯多头组合回测、成本与涨跌停约束、报告生成全部固定；**唯一变的是测的因子**。机器学习产出的预测分数也作为一个普通因子，原封不动送入同一台回测引擎，保证与传统单因子 100% 同口径可比。

数据全部离线读取本地 `/workspace/quantdb_data`（QuantDB Parquet），运行时不消耗 API 流量配额。

## 一、目录结构

```
quantdb_lab/
├── run_lab.py                  # 唯一入口（CLI）
├── configs/config.yaml         # 全部默认参数（回测参数、预处理、因子池、ML超参）
├── examples/my_factors.py      # 外挂自定义因子示例（--plugin 加载）
├── lab/
│   ├── data.py                 # DuckDB -> (日期T × 股票N) float32 矩阵面板 + LRU缓存 + 可交易/涨跌停矩阵
│   ├── ops.py                  # 时序/截面算子、zscore、rank、行业/市值中性化（FWL 交替投影）
│   ├── factors.py              # @register 因子注册表（内置 33 个因子，覆盖估值/量价/技术/情绪/两融）
│   ├── evaluate.py             # 固定评价流：preprocess -> RankIC/ICIR/五分层多头 -> run_backtest
│   ├── backtest.py             # 固定回测引擎：TopK+缓冲、次日开盘、T+1、涨跌停限制、双边成本、MA200可选风控
│   ├── ml.py                   # 机器学习全流程：特征池 -> 标签 -> Walk-Forward(embargo) -> 预测分矩阵
│   ├── report.py               # 自包含 HTML 报告与 CSV/JSON 落盘
│   └── pipeline.py             # 流程编排
└── output/                     # 报告、净值、分年度、持仓、IC、排行榜 CSV 输出目录
```

## 二、最常用命令（换因子只改 `--factor`）

统一 Python 解释器：`/workspace/qlib_env/bin/python`，工作目录 `/workspace/quantdb_lab`。

```bash
cd /workspace/quantdb_lab

# 1) 测一个因子（唯一变的只有 rev20 这个名字）
/workspace/qlib_env/bin/python run_lab.py --mode single --factor rev20

# 2) 同时测几个指定因子
/workspace/qlib_env/bin/python run_lab.py --mode single --factor ep_ttm,bp,dividend_yield

# 3) 一键批量测试配置中的因子池，输出多头收益排行榜
/workspace/qlib_env/bin/python run_lab.py --mode battery

# 4) 只跑机器学习流程
/workspace/qlib_env/bin/python run_lab.py --mode ml

# 5) 因子池批量测试 + 机器学习对比，一次出完整报告
/workspace/qlib_env/bin/python run_lab.py --mode all

# 6) 临时改回测参数（不改 yaml），例如 Top50、每10日调仓、关闭行业/市值中性化、开启MA200风控
/workspace/qlib_env/bin/python run_lab.py --mode single --factor rev20 \
    --set backtest.topk=50 --set backtest.rebalance_days=10 \
    --set factor.neutral_ind=false --set factor.neutral_size=false --set backtest.ma200_timing=true
```

## 三、如何加入自己的因子（三种方式任选）

### 方式 A：外挂一个 `.py` 文件（最推荐，不动框架代码）
```python
# my_factor.py
from lab.factors import register
from lab import ops as O

@register("my_low_pe_rev", direction=1, desc="低PE + 20日反转复合", category="我的因子")
def my_low_pe_rev(ctx, n=20):
    pe = ctx.get("valuation", "pe_ttm")          # 任意本地表的任意字段
    c = ctx.adj_close                             # 后复权收盘价矩阵 (T, N)
    ep = O.cs_zscore(ctx.get("valuation","net_profit_ttm") / ctx.get("valuation","total_mv"))
    rev = O.cs_zscore(-O.pct_change(c, n))
    return 0.5 * ep + 0.5 * rev
```
运行时加载：
```bash
python run_lab.py --mode single --factor my_low_pe_rev --plugin my_factor.py
```

### 方式 B：直接写进 `lab/factors.py`
用 `@register("name", direction=..., desc=...)` 装饰任意函数即可，自动纳入 `battery` 因子池候选（也可把名字加进 `config.yaml` 的 `factor_test.battery` 或 `ml` 特征池）。

### 约定与接口
- `direction`：**先验方向**（+1 值越大越看多，-1 值越小越看多）。框架统一乘以 direction，并在此后计算 IC 和回测，**绝不根据回测结果事后翻转方向**。
- `ctx.get(dataset, field)` 可用数据集：
  - `daily_backward` / `daily_forward` / `daily_unadjusted`：`open, high, low, close, volume, amount`（amount 单位万元）
  - `valuation`：`total_mv, float_mv, pe_ttm, pb, ps_ttm, dividend_rate, net_profit_ttm, revenue_ttm, equity, circulating_capital...`
  - `tech`（technical_indicators）：`ma5..ma60, ma_gap_*, rsi_*, kdj_*, macd_*, vol_std_*, vol_to_ma*, beta_20...`（⚠️ 严禁用 `future_return_*`，那是未来数据）
  - `sentiment`（market_sentiment）：`buy_pressure, sell_pressure, upper_shadow, lower_shadow, am_pm_trend, liquidity_score, price_range...`
  - `margin`（margin_trading）：`finance_balance, finance_buy, finance_net, slo_volume...`（T 日数据 T 日晚间披露，次日开盘交易可用）
- 常用 `ctx` 属性：`ctx.adj_open`、`ctx.adj_close`（后复权价）、`ctx.lnmv`（ln 总市值）、`ctx.ret1`（日收益）、`ctx.elig`（当日可投池布尔矩阵）。

## 四、机器学习流程说明（`lab/ml.py`）

1. **特征**：默认 `DEFAULT_FEATURES` 28 个跨类别因子（可在 `ml.features` 自定义），逐个走与单因子相同的预处理，截面缺失填 0。
2. **标签**：`store.fwd_open_return(label_horizon)`，即 **信号日 t 收盘出信号 → t+1 开盘买入 → t+1+horizon 开盘卖出** 的收益；`label_type=excess` 时减去当日股票池等权均值，再截面 z-score。自己用后复权开盘价计算，不碰表里的 `future_return_*`。
3. **滚动训练（Walk-Forward）**：每年（`retrain_months`）重训一次，训练最近 `train_years` 年的截面样本（每 `sample_step` 天抽 1 个截面）。
4. **防泄露隔离（embargo）**：
   - 训练样本最后日期 `t` 满足 `t + 1 + horizon <= 预测起点 - embargo_days`（即标签在预测区间开始前已完整实现，外加安全垫）。
   - 训练集内部尾部切 `val_ratio` 做 early stopping 验证集，训练子集与验证子集之间同样留 `horizon + embargo` 天隔离。
5. **回测**：预测分数矩阵 `pred_mat` 通过 `run_one_factor(..., precomputed=pred_mat)` 进入完全相同的预处理、IC/分层评价和回测引擎。
6. 支持切换线性基线模型：`--set ml.model_type=ridge --set ml.params.alpha=10`。

## 五、回测规则与已知假设

预处理默认配置：`factor.neutral_size: true` + `factor.neutral_ind: true`，即**先逐日横截面做申万一级行业去均值、再对 ln(总市值) 做 OLS 取残差（FWL 交替投影 3 轮），最后 2%/98% 去极值 + z-score**。单因子、ML 的 28 个特征、ML 预测分进入回测前均走同一套预处理。若只想做市值中性化或完全不中性化，用 `--set factor.neutral_ind=false` / `--set factor.neutral_size=false` 切换。

| 项目 | 规则 |
|---|---|
| 股票池 | 默认逐日历史中证800成分（并集约 1515 只），可切 `csi300` / `csi500` / `csi1000` / `all_a` |
| 可投过滤 | 按真实上市日期 J_start 上市满一年（365 自然日）、收盘价 ≥3 元、20 日均成交额 ≥5000 万元、剔除疑似 ST（60 日内多次 4.8%~5.2% 涨停且未突破 5.5%）与名称含 ST 标的 |
| 成交时点 | 信号日 t 收盘计算 → t+1 开盘价成交 |
| 交易限制 | T+1；开盘涨停不能买、跌停/停牌不能卖（用后复权开盘缺口判涨跌停，消除分红除息假跌停；创业板/科创板 20%、主板 10%，创业板 2020-08-24 后切 20%） |
| 组合构建 | Top `topk` 等权，旧持仓排名 ≤ `buffer` 保留；偏离目标权重 5% 以内不调，控制换手 |
| 成本 | 佣金万三 + 滑点千一（单边），印花税（2023-08-28 前千一、后万五），只卖出收 |

已知局限（如实说明）：
- 申万一级行业映射取自当前 `instrument_list` 静态快照，开启行业中性化时存在轻微行业归属前视（行业变动频率低，影响有限）；市值中性化使用逐日真实总市值，无未来函数。
- 没有历史逐日 ST 官方名单，用"5% 涨停特征 + 名称"代理，可能有少量漏判/误判。
- 默认关闭 MA200 择时（纯选股满仓口径），需要时可一键开启对比。

## 六、业界验证有效因子与 CGO（2026-12 新增）

在 `lab/factors.py` 中新增 24 个因子（可用 `--factor <名字>` 直接测，也可用 `--mode battery --factors` 批量测），配置文件 `configs/config.yaml` 新增 `factor_test.industry_battery` 列表：

- **CGO 家族（行为金融）**：`cgo_20 / cgo_60 / cgo_100 / cgo_120`（Grinblatt & Han 2005 资本利得突出量，换手率加权复权 VWAP 参考价格 RP，`direction=-1` 低 CGO 看多）、`cgo_disp100`（筹码成本分歧度）、`cgo_resid_rev20`（横截面剔除 rev20 后的 CGO 残差）。
- **质量/成长**：`roe_ttm`、`net_margin`、`np_growth_yoy`、`rev_growth_yoy`、`earn_stable`；**风险/量价**：`ivol60`、`downside_vol60`、`skew60`、`amp20`、`vwap_dev20`、`slope60`、`corr_rank_pv20`、`vol_of_vol`、`up_days20`、`nonlinear_mv`；**复合**：`div_lowvol_bp`、`quality_div_lowvol`、`cgo_div_lowvol`、`four_low_corr`。
- **实测结论**（同口径扣费超额 vs 沪深300）：`dividend_yield +5.82%`、`div_lowvol_bp +5.75%`、`four_low_corr +5.82%`、`bp +4.56%`、`nonlinear_mv +3.82%`、`vol60 +3.59%`、`ivol60 +3.30%`；**CGO 本体 20/60/100/120 日全部为负（-1.19% ~ -1.65%）**，7 种口径（中性化开/关 × 周频/月频 × 中证800/1000/全A）敏感性同样全部跑输，剔除反转后失效（与华宝证券研报一致）。
- 复现脚本：`run_industry_battery.py`（34 因子排行榜+相关性）、`run_cgo_sensitivity.py`（CGO 口径敏感性）、`build_industry_report.py`（HTML 报告）；详见 `/workspace/业界有效因子与CGO实测报告.html`。

## 七、持有缓冲区（buffer）降换手专题（2026-12 更新）

- 默认 `backtest.buffer` 从 `250` 提高到 `400`；`backtest.buffer_by_factor` 给已实测平台期的因子配置专属 buffer：
  - `four_low_corr / div_lowvol_bp`: 400（换手 ~78%/85%，超额 +5.93%/+5.92%）
  - `vol60 / ivol60 / margin_overheat / turnover20 / corr_pv20 / ml_prediction`: 600
    （ivol60 换手 202%→87%、超额 +3.30%→+7.75%；ML 换手 399%→122%、超额 +2.77%→+4.50%）
  - `rev20`: 800（换手 765%→68%，超额 -2.41%→+1.21%）
- 命令行 `--set backtest.buffer=X` 会自动清空 `buffer_by_factor`，所有因子统一听命令行。
- 新增 `backtest.weight_band`（默认 0.05，与旧行为一致；调大到 0.2~0.5 可进一步压权重微调换手，必须 <1）。
- metrics 新增 `换手_换股卖出贡献` 与 `换手_权重微调贡献` 拆解。
- 注意：中证800 日均有效可投股票约 694 只，buffer ≥700~800 后基本等同「不出股票池就死拿」；跌出可投池的股票排名为 N+10≈1525，只要 buffer <1500 都会被正常清出。
- 复现脚本：`run_buffer_sweep.py`（S1/S2/S3 扫描）、`run_ml_buffer.py`（ML 预测分缓存+扫描）、`build_buffer_report.py`（生成报告）。

## 八、七方向本地零下载因子补充（2026-12-28）

- 重要纠错：`market_sentiment.amount_per_trade` 实测为**成交均价 VWAP**，不是单笔成交额（本地无成交笔数字段），不能冒充开源原版理想反转切割指标。
- 新增 13 个本地因子（`lab/factors.py`）：
  - 交易行为：`ideal_amp`（理想振幅精确版）、`wcut_rev_amt`、`wcut_mhigh_amt`、`wcut_rev_vol`（成交额/成交量切割近似变体）
  - 融券空头：`slo_crowd_days`、`slo_chg20`、`slo_net_ratio20`
  - 行业映射（**必须 `--set factor.neutral_ind=false`**，否则行业间信号被中性化成 0）：`ind_mom20`、`ind_mom60`、`ind_crowd20`、`ind_mom_lowcrowd`
  - 股本净发行：`net_issuance_250`、`net_issuance_120`
- 新注册复合因子（默认口径可用）：`amp_vol60`（理想振幅+低波）、`amp_div_lowvol`（理想振幅+股息率+低波）。
- 报告：《七方向本地可直接做因子实测报告.html》；复现：`run_local_followup.py`、`build_local7_report.py`。

## 九、财务七表 PIT 接入与近一年 5 分钟线因子（2026-12-28 更新）

### 新增数据
- 财务七表：`/workspace/quantdb_data/3_financial_data/{income,balance,cashflow,holder_num,pershare_index,capital,dividend_factors}`（V1 逐股全历史，报告期 2016Q1~2026Q3，按 `m_anntime` 公告日对齐）。
- 5 分钟线：`/workspace/quantdb_data/1_kline_data/min5_kline/dt=YYYYMMDD/data.parquet`（本次只下近一年 2025-12-29 ~ 2026-12-25，241 天，48 根/日，未复权价已在加载层乘复权因子对齐）。
- 下载脚本 `/workspace/quantdb_project/download_daily.py` 新增 `--datasets financial`、`min5_kline` 及 `--start-date/--end-date`（YYYYMMDD）过滤。

### 新增模块
- `lab/fin_data.py`：`FinPack` 把各财务表读成 43 个规则季度的 `(Q,N)` 面板，先在季度序列精确算 TTM/同比/SUE，再按「各成分表 m_anntime 最大值的第一个 >= 交易日」映射到日频网格，绝不使用报告期冒充公告日。
- `lab/fin_factors.py`：21 个财务/筹码因子 + 3 个复合因子 `cash_flow_trio`、`div_amp_cash`、`amp_cash_holder`（红利振幅低波+营收现金含量+股东户数减少）。
  - 重要口径：income 利润表主字段是【单季度】；cashflow 现金流主字段是【YTD 累计】（已差分还原）；pershare_index 毛利率是 YTD 百分比（91.31=91.31%），增速字段是 YTD 同比（故单季同比统一自己算）。
- `lab/minute_data.py` / `lab/minute_factors.py`：12 个 5 分钟因子（`smart_money_10` 聪明钱2.0、`apm_20`、`m_open_vol30` 早盘半小时成交占比等）。分钟因子自动起点已内置于 `evaluate.py`（无需手动传 start_idx 也会自动从 2026 年初有效日起测）。
- 配置 `configs/config.yaml` 的 `factor_test` 新增 `fin_battery`（21 个）与 `min_battery`（12 个）列表。

### 快捷命令
```bash
# 财务复合（自动起点/默认 r20 b400）
python run_lab.py --mode single --factor ocf_rev_ttm,amp_cash_holder
# 分钟策略（自动从 2026 年有效日起测，建议双周或周频 + 适度缓冲）
python run_lab.py --mode single --factor m_open_vol30,m_bigvol_rev20,smart_money_10 \
  --set backtest.rebalance_days=10 --set backtest.buffer=600
```
