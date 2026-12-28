# -*- coding: utf-8 -*-
"""策略三：自定义因子策略 —— 不用 Alpha158，用自己设计的因子。

演示三种自定义因子的方式（全部基于 QlibDataLoader + 表达式）:
  1. 量价背离因子: 涨幅 vs 换手率变化
  2. 波动率调整动量: 20日收益 / 10日波动率
  3. 反转因子: 近5日收益取负
外加一个自定义标签: 未来3日收益。

这展示了"自建策略"的标准流程:
  自定义 fields/names → QlibDataLoader → DataHandlerLP → DatasetH → Model → Strategy → Backtest
"""
import os
os.environ["MLFLOW_ALLOW_FILE_STORE"] = "true"
from pathlib import Path
import qlib
from qlib.utils import init_instance_by_config
from qlib.data.dataset.loader import QlibDataLoader
from qlib.data.dataset.handler import DataHandlerLP
from qlib.contrib.evaluate import backtest_daily
from qlib.contrib.data.handler import check_transform_proc

QLIB_DATA = str(Path(__file__).parent / "qlib_data" / "cn_data")
RESULTS = Path(__file__).parent / "results"
RESULTS.mkdir(exist_ok=True)
qlib.init(provider_uri=QLIB_DATA, region="cn")

# ============ 第1步: 定义自己的因子(表达式) ============
# 每个因子 = (表达式字符串, 因子名)。表达式用 qlib 语法: $字段 / Ref(引用过去) / Mean/Std 等算子
CUSTOM_FIELDS = [
    # --- 我自己的因子 ---
    "($close/Ref($close,1)-1) / ($turn/Ref($turn,1)+1e-6)",  # 量价背离: 收益/换手变化
    "($close/Ref($close,20)-1) / (Std($close,10)/$close+1e-6)",  # 波动率调整动量
    "Ref($close,5)/$close - 1",                               # 5日反转(过去5日涨得越多分数越低)
    "$close/Mean($close,20) - 1",                              # 价格偏离20日均线
    "($high-$low)/$close",                                     # 日内振幅
    "Mean($volume,5)/($volume+1e-6)",                          # 量能比
    "$turn",                                                   # 换手率
    "$pb",                                                     # 市净率(价值因子)
    "$pe_ttm",                                                 # 市盈率TTM
]
CUSTOM_NAMES = [
    "VolPriceDivergence",  # 量价背离
    "VolAdjMomentum",      # 波动率调整动量
    "Reversal5",           # 5日反转
    "PriceDevMA20",        # 均线偏离
    "IntradayAmp",         # 日内振幅
    "VolumeRatio5",        # 量能比
    "Turnover",            # 换手
    "PB",                  # 市净率
    "PETTM",               # 市盈率
]

# 自定义标签: 未来3日收益 (T+1买入, T+3卖出)
LABEL_FIELDS = ["Ref($close,-3)/Ref($close,-1) - 1"]
LABEL_NAMES = ["LABEL_CUSTOM"]


def build_dataset():
    """第2步: 用 QlibDataLoader 装载自定义因子, 包成 DataHandlerLP, 再切成 DatasetH"""
    data_loader = {
        "class": "QlibDataLoader",
        "kwargs": {
            "config": {
                "feature": (CUSTOM_FIELDS, CUSTOM_NAMES),
                "label": (LABEL_FIELDS, LABEL_NAMES),
            }
        },
    }
    # check_transform_proc 自动把 fit_start/end 注入需要它的 processor(如 RobustZScoreNorm)
    infer_procs = check_transform_proc(
        [
            {"class": "RobustZScoreNorm", "kwargs": {"fields_group": "feature", "clip_outlier": True}},
            {"class": "Fillna"},
        ],
        "2017-01-01", "2020-12-31",
    )
    learn_procs = check_transform_proc(
        [
            {"class": "DropnaLabel"},
            {"class": "CSRankNorm", "kwargs": {"fields_group": "label"}},
        ],
        "2017-01-01", "2020-12-31",
    )
    handler = {
        "class": "DataHandlerLP",
        "module_path": "qlib.data.dataset.handler",
        "kwargs": {
            "instruments": "all",
            "start_time": "2017-01-01",
            "end_time": "2025-12-31",
            "data_loader": data_loader,
            "infer_processors": infer_procs,
            "learn_processors": learn_procs,
        },
    }
    dataset = {
        "class": "DatasetH",
        "module_path": "qlib.data.dataset",
        "kwargs": {
            "handler": handler,
            "segments": {
                "train": ("2017-01-01", "2020-12-31"),
                "valid": ("2021-01-01", "2022-12-31"),
                "test": ("2023-01-01", "2025-12-24"),
            },
        },
    }
    return init_instance_by_config(dataset)


def main():
    print("[step1] 构建自定义因子数据集...")
    ds = build_dataset()
    x = ds.prepare("train", col_set="feature")
    y = ds.prepare("train", col_set="label")
    print(f"  自定义因子矩阵: {x.shape}  (我自己定义的 {len(CUSTOM_NAMES)} 个因子)")
    print(f"  因子名: {list(x.columns)}")
    print(f"  标签: {list(y.columns)}")

    print("[step2] 训练 LightGBM...")
    model = init_instance_by_config({
        "class": "LGBModel", "module_path": "qlib.contrib.model.gbdt",
        "kwargs": {"loss": "mse", "learning_rate": 0.05, "num_leaves": 15,
                   "n_estimators": 200, "verbosity": -1, "num_threads": 4},
    })
    model.fit(ds)
    pred = model.predict(ds, segment="test")

    print("[step3] 回测...")
    strategy = init_instance_by_config({
        "class": "TopkDropoutStrategy", "module_path": "qlib.contrib.strategy",
        "kwargs": {"signal": pred, "topk": 8, "n_drop": 2},
    })
    report, _ = backtest_daily(
        start_time="2023-01-01", end_time="2025-12-24",
        strategy=strategy, benchmark="SH000300", account=10000000,
        exchange_kwargs={"freq": "day", "open_cost": 0.0005, "close_cost": 0.0015,
                         "min_cost": 5, "limit_threshold": 0.095, "deal_price": "close"},
    )
    print(f"  account: {report['account'].iloc[0]:,.0f} -> {report['account'].iloc[-1]:,.0f}")
    report.to_csv(RESULTS / "custom_report.csv")
    print(f"[saved] {RESULTS}/custom_report.csv")


if __name__ == "__main__":
    main()
