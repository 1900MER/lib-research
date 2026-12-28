# -*- coding: utf-8 -*-
"""策略一：LightGBM + Alpha158 因子选股（qlib 官方招牌工作流）。
用日频数据预测未来收益，TopkDropout 选股回测。
"""
import os
from pathlib import Path
os.environ["MLFLOW_ALLOW_FILE_STORE"] = "true"  # 新版 mlflow 默认禁用 file store
import qlib
from qlib.utils import init_instance_by_config
from qlib.workflow import R
from qlib.contrib.evaluate import backtest_daily, risk_analysis

QLIB_DATA = str(Path(__file__).parent / "qlib_data" / "cn_data")
RESULTS = Path(__file__).parent / "results"
RESULTS.mkdir(exist_ok=True)

qlib.init(provider_uri=QLIB_DATA, region="cn")
print(f"[qlib] provider_uri={QLIB_DATA}")

# ---------- 1. 数据集配置：Alpha158 因子 + 未来2日收益标签 ----------
# 训练/验证/测试按时间切分，避免未来函数
dataset_config = {
    "class": "DatasetH",
    "module_path": "qlib.data.dataset",
    "kwargs": {
        "handler": {
            "class": "Alpha158",
            "module_path": "qlib.contrib.data.handler",
            "kwargs": {
                "start_time": "2017-01-01",
                "end_time": "2025-12-31",
                "fit_start_time": "2017-01-01",
                "fit_end_time": "2020-12-31",
                "instruments": "all",
                # Alpha158 默认 label = Ref($close,-2)/Ref($close,-1)-1, 即 T+1 买入 T+2 卖出收益
            },
        },
        "segments": {
            "train": ("2017-01-01", "2020-12-31"),
            "valid": ("2021-01-01", "2022-12-31"),
            "test": ("2023-01-01", "2025-12-31"),
        },
    },
}

# ---------- 2. 模型配置：LightGBM ----------
model_config = {
    "class": "LGBModel",
    "module_path": "qlib.contrib.model.gbdt",
    "kwargs": {
        "loss": "mse",
        "learning_rate": 0.05,
        "num_leaves": 31,
        "max_depth": -1,
        "n_estimators": 300,
        "subsample": 0.85,
        "colsample_bytree": 0.8,
        "min_child_samples": 30,
        "verbosity": -1,
        "num_threads": 4,
    },
}

# ---------- 3. 策略配置：TopkDropout ----------
strategy_config = {
    "class": "TopkDropoutStrategy",
    "module_path": "qlib.contrib.strategy",
    "kwargs": {"signal": "<PRED>", "topk": 8, "n_drop": 2},
}

backtest_config = {
    "start_time": "2023-01-01",
    "end_time": "2025-12-24",
    "account": 10000000,
    "benchmark": "SH000300",
    "exchange_kwargs": {
        "freq": "day",
        "open_cost": 0.0005,
        "close_cost": 0.0015,
        "min_cost": 5,
        "limit_threshold": 0.095,
        "deal_price": "close",
    },
}

def main():
    print("[step] building dataset (Alpha158)...")
    dataset = init_instance_by_config(dataset_config)
    print("[step] training LightGBM...")
    model = init_instance_by_config(model_config)
    model.fit(dataset)

    pred = model.predict(dataset, segment="test")
    print(f"[step] prediction shape={pred.shape}, head:\n{pred.head()}")

    # 记录预测打分供策略使用
    signal = pred

    print("[step] running backtest...")
    report, positions = backtest_daily(
        start_time=backtest_config["start_time"],
        end_time=backtest_config["end_time"],
        strategy=init_instance_by_config({
            "class": "TopkDropoutStrategy",
            "module_path": "qlib.contrib.strategy",
            "kwargs": {"signal": signal, "topk": 8, "n_drop": 2},
        }),
        benchmark=backtest_config["benchmark"],
        account=backtest_config["account"],
        exchange_kwargs=backtest_config["exchange_kwargs"],
    )
    print(f"\n[backtest] report rows={len(report)}, account {report['account'].iloc[0]:,.0f} -> {report['account'].iloc[-1]:,.0f}")
    report.to_csv(RESULTS / "lgbm_report.csv")
    print(f"[saved] results -> {RESULTS}")
    # 绩效指标由 calc_metrics.py 单独计算（规避 risk_analysis 兼容问题）

if __name__ == "__main__":
    main()
