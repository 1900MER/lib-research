# -*- coding: utf-8 -*-
"""策略二：横截面 20 日动量选股（TopkDropout）。
无需训练模型，以过去 20 日收益率作为打分，作为对照基准。
"""
from pathlib import Path
import qlib
import pandas as pd
from qlib.data import D
from qlib.contrib.strategy import TopkDropoutStrategy
from qlib.contrib.evaluate import backtest_daily, risk_analysis

QLIB_DATA = str(Path(__file__).parent / "qlib_data" / "cn_data")
RESULTS = Path(__file__).parent / "results"
RESULTS.mkdir(exist_ok=True)
qlib.init(provider_uri=QLIB_DATA, region="cn")

def main():
    cfgs = D.instruments(market="all")
    fields = ["Ref($close, 1) / Ref($close, 21) - 1"]  # 20 日动量
    df = D.features(cfgs, fields, start_time="2022-01-01", end_time="2025-12-24", freq="day")
    df.columns = ["momentum20"]
    df = df.dropna()
    # D.features 返回 MultiIndex(instrument, datetime)，TopkDropout 需要 (datetime, instrument)
    signal = df["momentum20"].swaplevel().sort_index()
    print(f"[momentum] signal records={len(signal)}, instruments={signal.index.get_level_values(1).nunique()}")

    strategy = TopkDropoutStrategy(signal=signal, topk=10, n_drop=3)
    report, positions = backtest_daily(
        start_time="2023-01-01", end_time="2025-12-24",
        strategy=strategy, benchmark="SH000300", account=10000000,
        exchange_kwargs={
            "freq": "day", "open_cost": 0.0005, "close_cost": 0.0015,
            "min_cost": 5, "limit_threshold": 0.095, "deal_price": "close",
        },
    )
    print(f"\n[backtest] report rows={len(report)}, account {report['account'].iloc[0]:,.0f} -> {report['account'].iloc[-1]:,.0f}")

    report.to_csv(RESULTS / "momentum_report.csv")
    # 绩效指标由 calc_metrics.py 单独计算（规避 risk_analysis 兼容问题）

if __name__ == "__main__":
    main()
