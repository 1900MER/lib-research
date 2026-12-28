# -*- coding: utf-8 -*-
"""从回测 report.csv 自行计算绩效指标（规避 qlib 0.9.7 与 pandas 2.x 的 risk_analysis 兼容问题）。"""
import sys
import json
import numpy as np
import pandas as pd

TRADING_DAYS = 242  # A 股年均交易日


def calc(report_path: str) -> dict:
    df = pd.read_csv(report_path)
    df["datetime"] = pd.to_datetime(df["datetime"])
    df = df.sort_values("datetime").reset_index(drop=True)
    ret = df["return"].astype(float)          # 策略日收益
    bench = df["bench"].astype(float)         # 基准日收益 (相对基准净值的变化)
    account = df["account"].astype(float)

    n = len(ret)
    years = n / TRADING_DAYS
    total_return = account.iloc[-1] / account.iloc[0] - 1
    annualized = (1 + total_return) ** (1 / years) - 1
    ann_vol = ret.std() * np.sqrt(TRADING_DAYS)
    sharpe = (ret.mean() * TRADING_DAYS) / ann_vol if ann_vol > 0 else 0

    # 最大回撤（基于账户净值）
    cummax = account.cummax()
    drawdown = account / cummax - 1
    max_dd = drawdown.min()

    # 基准：bench 列是基准净值相对起点的比例，还原为净值序列
    bench_nav = (1 + bench).cumprod()
    bench_total = bench_nav.iloc[-1] - 1
    bench_ann = (1 + bench_total) ** (1 / years) - 1
    excess_ann = annualized - bench_ann

    # 信息比率
    active = ret - bench
    ir = (active.mean() * TRADING_DAYS) / (active.std() * np.sqrt(TRADING_DAYS)) if active.std() > 0 else 0

    # 胜率
    win_rate = (ret > 0).mean()

    return {
        "回测区间": f"{df['datetime'].iloc[0].date()} ~ {df['datetime'].iloc[-1].date()}",
        "交易日数": n,
        "期初资金": f"{account.iloc[0]:,.0f}",
        "期末资金": f"{account.iloc[-1]:,.0f}",
        "累计收益": f"{total_return*100:.2f}%",
        "年化收益": f"{annualized*100:.2f}%",
        "年化波动": f"{ann_vol*100:.2f}%",
        "夏普比率": f"{sharpe:.2f}",
        "最大回撤": f"{max_dd*100:.2f}%",
        "基准累计(沪深300)": f"{bench_total*100:.2f}%",
        "基准年化": f"{bench_ann*100:.2f}%",
        "超额年化": f"{excess_ann*100:.2f}%",
        "信息比率": f"{ir:.2f}",
        "日胜率": f"{win_rate*100:.2f}%",
    }


if __name__ == "__main__":
    report = sys.argv[1]
    name = sys.argv[2]
    metrics = calc(report)
    txt = f"========== {name} ==========\n"
    txt += "\n".join(f"{k:>20s} : {v}" for k, v in metrics.items()) + "\n"
    print(txt)
    out = pd.Series(metrics, name=name)
    out.to_csv(f"qlib_project/results/{name}_metrics.csv", header=["value"])
    with open(f"qlib_project/results/{name}_analysis.txt", "w") as f:
        f.write(txt)
