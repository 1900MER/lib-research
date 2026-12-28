"""回测引擎封装：把日度打分转成 qlib TopkDropout 多头组合并执行撮合。"""
import warnings
import numpy as np
import pandas as pd
from qlib.contrib.strategy import TopkDropoutStrategy
from qlib.contrib.evaluate import backtest_daily

warnings.filterwarnings("ignore", category=RuntimeWarning)


def run_backtest(score: pd.Series, cfg: dict) -> pd.DataFrame:
    """score: (datetime, instrument) 打分，仅回测区间非空。

    采用 TopkDropoutStrategy（只做多、纯多头组合，不做空）：
    每期持有 topk 只，调仓时最多替换 n_drop 只，控制换手。
    返回 qlib 的日度报告（含 account 净值、return、bench、turnover、cost）。
    """
    # TopkDropoutStrategy 要求索引为 (datetime, instrument)，且 instrument 与交易所一致（小写代码）
    sig = score.dropna().sort_index()
    if sig.empty:
        raise ValueError("打分序列为空，无法回测，请检查因子覆盖与回测区间")

    pf = cfg.get("portfolio", {})
    strategy = TopkDropoutStrategy(signal=sig, topk=pf.get("topk", 8), n_drop=pf.get("n_drop", 2))

    report, _positions = backtest_daily(
        start_time=cfg["backtest_start"],
        end_time=cfg["backtest_end"],
        strategy=strategy,
        benchmark=cfg.get("benchmark", "SH000300"),
        account=cfg.get("account", 10000000),
        exchange_kwargs=cfg["exchange_kwargs"],
    )
    report.index = pd.to_datetime(report.index)
    return report
