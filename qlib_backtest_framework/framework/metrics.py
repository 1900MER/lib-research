"""绩效评价与因子有效性指标（只统计多头组合与基准，不计算多空对冲收益）。"""
import numpy as np
import pandas as pd

TRADING_DAYS = 242  # A股年均交易日


def _max_dd(nav: pd.Series) -> float:
    return float((nav / nav.cummax() - 1).min())


def calc_performance(report: pd.DataFrame, account_init: float) -> dict:
    """从回测报告计算多头组合的净值与绩效。

    account 已扣交易成本，日收益用净值环比计算最准确。
    """
    acct = report["account"].astype(float)
    bench_ret = report["bench"].astype(float).fillna(0)
    cost = report["cost"].astype(float).fillna(0)
    turnover = report["turnover"].astype(float).fillna(0)

    nav = acct / acct.iloc[0]
    ret = nav.pct_change().fillna(0)
    # 基准净值：bench 为日收益率序列，起点对齐到与策略同日
    bench_nav = (1 + bench_ret).cumprod() / (1 + bench_ret).iloc[0]

    n = len(nav)
    years = n / TRADING_DAYS
    total = float(nav.iloc[-1] - 1)
    annual = float(nav.iloc[-1] ** (1 / years) - 1)
    vol = float(ret.std() * np.sqrt(TRADING_DAYS))
    sharpe = float((ret.mean() * TRADING_DAYS) / vol) if vol > 0 else 0.0
    mdd = _max_dd(nav)

    b_total = float(bench_nav.iloc[-1] - 1)
    b_annual = float(bench_nav.iloc[-1] ** (1 / years) - 1)
    excess_nav = nav / bench_nav  # 超额净值（相对基准）
    excess_total = float(excess_nav.iloc[-1] - 1)
    excess_annual = float(excess_nav.iloc[-1] ** (1 / years) - 1)

    active_ret = ret - bench_ret
    te = float(active_ret.std() * np.sqrt(TRADING_DAYS))
    ir = float((active_ret.mean() * TRADING_DAYS) / te) if te > 0 else 0.0

    # 月度胜率（月度超额 > 0 的比例）
    m_nav = nav.resample("ME").last()
    m_b = bench_nav.resample("ME").last()
    m_ret = m_nav.pct_change().dropna()
    m_bret = m_b.pct_change().dropna().reindex(m_ret.index).fillna(0)
    win_month = float((m_ret > m_bret).mean()) if len(m_ret) else 0.0

    return {
        "回测天数": n,
        "累计收益": total,
        "年化收益": annual,
        "年化波动": vol,
        "夏普比率": sharpe,
        "最大回撤": mdd,
        "卡玛比率": annual / abs(mdd) if mdd < 0 else 0.0,
        "基准累计收益": b_total,
        "基准年化": b_annual,
        "超额累计收益": excess_total,
        "超额年化": excess_annual,
        "跟踪误差": te,
        "信息比率": ir,
        "超额最大回撤": _max_dd(excess_nav),
        "月胜率": win_month,
        "日均换手率(双边)": float(turnover.mean()),
        "年化换手率(双边)": float(turnover.mean() * TRADING_DAYS),
        "年化成本拖累": float(cost.mean() * TRADING_DAYS),  # 佣金+印花税折合年化侵蚀的收益比例
        "总交易成本(元)": float(report["total_cost"].astype(float).iloc[-1]),
        "期末资产(元)": float(acct.iloc[-1]),
    }


def nav_frame(report: pd.DataFrame) -> pd.DataFrame:
    """输出供画图的净值/超额净值/回撤表。"""
    acct = report["account"].astype(float)
    bench_ret = report["bench"].astype(float).fillna(0)
    nav = acct / acct.iloc[0]
    bench_nav = (1 + bench_ret).cumprod() / (1 + bench_ret).iloc[0]
    excess_nav = nav / bench_nav
    out = pd.DataFrame({
        "strategy_nav": nav,
        "benchmark_nav": bench_nav,
        "excess_nav": excess_nav,
        "drawdown": nav / nav.cummax() - 1,
        "excess_drawdown": excess_nav / excess_nav.cummax() - 1,
    })
    return out


def yearly_returns(report: pd.DataFrame) -> pd.DataFrame:
    """分年度策略收益 / 基准收益 / 超额（算术差）。"""
    acct = report["account"].astype(float)
    nav = acct / acct.iloc[0]
    bench_nav = (1 + report["bench"].astype(float).fillna(0)).cumprod()
    bench_nav = bench_nav / bench_nav.iloc[0]
    rows = []
    for yr, g in nav.groupby(nav.index.year):
        gb = bench_nav.loc[g.index]
        s_ret = g.iloc[-1] / g.iloc[0] - 1 if len(g) > 1 else 0.0
        b_ret = gb.iloc[-1] / gb.iloc[0] - 1 if len(gb) > 1 else 0.0
        rows.append({"年份": int(yr), "策略收益": s_ret, "基准收益": b_ret, "超额": s_ret - b_ret})
    return pd.DataFrame(rows)
