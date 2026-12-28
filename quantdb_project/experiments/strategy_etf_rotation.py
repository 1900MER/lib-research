# -*- coding: utf-8 -*-
"""
QuantDB ETF 日线 · 趋势动量轮动策略（纯多头 + 现金避险，无印花税）
- 复权处理：etf_kline(不复权) × etf_adjust_factors(adj_factor) 还原分红与份额折算
- 规则：20日均成交额 >= 5000万、上市 >= 60 个交易日；
        趋势过滤：复权收盘价 > MA60 且 20日动量 > 0；
        按 20日动量 排序持有 Top5 等权，剩余空仓持币；每 5 个交易日调仓
- 执行：t 收盘信号 -> t+1 开盘成交；佣金万二 + 单边滑点 5bp；ETF 免印花税
"""
import glob
import json
import os
import time

import duckdb
import numpy as np
import pandas as pd

DATA_DIR = "/workspace/quantdb_data"
OUT_DIR = "/workspace/quantdb_project/output"
os.makedirs(OUT_DIR, exist_ok=True)

TOPK = 5
REBALANCE_DAYS = 5
CAPITAL = 10_000_000.0
COST_RATE = 0.0002 + 0.0005  # 佣金万二 + 滑点5bp


def main():
    t0 = time.time()
    con = duckdb.connect()
    e = con.execute(f"SELECT time, symbol, open, close, volume, amount FROM read_parquet('{DATA_DIR}/4_bond_etf/etf_kline/*/*.parquet')").fetchdf()
    e["time"] = pd.to_datetime(e["time"]).dt.normalize()
    dates = sorted(e["time"].unique())
    dates = pd.DatetimeIndex(dates)
    # 只保留沪深场内 ETF（剔除北交所等）
    symbols = sorted(s for s in e["symbol"].unique() if s.endswith((".SH", ".SZ")))
    print(f"ETF 标的数: {len(symbols)}, 交易日数: {len(dates)}", flush=True)

    u_open = e.pivot(index="time", columns="symbol", values="open").reindex(index=dates, columns=symbols)
    u_close = e.pivot(index="time", columns="symbol", values="close").reindex(index=dates, columns=symbols)
    amt = e.pivot(index="time", columns="symbol", values="amount").reindex(index=dates, columns=symbols)
    vol = e.pivot(index="time", columns="symbol", values="volume").reindex(index=dates, columns=symbols)
    del e, con

    # 读 ETF 复权因子并对齐
    fac_dir = f"{DATA_DIR}/3_financial_data/etf_adjust_factors"
    f_rows = []
    for p in glob.glob(f"{fac_dir}/**/*.parquet", recursive=True):
        d = pd.read_parquet(p, columns=["time", "Symbol", "adj_factor"])
        f_rows.append(d)
    f_all = pd.concat(f_rows, ignore_index=True)
    f_all["time"] = pd.to_datetime(f_all["time"]).dt.normalize()
    f_piv = f_all.pivot_table(index="time", columns="Symbol", values="adj_factor", aggfunc="last").reindex(index=dates, columns=symbols).ffill().bfill()
    fac = f_piv.values
    a_open = u_open.values * fac
    a_close = u_close.values * fac
    amt_v = amt.values
    vol_v = vol.values

    amt20 = amt.rolling(20).mean().values
    ma60 = pd.DataFrame(a_close, index=dates, columns=symbols).rolling(60).mean().values
    mom20 = a_close / np.vstack([np.full((20, len(symbols)), np.nan), a_close[:-20]]) - 1.0

    T, N = len(dates), len(symbols)
    # 上市交易日数 >= 60
    bars_cnt = (~np.isnan(a_close)).cumsum(axis=0)
    eligible = (bars_cnt >= 60) & (amt20 >= 5000.0) & (vol_v > 0) & (a_close > ma60) & (mom20 > 0)
    score = np.where(eligible, mom20, np.nan)

    # 沪深300ETF(510300.SH)复权价作为含分红的公平基准
    b300_etf = pd.Series(a_close[:, symbols.index("510300.SH")], index=dates)
    con = duckdb.connect()
    idx = con.execute(f"SELECT time, close FROM read_parquet('{DATA_DIR}/1_kline_data/index_daily/000300.SH.parquet')").fetchdf()
    idx["time"] = pd.to_datetime(idx["time"]).dt.normalize()
    b300_px = idx.set_index("time")["close"].reindex(dates).ffill()

    # 回测：t-1 收盘信号 -> t 开盘成交（T+1 保守口径，不利用部分ETF T+0规则）
    warmup = 130
    start_idx = warmup
    exec_map = {s + 1: s for s in range(start_idx, T - 1, REBALANCE_DAYS)}
    pos_val = np.zeros(N)
    cash = CAPITAL
    equity = np.full(T, np.nan)
    equity[0] = CAPITAL
    turn = np.zeros(T)

    for t in range(1, T):
        # 昨收到今开估值
        prev_c = a_close[t - 1]
        op = np.where(np.isfinite(a_open[t]) & (a_open[t] > 0), a_open[t], prev_c)
        ratio_o = np.where(np.isfinite(op / prev_c), op / prev_c, 1.0)
        pos_val = pos_val * ratio_o
        equity_open = cash + pos_val.sum()

        if t in exec_map:
            s = exec_map[t]
            sc = score[s]
            order = np.where(np.isfinite(sc))[0]
            order = order[np.argsort(-sc[order])]
            target = list(order[:TOPK])
            target_set = set(target)
            traded = 0.0

            # 卖出掉出名单的持仓
            for j in np.where(pos_val > 1)[0]:
                if j not in target_set and vol_v[t, j] > 0 and np.isfinite(op[j]):
                    traded += pos_val[j]
                    cash += pos_val[j] * (1.0 - COST_RATE)
                    pos_val[j] = 0.0

            # 目标等权（TOPK 固定槽位，未选满的部分留现金）
            slot = equity_open / TOPK
            # 先卖后买一遍调整，避免现金不足
            for j in target:
                cur = pos_val[j]
                if cur > slot * 1.05 and np.isfinite(op[j]) and vol_v[t, j] > 0:
                    sell_v = cur - slot
                    cash += sell_v * (1.0 - COST_RATE)
                    pos_val[j] = cur - sell_v
                    traded += sell_v
            for j in target:
                cur = pos_val[j]
                if cur < slot * 0.95 and np.isfinite(op[j]) and vol_v[t, j] > 0:
                    buy_v = min(slot - cur, cash / (1.0 + COST_RATE))
                    if buy_v > 1:
                        pos_val[j] = cur + buy_v
                        cash -= buy_v * (1.0 + COST_RATE)
                        traded += buy_v
            turn[t] = traded / max(equity_open, 1.0)

        # 今开到今收估值
        cl = np.where(np.isfinite(a_close[t]) & (a_close[t] > 0), a_close[t], op)
        ratio_c = np.where(np.isfinite(cl / op), cl / op, 1.0)
        pos_val = pos_val * ratio_c
        equity[t] = cash + pos_val.sum()

    idx_sl = slice(start_idx, T)
    out_dates = dates[idx_sl]
    df = pd.DataFrame({
        "策略": equity[idx_sl] / equity[idx_sl][0],
        "沪深300指数(不含分红)": b300_px.reindex(out_dates).values / b300_px.reindex(out_dates).values[0],
        "沪深300ETF(含分红复权)": b300_etf.reindex(out_dates).values / b300_etf.reindex(out_dates).values[0],
    }, index=out_dates).dropna()
    df = df / df.iloc[0]

    def stats(s):
        r = s.pct_change(fill_method=None).dropna()
        n = len(s)
        ann = s.iloc[-1] ** (242 / (n - 1)) - 1
        vol = r.std() * np.sqrt(242)
        return {
            "累计收益": float(s.iloc[-1] - 1), "年化收益": float(ann), "年化波动": float(vol),
            "夏普比率": float(r.mean() * 242 / vol) if vol > 0 else None,
            "最大回撤": float((s / s.cummax() - 1).min()),
        }

    m = {
        "区间": f"{out_dates[0].strftime('%Y-%m-%d')} ~ {out_dates[-1].strftime('%Y-%m-%d')}",
        "策略": stats(df["策略"]),
        "沪深300指数(不含分红)": stats(df["沪深300指数(不含分红)"]),
        "沪深300ETF(含分红复权)": stats(df["沪深300ETF(含分红复权)"]),
        "年化单边换手率": float(turn[idx_sl].mean() * 242 / 2.0),
        "参数": {"topk": TOPK, "rebalance_days": REBALANCE_DAYS, "ma_filter": 60, "mom_window": 20,
                 "min_amt20_wan": 5000, "cost_per_side": COST_RATE},
    }
    # 相对沪深300ETF超额
    ex_nav = df["策略"] / df["沪深300ETF(含分红复权)"]
    m["相对沪深300ETF超额"] = stats(ex_nav / ex_nav.iloc[0])

    def yret(s):
        y = s.resample("YE").last()
        prev = pd.concat([pd.Series([s.iloc[0]], index=[s.index[0]]), y]).shift(1).iloc[1:]
        return y.values / prev.values - 1
    yr = pd.DataFrame({c: yret(df[c]) for c in df.columns}, index=df.resample("YE").last().index)
    yr.index = yr.index.year
    yr["超额(vs沪深300ETF)"] = (1 + yr["策略"]) / (1 + yr["沪深300ETF(含分红复权)"]) - 1
    m["分年度收益"] = yr.to_dict(orient="index")

    out = df.copy()
    out["回撤"] = out["策略"] / out["策略"].cummax() - 1
    out.to_csv(f"{OUT_DIR}/etf_nav.csv", encoding="utf-8-sig")
    with open(f"{OUT_DIR}/etf_metrics.json", "w", encoding="utf-8") as f:
        json.dump(m, f, ensure_ascii=False, indent=2)
    print(json.dumps({k: v for k, v in m.items() if k != "分年度收益"}, ensure_ascii=False, indent=2))
    print("分年度(%):\n", (yr * 100).round(2).to_string())
    print(f"耗时 {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
