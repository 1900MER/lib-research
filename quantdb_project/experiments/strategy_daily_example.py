# -*- coding: utf-8 -*-
"""
QuantDB 全量日线 · 纯多头多因子策略示例（无未来函数、T+1、涨跌停/停牌约束、含交易成本）
因子：20日反转 + 20日低波动 + 低异常放量（均为过去数据，横截面分位数等权合成）
执行：信号日 t 收盘算因子 -> t+1 开盘价成交，每 5 个交易日调仓，Top50 + 2倍排名缓冲
"""
import gc
import json
import os
import time

import duckdb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

DATA_DIR = "/workspace/quantdb_data"
OUT_DIR = "/workspace/quantdb_project/output"
os.makedirs(OUT_DIR, exist_ok=True)

TOPK = 100
BUFFER = 300
REBALANCE_DAYS = 10
CAPITAL = 10_000_000.0
SLIPPAGE = 0.001          # 单边滑点 10bp
COMMISSION = 0.0003       # 佣金万三（10M 本金每仓约 20 万，最低5元影响极小）
START_DATE = "2016-07-01"
WARMUP_BARS = 120

plt.rcParams["font.sans-serif"] = ["Noto Sans CJK SC", "Noto Sans CJK JP", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
import matplotlib.font_manager as fm
fm.fontManager.addfont("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
plt.rcParams["font.sans-serif"] = ["Noto Sans CJK JP"]


def load_pivot(pattern, value_cols, dates, symbols):
    con = duckdb.connect()
    q = f"SELECT time, symbol, {', '.join(value_cols)} FROM read_parquet('{pattern}', union_by_name=true)"
    df = con.execute(q).fetchdf()
    con.close()
    df["time"] = pd.to_datetime(df["time"]).dt.normalize()
    out = {}
    for col in value_cols:
        p = df.pivot(index="time", columns="symbol", values=col)
        out[col] = p.reindex(index=dates, columns=symbols)
    del df
    gc.collect()
    return out


def perf_stats(nav: pd.Series, bench: pd.Series | None = None):
    ret = nav.pct_change().fillna(0.0)
    n = len(nav)
    ann = (nav.iloc[-1] / nav.iloc[0]) ** (242.0 / max(n - 1, 1)) - 1
    vol = ret.std() * np.sqrt(242)
    dd = (nav / nav.cummax() - 1).min()
    sharpe = (ret.mean() * 242) / vol if vol > 0 else np.nan
    d = {
        "累计收益": float(nav.iloc[-1] / nav.iloc[0] - 1),
        "年化收益": float(ann),
        "年化波动": float(vol),
        "夏普比率": float(sharpe),
        "最大回撤": float(dd),
    }
    if bench is not None:
        b_ret = bench.pct_change().fillna(0.0)
        ex_nav = nav / bench
        ex_ret = ex_nav.pct_change().fillna(0.0)
        ex_ann = ex_nav.iloc[-1] ** (242.0 / max(n - 1, 1)) - 1
        ex_vol = ex_ret.std() * np.sqrt(242)
        d["超额年化(几何)"] = float(ex_ann)
        d["信息比率IR"] = float(ex_ret.mean() * 242 / ex_vol) if ex_vol > 0 else np.nan
        d["超额最大回撤"] = float((ex_nav / ex_nav.cummax() - 1).min())
    return d


def main():
    t0 = time.time()
    print("[1/6] 读取交易日历、指数与基础信息...", flush=True)
    idx_files = f"{DATA_DIR}/1_kline_data/index_daily/*.parquet"
    con = duckdb.connect()
    idx_df = con.execute(
        f"SELECT time, symbol, close FROM read_parquet('{idx_files}') "
        "WHERE symbol IN ('000300.SH','000905.SH','000852.SH')"
    ).fetchdf()
    idx_df["time"] = pd.to_datetime(idx_df["time"]).dt.normalize()
    bench_piv = idx_df.pivot(index="time", columns="symbol", values="close").sort_index()
    dates = bench_piv.index
    del idx_df
    gc.collect()

    info_path = None
    for root, _, files in os.walk(DATA_DIR):
        for f in files:
            if root.endswith("instrument_detail") and f.endswith(".parquet"):
                info_path = os.path.join(root, f)
    info = pd.read_parquet(info_path)
    name_map = dict(zip(info["Symbol"], info["Name"]))
    start_map = dict(zip(info["Symbol"], pd.to_datetime(info["J_start"].astype(str), format="%Y%m%d", errors="coerce")))
    st_now = set(info.loc[info["IsSTGP"] == 1, "Symbol"])

    print("[2/6] 读取全市场后复权与不复权日线并构建矩阵...", flush=True)
    b = load_pivot(f"{DATA_DIR}/1_kline_data/daily_backward/*/*.parquet", ["open", "close"], dates, None) if False else None
    # 先获取全部股票代码列表
    con = duckdb.connect()
    symbols = sorted(r[0] for r in con.execute(
        f"SELECT DISTINCT symbol FROM read_parquet('{DATA_DIR}/1_kline_data/daily_backward/*/*.parquet')"
    ).fetchall())
    con.close()
    # 仅保留沪深A股代码前缀，剔除B股/北交所/基金代码
    def is_a_share(s):
        if s.endswith(".SH"):
            return s.startswith(("600", "601", "603", "605", "688"))
        if s.endswith(".SZ"):
            return s.startswith(("000", "001", "002", "003", "300", "301"))
        return False
    symbols = [s for s in symbols if is_a_share(s)]
    print(f"      沪深A股标的数: {len(symbols)}, 交易日数: {len(dates)}", flush=True)

    b = load_pivot(f"{DATA_DIR}/1_kline_data/daily_backward/*/*.parquet", ["open", "close"], dates, symbols)
    u = load_pivot(f"{DATA_DIR}/1_kline_data/daily_unadjusted/*/*.parquet", ["open", "close", "volume", "amount"], dates, symbols)
    b_open, b_close = b["open"].values, b["close"].values
    u_open, u_close, vol, amt = u["open"].values, u["close"].values, u["volume"].values, u["amount"].values
    del b, u
    gc.collect()

    print("[3/6] 计算三因子、过滤条件与 RankIC...", flush=True)
    b_close_df = pd.DataFrame(b_close, index=dates, columns=symbols)
    b_open_df = pd.DataFrame(b_open, index=dates, columns=symbols)
    amt_df = pd.DataFrame(amt, index=dates, columns=symbols)
    vol_df = pd.DataFrame(vol, index=dates, columns=symbols)

    ret1 = b_close_df.pct_change(fill_method=None)
    f_rev = -(b_close_df / b_close_df.shift(20) - 1.0)          # 反转：过去20日跌得多，分高
    f_lowvol = -ret1.rolling(60).std()                          # 低波动：60日波动低，分高
    f_volratio = -(vol_df.rolling(10).mean() / vol_df.rolling(120).mean())  # 低异常放量：分高

    # 上市天数过滤（基础信息缺失的股票用K线根数>=120替代）
    T, N = len(dates), len(symbols)
    list_ser = pd.to_datetime(pd.Series(start_map).reindex(symbols), errors="coerce")
    list_arr = list_ser.values
    listed_days_ok = np.zeros((T, N), dtype=bool)
    bars_cnt = (~np.isnan(b_close)).cumsum(axis=0)
    listed_days_ok |= bars_cnt >= WARMUP_BARS
    has_list = list_ser.notna().values
    for j in np.where(has_list)[0]:
        listed_days_ok[:, j] = (dates >= (list_arr[j] + np.timedelta64(180, "D")))

    amt20 = amt_df.rolling(20).mean().values
    valid_bar = ~np.isnan(b_close) & (vol > 0)
    max_abs20 = np.nan_to_num(ret1.abs().rolling(20).max().values, nan=1.0)
    st_now_arr = np.array([s in st_now for s in symbols])
    # 剔除疑似ST（20日最大单日涨跌幅不足6%，主要是5%涨跌幅限制的ST股）及当前ST股
    eligible = (listed_days_ok & (u_close >= 3.0) & (amt20 >= 10000.0) & valid_bar
                & (max_abs20 >= 0.06) & (~st_now_arr[None, :]))

    r1 = f_rev.where(eligible).rank(axis=1, pct=True)
    r2 = f_lowvol.where(eligible).rank(axis=1, pct=True)
    r3 = f_volratio.where(eligible).rank(axis=1, pct=True)
    score = ((r1 + r2 + r3) / 3.0).values  # 0~1，越大越好

    # 计算 IC：信号日 t -> t+1开盘买入到持有10日后开盘卖出的收益（与实际执行对齐）
    fwd_n = (b_open_df.shift(-(REBALANCE_DAYS + 1)) / b_open_df.shift(-1) - 1.0).values
    ic_list = []
    for t in range(WARMUP_BARS, T - REBALANCE_DAYS - 2, REBALANCE_DAYS):
        m = eligible[t] & np.isfinite(score[t]) & np.isfinite(fwd_n[t])
        if m.sum() > 100:
            ic = pd.Series(score[t, m]).corr(pd.Series(fwd_n[t, m]), method="spearman")
            ic_list.append((dates[t], ic))
    ic_df = pd.DataFrame(ic_list, columns=["date", "rank_ic"]).set_index("date")
    ic_df.to_csv(f"{OUT_DIR}/factor_ic.csv")
    print(f"      因子 RankIC 均值={ic_df['rank_ic'].mean():.4f}, ICIR={ic_df['rank_ic'].mean()/ic_df['rank_ic'].std():.3f}, IC>0占比={(ic_df['rank_ic']>0).mean():.1%}", flush=True)

    # 涨跌停判定参数（按板块与日期）
    limit_pct = np.full(N, 0.10, dtype=np.float64)
    is_20pct_board = np.array([s.startswith(("688", "300", "301")) for s in symbols])
    chi_next = np.array([s.startswith(("300", "301")) for s in symbols])

    # 用后复权开盘价/前日后复权收盘价计算真实开盘涨跌幅（消除分红送转除权缺口造成的假跌停）
    pre_b_close = np.vstack([np.full((1, N), np.nan), b_close[:-1]])
    open_gap = b_open / pre_b_close - 1.0
    lim_mat = np.repeat(limit_pct[None, :], T, axis=0)
    cy_idx = np.where(chi_next)[0]
    after_20200824 = dates >= pd.Timestamp("2020-08-24")
    lim_mat[np.ix_(~after_20200824, cy_idx)] = 0.10
    lim_mat[np.ix_(after_20200824, cy_idx)] = 0.20
    lim_mat[:, is_20pct_board & ~chi_next] = 0.20

    can_trade_base = np.isfinite(u_open) & (vol > 0)
    can_buy_mat = can_trade_base & (open_gap < lim_mat - 0.003)
    can_sell_mat = can_trade_base & (open_gap > -lim_mat + 0.003)

    print("[4/6] 开始纯多头组合回测...", flush=True)
    warmup = max(WARMUP_BARS, int(np.searchsorted(dates.values, np.datetime64(START_DATE))))
    exec_map = {s + 1: s for s in range(warmup, T - 1, REBALANCE_DAYS)}

    pos_val = np.zeros(N, dtype=np.float64)
    cash = CAPITAL
    equity_series = np.full(T, np.nan)
    equity_series[0] = CAPITAL
    turnover_daily = np.zeros(T)
    holdings_cnt = np.zeros(T, dtype=int)
    buy_cost_rate = COMMISSION + SLIPPAGE
    stamp_old, stamp_new = 0.001, 0.0005

    for t in range(1, T):
        stamp = stamp_new if dates[t] >= pd.Timestamp("2023-08-28") else stamp_old
        sell_cost_rate = COMMISSION + SLIPPAGE + stamp

        if t in exec_map:
            s = exec_map[t]
            # 昨收 -> 今开 的持仓市值变动
            with np.errstate(invalid="ignore", divide="ignore"):
                open_ratio = np.where(np.isfinite(b_open[t] / b_close[t - 1]), b_open[t] / b_close[t - 1], 1.0)
            pos_val = pos_val * open_ratio
            equity_open = cash + pos_val.sum()

            sc = score[s]
            # 排名（值越大越靠前），未入选池的排名为 N+1
            rank_arr = np.full(N, N + 1)
            fin = np.where(np.isfinite(sc))[0]
            order = fin[np.argsort(-sc[fin])]
            rank_arr[order] = np.arange(1, len(order) + 1)

            held_idx = np.where(pos_val > 0)[0]
            # 老持仓保留条件：排名在缓冲区内；若停牌/跌停卖不出则强制保留并占仓位
            forced_keep = [j for j in held_idx if not can_sell_mat[t, j]]
            keep_old = [j for j in held_idx if j not in forced_keep and rank_arr[j] <= BUFFER]
            keep_old.sort(key=lambda j: rank_arr[j])

            target = list(dict.fromkeys(forced_keep + keep_old))
            for j in order:
                if len(target) >= TOPK:
                    break
                if j not in target:
                    target.append(j)
            target = target[:TOPK]

            # 1) 卖出不在目标池且可卖的持仓
            target_set = set(target)
            traded_value = 0.0
            for j in held_idx:
                if j not in target_set and can_sell_mat[t, j]:
                    proceeds = pos_val[j] * (1.0 - sell_cost_rate)
                    cash += proceeds
                    traded_value += pos_val[j]
                    pos_val[j] = 0.0

            # 2) 对目标持仓向等权目标市值调整
            n_slots = max(len(target), TOPK)
            equity_open = cash + pos_val.sum()
            slot_val = equity_open / n_slots
            for j in target:
                cur = pos_val[j]
                if not (np.isfinite(cur) and cur >= 0):
                    cur = 0.0
                diff = slot_val - cur
                if abs(diff) < slot_val * 0.02:  # 偏离小于2%不动，省交易费
                    continue
                if diff > 0:
                    if can_buy_mat[t, j] and cash > 1000:
                        spend_val = min(diff, cash / (1.0 + buy_cost_rate))
                        pos_val[j] = cur + spend_val
                        cash -= spend_val * (1.0 + buy_cost_rate)
                        traded_value += spend_val
                else:
                    if can_sell_mat[t, j]:
                        sell_val = min(-diff, cur)
                        cash += sell_val * (1.0 - sell_cost_rate)
                        pos_val[j] = cur - sell_val
                        traded_value += sell_val

            turnover_daily[t] = traded_value / max(equity_open, 1.0)

        # 今开/昨收到今收盘的估值更新
        if t in exec_map:
            base_price = np.where(np.isfinite(b_open[t]) & (b_open[t] > 0), b_open[t], b_close[t - 1])
        else:
            base_price = b_close[t - 1]
        with np.errstate(invalid="ignore", divide="ignore"):
            intraday = np.where(np.isfinite(b_close[t] / base_price) & (b_close[t] > 0), b_close[t] / base_price, 1.0)
        pos_val = pos_val * intraday
        equity_series[t] = cash + pos_val.sum()
        holdings_cnt[t] = int((pos_val > 1).sum())

    sl = slice(warmup, T)
    out_dates = dates[sl]
    nav_df = pd.DataFrame(index=out_dates)
    nav_df["策略"] = equity_series[sl] / equity_series[sl][0]
    for k in ["000300.SH", "000905.SH", "000852.SH"]:
        v = bench_piv[k].reindex(out_dates).ffill()
        nav_df[k] = v / v.dropna().iloc[0]
    nav_vals = nav_df.dropna()
    nav_vals = nav_vals / nav_vals.iloc[0]

    daily_ret = nav_vals.pct_change().fillna(0.0)
    dd_df = nav_vals / nav_vals.cummax() - 1.0
    ex_300 = nav_vals["策略"] / nav_vals["000300.SH"]
    ex_500 = nav_vals["策略"] / nav_vals["000905.SH"]

    print("[5/6] 汇总绩效并绘图...", flush=True)
    metrics = {
        "区间": f"{nav_vals.index[0].strftime('%Y-%m-%d')} ~ {nav_vals.index[-1].strftime('%Y-%m-%d')}",
        "策略": perf_stats(nav_vals["策略"]),
        "沪深300": perf_stats(nav_vals["000300.SH"]),
        "中证500": perf_stats(nav_vals["000905.SH"]),
        "中证1000": perf_stats(nav_vals["000852.SH"]),
        "相对沪深300超额": perf_stats(ex_300 / ex_300.iloc[0]),
        "相对中证500超额": perf_stats(ex_500 / ex_500.iloc[0]),
        "年化单边换手率(约)": float(turnover_daily[warmup:].mean() * 242 / 2.0),
        "年均调仓次数": 242 / REBALANCE_DAYS,
        "RankIC均值": float(ic_df["rank_ic"].mean()),
        "RankICIR": float(ic_df["rank_ic"].mean() / ic_df["rank_ic"].std()),
        "RankIC为正比例": float((ic_df["rank_ic"] > 0).mean()),
        "最新持仓数量": int(holdings_cnt[-1]),
    }

    yearly = pd.DataFrame({
        "策略": nav_vals["策略"].resample("YE").last() / nav_vals["策略"].resample("YE").first().values - 1,
    })
    # 正确年度收益（用前一年末为基期）
    def yearly_ret(s):
        y = s.resample("YE").last()
        y0 = pd.concat([pd.Series([s.iloc[0]], index=[s.index[0]]), y]).shift(1).iloc[1:]
        y0.index = y.index
        return y / y0.values - 1
    yr_tbl = pd.DataFrame({
        "策略收益": yearly_ret(nav_vals["策略"]),
        "沪深300": yearly_ret(nav_vals["000300.SH"]),
        "中证500": yearly_ret(nav_vals["000905.SH"]),
        "中证1000": yearly_ret(nav_vals["000852.SH"]),
    })
    yr_tbl.index = yr_tbl.index.year
    yr_tbl["超额(vs沪深300)"] = (1 + yr_tbl["策略收益"]) / (1 + yr_tbl["沪深300"]) - 1
    metrics["分年度收益"] = yr_tbl.to_dict(orient="index")

    # 保存净值和最新持仓
    save_df = nav_vals.copy()
    save_df["策略回撤"] = dd_df["策略"]
    save_df["超额净值_沪深300"] = ex_300
    save_df["日换手率"] = turnover_daily[warmup:][-len(save_df):]
    save_df["持仓数"] = holdings_cnt[warmup:][-len(save_df):]
    save_df.to_csv(f"{OUT_DIR}/daily_nav.csv", encoding="utf-8-sig")

    last_valid_idx = T - 1
    held_last = np.where(pos_val > 1)[0]
    held_last = held_last[np.argsort(-pos_val[held_last])]
    h_rows = [{"代码": symbols[j], "名称": name_map.get(symbols[j], ""), "市值(元)": round(float(pos_val[j]), 0)} for j in held_last]
    pd.DataFrame(h_rows).to_csv(f"{OUT_DIR}/latest_holdings.csv", index=False, encoding="utf-8-sig")

    fig, axes = plt.subplots(3, 1, figsize=(13, 12), sharex=True, gridspec_kw={"height_ratios": [3, 2, 1.4]})
    ax = axes[0]
    ax.plot(nav_vals.index, nav_vals["策略"], color="#d93026", lw=1.8, label="多因子多头策略")
    ax.plot(nav_vals.index, nav_vals["000300.SH"], color="#555", lw=1.2, label="沪深300")
    ax.plot(nav_vals.index, nav_vals["000905.SH"], color="#3370ff", lw=1.2, label="中证500")
    ax.plot(nav_vals.index, nav_vals["000852.SH"], color="#8f63d2", lw=1.0, alpha=0.8, label="中证1000")
    ax.set_title(f"QuantDB 全量日线策略示例（{metrics['区间']}，Top{TOPK} 纯多头，含佣金/印花税/滑点）", fontsize=13)
    ax.set_ylabel("净值（首日=1）")
    ax.legend(loc="upper left")
    ax.grid(alpha=0.25)

    ax = axes[1]
    ax.plot(ex_300.index, ex_300 / ex_300.iloc[0], color="#d93026", lw=1.5, label="策略/沪深300 超额净值")
    ax.plot(ex_500.index, ex_500 / ex_500.iloc[0], color="#3370ff", lw=1.3, label="策略/中证500 超额净值")
    ax.axhline(1.0, color="#999", ls="--", lw=0.8)
    ax.set_ylabel("相对超额净值")
    ax.legend(loc="upper left")
    ax.grid(alpha=0.25)

    ax = axes[2]
    ax.fill_between(dd_df.index, dd_df["策略"].values * 100, 0, color="#d93026", alpha=0.35, label="策略回撤")
    ax.plot(dd_df.index, dd_df["000300.SH"].values * 100, color="#666", lw=0.8, label="沪深300回撤")
    ax.set_ylabel("回撤 (%)")
    ax.legend(loc="lower left")
    ax.grid(alpha=0.25)
    plt.tight_layout()
    fig.savefig(f"{OUT_DIR}/strategy_nav.png", dpi=140)
    plt.close(fig)

    with open(f"{OUT_DIR}/metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    print(json.dumps({k: v for k, v in metrics.items() if k != "分年度收益"}, ensure_ascii=False, indent=2), flush=True)
    print("分年度:\n", (yr_tbl * 100).round(2).to_string(), flush=True)
    print(f"[6/6] 完成，耗时 {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
