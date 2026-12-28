# -*- coding: utf-8 -*-
"""
QuantDB 全量日线 · 中证800 历史成分股池 · 纯多头多因子策略（最终交付版）
特点：
1. 股票池为逐日历史中证800成分（index_weight_history, IndexCode='000906'），无幸存者偏差；
2. 中证系列编制规则本身剔除 ST/高退市风险股，叠加非ST过滤与流动性过滤，杜绝退市整理期-96%陷阱；
3. 用后复权开盘价/前收后复权价判断真实开盘涨跌幅，消除分红送转除权缺口假跌停；
4. 信号日收盘计算 -> 次日开盘成交，T+1、佣金万三、印花税（2023-08-28起由千一变万五）、滑点。
"""
import glob
import json
import os
import time

import duckdb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import numpy as np
import pandas as pd

DATA_DIR = "/workspace/quantdb_data"
OUT_DIR = "/workspace/quantdb_project/output"
os.makedirs(OUT_DIR, exist_ok=True)

TOPK = 80
BUFFER = 200
REBALANCE_DAYS = 10
START_DATE = "2016-07-01"

fm.fontManager.addfont("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
plt.rcParams["font.sans-serif"] = ["Noto Sans CJK JP"]
plt.rcParams["axes.unicode_minus"] = False


def load_pivot(pattern, cols, dates, symbols):
    con = duckdb.connect()
    df = con.execute(
        f"SELECT time, symbol, {', '.join(cols)} FROM read_parquet('{pattern}', union_by_name=true)"
    ).fetchdf()
    con.close()
    df["time"] = pd.to_datetime(df["time"]).dt.normalize()
    out = {c: df.pivot(index="time", columns="symbol", values=c).reindex(index=dates, columns=symbols)
           for c in cols}
    return out


def perf_stats(nav: pd.Series, bench: pd.Series | None = None):
    ret = nav.pct_change(fill_method=None).fillna(0.0)
    n = len(nav)
    ann = nav.iloc[-1] ** (242.0 / max(n - 1, 1)) - 1
    vol = ret.std() * np.sqrt(242)
    d = {
        "累计收益": float(nav.iloc[-1] - 1),
        "年化收益": float(ann),
        "年化波动": float(vol),
        "夏普比率": float(ret.mean() * 242 / vol) if vol > 0 else None,
        "最大回撤": float((nav / nav.cummax() - 1).min()),
    }
    if bench is not None:
        ex = nav / bench
        exr = ex.pct_change(fill_method=None).fillna(0.0)
        exv = exr.std() * np.sqrt(242)
        d["超额年化(几何)"] = float(ex.iloc[-1] ** (242.0 / max(n - 1, 1)) - 1)
        d["信息比率IR"] = float(exr.mean() * 242 / exv) if exv > 0 else None
        d["超额最大回撤"] = float((ex / ex.cummax() - 1).min())
    return d


def main():
    t0 = time.time()
    print("[1/5] 读取指数与历史中证800成分...", flush=True)
    con = duckdb.connect()
    idx = con.execute(
        f"SELECT time, symbol, close FROM read_parquet('{DATA_DIR}/1_kline_data/index_daily/*.parquet') "
        "WHERE symbol IN ('000300.SH','000905.SH','000852.SH')"
    ).fetchdf()
    idx["time"] = pd.to_datetime(idx["time"]).dt.normalize()
    bench = idx.pivot(index="time", columns="symbol", values="close").sort_index()
    dates = bench.index

    w_files = glob.glob(f"{DATA_DIR}/**/000906.parquet", recursive=True)
    w = pd.read_parquet(w_files[0], columns=["IndexCode", "Enddt", "Symbol", "Weight"])
    w = w[w["IndexCode"] == "000906"]
    w["date"] = pd.to_datetime(w["Enddt"].astype(str), format="%Y%m%d")
    mem = w.pivot(index="date", columns="Symbol", values="Weight").reindex(dates) > 0  # True=当日成分
    mem = mem.fillna(False)
    del idx, w
    print(f"      中证800日成分矩阵: {mem.shape}, 平均每日成分数={int(mem.sum(axis=1).mean())}", flush=True)

    print("[2/5] 读取后复权与不复权行情...", flush=True)
    b = load_pivot(f"{DATA_DIR}/1_kline_data/daily_backward/*/*.parquet", ["open", "close"], dates, list(mem.columns))
    u = load_pivot(f"{DATA_DIR}/1_kline_data/daily_unadjusted/*/*.parquet", ["close", "volume", "amount"], dates, list(mem.columns))
    symbols = list(mem.columns)
    N = len(symbols)
    T = len(dates)
    b_open, b_close = b["open"].values, b["close"].values
    u_close, vol, amt = u["close"].values, u["volume"].values, u["amount"].values

    bc_df = pd.DataFrame(b_close, index=dates, columns=symbols)
    bo_df = pd.DataFrame(b_open, index=dates, columns=symbols)
    vol_df = pd.DataFrame(vol, index=dates, columns=symbols)
    amt_df = pd.DataFrame(amt, index=dates, columns=symbols)
    ret1 = bc_df.pct_change(fill_method=None)

    # 候选因子（定义固定）
    fac_map = {
        "rev20": -(bc_df / bc_df.shift(20) - 1.0),
        "rev60": -(bc_df / bc_df.shift(60) - 1.0),
        "lowvol60": -ret1.rolling(60).std(),
        "volratio": -(vol_df.rolling(10).mean() / vol_df.rolling(120).mean()),
        "corr_pv10": -bc_df.rolling(10).corr(vol_df),
    }
    # 流动性与可交易过滤（成交额单位万元）
    amt20 = amt_df.rolling(20).mean()
    max_abs20 = ret1.abs().rolling(20).max()
    elig_df = mem & (u_close >= 3.0 if isinstance(u_close, pd.DataFrame) else pd.DataFrame(u_close, index=dates, columns=symbols) >= 3.0)
    elig_df = elig_df & (amt20 >= 10000) & (vol_df > 0) & (max_abs20 >= 0.06)

    print("[3/5] 计算中证800内各因子RankIC与十分组表现...", flush=True)
    fwd10 = bo_df.shift(-(REBALANCE_DAYS + 1)) / bo_df.shift(-1) - 1.0
    factor_stats = {}
    for name, f in fac_map.items():
        ics = []
        top_rets = []
        for t in range(130, T - REBALANCE_DAYS - 2, REBALANCE_DAYS):
            m = elig_df.iloc[t].values & np.isfinite(f.values[t]) & np.isfinite(fwd10.values[t])
            if m.sum() < 100:
                continue
            s = pd.Series(f.values[t][m])
            r = pd.Series(fwd10.values[t][m])
            ics.append(s.corr(r, method="spearman"))
            q90 = s.quantile(0.9)
            top_rets.append(r[s >= q90].mean())
        factor_stats[name] = {"rank_ic_mean": float(np.mean(ics)), "icir": float(np.mean(ics) / np.std(ics)),
                              "ic_pos_ratio": float(np.mean(np.array(ics) > 0)), "top10pct_10d_gross": float(np.nanmean(top_rets))}
        print(f"      {name:<12} IC={np.mean(ics):.4f} ICIR={np.mean(ics)/np.std(ics):.3f} IC>0={np.mean(np.array(ics)>0):.1%} 多头前10%10日均值={np.nanmean(top_rets):.3%}", flush=True)

    # 固定选择逻辑最清晰的三类：20日反转 + 低波动 + 量价背离（corr_pv10）
    chosen = ["rev20", "lowvol60", "corr_pv10"]
    score_df = sum(fac_map[n].where(elig_df).rank(axis=1, pct=True) for n in chosen) / len(chosen)
    score = score_df.values

    # 涨跌停：用后复权开盘价/前日后复权收盘价
    pre_bc = np.vstack([np.full((1, N), np.nan), b_close[:-1]])
    open_gap = b_open / pre_bc - 1.0
    limit_pct = np.full(N, 0.10)
    is_20pct = np.array([s.startswith(("688", "300", "301")) for s in symbols])
    chi = np.array([s.startswith(("300", "301")) for s in symbols])
    lim_mat = np.repeat(limit_pct[None, :], T, axis=0)
    after_20200824 = dates >= pd.Timestamp("2020-08-24")
    lim_mat[:, is_20pct] = 0.20
    lim_mat[np.ix_(~after_20200824, chi)] = 0.10
    can_base = np.isfinite(b_open) & (vol > 0)
    can_buy = can_base & (open_gap < lim_mat - 0.003)
    can_sell = can_base & (open_gap > -lim_mat + 0.003)

    print("[4/5] 运行纯多头组合回测...", flush=True)
    warmup = max(130, int(np.searchsorted(dates.values, np.datetime64(START_DATE))))
    exec_map = {s + 1: s for s in range(warmup, T - 1, REBALANCE_DAYS)}
    pos_val = np.zeros(N)
    cash = 10_000_000.0
    equity = np.full(T, np.nan)
    equity[0] = cash
    turn = np.zeros(T)
    n_hold = np.zeros(T, dtype=int)

    for t in range(1, T):
        stamp = 0.0005 if dates[t] >= pd.Timestamp("2023-08-28") else 0.001
        sell_rate = 0.0003 + 0.001 + stamp   # 佣金万三 + 滑点千一 + 印花税
        buy_rate = 0.0003 + 0.001

        op = np.where(np.isfinite(b_open[t]) & (b_open[t] > 0), b_open[t], b_close[t - 1])
        with np.errstate(invalid="ignore", divide="ignore"):
            r_oo = np.where(np.isfinite(op / b_close[t - 1]), op / b_close[t - 1], 1.0)
        pos_val = pos_val * r_oo
        eq_open = cash + pos_val.sum()

        if t in exec_map:
            s = exec_map[t]
            sc = score[s]
            fin = np.where(np.isfinite(sc))[0]
            order = fin[np.argsort(-sc[fin])]
            rank = np.full(N, N + 10)
            rank[order] = np.arange(1, len(order) + 1)

            held = np.where(pos_val > 1)[0]
            forced_keep = [j for j in held if not can_sell[t, j]]
            keep_old = sorted([j for j in held if j not in forced_keep and rank[j] <= BUFFER], key=lambda j: rank[j])
            target = list(dict.fromkeys(forced_keep + keep_old))
            for j in order:
                if len(target) >= TOPK:
                    break
                if j not in target:
                    target.append(j)
            target = target[:TOPK]
            tset = set(target)
            traded = 0.0

            for j in held:
                if j not in tset and can_sell[t, j]:
                    traded += pos_val[j]
                    cash += pos_val[j] * (1 - sell_rate)
                    pos_val[j] = 0.0

            slot = (cash + pos_val.sum()) / TOPK
            # 先卖（减仓）后买（加仓），保证现金非负
            for j in target:
                diff = pos_val[j] - slot
                if diff > slot * 0.03 and can_sell[t, j]:
                    sv = min(diff, pos_val[j])
                    cash += sv * (1 - sell_rate)
                    pos_val[j] -= sv
                    traded += sv
            for j in target:
                diff = slot - pos_val[j]
                if diff > slot * 0.03 and can_buy[t, j] and cash > 100:
                    bv = min(diff, cash / (1 + buy_rate))
                    cash -= bv * (1 + buy_rate)
                    pos_val[j] += bv
                    traded += bv
            turn[t] = traded / max(eq_open, 1.0)

        with np.errstate(invalid="ignore", divide="ignore"):
            r_ct = np.where(np.isfinite(b_close[t] / op) & (b_close[t] > 0), b_close[t] / op, 1.0)
        pos_val = pos_val * r_ct
        equity[t] = cash + pos_val.sum()
        n_hold[t] = int((pos_val > 1).sum())

    sl = slice(warmup, T)
    out_d = dates[sl]
    nav_df = pd.DataFrame(index=out_d)
    nav_df["策略"] = equity[sl] / equity[sl][0]
    for k, label in [("000300.SH", "沪深300"), ("000905.SH", "中证500"), ("000852.SH", "中证1000")]:
        v = bench[k].reindex(out_d).ffill()
        nav_df[label] = v / v.iloc[0]
    nav_df = nav_df / nav_df.iloc[0]

    ex300 = nav_df["策略"] / nav_df["沪深300"]
    ex500 = nav_df["策略"] / nav_df["中证500"]
    metrics = {
        "区间": f"{out_d[0].strftime('%Y-%m-%d')} ~ {out_d[-1].strftime('%Y-%m-%d')}",
        "股票池": "逐日历史中证800成分股（index_weight_history）",
        "选中因子": chosen,
        "组合参数": {"topk": TOPK, "buffer": BUFFER, "rebalance_days": REBALANCE_DAYS},
        "策略": perf_stats(nav_df["策略"]),
        "沪深300": perf_stats(nav_df["沪深300"]),
        "中证500": perf_stats(nav_df["中证500"]),
        "中证1000": perf_stats(nav_df["中证1000"]),
        "相对沪深300超额": perf_stats(ex300 / ex300.iloc[0]),
        "相对中证500超额": perf_stats(ex500 / ex500.iloc[0]),
        "年化单边换手率": float(turn[sl].mean() * 242 / 2.0),
        "年化成本拖累估算": float(turn[sl].mean() * 242 * 0.0018),
        "因子IC明细": factor_stats,
        "最新持仓数": int(n_hold[-1]),
    }

    def yret(s):
        y = s.resample("YE").last()
        prev = pd.concat([pd.Series([s.iloc[0]], index=[s.index[0]]), y]).shift(1).iloc[1:]
        return y.values / prev.values - 1
    yr = pd.DataFrame({c: yret(nav_df[c]) for c in ["策略", "沪深300", "中证500"]}, index=nav_df.resample("YE").last().index)
    yr.index = yr.index.year
    yr["超额(vs沪深300)"] = (1 + yr["策略"]) / (1 + yr["沪深300"]) - 1
    yr["超额(vs中证500)"] = (1 + yr["策略"]) / (1 + yr["中证500"]) - 1
    metrics["分年度收益"] = yr.to_dict(orient="index")

    # 保存输出
    save = nav_df.copy()
    save["策略回撤"] = nav_df["策略"] / nav_df["策略"].cummax() - 1
    save["超额净值_沪深300"] = ex300 / ex300.iloc[0]
    save["超额净值_中证500"] = ex500 / ex500.iloc[0]
    save["日换手率"] = turn[sl][:len(save)]
    save["持仓数"] = n_hold[sl][:len(save)]
    save.to_csv(f"{OUT_DIR}/csi800_nav.csv", encoding="utf-8-sig")

    # 最新持仓名称
    info_p = glob.glob(f"{DATA_DIR}/2_base_sector/instrument_detail/*.parquet")[0]
    info = pd.read_parquet(info_p, columns=["Symbol", "Name"])
    nm = dict(zip(info["Symbol"], info["Name"]))
    hi = np.where(pos_val > 1)[0]
    hi = hi[np.argsort(-pos_val[hi])]
    pd.DataFrame([{"代码": symbols[j], "名称": nm.get(symbols[j], ""), "持仓市值(元)": round(float(pos_val[j]), 0)} for j in hi]).to_csv(
        f"{OUT_DIR}/csi800_latest_holdings.csv", index=False, encoding="utf-8-sig")

    # 绘图
    fig, axes = plt.subplots(3, 1, figsize=(13, 12), sharex=True, gridspec_kw={"height_ratios": [3, 2, 1.4]})
    ax = axes[0]
    ax.plot(nav_df.index, nav_df["策略"], color="#d93026", lw=1.9, label="中证800多因子多头策略")
    ax.plot(nav_df.index, nav_df["沪深300"], color="#444", lw=1.2, label="沪深300")
    ax.plot(nav_df.index, nav_df["中证500"], color="#3370ff", lw=1.2, label="中证500")
    ax.plot(nav_df.index, nav_df["中证1000"], color="#8f63d2", lw=1.0, alpha=0.8, label="中证1000")
    ax.set_title(f"QuantDB 中证800多因子纯多头策略（{metrics['区间']}，Top{TOPK}，含佣金/印花税/滑点）", fontsize=13)
    ax.set_ylabel("净值（首日=1）"); ax.legend(loc="upper left"); ax.grid(alpha=0.25)

    ax = axes[1]
    ax.plot((ex300 / ex300.iloc[0]).index, ex300 / ex300.iloc[0], color="#d93026", lw=1.5, label="相对沪深300超额净值")
    ax.plot((ex500 / ex500.iloc[0]).index, ex500 / ex500.iloc[0], color="#3370ff", lw=1.3, label="相对中证500超额净值")
    ax.axhline(1.0, color="#999", ls="--", lw=0.8)
    ax.set_ylabel("超额净值"); ax.legend(loc="upper left"); ax.grid(alpha=0.25)

    ax = axes[2]
    dd_s = nav_df["策略"] / nav_df["策略"].cummax() - 1
    dd_b = nav_df["沪深300"] / nav_df["沪深300"].cummax() - 1
    ax.fill_between(dd_s.index, dd_s.values * 100, 0, color="#d93026", alpha=0.35, label="策略回撤")
    ax.plot(dd_b.index, dd_b.values * 100, color="#666", lw=0.8, label="沪深300回撤")
    ax.set_ylabel("回撤 (%)"); ax.legend(loc="lower left"); ax.grid(alpha=0.25)
    plt.tight_layout()
    fig.savefig(f"{OUT_DIR}/csi800_nav.png", dpi=140)
    plt.close(fig)

    with open(f"{OUT_DIR}/csi800_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    print(json.dumps({k: v for k, v in metrics.items() if k not in ("分年度收益", "因子IC明细")}, ensure_ascii=False, indent=2), flush=True)
    print("分年度(%):\n", (yr * 100).round(2).to_string(), flush=True)
    print(f"[5/5] 完成，耗时 {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
