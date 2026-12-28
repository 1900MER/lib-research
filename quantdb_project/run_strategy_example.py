# -*- coding: utf-8 -*-
"""
QuantDB 真实数据 · 完整策略示例（最终可复现脚本）
策略：中证800 历史成分股池内 · 市值中性化三因子纯多头增强
  1. 股票池：index_weight_history 中 IndexCode='000906' 的逐日历史成分（无幸存者偏差，指数编制已剔除ST/高退市风险股）
  2. 因子（全部截面去极值+zscore，并对 ln(总市值) 做横截面 OLS 中性化取残差）：
     - rev20     : 20日反转  = -(close_t / close_{t-20} - 1)
     - corr_pv10 : 量价背离  = -corr(close, amount, 10)
     - volratio  : 低异常放量 = -(mean(amount,10) / mean(amount,120))
  3. 组合：月度调仓（每20个交易日），Top100 等权，200名缓冲区降换手；信号日 t 收盘算 -> t+1 开盘成交
  4. 风控与交易规则：T+1、涨停不能买、跌停/停牌不能卖（用复权开盘缺口判定，消除分红除权假跌停）、
     佣金万三、印花税（2023-08-28 前千一、之后万五）、单边滑点千一
运行：source /root/.config/quantdb/env.sh（仅下载需要）；运行本脚本无需联网
  /workspace/qlib_env/bin/python /workspace/quantdb_project/run_strategy_example.py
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

TOPK = 100
BUFFER = 250
REBALANCE_DAYS = 20
FACTORS = ["rev20", "corr_pv10", "volratio"]

fm.fontManager.addfont("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
plt.rcParams["font.sans-serif"] = ["Noto Sans CJK JP"]
plt.rcParams["axes.unicode_minus"] = False


def load_pivot(pattern, cols, dates, symbols):
    con = duckdb.connect()
    df = con.execute(f"SELECT time, symbol, {', '.join(cols)} FROM read_parquet('{pattern}', union_by_name=true)").fetchdf()
    con.close()
    df["time"] = pd.to_datetime(df["time"]).dt.normalize()
    return {c: df.pivot(index="time", columns="symbol", values=c).reindex(index=dates, columns=symbols) for c in cols}


def cs_z(df):
    lo, hi = df.quantile(0.02, axis=1), df.quantile(0.98, axis=1)
    x = df.clip(lo, hi, axis=0)
    return x.sub(x.mean(axis=1), axis=0).div(x.std(axis=1), axis=0)


def cs_neutral_size(z_df, lnmv_df):
    """逐日横截面 OLS：y = alpha + beta*ln(市值) + resid，返回标准化残差。"""
    xv, zv = lnmv_df.values, z_df.values
    m = np.isfinite(xv) & np.isfinite(zv)
    cnt = np.maximum(m.sum(axis=1).astype(float), 1.0)
    xm = np.where(m, xv, 0.0).sum(axis=1) / cnt
    zm = np.where(m, zv, 0.0).sum(axis=1) / cnt
    xc = np.where(m, xv - xm[:, None], 0.0)
    zc = np.where(m, zv - zm[:, None], 0.0)
    beta = (xc * zc).sum(axis=1) / np.maximum((xc * xc).sum(axis=1), 1e-12)
    res = zc - beta[:, None] * xc
    res[~m] = np.nan
    return cs_z(pd.DataFrame(res, index=z_df.index, columns=z_df.columns))


def perf_stats(nav: pd.Series, bench: pd.Series | None = None):
    r = nav.pct_change(fill_method=None).dropna()
    n = len(nav)
    ann = nav.iloc[-1] ** (242.0 / (n - 1)) - 1
    vol = r.std() * np.sqrt(242)
    d = {
        "累计收益": float(nav.iloc[-1] - 1), "年化收益": float(ann), "年化波动": float(vol),
        "夏普比率": float(r.mean() * 242 / vol) if vol > 0 else None,
        "最大回撤": float((nav / nav.cummax() - 1).min()),
    }
    if bench is not None:
        ex = nav / bench
        exr = ex.pct_change(fill_method=None).fillna(0.0)
        exv = exr.std() * np.sqrt(242)
        d["超额年化(几何)"] = float(ex.iloc[-1] ** (242.0 / (n - 1)) - 1)
        d["信息比率IR"] = float(exr.mean() * 242 / exv) if exv > 0 else None
        d["超额最大回撤"] = float((ex / ex.cummax() - 1).min())
    return d


def main():
    t0 = time.time()
    print("[1/5] 加载历史指数、成分与行情...", flush=True)
    con = duckdb.connect()
    idx = con.execute(
        f"SELECT time, symbol, close FROM read_parquet('{DATA_DIR}/1_kline_data/index_daily/*.parquet') "
        "WHERE symbol IN ('000300.SH','000905.SH','000852.SH')").fetchdf()
    idx["time"] = pd.to_datetime(idx["time"]).dt.normalize()
    bench = idx.pivot(index="time", columns="symbol", values="close").sort_index()
    dates = bench.index
    del idx

    w_path = [p for p in glob.glob(f"{DATA_DIR}/**/000906.parquet", recursive=True)
              if "index_weight_history" in p][0]
    w = pd.read_parquet(w_path, columns=["IndexCode", "Enddt", "Symbol", "Weight"])
    w = w[w["IndexCode"] == "000906"]
    w["date"] = pd.to_datetime(w["Enddt"].astype(str), format="%Y%m%d")
    mem = w.pivot(index="date", columns="Symbol", values="Weight").reindex(index=dates, columns=None) > 0
    mem = mem.fillna(False)
    # 仅沪深A股代码
    symbols = [s for s in mem.columns if s.startswith(("600", "601", "603", "605", "688", "000", "001", "002", "003", "300", "301"))]
    mem = mem[symbols]
    T, N = len(dates), len(symbols)

    b = load_pivot(f"{DATA_DIR}/1_kline_data/daily_backward/*/*.parquet", ["open", "close"], dates, symbols)
    u = load_pivot(f"{DATA_DIR}/1_kline_data/daily_unadjusted/*/*.parquet", ["close", "volume", "amount"], dates, symbols)
    v = load_pivot(f"{DATA_DIR}/5_technical_derived/valuation/*/*.parquet", ["total_mv"], dates, symbols)

    bo_df, bc_df = b["open"], b["close"]
    vol_df, amt_df = u["volume"], u["amount"]
    lnmv_df = np.log(v["total_mv"].where(v["total_mv"] > 0))
    ret1 = bc_df.pct_change(fill_method=None)

    # 可投资股票池过滤：中证800成分 + 非低价 + 近20日均成交额>=5000万元 + 剔除疑似ST(20日最大单日涨跌<6%)
    elig = (mem & (u["close"] >= 3.0) & (amt_df.rolling(20).mean() >= 5000)
            & (vol_df > 0) & (ret1.abs().rolling(20).max() >= 0.06))

    print("[2/5] 计算因子与市值中性化...", flush=True)
    raw_facs = {
        "rev20": -(bc_df / bc_df.shift(20) - 1.0),
        "corr_pv10": -bc_df.rolling(10).corr(amt_df),
        "volratio": -(amt_df.rolling(10).mean() / amt_df.rolling(120).mean()),
    }
    z_facs = {k: cs_neutral_size(cs_z(f.where(elig)), lnmv_df) for k, f in raw_facs.items()}
    score_df = sum(z_facs[k] for k in FACTORS) / len(FACTORS)
    score_df = score_df.where(elig)
    score = score_df.values

    # 因子中性化后与ln市值的截面相关性验证（应≈0）
    corr_before = float(np.nanmean([raw_facs["rev20"].iloc[t].corr(lnmv_df.iloc[t]) for t in range(200, T, 50) if elig.iloc[t].any()]))
    corr_after = float(np.nanmean([z_facs["rev20"].iloc[t].corr(lnmv_df.iloc[t]) for t in range(200, T, 50) if elig.iloc[t].any()]))

    # IC 评估（与持有20日对齐：t+1开盘 -> t+21开盘）
    fwd20 = (bo_df.shift(-(REBALANCE_DAYS + 1)) / bo_df.shift(-1) - 1.0).values
    ics = []
    top_rets = []
    for t in range(200, T - REBALANCE_DAYS - 2, REBALANCE_DAYS):
        m = np.isfinite(score[t]) & np.isfinite(fwd20[t])
        if m.sum() < 100:
            continue
        s = pd.Series(score[t, m]); r = pd.Series(fwd20[t, m])
        ics.append(s.corr(r, method="spearman"))
        top_rets.append(r[s >= s.quantile(0.9)].mean())

    # 涨跌停判定（复权开盘缺口，避免分红除息假跌停）
    b_open, b_close, vol_v = bo_df.values, bc_df.values, vol_df.values
    pre_bc = np.vstack([np.full((1, N), np.nan), b_close[:-1]])
    open_gap = b_open / pre_bc - 1.0
    lim = np.where(np.array([s.startswith(("688", "300", "301")) for s in symbols]), 0.20, 0.10)[None, :]
    lim_mat = np.repeat(lim, T, axis=0)
    chi = np.array([s.startswith(("300", "301")) for s in symbols])
    after_20200824 = dates >= pd.Timestamp("2020-08-24")
    lim_mat[np.ix_(~after_20200824, chi)] = 0.10
    can_base = np.isfinite(b_open) & (vol_v > 0)
    can_buy = can_base & (open_gap < lim_mat - 0.003)
    can_sell = can_base & (open_gap > -lim_mat + 0.003)

    print("[3/5] 执行纯多头回测（满仓版 + MA200风控版）...", flush=True)
    warmup = 150
    exec_map = {s + 1: s for s in range(warmup, T - 1, REBALANCE_DAYS)}
    csi300_ma200 = bench["000300.SH"].rolling(200).mean()
    bull_arr = (bench["000300.SH"] > csi300_ma200).values

    def simulate(timing_overlay=False):
        pos_val = np.zeros(N)
        cash = 10_000_000.0
        equity = np.full(T, np.nan); equity[0] = cash
        turn = np.zeros(T); n_hold = np.zeros(T, dtype=int)
        total_cost_paid = 0.0
        for t in range(1, T):
            stamp = 0.0005 if dates[t] >= pd.Timestamp("2023-08-28") else 0.001
            sell_rate = 0.0003 + 0.001 + stamp
            buy_rate = 0.0003 + 0.001

            op = np.where(np.isfinite(b_open[t]) & (b_open[t] > 0), b_open[t], b_close[t - 1])
            with np.errstate(invalid="ignore", divide="ignore"):
                r_oo = np.where(np.isfinite(op / b_close[t - 1]), op / b_close[t - 1], 1.0)
            pos_val = pos_val * r_oo
            eq_open = cash + pos_val.sum()

            if t in exec_map:
                sig_t = exec_map[t]
                sc = score[sig_t]
                fin = np.where(np.isfinite(sc))[0]
                order = fin[np.argsort(-sc[fin])]
                rank = np.full(N, N + 10)
                rank[order] = np.arange(1, len(order) + 1)

                target_expo = 1.0 if (not timing_overlay or bull_arr[sig_t]) else 0.30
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
                        fee = pos_val[j] * sell_rate
                        total_cost_paid += fee
                        cash += pos_val[j] - fee
                        pos_val[j] = 0.0

                slot = (cash + pos_val.sum()) * target_expo / TOPK
                for j in target:
                    diff = pos_val[j] - slot
                    if diff > max(slot * 0.05, (cash + pos_val.sum()) * 0.002) and can_sell[t, j]:
                        cash += diff * (1 - sell_rate)
                        pos_val[j] -= diff
                        total_cost_paid += diff * sell_rate
                        traded += diff
                for j in target:
                    diff = slot - pos_val[j]
                    if diff > slot * 0.05 and can_buy[t, j] and cash > 100:
                        bv = min(diff, cash / (1 + buy_rate))
                        fee = bv * buy_rate
                        total_cost_paid += fee
                        cash -= bv + fee
                        pos_val[j] += bv
                        traded += bv
                turn[t] = traded / max(eq_open, 1.0)

            cl = np.where(np.isfinite(b_close[t]) & (b_close[t] > 0), b_close[t], op)
            with np.errstate(invalid="ignore", divide="ignore"):
                r_ct = np.where(np.isfinite(cl / op), cl / op, 1.0)
            pos_val = pos_val * r_ct
            equity[t] = cash + pos_val.sum()
            n_hold[t] = int((pos_val > 1).sum())
        return equity, turn, n_hold, total_cost_paid, pos_val

    eq_full, turn_full, hold_full, cost_full, pos_full = simulate(False)
    eq_time, turn_time, hold_time, cost_time, _ = simulate(True)

    sl = slice(warmup, T)
    out_d = dates[sl]
    nav = pd.DataFrame(index=out_d)
    nav["策略(纯选股满仓)"] = eq_full[sl] / eq_full[sl][0]
    nav["策略(加MA200风控)"] = eq_time[sl] / eq_time[sl][0]
    for k, label in [("000300.SH", "沪深300"), ("000905.SH", "中证500"), ("000852.SH", "中证1000")]:
        ser = bench[k].reindex(out_d).ffill()
        nav[label] = ser / ser.iloc[0]
    nav = nav / nav.iloc[0]

    ex300 = nav["策略(纯选股满仓)"] / nav["沪深300"]
    ex500 = nav["策略(纯选股满仓)"] / nav["中证500"]

    def common_pack(col, turn, cost):
        return {
            "自身": perf_stats(nav[col]),
            "相对沪深300超额": perf_stats(nav[col] / nav["沪深300"] / (nav[col].iloc[0] / nav["沪深300"].iloc[0])),
            "相对中证500超额": perf_stats(nav[col] / nav["中证500"] / (nav[col].iloc[0] / nav["中证500"].iloc[0])),
            "年化单边换手率": float(turn[sl].mean() * 242 / 2.0),
            "累计交易成本(元)": float(cost),
            "年均成本占初始本金": float(cost / len(out_d) * 242 / 10_000_000),
        }

    metrics = {
        "区间": f"{out_d[0].strftime('%Y-%m-%d')} ~ {out_d[-1].strftime('%Y-%m-%d')}",
        "股票池": "逐日历史中证800成分股（剔除低价/低流动性/疑似ST）",
        "因子与预处理": "20日反转 + 量价背离(10日) + 低异常放量(10/120日)，等权合成；均做2%去极值、zscore与总市值OLS中性化",
        "组合参数": {"topk": TOPK, "buffer": BUFFER, "rebalance_days": REBALANCE_DAYS, "初始资金": 10_000_000,
                   "MA200风控规则": "信号日沪深300收盘价高于MA200则100%仓位，跌破则降至30%仓位，其余留现金"},
        "纯选股满仓版": common_pack("策略(纯选股满仓)", turn_full, cost_full),
        "加MA200风控版": common_pack("策略(加MA200风控)", turn_time, cost_time),
        "沪深300": perf_stats(nav["沪深300"]),
        "中证500": perf_stats(nav["中证500"]),
        "中证1000": perf_stats(nav["中证1000"]),
        "信号统计": {
            "20日持有期RankIC均值": float(np.mean(ics)),
            "RankICIR": float(np.mean(ics) / np.std(ics)),
            "RankIC为正比例": float(np.mean(np.array(ics) > 0)),
            "前10%组合20日毛收益均值": float(np.mean(top_rets)),
            "市值中性化验证_与ln市值截面相关": {"rev20中性化前": corr_before, "rev20中性化后": corr_after},
        },
    }

    def yret(s):
        y = s.resample("YE").last()
        prev = pd.concat([pd.Series([s.iloc[0]], index=[s.index[0]]), y]).shift(1).iloc[1:]
        return y.values / prev.values - 1
    cols = ["策略(纯选股满仓)", "策略(加MA200风控)", "沪深300", "中证500"]
    yr = pd.DataFrame({c: yret(nav[c]) for c in cols}, index=nav.resample("YE").last().index)
    yr.index = yr.index.year
    yr["满仓超额(vs沪深300)"] = (1 + yr["策略(纯选股满仓)"]) / (1 + yr["沪深300"]) - 1
    yr["满仓超额(vs中证500)"] = (1 + yr["策略(纯选股满仓)"]) / (1 + yr["中证500"]) - 1
    metrics["分年度收益"] = yr.to_dict(orient="index")

    save = nav.copy()
    save["满仓回撤"] = nav["策略(纯选股满仓)"] / nav["策略(纯选股满仓)"].cummax() - 1
    save["风控回撤"] = nav["策略(加MA200风控)"] / nav["策略(加MA200风控)"].cummax() - 1
    save["超额净值_沪深300"] = ex300 / ex300.iloc[0]
    save["超额净值_中证500"] = ex500 / ex500.iloc[0]
    save.to_csv(f"{OUT_DIR}/strategy_nav.csv", encoding="utf-8-sig")

    # 最新持仓明细（满仓版）
    info_p = glob.glob(f"{DATA_DIR}/2_base_sector/instrument_detail/*.parquet")[0]
    info = pd.read_parquet(info_p, columns=["Symbol", "Name"])
    nm = dict(zip(info["Symbol"], info["Name"]))
    hi = np.where(pos_full > 1)[0]
    hi = hi[np.argsort(-pos_full[hi])]
    h_df = pd.DataFrame([{"代码": symbols[j], "名称": nm.get(symbols[j], ""), "持仓市值(元)": round(float(pos_full[j]), 0)} for j in hi])
    h_df.to_csv(f"{OUT_DIR}/latest_holdings.csv", index=False, encoding="utf-8-sig")

    print("[4/5] 绘图并保存指标...", flush=True)
    fig, axes = plt.subplots(3, 1, figsize=(13, 12), sharex=True, gridspec_kw={"height_ratios": [3, 2, 1.4]})
    ax = axes[0]
    ax.plot(nav.index, nav["策略(纯选股满仓)"], color="#d93026", lw=1.9, label="纯选股满仓版")
    ax.plot(nav.index, nav["策略(加MA200风控)"], color="#ff7a45", lw=1.6, ls="-", label="加MA200风控版")
    ax.plot(nav.index, nav["沪深300"], color="#444", lw=1.2, label="沪深300")
    ax.plot(nav.index, nav["中证500"], color="#3370ff", lw=1.2, label="中证500")
    ax.set_title(f"QuantDB 策略示例：中证800市值中性化多因子纯多头（{metrics['区间']}，含交易成本）", fontsize=13)
    ax.set_ylabel("净值（首日=1）"); ax.legend(loc="upper left"); ax.grid(alpha=0.25)

    ax = axes[1]
    ax.plot(ex300.index, ex300 / ex300.iloc[0], color="#d93026", lw=1.6, label="满仓版相对沪深300超额净值")
    ax.plot(ex500.index, ex500 / ex500.iloc[0], color="#3370ff", lw=1.4, label="满仓版相对中证500超额净值")
    ax.axhline(1.0, color="#999", ls="--", lw=0.8)
    ax.set_ylabel("超额净值"); ax.legend(loc="upper left"); ax.grid(alpha=0.25)

    ax = axes[2]
    dd_s = nav["策略(纯选股满仓)"] / nav["策略(纯选股满仓)"].cummax() - 1
    dd_t = nav["策略(加MA200风控)"] / nav["策略(加MA200风控)"].cummax() - 1
    ax.plot(dd_s.index, dd_s.values * 100, color="#d93026", lw=1.2, label="满仓版回撤")
    ax.fill_between(dd_t.index, dd_t.values * 100, 0, color="#ff7a45", alpha=0.25, label="风控版回撤")
    ax.set_ylabel("回撤 (%)"); ax.legend(loc="lower left"); ax.grid(alpha=0.25)
    plt.tight_layout()
    fig.savefig(f"{OUT_DIR}/strategy_nav.png", dpi=140)
    plt.close(fig)

    with open(f"{OUT_DIR}/strategy_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    print(json.dumps({k: v for k, v in metrics.items() if k not in ("分年度收益",)}, ensure_ascii=False, indent=2), flush=True)
    print("分年度(%):\n", (yr * 100).round(2).to_string(), flush=True)
    print(f"[5/5] 完成，耗时 {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
