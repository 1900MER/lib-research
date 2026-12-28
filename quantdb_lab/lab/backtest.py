# -*- coding: utf-8 -*-
"""纯多头回测引擎（固定不变）：TopK + 缓冲区、次日开盘成交、T+1、涨跌停/停牌限制、交易成本、可选 MA200 仓位控制。"""
import numpy as np
import pandas as pd

BENCH_LABELS = {"000300.SH": "沪深300", "000905.SH": "中证500", "000852.SH": "中证1000"}


def perf_stats(nav: pd.Series, bench: pd.Series | None = None):
    nav = nav.dropna()
    if len(nav) < 2:
        return {}
    r = nav.pct_change(fill_method=None).dropna()
    n = len(nav)
    ann = float(nav.iloc[-1] ** (242.0 / max(n - 1, 1)) - 1.0)
    vol = float(r.std() * np.sqrt(242))
    d = {
        "累计收益": float(nav.iloc[-1] - 1),
        "年化收益": ann,
        "年化波动": vol,
        "夏普比率": float(r.mean() * 242 / vol) if vol > 1e-12 else 0.0,
        "最大回撤": float((nav / nav.cummax() - 1).min()),
    }
    if bench is not None:
        ex = nav / bench
        exr = ex.pct_change(fill_method=None).fillna(0.0)
        exv = float(exr.std() * np.sqrt(242))
        d["超额年化"] = float(ex.iloc[-1] ** (242.0 / max(n - 1, 1)) - 1.0)
        d["信息比率IR"] = float(exr.mean() * 242 / exv) if exv > 1e-12 else 0.0
        d["超额最大回撤"] = float((ex / ex.cummax() - 1).min())
    return d


def yearly_returns(nav: pd.Series):
    y = nav.resample("YE").last()
    prev = pd.concat([pd.Series([nav.iloc[0]], index=[nav.index[0]]), y]).shift(1).iloc[1:]
    out = pd.Series(y.values / prev.values - 1.0, index=[d.year for d in y.index])
    return out


def run_backtest(store, score, cfg, bench_col="000300.SH", start_idx=None):
    """score: (T, N) 因子/模型打分矩阵（已按股票池遮罩），NaN 表示不可选。start_idx 指定净值起算行（默认 warmup）。"""
    dates, symbols = store.dates, store.symbols
    N = len(symbols)
    T = len(dates)
    bo, bc = store.adj_open, store.adj_close
    bvals = store.bench[bench_col].reindex(dates).ffill()
    ma = bvals.rolling(cfg.get("ma_window", 200), min_periods=cfg.get("ma_window", 200) // 2).mean()
    bull = (bvals > ma).values

    topk = int(cfg.get("topk", 100))
    buffer = int(cfg.get("buffer", 250))
    reb = int(cfg.get("rebalance_days", 20))
    warmup = int(cfg.get("warmup", 160))
    init_cash = float(cfg.get("init_cash", 10_000_000.0))
    comm = float(cfg.get("commission", 0.0003))
    slip = float(cfg.get("slippage", 0.001))
    timing = bool(cfg.get("ma200_timing", False))
    bear_expo = float(cfg.get("bear_exposure", 0.30))

    start_i = warmup if start_idx is None else int(start_idx)
    exec_map = {s + 1: s for s in range(start_i, T - 1, reb)}
    score = np.where(np.isfinite(score), score, -np.inf)

    pos_val = np.zeros(N, dtype=np.float64)
    cash = init_cash
    equity = np.full(T, np.nan)
    equity[max(start_i - 1, 0)] = cash
    turn = np.zeros(T)
    n_hold = np.zeros(T, dtype=int)
    cost_sum = 0.0
    last_hold = np.zeros(N, dtype=bool)
    weight_band = float(cfg.get("weight_band", 0.05))  # 持仓偏离目标等权超过该比例才微调（0.05=偏离5%）
    turn_sell_full = np.zeros(T)   # 换股（清仓卖出）对单边换手的贡献
    turn_trim = np.zeros(T)        # 持仓超配减仓（权重再平衡）对单边换手的贡献

    for t in range(max(1, start_i), T):
        stamp = 0.0005 if dates[t] >= pd.Timestamp("2023-08-28") else 0.001
        sell_rate = comm + slip + stamp
        buy_rate = comm + slip

        prev_cl = bc[t - 1]
        op = np.where(np.isfinite(bo[t]) & (bo[t] > 0), bo[t], prev_cl)
        with np.errstate(invalid="ignore", divide="ignore"):
            r_oo = np.where(np.isfinite(op / prev_cl) & (op > 0) & (prev_cl > 0), op / prev_cl, 1.0)
        pos_val *= r_oo
        eq_open = cash + pos_val.sum()

        if t in exec_map:
            sig_t = exec_map[t]
            sc = score[sig_t]
            fin = np.where(np.isfinite(sc) & (sc > -np.inf))[0]
            order = fin[np.argsort(-sc[fin], kind="mergesort")]
            rank = np.full(N, N + 10)
            rank[order] = np.arange(1, len(order) + 1)

            target_expo = 1.0 if (not timing or bull[sig_t]) else bear_expo
            held = np.where(pos_val > 1)[0]
            held_set = set(held.tolist())
            can_sell = store.can_sell[t]
            can_buy = store.can_buy[t]

            forced_keep = [j for j in held if not can_sell[j]]
            keep_old = sorted([j for j in held if j in held_set and j not in forced_keep and rank[j] <= buffer],
                              key=lambda j: rank[j])
            target = list(dict.fromkeys(forced_keep + keep_old))
            for j in order:
                if len(target) >= topk:
                    break
                if j not in target:
                    target.append(j)
            target = target[:topk]
            tset = set(target)
            traded = 0.0

            # 先卖后买
            sold_full = 0.0
            for j in held:
                if j not in tset and can_sell[j]:
                    v = pos_val[j]
                    fee = v * sell_rate
                    cost_sum += fee
                    cash += v - fee
                    pos_val[j] = 0.0
                    traded += v
                    sold_full += v

            eq_now = cash + pos_val.sum()
            slot = eq_now * target_expo / topk
            # 超配减仓（阈值内不动，控制换手）
            trimmed = 0.0
            for j in target:
                diff = pos_val[j] - slot
                if diff > max(slot * weight_band, eq_now * 0.002) and can_sell[j]:
                    cash += diff * (1 - sell_rate)
                    pos_val[j] -= diff
                    cost_sum += diff * sell_rate
                    traded += diff
                    trimmed += diff
            turn_sell_full[t] = sold_full / max(eq_open, 1.0)
            turn_trim[t] = trimmed / max(eq_open, 1.0)
            # 低配补仓
            for j in target:
                diff = slot - pos_val[j]
                if diff > slot * weight_band and can_buy[j] and cash > 100:
                    bv = min(diff, cash / (1 + buy_rate))
                    fee = bv * buy_rate
                    cost_sum += fee
                    cash -= bv + fee
                    pos_val[j] += bv
                    traded += bv
            turn[t] = traded / max(eq_open, 1.0)

        cl = np.where(np.isfinite(bc[t]) & (bc[t] > 0), bc[t], op)
        with np.errstate(invalid="ignore", divide="ignore"):
            r_ct = np.where(np.isfinite(cl / op) & (op > 0), cl / op, 1.0)
        pos_val *= r_ct
        equity[t] = cash + pos_val.sum()
        n_hold[t] = int((pos_val > 1).sum())
        last_hold = pos_val > 1

    sl = slice(start_i, T)
    out_d = dates[sl]
    nav = pd.DataFrame(index=out_d)
    nav["strategy"] = equity[sl] / equity[sl][0]
    for k, label in BENCH_LABELS.items():
        s = store.bench[k].reindex(out_d).ffill()
        nav[label] = s / s.iloc[0]
    nav["超额_vs300"] = nav["strategy"] / nav["沪深300"]
    nav["超额_vs300"] /= nav["超额_vs300"].iloc[0]

    st = perf_stats(nav["strategy"])
    st_b = perf_stats(nav["strategy"], nav["沪深300"])
    st_5 = perf_stats(nav["strategy"], nav["中证500"])
    metrics = {
        "累计收益": st["累计收益"], "年化收益": st["年化收益"], "年化波动": st["年化波动"],
        "夏普": st["夏普比率"], "最大回撤": st["最大回撤"],
        "超额年化_vs沪深300": st_b.get("超额年化", 0.0), "IR_vs沪深300": st_b.get("信息比率IR", 0.0),
        "超额最大回撤_vs沪深300": st_b.get("超额最大回撤", 0.0),
        "超额年化_vs中证500": st_5.get("超额年化", 0.0), "IR_vs中证500": st_5.get("信息比率IR", 0.0),
        "年化单边换手": float(turn[sl].mean() * 242.0 / 2.0),
        "buffer": buffer, "topk": topk, "rebalance_days": reb,
        "换手_换股卖出贡献": float(turn_sell_full[sl].mean() * 242.0),
        "换手_权重微调贡献": float(turn_trim[sl].mean() * 242.0),
        "年均成本率": float(cost_sum / len(out_d) * 242 / init_cash),
        "平均持仓数": float(n_hold[sl].mean()),
    }
    yr = pd.DataFrame({
        "策略": yearly_returns(nav["strategy"]),
        "沪深300": yearly_returns(nav["沪深300"]),
        "中证500": yearly_returns(nav["中证500"]),
    })
    yr["超额_vs300"] = (1 + yr["策略"]) / (1 + yr["沪深300"]) - 1

    # 最新持仓
    hi = np.where(last_hold)[0]
    hi = hi[np.argsort(-pos_val[hi])]
    total_v = pos_val[hi].sum()
    holdings = pd.DataFrame([
        {"symbol": symbols[j], "name": store.name_map.get(symbols[j], ""), "industry": store.ind_names[j],
         "weight": float(pos_val[j] / total_v) if total_v > 0 else 0.0}
        for j in hi
    ])
    return {"nav": nav, "metrics": metrics, "yearly": yr, "holdings": holdings,
            "turn": turn[sl], "dates": out_d}
