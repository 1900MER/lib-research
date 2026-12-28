# -*- coding: utf-8 -*-
"""因子评价：IC/RankIC/ICIR、五分层多头收益、完整组合回测。所有被测对象统一走这一条流程。"""
import time
import numpy as np
import pandas as pd

from . import ops as O
from .backtest import run_backtest
from .factors import compute_factor, FACTORY


def rank_ic_matrix(z, fwd, indices):
    """在调仓截面 indices 上计算 RankIC 与十分位多头收益统计。"""
    ics, top_excess, top_abs, layer_sums, layer_cnt = [], [], [], np.zeros(5), np.zeros(5)
    for t in indices:
        s, r = z[t], fwd[t]
        m = np.isfinite(s) & np.isfinite(r)
        if m.sum() < 60:
            continue
        sr = pd.Series(s[m]).rank().values
        rr = pd.Series(r[m]).rank().values
        ic = np.corrcoef(sr, rr)[0, 1]
        if not np.isfinite(ic):
            continue
        ics.append(float(ic))
        q = np.minimum((sr - 1.0) / len(sr) * 5, 4.99).astype(int)
        for k in range(5):
            sel = q == k
            if sel.sum() > 0:
                layer_sums[k] += r[m][sel].mean()
                layer_cnt[k] += 1
        top_sel = (sr > np.quantile(sr, 0.9))
        tr = float(r[m][top_sel].mean())
        mr = float(r[m].mean())
        top_abs.append(tr)
        top_excess.append(tr - mr)
    return np.array(ics), np.array(top_excess), np.array(top_abs), layer_sums, layer_cnt


def run_one_factor(store, cfg, name, params=None, direction_override=None, label=None, precomputed=None, start_idx=None):
    """任何打分矩阵（内置因子、自定义因子或 ML 预测分）统一入口：preprocess -> IC/分层 -> run_backtest。"""
    t0 = time.time()
    fc = dict(cfg.get("factor", {}))
    bt_cfg = dict(cfg.get("backtest", {}))
    # 按因子专属缓冲区（--set backtest.buffer=X 已在 apply_overrides 中清空 buffer_by_factor，优先听命令行）
    buf_map = bt_cfg.get("buffer_by_factor") or {}
    if name in buf_map:
        bt_cfg["buffer"] = int(buf_map[name])
    reb = int(bt_cfg.get("rebalance_days", 20))
    warmup = int(bt_cfg.get("warmup", 160)) if start_idx is None else int(start_idx)
    skip_size_note = ""

    ctx = store._ctx
    if precomputed is not None:
        raw = np.where(store.elig_base, precomputed, np.nan).astype(np.float32)
        direction_used = 1
        meta_desc = label or "外部传入打分矩阵（如机器学习预测分）"
    else:
        raw = compute_factor(ctx, name, params=params, direction_override=direction_override, mask_elig=True)
        spec = FACTORY[name]
        direction_used = spec["direction"] if direction_override is None else int(direction_override)
        meta_desc = label or spec["desc"]

    # 短历史因子自动起点：未显式指定 start_idx 时，从打分首次达到可投规模的日子起算（避免分钟线等因子从2016空持现金）
    if start_idx is None:
        raw_fin_cnt = np.isfinite(raw).sum(axis=1)
        good_days = np.where(raw_fin_cnt >= 50)[0]
        if len(good_days) and int(good_days[0]) > warmup:
            warmup = int(good_days[0])
            skip_size_note += f"（该因子自 {store.dates[warmup].strftime('%Y-%m-%d')} 起才有足够截面覆盖，回测与IC自动从该日起算）"

    # 市值中性化退化保护：若因子与 ln(总市值) 高度重合（如 small_mv 本身），跳过市值中性化
    if fc.get("neutral_size", False):
        sub_x = raw[warmup:warmup + 200]
        sub_m = store.lnmv[warmup:warmup + 200]
        ok = np.isfinite(sub_x) & np.isfinite(sub_m)
        corrs = []
        for ti in range(0, sub_x.shape[0], 20):
            m = ok[ti]
            if m.sum() > 50 and np.std(sub_x[ti][m]) > 1e-12 and np.std(sub_m[ti][m]) > 1e-12:
                corrs.append(abs(np.corrcoef(sub_x[ti][m], sub_m[ti][m])[0, 1]))
        if corrs and np.mean(corrs) > 0.99:
            fc["neutral_size"] = False
            skip_size_note = "（与市值本身重合，已自动跳过市值中性化）"

    method = fc.get("preprocess", "zscore")
    if fc.get("preprocess") == "rank":
        z = O.preprocess(raw, store.lnmv, store.ind_codes, method="rank",
                         neutral_size=fc.get("neutral_size", False), neutral_ind=fc.get("neutral_ind", False))
    else:
        z = O.preprocess(raw, store.lnmv, store.ind_codes, method="zscore",
                         neutral_size=fc.get("neutral_size", False), neutral_ind=fc.get("neutral_ind", False))
    z = np.where(np.isfinite(z), z, np.nan).astype(np.float32)

    # IC / 分层（持有期与调仓周期对齐：t+1开盘 -> t+1+reb开盘）
    fwd = store.fwd_open_return(reb)
    idx_raw = np.arange(warmup, len(store.dates) - reb - 2, reb)
    # 预先筛出截面有效的调仓日，保证 ics / idx / bench_hold_ret 严格一一对应
    idx = np.array([t for t in idx_raw
                    if np.isfinite(z[t]).sum() >= 60
                    and np.isfinite(fwd[t]).sum() >= 60], dtype=np.int64)
    ics, top_ex, top_abs, layer_s, layer_c = rank_ic_matrix(z, fwd, idx)
    ic_mean = float(np.mean(ics)) if len(ics) else 0.0
    ic_std = float(np.std(ics, ddof=1)) if len(ics) > 1 else 1e-12
    icir = ic_mean / ic_std if ic_std > 0 else 0.0
    ann_scale = 242.0 / reb
    layer_ann = [(float(layer_s[k] / layer_c[k]) * ann_scale if layer_c[k] > 0 else 0.0) for k in range(5)]

    # 多头 Top 组相对沪深300 的持有期超额（按调仓日对齐指数收益）
    bench_close = store.bench["000300.SH"].reindex(store.dates).ffill().values
    bench_hold_ret = bench_close[idx + 1 + reb] / bench_close[idx + 1] - 1.0
    n_valid = min(len(top_abs), len(bench_hold_ret))
    top_ex_bench = (np.array(top_abs[:n_valid]) - bench_hold_ret[:n_valid])
    top_ann_abs = float(np.mean(top_abs[:n_valid]) * ann_scale) if n_valid else 0.0
    top_ann_ex_bench = float(np.mean(top_ex_bench) * ann_scale) if n_valid else 0.0

    bt = run_backtest(store, z, bt_cfg, start_idx=warmup)
    coverage = float(np.isfinite(z[warmup:][store.elig_base[warmup:]]).mean()) if store.elig_base[warmup:].any() else 0.0

    ic_dates = pd.to_datetime(store.dates[idx[:len(ics)]])
    res = {
        "name": name, "label": label or name, "desc": meta_desc + skip_size_note,
        "start_date": str(store.dates[warmup].strftime("%Y-%m-%d")), "direction": direction_used,
        "ic_mean": ic_mean, "icir": float(icir), "ic_win_rate": float(np.mean(np.array(ics) > 0)) if len(ics) else 0.0,
        "top10_ann_ret_gross": top_ann_abs, "top10_ann_excess_vs300_gross": top_ann_ex_bench,
        "layer_ann_gross": layer_ann, "coverage": coverage,
        "metrics": bt["metrics"], "nav": bt["nav"], "yearly": bt["yearly"], "holdings": bt["holdings"],
        "bt_cfg": bt_cfg,
        "ic_series": pd.Series(ics, index=ic_dates), "elapsed": round(time.time() - t0, 1),
    }
    return res
