# -*- coding: utf-8 -*-
"""分钟级因子库（基于近一年 5 分钟线，48 根/日）。

注册方向均为「先验方向」（direction=-1 表示因子原值越小越看多），不在样本内翻转。
覆盖：
- 开源金工原版近似：聪明钱2.0（smart_money_10）、APM（apm_20）
- 时段切割与拥挤度：早盘半小时量占比/收益、尾盘量占比/尾盘拉升
- 高频分布特征：分钟收益偏度、下行波动占比、已实现波动率、量价相关、收盘偏离VWAP
- 分钟量能切割反转（替代日频缺成交笔数的理想反转近似）
"""
from numpy.lib.stride_tricks import sliding_window_view
import numpy as np
import pandas as pd

from .factors import register
from .minute_data import get_minute_pack, place_on_store_grid


def _roll_mean(x, w, min_periods=None):
    mp = w if min_periods is None else min_periods
    return pd.DataFrame(x).rolling(w, min_periods=mp).mean().values


def _bar_returns(pk):
    """连续 bar 序列的收盘环比收益（含跨日首根，复权价已对齐）。"""
    c = pk["close"]
    D, B, N = c.shape
    flat = c.reshape(D * B, N).astype(np.float64)
    prev = np.vstack([np.full((1, N), np.nan), flat[:-1]])
    with np.errstate(invalid="ignore", divide="ignore"):
        r = np.where(prev > 0, flat / prev - 1.0, np.nan)
    r = np.where(np.abs(r) < 0.5, r, np.nan)  # 防异常脏价格（如复牌超50%跳变数据错误，涨跌停内不会触发）
    return r.reshape(D, B, N)


@register("smart_money_10", -1,
          "聪明钱2.0(5min近似)：10日内 S=|R|/V^0.25 排序，累计成交量前20%的VWAP/全量VWAP，低为佳",
          "分钟高频")
def f_smart_money(ctx, window=10, q_ratio=0.2):
    key = f"raw_smart_money_{window}_{q_ratio}"
    if key in ctx._derived:
        return ctx._derived[key]
    store = ctx.store
    pk = get_minute_pack(store)
    D, B, N = pk["close"].shape
    K = window * B
    V = np.where(pk["vol"] > 0, pk["vol"], 0.0).reshape(D * B, N).astype(np.float64)
    P = np.where(np.isfinite(pk["vwap"]), pk["vwap"], 0.0).reshape(D * B, N).astype(np.float64)
    R = _bar_returns(pk).reshape(D * B, N)
    S = np.where(np.isfinite(R) & (V > 0), np.abs(np.nan_to_num(R, nan=0.0)) / np.power(np.maximum(V, 1.0), 0.25), np.nan)

    out_d = np.full((D, N), np.nan, dtype=np.float64)
    v_all_num = V * P
    # sliding_window_view 沿时间轴窗口 K，步长 B 天对应 48 根
    Sw = sliding_window_view(S, K, axis=0)[0::B][:D - window + 1]
    Vw = sliding_window_view(V, K, axis=0)[0::B][:D - window + 1]
    Pw = sliding_window_view(P, K, axis=0)[0::B][:D - window + 1]
    VNw = sliding_window_view(v_all_num, K, axis=0)[0::B][:D - window + 1]

    for s in range(0, Sw.shape[0], 16):
        e = min(s + 16, Sw.shape[0])
        sc = np.where(np.isfinite(Sw[s:e]), Sw[s:e], -np.inf)  # (c, N, K)
        order = np.argsort(-sc, axis=2, kind="stable")
        Vs = np.take_along_axis(Vw[s:e], order, axis=2)
        Ps = np.take_along_axis(Pw[s:e], order, axis=2)
        Vs = np.where(Vs > 0, Vs, 0.0)
        cum = np.cumsum(Vs, axis=2)
        tot = cum[:, :, -1:]
        mask = (cum <= q_ratio * np.maximum(tot, 1e-12)) & (Vs > 0)
        mask[:, :, 0] = mask[:, :, 0] | (Vs[:, :, 0] > 0)
        v_den = (Vs * mask).sum(axis=2)
        vwap_s = (Ps * Vs * mask).sum(axis=2) / np.maximum(v_den, 1e-12)
        vwap_a = VNw[s:e].sum(axis=2) / np.maximum(Vw[s:e].sum(axis=2), 1e-12)
        with np.errstate(invalid="ignore", divide="ignore"):
            q = np.where((v_den > 0) & (Vw[s:e].sum(axis=2) > 0) & (tot[:, :, 0] > 0), vwap_s / vwap_a, np.nan)
        out_d[window - 1 + s: window - 1 + e] = q
    res = place_on_store_grid(store, out_d, pk["row_idx"])
    ctx._derived[key] = res
    return res


@register("apm_20", 1,
          "APM(5min近似)：20日隔夜与下午收益共40组对市值加权市场收益回归，残差差δ的t统计再对Ret20回归取残差",
          "分钟高频")
def f_apm(ctx, window=20):
    store = ctx.store
    pk = get_minute_pack(store)
    D, B, N = pk["close"].shape
    r_on = pk["day_open"] / pk["prev_daily_close"] - 1.0
    r_pm = pk["day_close"] / pk["am_close"] - 1.0
    # 流通市值加权市场组合（权重用前一日 float_mv 防当日权重内生）
    w_mv = pd.DataFrame(pk["float_mv"]).shift(1).values.astype(np.float64)
    def mkt_ret(r):
        rr = np.asarray(r, dtype=np.float64)
        ok = np.isfinite(rr) & np.isfinite(w_mv) & (w_mv > 0)
        num = (np.where(ok, rr, 0.0) * np.where(ok, w_mv, 0.0)).sum(axis=1)
        den = np.where(ok, w_mv, 0.0).sum(axis=1)
        return np.where(den > 0, num / np.maximum(den, 1e-12), np.nan)
    m_on, m_pm = mkt_ret(r_on), mkt_ret(r_pm)

    bc = store.adj_close[pk["row_idx"]]
    ret20 = bc / np.vstack([np.full((20, N), np.nan), bc[:-20]]) - 1.0

    out_d = np.full((D, N), np.nan, dtype=np.float64)
    W = window
    for t in range(W - 1, D):
        ro = r_on[t - W + 1: t + 1].astype(np.float64)
        rp = r_pm[t - W + 1: t + 1].astype(np.float64)
        mo = np.broadcast_to(m_on[t - W + 1: t + 1, None], ro.shape)
        mp = np.broadcast_to(m_pm[t - W + 1: t + 1, None], rp.shape)
        r40 = np.vstack([ro, rp])          # (2W, N)
        R40 = np.vstack([mo, mp])
        valid = np.isfinite(r40) & np.isfinite(R40)
        n_v = valid.sum(axis=0)
        r_c = np.where(valid, r40, 0.0)
        R_c = np.where(valid, R40, 0.0)
        mr = r_c.sum(0) / np.maximum(n_v, 1)
        mR = R_c.sum(0) / np.maximum(n_v, 1)
        cov = ((r_c - mr) * (R_c - mR)).sum(0)
        var = ((R_c - mR) ** 2).sum(0)
        beta = np.where(var > 1e-12, cov / np.maximum(var, 1e-12), 0.0)
        alpha = mr - beta * mR
        eps = np.where(valid, r40 - (alpha[None, :] + beta[None, :] * R40), np.nan)
        delta = eps[:W] - eps[W:]
        nd = np.isfinite(delta).sum(0)
        with np.errstate(invalid="ignore", divide="ignore"), np.errstate(all="ignore"):
            md = np.nanmean(delta, axis=0)
            sd = np.nanstd(delta, axis=0, ddof=1)
            stat = np.where((nd >= 15) & (sd > 1e-12), md / (sd / np.sqrt(np.maximum(nd, 1))), np.nan)

        # 横截面 stat 对 Ret20 OLS 去动量，取残差
        x = ret20[t].astype(np.float64)
        ok = np.isfinite(stat) & np.isfinite(x)
        if ok.sum() > 50:
            xv, yv = x[ok], stat[ok]
            b = np.cov(yv, xv)[0, 1] / max(np.var(xv), 1e-12)
            a = yv.mean() - b * xv.mean()
            out_d[t, ok] = stat[ok] - (a + b * xv)
    return place_on_store_grid(store, out_d, pk["row_idx"])


@register("m_open_vol30", -1, "早盘半小时成交占比：09:35-10:00共6根bar成交量/全天量 的20日均值（开盘拥挤反向）", "分钟高频")
def f_m_open_vol30(ctx, window=20):
    pk = get_minute_pack(ctx.store)
    share = pk["vol"][:, :6, :].sum(axis=1) / np.maximum(pk["vol"].sum(axis=1), 1.0)
    share = np.where(pk["vol"].sum(axis=1) > 0, share, np.nan)
    return place_on_store_grid(ctx.store, _roll_mean(share, window), pk["row_idx"])


@register("m_open_ret20", -1, "早盘半小时收益动量(反向)：09:30开盘到10:00收盘收益 的20日均值（早盘追涨过热易反转）", "分钟高频")
def f_m_open_ret20(ctx, window=20):
    pk = get_minute_pack(ctx.store)
    r = pk["close"][:, 5, :] / pk["day_open"] - 1.0
    return place_on_store_grid(ctx.store, _roll_mean(r, window), pk["row_idx"])


@register("m_tail_vol20", -1, "尾盘半小时成交占比：14:35-15:00共6根bar成交量/全天量 的20日均值", "分钟高频")
def f_m_tail_vol20(ctx, window=20):
    pk = get_minute_pack(ctx.store)
    share = pk["vol"][:, -6:, :].sum(axis=1) / np.maximum(pk["vol"].sum(axis=1), 1.0)
    share = np.where(pk["vol"].sum(axis=1) > 0, share, np.nan)
    return place_on_store_grid(ctx.store, _roll_mean(share, window), pk["row_idx"])


@register("m_tail_ret20", -1, "尾盘半小时拉升因子(反向)：14:30收盘到15:00收盘收益 的20日均值（尾盘急拉易次日回吐）", "分钟高频")
def f_m_tail_ret20(ctx, window=20):
    pk = get_minute_pack(ctx.store)
    # slot 41 = 14:30（索引: 14:30是倒数第7根 -> index 41）
    r = pk["day_close"] / pk["close"][:, 41, :] - 1.0
    return place_on_store_grid(ctx.store, _roll_mean(r, window), pk["row_idx"])


@register("m_vwap_dev20", -1, "收盘相对日内VWAP偏离(反向)：close/VWAP_day - 1 的20日均值（尾盘追高收盘价偏离均价）", "分钟高频")
def f_m_vwap_dev20(ctx, window=20):
    pk = get_minute_pack(ctx.store)
    vsum = np.where(pk["vol"] > 0, pk["vol"], 0.0).sum(axis=1)
    # 用已复权的 bar 级 VWAP 做成交量加权，保证跨日同口径
    vw_adj = (np.where(pk["vol"] > 0, pk["vwap"] * pk["vol"], 0.0).sum(axis=1)) / np.maximum(vsum, 1.0)
    dev = np.where(vsum > 0, pk["day_close"] / np.maximum(vw_adj, 1e-6) - 1.0, np.nan)
    return place_on_store_grid(ctx.store, _roll_mean(dev, window), pk["row_idx"])


@register("m_skew20", -1, "高频分钟收益偏度(反向)：每日48根5min收益偏度的20日均值（彩票偏好/正偏高估反向）", "分钟高频")
def f_m_skew20(ctx, window=20):
    pk = get_minute_pack(ctx.store)
    R = _bar_returns(pk).astype(np.float64)
    valid = np.isfinite(R)
    n = valid.sum(axis=1)
    R0 = np.where(valid, R, 0.0)
    m = R0.sum(axis=1) / np.maximum(n, 1)
    m2 = (np.where(valid, (R - m[:, None, :]) ** 2, 0.0)).sum(axis=1) / np.maximum(n, 1)
    m3 = (np.where(valid, (R - m[:, None, :]) ** 3, 0.0)).sum(axis=1) / np.maximum(n, 1)
    skew = np.where(n >= 30, m3 / np.power(np.maximum(m2, 1e-14), 1.5), np.nan)
    return place_on_store_grid(ctx.store, _roll_mean(skew, window), pk["row_idx"])


@register("m_downvol_ratio20", -1, "下行波动占比(反向)：20日内下跌5min bar的收益平方和 / 全部bar收益平方和", "分钟高频")
def f_m_downvol20(ctx, window=20):
    pk = get_minute_pack(ctx.store)
    D, B, N = pk["close"].shape
    R = _bar_returns(pk).reshape(D * B, N).astype(np.float64)
    r2 = np.where(np.isfinite(R), R * R, 0.0).reshape(D, B, N).sum(axis=1)
    r2_dn = np.where(np.isfinite(R) & (R < 0), R * R, 0.0).reshape(D, B, N).sum(axis=1)
    s2 = pd.DataFrame(r2).rolling(window, min_periods=window).sum().values
    s2_dn = pd.DataFrame(r2_dn).rolling(window, min_periods=window).sum().values
    ratio = np.where(s2 > 0, s2_dn / np.maximum(s2, 1e-18), np.nan)
    return place_on_store_grid(ctx.store, ratio, pk["row_idx"])


@register("m_rv20", -1, "高频已实现波动率(反向)：sqrt(20日全部5min bar收益平方和)，年化前相对量", "分钟高频")
def f_m_rv20(ctx, window=20):
    pk = get_minute_pack(ctx.store)
    D, B, N = pk["close"].shape
    R = _bar_returns(pk).reshape(D * B, N).astype(np.float64)
    r2 = np.where(np.isfinite(R), R * R, 0.0).reshape(D, B, N).sum(axis=1)
    s2_sum = pd.DataFrame(r2).rolling(window, min_periods=window).sum().values
    rv = np.sqrt(np.maximum(s2_sum, 0.0))
    return place_on_store_grid(ctx.store, rv, pk["row_idx"])


@register("m_pv_corr20", -1, "分钟量价相关(反向)：每日 corr(5min收益, 5min成交量) 的20日均值（放量拉升拥挤反向）", "分钟高频")
def f_m_pv_corr20(ctx, window=20):
    pk = get_minute_pack(ctx.store)
    R = _bar_returns(pk).astype(np.float64)
    V = pk["vol"].astype(np.float64)
    ok = np.isfinite(R) & np.isfinite(V) & (V > 0)
    n = ok.sum(axis=1)
    r = np.where(ok, R, 0.0)
    v = np.where(ok, V, 0.0)
    mr = r.sum(1) / np.maximum(n, 1)
    mv = v.sum(1) / np.maximum(n, 1)
    cov = (np.where(ok, r - mr[:, None, :], 0.0) * np.where(ok, v - mv[:, None, :], 0.0)).sum(1)
    sr = np.sqrt((np.where(ok, r - mr[:, None, :], 0.0) ** 2).sum(1))
    sv = np.sqrt((np.where(ok, v - mv[:, None, :], 0.0) ** 2).sum(1))
    corr = np.where((n >= 30) & (sr > 1e-12) & (sv > 1e-12), cov / np.maximum(sr * sv, 1e-12), np.nan)
    return place_on_store_grid(ctx.store, _roll_mean(corr, window), pk["row_idx"])


@register("m_bigvol_rev20", -1, "分钟量能切割反转(5min版理想反转近似)：20日内成交量最高20% bar收益和 - 最低20% bar收益和", "分钟高频")
def f_m_bigvol_rev20(ctx, window=20, pct=0.2):
    key = f"raw_bigvol_rev_{window}_{pct}"
    if key in ctx._derived:
        return ctx._derived[key]
    store = ctx.store
    pk = get_minute_pack(store)
    D, B, N = pk["close"].shape
    K = window * B
    V = pk["vol"].reshape(D * B, N).astype(np.float64)
    R = _bar_returns(pk).reshape(D * B, N).astype(np.float64)
    valid = np.isfinite(V) & (V > 0) & np.isfinite(R)
    V0 = np.where(valid, V, -1.0)
    R0 = np.where(valid, R, 0.0)

    Vw = sliding_window_view(V0, K, axis=0)[0::B][:D - window + 1]
    Rw = sliding_window_view(R0, K, axis=0)[0::B][:D - window + 1]
    out_d = np.full((D, N), np.nan, dtype=np.float64)
    for s in range(0, Vw.shape[0], 16):
        e = min(s + 16, Vw.shape[0])
        order = np.argsort(-Vw[s:e], axis=2, kind="stable")  # 成交量从大到小
        Rs = np.take_along_axis(Rw[s:e], order, axis=2)
        Vs = np.take_along_axis(Vw[s:e], order, axis=2)
        n_val = (Vs >= 0).sum(axis=2)
        n_grp = np.floor(n_val * pct).astype(int)
        # 前 n_grp 组与后 n_grp 组分别求和
        rank_pos = np.arange(K)[None, None, :]
        top_mask = rank_pos < n_grp[:, :, None]
        bot_mask = (rank_pos >= (n_val - n_grp)[:, :, None]) & (rank_pos < n_val[:, :, None])
        hi_sum = (Rs * top_mask).sum(axis=2)
        lo_sum = (Rs * bot_mask).sum(axis=2)
        val = np.where(n_grp >= 20, hi_sum - lo_sum, np.nan)
        out_d[window - 1 + s: window - 1 + e] = val
    res = place_on_store_grid(store, out_d, pk["row_idx"])
    ctx._derived[key] = res
    return res
