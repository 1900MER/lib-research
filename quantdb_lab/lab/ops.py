# -*- coding: utf-8 -*-
"""算子库：时序算子（沿 axis=0）与截面算子（逐行）均作用于 (T, N) float32 矩阵。"""
import warnings
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", message="All-NaN slice encountered")
warnings.filterwarnings("ignore", message="Mean of empty slice")
warnings.filterwarnings("ignore", message="Degrees of freedom <= 0")


def delay(x, n):
    out = np.full_like(x, np.nan, dtype=np.float32)
    if n == 0:
        return x.astype(np.float32)
    out[n:] = x[:-n]
    return out


def ts_mean(x, w):
    return pd.DataFrame(x).rolling(w, min_periods=max(2, w // 2)).mean().values.astype(np.float32)


def ts_std(x, w):
    return pd.DataFrame(x).rolling(w, min_periods=max(2, w // 2)).std().values.astype(np.float32)


def ts_max(x, w):
    return pd.DataFrame(x).rolling(w, min_periods=max(2, w // 2)).max().values.astype(np.float32)


def ts_min(x, w):
    return pd.DataFrame(x).rolling(w, min_periods=max(2, w // 2)).min().values.astype(np.float32)


def ts_corr(x, y, w):
    return pd.DataFrame(x).rolling(w, min_periods=max(3, w // 2)).corr(pd.DataFrame(y)).values.astype(np.float32)


def ts_sum(x, w):
    return pd.DataFrame(x).rolling(w, min_periods=max(2, w // 2)).sum().values.astype(np.float32)


def ts_rank(x, w):
    """当前值在过去 w 日窗口中的分位（0~1）。"""
    def _last_rank(a):
        return (np.sum(a[:-1] <= a[-1]) + 0.5 * np.sum(a[:-1] == a[-1])) / max(len(a) - 1, 1)
    df = pd.DataFrame(x)
    return df.rolling(w, min_periods=max(5, w // 2)).apply(_last_rank, raw=True).values.astype(np.float32)


def pct_change(x, n):
    d = delay(x, n)
    with np.errstate(invalid="ignore", divide="ignore"):
        return (x / d - 1.0).astype(np.float32)


def cs_rank(x):
    """截面百分位排名到 [-1, 1]。"""
    df = pd.DataFrame(x)
    r = df.rank(axis=1, pct=True).values
    r = (r - 0.5) * 2.0
    r[~np.isfinite(x)] = np.nan
    return r.astype(np.float32)


def cs_zscore(x, winsor=(0.02, 0.98)):
    """截面去极值 + 标准化。"""
    arr = np.asarray(x, dtype=np.float64)
    if winsor:
        lo = np.nanquantile(arr, winsor[0], axis=1, keepdims=True)
        hi = np.nanquantile(arr, winsor[1], axis=1, keepdims=True)
        arr = np.clip(arr, lo, hi)
    m = np.nanmean(arr, axis=1, keepdims=True)
    s = np.nanstd(arr, axis=1, keepdims=True)
    out = (arr - m) / np.where(s > 1e-12, s, 1.0)
    out[~np.isfinite(out)] = np.nan
    return out.astype(np.float32)


def demean_industry(arr, ind_codes):
    """行业组内去均值（等价于行业哑变量 OLS 的残差）。"""
    out = arr.astype(np.float64).copy()
    T = out.shape[0]
    for c in np.unique(ind_codes):
        if c < 0:
            continue
        cols = np.where(ind_codes == c)[0]
        sub = out[:, cols]
        with np.errstate(all="ignore"):
            m = np.nanmean(sub, axis=1, keepdims=True)
        out[:, cols] = sub - m
    out[~np.isfinite(arr)] = np.nan
    return out


def neutralize(x, lnmv, ind_codes=None, industry=False, size=True, n_iter=3):
    """Frisch-Waugh-Lovell 交替正交投影：先行业去均值，再对 ln(市值) OLS 残差，最后 z-score。"""
    z = np.asarray(x, dtype=np.float64).copy()
    z[~np.isfinite(z)] = np.nan
    valid_mv = np.isfinite(lnmv)
    z = np.where(valid_mv, z, np.nan)
    for _ in range(n_iter if (industry and size) else 1):
        if industry and ind_codes is not None:
            z = demean_industry(z, ind_codes)
        if size:
            xv = lnmv.astype(np.float64)
            m = np.isfinite(xv) & np.isfinite(z)
            cnt = np.maximum(m.sum(axis=1), 1)
            xm = np.where(m, xv, 0.0).sum(axis=1) / cnt
            zm = np.where(m, z, 0.0).sum(axis=1) / cnt
            xc = np.where(m, xv - xm[:, None], 0.0)
            zc = np.where(m, z - zm[:, None], 0.0)
            beta = (xc * zc).sum(axis=1) / np.maximum((xc * xc).sum(axis=1), 1e-12)
            res = zc - beta[:, None] * xc
            res[~m] = np.nan
            z = res
    return cs_zscore(z)


def preprocess(x, lnmv, ind_codes=None, method="zscore", neutral_size=False, neutral_ind=False):
    if method == "rank":
        z = cs_rank(x)
        if neutral_size or neutral_ind:
            z = neutralize(z, lnmv, ind_codes, industry=neutral_ind, size=neutral_size, n_iter=3)
        return z
    if neutral_size or neutral_ind:
        return neutralize(x, lnmv, ind_codes, industry=neutral_ind, size=neutral_size, n_iter=3)
    return cs_zscore(x)
