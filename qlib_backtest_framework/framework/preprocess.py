"""截面预处理：去极值 → 中性化（OLS / 岭回归取残差）→ 标准化。

所有操作都按「交易日」横截面逐日进行，只使用当日已知信息（ln 市值、行业都是当日已知暴露），
不涉及任何未来数据。
"""
import numpy as np
import pandas as pd


def winsorize_mad(s: pd.Series, n: float = 3.0) -> pd.Series:
    """MAD 中位数去极值：截断到 [median - n*1.4826*MAD, median + n*1.4826*MAD]。"""
    x = s.dropna()
    if len(x) < 5:
        return s
    med = x.median()
    mad = (x - med).abs().median() * 1.4826
    if mad == 0 or np.isnan(mad):
        return s
    return s.clip(med - n * mad, med + n * mad)


def zscore(s: pd.Series) -> pd.Series:
    x = s.dropna()
    std = x.std()
    if len(x) < 3 or std == 0 or np.isnan(std):
        return s * np.nan
    return (s - x.mean()) / std


def _ols_resid(y: np.ndarray, X: np.ndarray, ridge: np.ndarray | None = None) -> np.ndarray:
    """线性回归残差 y - X @ beta。ridge 为各列惩罚向量（截距列置 0 不正则化）。"""
    if ridge is None:
        beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    else:
        beta = np.linalg.solve(X.T @ X + np.diag(ridge), X.T @ y)
    return y - X @ beta


def process_one_factor(
    df: pd.DataFrame,
    col: str,
    direction: float = 1.0,
    winsorize: bool = True,
    neutralize: list | None = None,
    standardize: bool = True,
    industry_ridge: float = 1.0,
) -> pd.Series:
    """对 df[col] 按交易日依次做 去极值→方向调整→中性化→标准化。

    df 的索引必须为 (datetime, instrument) 的 MultiIndex。
    neutralize 可选元素：'mktcap'（ln流通市值，列名 log_mktcap）、'industry'（行业哑变量）
    返回与 df 索引对齐的 Series。
    """
    neutralize = neutralize or []
    s_all = (df[col] * direction).astype(float)

    for dt, g in df.groupby(level="datetime"):
        s = s_all.loc[g.index].copy()
        if winsorize:
            s = winsorize_mad(s)

        if neutralize:
            # 构造自变量矩阵 X：截距 + [ln市值] + [行业哑变量]
            parts = [np.ones(len(g))]
            pen = [0.0]
            ok_mask = s.notna().values

            if "mktcap" in neutralize:
                if "log_mktcap" not in g.columns:
                    raise KeyError("市值中性化需要在 df 中包含 log_mktcap 列")
                mc = g["log_mktcap"].values.astype(float)
                parts.append(mc)
                pen.append(0.0)
                ok_mask &= ~np.isnan(mc)

            if "industry" in neutralize:
                if "industry" not in g.columns:
                    raise KeyError("行业中性化需要在 df 中包含 industry 列")
                ind = g["industry"].fillna("未知").values
                # 只对本次有效样本生成哑变量，避免整列全 0 的冗余
                dummies = pd.get_dummies(pd.Series(ind, index=g.index), drop_first=True).values.astype(float)
                parts.append(dummies)
                pen.extend([industry_ridge] * dummies.shape[1])

            X = np.column_stack(parts)
            y = s.values.astype(float)
            # 剔除因子或自变量缺失的行，用剩余股票做回归
            valid = ok_mask & ~np.isnan(y) & ~np.isnan(X).any(axis=1)
            out_g = pd.Series(np.nan, index=g.index, dtype=float)
            if valid.sum() > X.shape[1] + 2:
                resid = _ols_resid(y[valid], X[valid], np.array(pen))
                out_g.iloc[np.where(valid)[0]] = resid
            s = out_g

        if standardize:
            s = zscore(s)
        s_all.loc[g.index] = s.values

    return s_all
