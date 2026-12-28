"""信号模型层：把处理后的因子矩阵变成每日每只股票的打分（signal）。

两类模型：
- blend：线性合成（多因子按权重加权求和，或按训练期 ICIR 自动定权）
- lgbm：LightGBM 回归模型，在 train 区间训练、valid 区间早停，在回测区间输出预测值
两者输出格式完全一致：索引为 (datetime, instrument) 的打分 Series，分数越高越买。
"""
import numpy as np
import pandas as pd
import lightgbm as lgb


def build_linear_blend(df: pd.DataFrame, features: list[str], weights: list[float] | None = None) -> pd.Series:
    """等权或自定义权重的线性打分（要求各因子已完成预处理）。"""
    if weights is None:
        weights = [1.0] * len(features)
    w = np.array(weights, dtype=float)
    w = w / np.abs(w).sum()
    mat = df[features].values
    # 某日某因子缺失时按可用因子权重重新归一化，避免直接整行丢弃
    valid = ~np.isnan(mat)
    denom = (valid * np.abs(w)).sum(axis=1)
    num = (np.nan_to_num(mat) * w).sum(axis=1)
    out = np.where(denom > 0, num / np.where(denom == 0, 1, denom), np.nan)
    s = pd.Series(out, index=df.index)
    return s


def rank_ic_series(score: pd.Series, label: pd.Series) -> pd.Series:
    """逐日 Spearman 相关系数（RankIC）序列，用于因子评价与 ICIR 定权。"""
    d = pd.DataFrame({"s": score, "y": label}).dropna()
    ic = d.groupby(level="datetime").apply(lambda g: g["s"].corr(g["y"], method="spearman") if len(g) >= 5 else np.nan)
    return ic.dropna()


def build_icir_weights(df: pd.DataFrame, features: list[str], train_start: str, train_end: str) -> list[float]:
    """仅用训练区间数据计算各因子的 RankICIR，作为合成权重（严格无未来函数）。"""
    tr = df.loc[train_start:train_end]
    weights = []
    for f in features:
        ic = rank_ic_series(tr[f], tr["_label"])
        ir = ic.mean() / ic.std() if len(ic) > 10 and ic.std() > 0 else 0.0
        weights.append(ir)  # 注意 ICIR 已带方向正负（因子已乘 direction 预处理），直接加权
    return weights


def build_lgbm(
    df: pd.DataFrame,
    features: list[str],
    train_start: str,
    train_end: str,
    valid_start: str,
    valid_end: str,
    predict_start: str,
    predict_end: str,
    params: dict | None = None,
) -> pd.Series:
    """训练 LightGBM 并输出回测区间的每日预测分（train/valid 严格早于回测区间）。"""
    default_params = dict(
        n_estimators=500,
        learning_rate=0.03,
        num_leaves=31,
        max_depth=-1,
        min_child_samples=100,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        reg_alpha=0.1,
        reg_lambda=1.0,
        random_state=42,
        n_jobs=4,
        verbosity=-1,
    )
    if params:
        default_params.update(params)

    tr_mask = (df.index.get_level_values("datetime") >= train_start) & (df.index.get_level_values("datetime") <= train_end)
    va_mask = (df.index.get_level_values("datetime") >= valid_start) & (df.index.get_level_values("datetime") <= valid_end)
    pr_mask = (df.index.get_level_values("datetime") >= predict_start) & (df.index.get_level_values("datetime") <= predict_end)

    tr = df.loc[tr_mask, features + ["_label"]].dropna()
    va = df.loc[va_mask, features + ["_label"]].dropna()

    params_raw = {k: v for k, v in default_params.items() if k != "n_estimators"}
    params_raw["objective"] = "regression"
    params_raw["metric"] = "l2"
    num_round = default_params["n_estimators"]

    dtrain = lgb.Dataset(tr[features], label=tr["_label"])
    score = pd.Series(np.nan, index=df.loc[pr_mask].index)
    if len(tr) > 0 and len(va) > 0:
        dvalid = lgb.Dataset(va[features], label=va["_label"], reference=dtrain)
        booster = lgb.train(params_raw, dtrain, num_boost_round=num_round, valid_sets=[dvalid],
                            callbacks=[lgb.early_stopping(50, verbose=False)])
    elif len(tr) > 0:
        booster = lgb.train(params_raw, dtrain, num_boost_round=num_round)
    else:
        raise ValueError("训练集为空，请检查 train_start / train_end")

    if len(score):
        score[:] = booster.predict(df.loc[pr_mask, features])
    importance = pd.Series(booster.feature_importance(importance_type="gain"), index=features)
    importance = (importance / importance.sum()).sort_values(ascending=False)
    info = type("LGBResult", (), {"best_iteration_": booster.best_iteration, "n_estimators": num_round,
                                  "importance": importance})()
    return score, info
