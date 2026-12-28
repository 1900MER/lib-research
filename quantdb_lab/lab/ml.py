# -*- coding: utf-8 -*-
"""机器学习流程：多因子特征池 -> 未来收益标签 -> Walk-Forward 滚动训练（严格 embargo 隔离）-> 预测打分矩阵。

防泄露设计：
1. 训练样本日期 t 的标签是 [t+1开盘, t+1+horizon开盘] 收益，强制要求 t + 1 + horizon <= i0 - embargo，
   确保预测区间第一天 i0 之前标签已经完整实现，绝不使用未来信息训练。
2. 训练集内部再按时间切早停验证集，两者间隔同样保留 horizon + embargo 天隔离。
3. 特征预处理、标签截面标准化均为逐日横截面操作，不跨时间引用。
"""
import time
import warnings
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", category=Warning, module="lightgbm")

from . import ops as O
from .factors import compute_factor

DEFAULT_FEATURES = [
    "ep_ttm", "bp", "sp_ttm", "dividend_yield", "small_mv",
    "rev5", "rev20", "rev60", "mom_20_120", "overnight_ret20", "intraday_ret20",
    "vol20", "vol60", "max_ret20", "turnover20", "turnover_chg", "amihud", "corr_pv10", "corr_pv20",
    "rsi6", "bias20", "macd_hist", "vol_ratio20", "beta20",
    "buy_pressure", "am_pm_trend", "margin_net_inflow", "margin_chg20",
]


def build_features(ctx, feature_names, cfg_factor):
    mats = []
    for name in feature_names:
        raw = compute_factor(ctx, name, mask_elig=False)
        z = O.preprocess(raw, ctx.lnmv, ctx.ind_codes, method=cfg_factor.get("preprocess", "zscore"),
                         neutral_size=cfg_factor.get("neutral_size", False),
                         neutral_ind=cfg_factor.get("neutral_ind", False))
        # 缺失截面均值填 0（zscore 后均值为0），并截断极端预测输入
        z = np.where(np.isfinite(z), z, 0.0)
        mats.append(np.clip(z, -5, 5).astype(np.float32))
    # (K, T, N) -> 按需索引，避免一次性展开大矩阵
    return np.stack(mats, axis=0)


def make_label(store, horizon, label_type="excess", transform="zscore"):
    fwd = store.fwd_open_return(horizon).astype(np.float64)
    if label_type == "excess":
        # 股票池内等权超额收益
        m = np.where(store.elig_base, fwd, np.nan)
        cm = np.nanmean(m, axis=1, keepdims=True)
        y = m - cm
    else:
        y = np.where(store.elig_base, fwd, np.nan)
    if transform == "zscore":
        y = O.cs_zscore(y)
    elif transform == "rank":
        y = O.cs_rank(y)
    else:
        y = y.astype(np.float32)
    return y


def _ridge_fit_predict(Xtr, ytr, Xte, alpha=10.0):
    xm = Xtr.mean(axis=0, keepdims=True)
    ym = ytr.mean()
    Xc = Xtr - xm
    A = Xc.T @ Xc + alpha * np.eye(Xtr.shape[1], dtype=np.float64)
    w = np.linalg.solve(A, Xc.T @ (ytr - ym))
    return (Xte - xm) @ w, w


def run_ml(store, cfg, progress=print):
    t0 = time.time()
    mlc = cfg.get("ml", {})
    fc = cfg.get("factor", {})
    bt_cfg = cfg.get("backtest", {})
    features = mlc.get("features", DEFAULT_FEATURES)
    horizon = int(mlc.get("label_horizon", bt_cfg.get("rebalance_days", 20)))
    embargo = int(mlc.get("embargo_days", 5))
    train_years = float(mlc.get("train_years", 4))
    retrain_months = int(mlc.get("retrain_months", 12))
    sample_step = int(mlc.get("sample_step", 5))
    val_ratio = float(mlc.get("val_ratio", 0.15))
    model_type = mlc.get("model_type", "lightgbm")
    params = mlc.get("params", {})

    progress(f"[ML] 构建 {len(features)} 个特征矩阵...")
    F = build_features(store._ctx, features, fc)
    K, T, N = F.shape
    y_all = make_label(store, horizon, mlc.get("label_type", "excess"), mlc.get("label_transform", "zscore"))
    feat_elig = store.elig_base

    warmup = int(bt_cfg.get("warmup", 160))
    # 机器学习样本外起点：至少攒够 min_train_days 个交易日训练历史，避免预测起点前长期空仓
    min_train_days = int(mlc.get("min_train_days", 480))
    i0_global = max(warmup, min_train_days)
    dates = store.dates
    # 对齐到 >= i0_global 的第一个自然月首日作为首个预测起点
    month_firsts = []
    prev_m = -1
    for i in range(i0_global, T):
        m = int(dates.year[i] * 12 + (dates.month[i] - 1))
        if m != prev_m:
            month_firsts.append(i)
            prev_m = m
    if not month_firsts:
        month_firsts = [i0_global]
    first_p = month_firsts[0]
    m_first = int(dates.year[first_p] * 12 + (dates.month[first_p] - 1))
    months = dates.year * 12 + (dates.month - 1)
    period_starts = []
    for p in month_firsts:
        if (int(months[p]) - m_first) % retrain_months == 0 and p < T - 5:
            period_starts.append(p)

    pred_mat = np.full((T, N), np.nan, dtype=np.float32)
    importances = np.zeros(K, dtype=np.float64)
    fold_info = []
    step_idx = np.arange(0, T, sample_step)
    span = int(train_years * 242)

    for fi, i0 in enumerate(period_starts):
        i1 = period_starts[fi + 1] if fi + 1 < len(period_starts) else T
        tr_hi = i0 - horizon - 1 - embargo  # t + 1 + horizon <= i0 - embargo
        tr_lo = max(warmup, tr_hi - span)
        cand_t = step_idx[(step_idx >= tr_lo) & (step_idx <= tr_hi)]
        if len(cand_t) < 15:
            continue
        # 内部早停验证集：最后 val_ratio 的截面，前面再留隔离带
        n_val = max(5, int(len(cand_t) * val_ratio))
        if n_val + 12 < len(cand_t):
            cut = len(cand_t) - n_val
            val_ts = cand_t[cut:]
            tr_ts = cand_t[cand_t <= val_ts[0] - horizon - embargo - 1]
        else:
            tr_ts, val_ts = cand_t, cand_t[-n_val:]

        def pack(ts_list):
            Xs, ys = [], []
            for t in ts_list:
                mask = feat_elig[t] & np.isfinite(y_all[t])
                if mask.sum() < 50:
                    continue
                Xs.append(F[:, t, mask].T)   # (n_stock, K)
                ys.append(y_all[t, mask])
            return np.concatenate(Xs, axis=0), np.concatenate(ys, axis=0)

        Xtr, ytr = pack(tr_ts)
        Xva, yva = pack(val_ts)
        te_t = np.arange(i0, min(i1, T))
        Xte = np.concatenate([F[:, t, :].T for t in te_t], axis=0)

        t_start = time.time()
        if model_type == "lightgbm":
            import lightgbm as lgb
            hp = dict(n_estimators=int(params.get("n_estimators", 500)),
                      learning_rate=float(params.get("learning_rate", 0.03)),
                      num_leaves=int(params.get("num_leaves", 31)),
                      subsample=float(params.get("subsample", 0.8)), subsample_freq=1,
                      colsample_bytree=float(params.get("colsample_bytree", 0.8)),
                      min_child_samples=int(params.get("min_child_samples", 100)),
                      reg_lambda=float(params.get("reg_lambda", 1.0)),
                      objective="regression", n_jobs=5, verbose=-1,
                      random_state=int(params.get("seed", 42)))
            model = lgb.LGBMRegressor(**hp)
            es = int(params.get("early_stopping_rounds", 50))
            es_used = True
            if len(Xva) > 100 and es > 0:
                from lightgbm import early_stopping, log_evaluation, LGBMRegressor
                model.fit(Xtr, ytr, eval_set=[(Xva, yva)],
                          callbacks=[early_stopping(es, verbose=False), log_evaluation(0)])
                best_iter = int(getattr(model, "best_iteration_", 0) or 0)
                # 早停轮数过少（<40）视为验证集噪声导致退化，回退固定轮数在全量训练子集重训
                if best_iter < int(mlc.get("min_iters", 40)):
                    fb = int(mlc.get("fallback_iters", 100))
                    model = LGBMRegressor(**dict(hp, n_estimators=fb))
                    model.fit(Xtr, ytr)
                    best_iter = fb
                    es_used = False
            else:
                model.fit(Xtr, ytr)
                best_iter = hp["n_estimators"]
                es_used = False
            p_te = model.predict(Xte)
            imp = model.feature_importances_.astype(np.float64)
        else:
            p_te, w = _ridge_fit_predict(Xtr.astype(np.float64), ytr.astype(np.float64),
                                         Xte.astype(np.float64), alpha=float(params.get("alpha", 10.0)))
            imp = np.abs(w)
            best_iter = 0

        # 写回预测矩阵
        row_ptr = 0
        for t in te_t:
            cnt = N
            pred_mat[t] = p_te[row_ptr:row_ptr + cnt]
            row_ptr += cnt
        importances += imp / max(np.max(imp), 1.0)
        # 训练窗口末端 IC 验证（纯样本外看预测段随后样本外 IC 由 evaluate 统一算）
        fold_info.append({"区间": f"{dates[i0].strftime('%Y-%m-%d')}~{dates[min(i1,T)-1].strftime('%Y-%m-%d')}",
                          "训练样本数": int(len(Xtr)), "训练截止": dates[tr_ts[-1]].strftime("%Y-%m-%d"),
                          "最佳迭代轮数": best_iter, "耗时s": round(time.time() - t_start, 1)})
        progress(f"[ML] Fold {fi+1}/{len(period_starts)} 预测 {fold_info[-1]['区间']} 完成 "
                 f"(train={len(Xtr)}, best_iter={best_iter}, {fold_info[-1]['耗时s']}s)")

    imp_df = pd.DataFrame({"feature": features, "importance": importances / max(len(fold_info), 1)})
    imp_df = imp_df.sort_values("importance", ascending=False).reset_index(drop=True)
    pred_mat = np.where(np.isfinite(pred_mat), pred_mat, np.nan)
    meta = {"model_type": model_type, "features": features, "horizon": horizon, "label_type": mlc.get("label_type", "excess"),
            "train_years": train_years, "retrain_months": retrain_months, "sample_step": sample_step,
            "embargo_days": embargo, "min_train_days": min_train_days, "min_train_months": int(min_train_days / 21),
            "predict_start_idx": int(period_starts[0]) if period_starts else warmup,
            "predict_start_date": dates[period_starts[0]].strftime("%Y-%m-%d") if period_starts else "",
            "folds": fold_info, "elapsed_sec": round(time.time() - t0, 1),
            "feature_importance": imp_df.to_dict(orient="records")}
    return pred_mat, meta
