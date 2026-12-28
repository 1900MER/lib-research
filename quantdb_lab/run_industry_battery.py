# -*- coding: utf-8 -*-
"""业界验证有效因子 + CGO 家族批量实测（与既有框架完全同口径，唯一变因子）。

运行：
  /workspace/qlib_env/bin/python /workspace/quantdb_lab/run_industry_battery.py
产出：
  /workspace/quantdb_lab/output_industry/factor_leaderboard.csv
  /workspace/quantdb_lab/output_industry/results.pkl
"""
import os
import pickle
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pandas as pd

from lab.data import DataStore
from lab.evaluate import run_one_factor
from lab.pipeline import load_config
from lab import report as R

OUT = "/workspace/quantdb_lab/output_industry"
os.makedirs(OUT, exist_ok=True)

# 对照组：此前已测的强因子 + 代表性弱因子，用于横向比较
REF = ["dividend_yield", "bp", "vol60", "margin_overheat", "ep_ttm",
       "corr_pv20", "turnover20", "small_mv", "rev20"]

# 用于相关性诊断的核心因子
CORR_KEYS = ["cgo_100", "cgo_60", "cgo_20", "cgo_resid_rev20", "rev20", "rev60",
             "dividend_yield", "bp", "ep_ttm", "vol60", "ivol60", "turnover20",
             "roe_ttm", "small_mv", "skew60", "amp20", "cgo_disp100"]


def cross_section_corr(store, cfg, names):
    """调仓截面上预处理后 z 分数的平均 Spearman 相关，衡量因子信息是否重复。"""
    from lab.factors import compute_factor
    from lab import ops as O
    fc = cfg["factor"]
    warm = int(cfg["backtest"]["warmup"])
    reb = int(cfg["backtest"]["rebalance_days"])
    idx = np.arange(warm, len(store.dates) - reb - 2, reb)[::3]  # 抽样截面
    zs = {}
    for name in names:
        raw = compute_factor(store._ctx, name, mask_elig=True)
        z = O.preprocess(raw, store.lnmv, store.ind_codes, method="zscore",
                         neutral_size=fc.get("neutral_size", False),
                         neutral_ind=fc.get("neutral_ind", False))
        zs[name] = z
    mat = np.full((len(idx), len(names), len(names)), np.nan, dtype=np.float32)
    for ii, t in enumerate(idx):
        arr = np.stack([zs[n][t] for n in names], axis=0)  # (K,N)
        ok = np.isfinite(arr).all(axis=0)
        a = arr[:, ok]
        if a.shape[1] < 60:
            continue
        r = pd.DataFrame(a.T).rank().values.T  # (K,N) 秩
        r = r - r.mean(axis=1, keepdims=True)
        sd = np.sqrt((r * r).sum(axis=1, keepdims=True))
        c = (r @ r.T) / np.maximum(sd @ sd.T, 1e-12)
        mat[ii] = c
    return pd.DataFrame(np.nanmean(mat, axis=0), index=names, columns=names)


def main():
    t0 = time.time()
    cfg = load_config("/workspace/quantdb_lab/configs/config.yaml")
    store = DataStore(cfg["data"]["dir"], universe=cfg["data"]["universe"],
                      cache_size=int(cfg["data"].get("cache_size", 48)))
    store.init_universe()
    print(f"[data] {len(store.dates)} 交易日, {len(store.symbols)} 只, 日均可投 {store.elig_base.sum(axis=1).mean():.0f}", flush=True)

    names = list(cfg["factor_test"]["industry_battery"]) + REF
    names = list(dict.fromkeys(names))
    results = []
    for i, name in enumerate(names, 1):
        r = run_one_factor(store, cfg, name)
        m = r["metrics"]
        results.append(r)
        print(f"[{i:2d}/{len(names)}] {name:20s} RankIC={r['ic_mean']:+.4f} ICIR={r['icir']:+.2f} "
              f"扣费年化={m['年化收益']:+.2%} 超额300={m['超额年化_vs沪深300']:+.2%} "
              f"IR={m['IR_vs沪深300']:+.2f} 回撤={m['最大回撤']:+.1%} 换手={m['年化单边换手']:.0%} ({r['elapsed']}s)", flush=True)

    df, img = R.plot_battery(results, OUT)
    print("\n=== 排行榜（按扣费后超额年化 vs 沪深300） ===", flush=True)
    print(df[["因子", "方向", "扣费年化收益", "超额年化vs沪深300", "IR_vs沪深300",
              "最大回撤", "年化单边换手", "RankIC", "ICIR"]].to_string(index=False), flush=True)

    corr = cross_section_corr(store, cfg, CORR_KEYS)
    corr.to_csv(f"{OUT}/factor_corr.csv", encoding="utf-8-sig")
    print("\n=== CGO / 关键因子相关性（预处理后截面秩相关均值） ===", flush=True)
    print(corr.round(2).to_string(), flush=True)

    with open(f"{OUT}/results.pkl", "wb") as f:
        pickle.dump({"results": results, "df": df, "corr": corr, "img": img,
                     "elapsed": round(time.time() - t0, 1)}, f)
    print(f"\n[done] 总耗时 {time.time()-t0:.1f}s -> {OUT}", flush=True)


if __name__ == "__main__":
    main()
