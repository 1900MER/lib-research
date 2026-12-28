# -*- coding: utf-8 -*-
"""复现 ML 合成因子预测分并缓存，扫描其持有缓冲区对换手与收益的影响。"""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pandas as pd

from lab.data import DataStore
from lab.ml import run_ml
from lab import ops as O
from lab.backtest import run_backtest
from lab.pipeline import load_config

OUT = "/workspace/quantdb_lab/output_buffer"


def main():
    t0 = time.time()
    cfg = load_config("/workspace/quantdb_lab/configs/config.yaml")
    store = DataStore(cfg["data"]["dir"], universe=cfg["data"]["universe"],
                      cache_size=int(cfg["data"].get("cache_size", 48)))
    store.init_universe()
    cache = f"{OUT}/ml_pred_cache.npz"
    if os.path.exists(cache):
        d = np.load(cache)
        pred_mat, start_idx = d["pred_mat"], int(d["start_idx"])
        print(f"[cache] loaded pred_mat {pred_mat.shape}, start_idx={start_idx}", flush=True)
    else:
        pred_mat, meta = run_ml(store, cfg, progress=lambda s: print(s, flush=True))
        start_idx = int(meta["predict_start_idx"])
        np.savez_compressed(cache, pred_mat=pred_mat, start_idx=start_idx)
        print(f"[ml] trained in {time.time()-t0:.1f}s, start_idx={start_idx}", flush=True)

    fc = cfg["factor"]
    raw = np.where(store.elig_base, pred_mat, np.nan).astype(np.float32)
    z = O.preprocess(raw, store.lnmv, store.ind_codes, method="zscore",
                     neutral_size=fc.get("neutral_size", True), neutral_ind=fc.get("neutral_ind", True))
    z = np.where(np.isfinite(z), z, np.nan).astype(np.float32)

    rows = []
    navs = {}
    for reb in [20, 40, 60]:
        for b in [100, 250, 400, 600, 800]:
            c = dict(cfg["backtest"], buffer=b, rebalance_days=reb, weight_band=0.05)
            bt = run_backtest(store, z, c, start_idx=start_idx)
            m = bt["metrics"]
            rows.append({
                "因子": "ml_prediction", "rebalance_days": reb, "buffer": b,
                "年化单边换手": m["年化单边换手"], "其中_换股卖出": m["换手_换股卖出贡献"],
                "其中_权重微调": m["换手_权重微调贡献"], "扣费年化": m["年化收益"],
                "超额vs300": m["超额年化_vs沪深300"], "IR_vs300": m["IR_vs沪深300"],
                "最大回撤": m["最大回撤"], "年均成本率": m["年均成本率"],
            })
            navs[f"reb{reb}_b{b}"] = bt["nav"]
            if reb == 20 and b == 250:
                print(f"[check baseline] 换手={m['年化单边换手']:.2%} 超额={m['超额年化_vs沪深300']:.2%} IR={m['IR_vs沪深300']:.3f}", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(f"{OUT}/ml_buffer_sweep.csv", index=False, encoding="utf-8-sig")
    print(df.to_string(index=False, float_format=lambda x: f"{x:.4f}"), flush=True)
    navs["基准沪深300_说明"] = "nav['超额_vs300'] 列即超额净值"
    import pickle
    with open(f"{OUT}/ml_navs.pkl", "wb") as f:
        pickle.dump(navs, f)


if __name__ == "__main__":
    main()
