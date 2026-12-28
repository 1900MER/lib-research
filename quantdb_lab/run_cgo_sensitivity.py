# -*- coding: utf-8 -*-
"""CGO 口径敏感性：为什么研报说有效、而默认口径下不赚钱？
对照：中性化开/关、周频/月频、中证800/中证1000/全A。
"""
import copy
import os
import pickle
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pandas as pd

from lab.data import DataStore
from lab.evaluate import run_one_factor
from lab.pipeline import load_config

OUT = "/workspace/quantdb_lab/output_industry"
os.makedirs(OUT, exist_ok=True)

SCENARIOS = [
    ("S1 默认:800/中性/20日", "csi800", True, 20, 250),
    ("S2 800/不中性/20日", "csi800", False, 20, 250),
    ("S3 800/中性/周频5日", "csi800", True, 5, 100),
    ("S4 800/不中性/周频5日", "csi800", False, 5, 100),
    ("S5 中证1000/中性/周频", "csi1000", True, 5, 100),
    ("S6 中证1000/不中性/周频", "csi1000", False, 5, 100),
    ("S7 全A/不中性/周频", "all_a", False, 5, 100),
]
FACTORS = ["cgo_100", "cgo_20", "cgo_resid_rev20", "rev20"]


def main():
    t0 = time.time()
    base = load_config("/workspace/quantdb_lab/configs/config.yaml")
    stores = {}
    rows = []
    for tag, uni, neutral, reb, buf in SCENARIOS:
        if uni not in stores:
            st = DataStore(base["data"]["dir"], universe=uni, cache_size=int(base["data"].get("cache_size", 48)))
            st.init_universe()
            stores[uni] = st
            print(f"[data] {uni}: {len(st.dates)} 天, {len(st.symbols)} 只, 日均可投 {st.elig_base.sum(axis=1).mean():.0f}", flush=True)
        cfg = copy.deepcopy(base)
        cfg["data"]["universe"] = uni
        cfg["factor"]["neutral_size"] = neutral
        cfg["factor"]["neutral_ind"] = neutral
        cfg["backtest"]["rebalance_days"] = reb
        cfg["backtest"]["buffer"] = buf
        for fn in FACTORS:
            r = run_one_factor(stores[uni], cfg, fn)
            m = r["metrics"]
            rows.append({"场景": tag, "股票池": uni, "中性化": neutral, "调仓日": reb,
                         "因子": fn, "RankIC": r["ic_mean"], "ICIR": r["icir"],
                         "扣费年化": m["年化收益"], "超额300": m["超额年化_vs沪深300"],
                         "IR300": m["IR_vs沪深300"], "换手": m["年化单边换手"],
                         "成本率": m["年均成本率"], "回撤": m["最大回撤"]})
            print(f"  {tag:24s} {fn:16s} IC={r['ic_mean']:+.4f} 超额300={m['超额年化_vs沪深300']:+.2%} "
                  f"换手={m['年化单边换手']:.0%} ({r['elapsed']}s)", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(f"{OUT}/cgo_sensitivity.csv", index=False, encoding="utf-8-sig")

    # 附带测低相关四因子复合（默认口径）
    cfg = copy.deepcopy(base)
    r = run_one_factor(stores["csi800"], cfg, "four_low_corr")
    m = r["metrics"]
    print(f"\n[四因子低相关复合] IC={r['ic_mean']:+.4f} ICIR={r['icir']:+.2f} "
          f"扣费年化={m['年化收益']:+.2%} 超额300={m['超额年化_vs沪深300']:+.2%} "
          f"IR={m['IR_vs沪深300']:+.2f} 换手={m['年化单边换手']:.0%} 回撤={m['最大回撤']:+.1%}", flush=True)
    with open(f"{OUT}/sensitivity.pkl", "wb") as f:
        pickle.dump({"df": df, "four": r, "elapsed": round(time.time() - t0, 1)}, f)
    print(f"[done] 总耗时 {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
