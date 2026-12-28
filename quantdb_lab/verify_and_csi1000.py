# -*- coding: utf-8 -*-
"""串行执行：1) 官方复验新复合 amp_cash_holder 并合入 report_data.pkl；2) 中证1000分钟测试（独占内存）。"""
import copy, pickle, subprocess, sys
import numpy as np
import pandas as pd
from lab.data import DataStore
from lab.evaluate import run_one_factor

OUT = "/workspace/quantdb_lab/output_fin_min"
cfg = {
    "factor": {"preprocess": "zscore", "neutral_size": True, "neutral_ind": True},
    "backtest": {"topk": 100, "buffer": 400, "rebalance_days": 20, "weight_band": 0.05,
                 "warmup": 160, "init_cash": 10000000.0, "commission": 0.0003,
                 "slippage": 0.001, "ma200_timing": False, "bear_exposure": 0.30, "ma_window": 200},
}

st = DataStore("/workspace/quantdb_data", universe="csi800", cache_size=30)
st.init_universe()
start_fin = int(np.where(st.dates >= pd.Timestamp("2018-05-02"))[0][0])
rows = []
navs_new, yr_new = {}, {}
for reb, buf in [(20, 400), (40, 600), (60, 600), (60, 800)]:
    c = copy.deepcopy(cfg)
    c["backtest"]["rebalance_days"] = reb
    c["backtest"]["buffer"] = buf
    c["backtest"]["buffer_by_factor"] = {}
    r = run_one_factor(st, c, "amp_cash_holder", start_idx=start_fin)
    m = r["metrics"]
    rows.append({"因子": "amp_cash_holder", "调仓日": reb, "buffer": buf, "RankIC": r["ic_mean"], "ICIR": r["icir"],
                 "扣费年化": m["年化收益"], "超额vs300": m["超额年化_vs沪深300"], "IR_vs300": m["IR_vs沪深300"],
                 "最大回撤": m["最大回撤"], "年化单边换手": m["年化单边换手"], "年均成本率": m["年均成本率"]})
    tag = f"amp_cash_holder|r{reb}_b{buf}"
    navs_new[tag] = r["nav"]
    yr_new[tag] = r["yearly"]
    print(rows[-1], flush=True)
pd.DataFrame(rows).to_csv(f"{OUT}/amp_cash_holder_official.csv", index=False, encoding="utf-8-sig")

d = pickle.load(open(f"{OUT}/report_data.pkl", "rb"))
d["navs"].update(navs_new)
d["yearly"].update(yr_new)
with open(f"{OUT}/report_data.pkl", "wb") as f:
    pickle.dump(d, f)
# 释放内存后再跑中证1000子进程
del st, r
import gc
gc.collect()
print("=== start sequential csi1000 subprocess ===", flush=True)
subprocess.run([sys.executable, "/workspace/quantdb_lab/run_min_csi1000.py"], cwd="/workspace/quantdb_lab", check=True)
