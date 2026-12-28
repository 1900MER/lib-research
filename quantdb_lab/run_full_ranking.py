# -*- coding: utf-8 -*-
"""全量因子统一口径总排行榜。

同一套回测参数（Top100、reb=20、buffer=400、市值+行业中性、2%/98%zscore、纯多头扣费），
把 FACTORY 里全部已注册因子重跑一遍，分两个严格可比区间：
  - 主榜 A：2018-05-02 起（日频 + 财务 + 全部复合，覆盖 110 因子中的非分钟因子）
  - 副榜 B：2026-01-28 起（分钟因子 + 全部因子同区间对照，近一年）
并导出每个因子的公式/定义。
"""
import sys, os, time, json
import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lab.data import DataStore
from lab import ops as O
from lab.factors import FACTORY, compute_factor

OUT = "/workspace/quantdb_lab/output_ranking"
os.makedirs(OUT, exist_ok=True)

cfg = yaml.safe_load(open("configs/config.yaml"))
# 统一口径：r20 / b400，清空因子专属 buffer，保证唯一变因子
bt = dict(cfg["backtest"])
bt["buffer"] = 400
bt["rebalance_days"] = 20
bt["buffer_by_factor"] = {}
cfg["backtest"] = bt
fc = cfg["factor"]

t0 = time.time()
store = DataStore(cfg["data"]["dir"], cfg["data"]["universe"], cfg["data"]["cache_size"])
store.init_universe()
print(f"[data] 加载完成 {time.time()-t0:.1f}s, T={len(store.dates)}, N={len(store.symbols)}", flush=True)

# 找两个统一起点索引
def idx_of(date_str):
    return int(np.searchsorted(store.dates.values, np.datetime64(date_str), side="left"))

start_a = idx_of("2018-05-02")
start_b = idx_of("2026-01-28")
print(f"[grid] start_a={start_a} ({store.dates[start_a].date()}), start_b={start_b} ({store.dates[start_b].date()})", flush=True)

from lab.backtest import run_backtest
from lab.evaluate import rank_ic_matrix

names = list(FACTORY.keys())
print(f"[rank] 因子总数={len(names)}", flush=True)

rows = []
fwd_cache = {}
bench_close = store.bench["000300.SH"].reindex(store.dates).ffill().values

for i, name in enumerate(names):
    spec = FACTORY[name]
    ti = time.time()
    try:
        raw = compute_factor(store._ctx, name, mask_elig=True)
    except Exception as e:
        print(f"[{i+1}/{len(names)}] {name:22s} COMPUTE FAIL: {e}", flush=True)
        rows.append({"因子": name, "方向": spec["direction"], "类别": spec.get("category", ""),
                     "公式": spec.get("desc", ""), "备注": f"计算失败:{e}"})
        continue

    z = O.preprocess(raw, store.lnmv, store.ind_codes, method=fc.get("preprocess", "zscore"),
                     neutral_size=fc.get("neutral_size", False), neutral_ind=fc.get("neutral_ind", False))
    z = np.where(np.isfinite(z), z, np.nan).astype(np.float32)

    for tag, st in (("A", start_a), ("B", start_b)):
        reb = 20
        if tag not in fwd_cache:
            fwd_cache[tag] = store.fwd_open_return(reb)
        fwd = fwd_cache[tag]
        cov = float(np.isfinite(z[st:][store.elig_base[st:]]).mean()) if store.elig_base[st:].any() else 0.0
        # 起点附近必须有有效覆盖，否则该因子在此区间前段为空仓（如分钟因子在主榜A会空仓8年）
        head_cov = float(np.isfinite(z[st:st+60][store.elig_base[st:st+60]]).mean()) if store.elig_base[st:st+60].any() else 0.0
        if cov < 0.05 or head_cov < 0.30:
            continue  # 该区间起点无有效数据（如分钟因子在主榜A）

        idx_raw = np.arange(st, len(store.dates) - reb - 2, reb)
        idx = np.array([t for t in idx_raw
                        if np.isfinite(z[t]).sum() >= 60 and np.isfinite(fwd[t]).sum() >= 60], dtype=np.int64)
        ics, _, _, _, _ = rank_ic_matrix(z, fwd, idx)
        ic_mean = float(np.mean(ics)) if len(ics) else 0.0
        ic_std = float(np.std(ics, ddof=1)) if len(ics) > 1 else 1e-12
        icir = ic_mean / ic_std if ic_std > 0 else 0.0

        bt_out = run_backtest(store, z, bt, start_idx=st)
        m = bt_out["metrics"]
        rows.append({
            "榜": tag, "因子": name, "类别": spec.get("category", ""), "方向": spec["direction"],
            "公式": spec.get("desc", ""), "起始日": str(store.dates[st].date()),
            "RankIC": ic_mean, "ICIR": icir,
            "扣费年化": m["年化收益"], "超额vs300": m["超额年化_vs沪深300"],
            "IR_vs300": m["IR_vs沪深300"], "超额vs500": m["超额年化_vs中证500"],
            "最大回撤": m["最大回撤"], "年化单边换手": m["年化单边换手"],
            "年均成本率": m["年均成本率"], "覆盖率": cov,
        })
    print(f"[{i+1}/{len(names)}] {name:22s} {time.time()-ti:5.1f}s", flush=True)

df = pd.DataFrame(rows)
df.to_csv(f"{OUT}/full_ranking_raw.csv", index=False, encoding="utf-8-sig")
print(f"[done] {time.time()-t0:.1f}s, rows={len(df)}", flush=True)
