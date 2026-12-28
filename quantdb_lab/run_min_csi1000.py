# -*- coding: utf-8 -*-
"""分钟因子在中证1000股票池的补充检验：验证开源因子是否因池子偏大（中证800）而失效。"""
import copy
import json
import numpy as np
import pandas as pd

from lab.data import DataStore
from lab.factors import compute_factor
from lab.evaluate import run_one_factor, rank_ic_matrix

OUT = "/workspace/quantdb_lab/output_fin_min"
MIN6 = ["smart_money_10", "apm_20", "m_open_vol30", "m_rv20", "m_bigvol_rev20", "m_skew20"]
BENCH = ["dividend_yield", "vol60", "ivol60"]


def make_cfg(cfg, reb, buf):
    c = copy.deepcopy(cfg)
    c["backtest"]["rebalance_days"] = reb
    c["backtest"]["buffer"] = buf
    c["backtest"]["buffer_by_factor"] = {}
    return c


def main():
    cfg = {
        "factor": {"preprocess": "zscore", "neutral_size": True, "neutral_ind": True},
        "backtest": {"topk": 100, "buffer": 400, "rebalance_days": 20, "weight_band": 0.05,
                     "warmup": 160, "init_cash": 10000000.0, "commission": 0.0003,
                     "slippage": 0.001, "ma200_timing": False, "bear_exposure": 0.30, "ma_window": 200},
    }
    st = DataStore("/workspace/quantdb_data", universe="csi1000", cache_size=50)
    st.init_universe()
    T = len(st.dates)
    print(f"csi1000 symbols={len(st.symbols)} avg elig={st.elig_base.sum(1).mean():.0f}", flush=True)

    raws = {nm: compute_factor(st._ctx, nm, mask_elig=True) for nm in MIN6}
    for i, nm in enumerate(MIN6, 1):
        print(f"[csi1000 compute {i}/6] {nm} done", flush=True)

    # 全部有效起点
    t0s = st.dates.get_loc(pd.Timestamp("2026-01-05"))
    start_min = next(t for t in range(t0s, T) if all(np.isfinite(raws[nm][t]).sum() >= 500 for nm in MIN6))
    print("start_min csi1000:", st.dates[start_min], flush=True)

    # 5日RankIC（非重叠43截面）
    fwd5 = st.fwd_open_return(5)
    idx5 = np.arange(start_min, T - 7, 5)
    ic_rows = []
    for nm in MIN6:
        from lab import ops as O
        z = O.preprocess(raws[nm], st.lnmv, st.ind_codes, method="zscore", neutral_size=True, neutral_ind=True)
        ics, _, _, _, _ = rank_ic_matrix(z, fwd5, idx5)
        ic_rows.append({"因子": nm, "股票池": "中证1000", "截面数": len(ics),
                        "5日RankIC": float(np.mean(ics)), "5日ICIR": float(np.mean(ics) / np.std(ics, ddof=1))})
    pd.DataFrame(ic_rows).to_csv(f"{OUT}/min_ic5_csi1000.csv", index=False, encoding="utf-8-sig")
    print(pd.DataFrame(ic_rows).to_string(index=False), flush=True)

    rows = []
    for reb in (5, 10, 20):
        for buf in (200, 600):
            for nm in MIN6 + BENCH:
                r = run_one_factor(st, make_cfg(cfg, reb, buf), nm, start_idx=start_min)
                m = r["metrics"]
                nav = r["nav"]
                ex1000_nav = nav["strategy"] / nav["中证1000"]
                ny = len(ex1000_nav) / 242.0
                ex1000_ann = float(ex1000_nav.iloc[-1] ** (1.0 / ny) - 1.0)
                rows.append({
                    "因子": nm, "分组": "分钟因子" if nm in MIN6 else "对照", "调仓日": reb, "buffer": buf,
                    "RankIC": r["ic_mean"], "ICIR": r["icir"], "扣费年化": m["年化收益"],
                    "超额vs300": m["超额年化_vs沪深300"], "超额vs中证1000": ex1000_ann,
                    "IR_vs中证1000": float((ex1000_nav.pct_change().fillna(0).mean() * 242) / max(ex1000_nav.pct_change().fillna(0).std() * np.sqrt(242), 1e-9)),
                    "年化单边换手": m["年化单边换手"], "最大回撤": m["最大回撤"],
                })
            print(f"[csi1000 grid] reb={reb} buf={buf} done", flush=True)
    pd.DataFrame(rows).to_csv(f"{OUT}/min_csi1000_grid.csv", index=False, encoding="utf-8-sig")
    print("saved csi1000 results", flush=True)


if __name__ == "__main__":
    main()
