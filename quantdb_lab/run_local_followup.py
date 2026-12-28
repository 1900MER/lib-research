# -*- coding: utf-8 -*-
"""七方向本地因子：主表落盘 + 降换手网格 + 相关性 + 复合增量（全部本地数据）。"""
import copy
import json
import os
import pickle
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pandas as pd
import yaml

from lab.data import DataStore
from lab.evaluate import rank_ic_matrix
from lab.factors import compute_factor
from lab.backtest import run_backtest
from lab import ops as O

OUT = "/workspace/quantdb_lab/output_local7"
os.makedirs(OUT, exist_ok=True)


def main():
    t0 = time.time()
    base_cfg = yaml.safe_load(open("configs/config.yaml", encoding="utf-8"))
    st = DataStore(base_cfg["data"]["dir"], universe="csi800", cache_size=48)
    st.init_universe()
    warmup = int(base_cfg["backtest"]["warmup"])
    N_TOTAL = len(st.dates)

    z_cache = {}

    def get_z(name, ns=True, ni=True):
        key = (name, ns, ni)
        if key not in z_cache:
            raw = compute_factor(st._ctx, name, mask_elig=True)
            z = O.preprocess(raw, st.lnmv, st.ind_codes, method="zscore",
                             neutral_size=ns, neutral_ind=ni)
            z_cache[key] = np.where(np.isfinite(z), z, np.nan).astype(np.float32)
        return z_cache[key]

    def eval_z(z, reb=20, buffer=400):
        fwd = st.fwd_open_return(reb)
        idx = np.arange(warmup, N_TOTAL - reb - 2, reb)
        ics, *_ = rank_ic_matrix(z, fwd, idx)
        ic_mean = float(np.mean(ics)) if len(ics) else 0.0
        ic_std = float(np.std(ics, ddof=1)) if len(ics) > 1 else 1e-12
        icir = ic_mean / ic_std if ic_std > 0 else 0.0
        bcfg = dict(base_cfg["backtest"], rebalance_days=int(reb), buffer=int(buffer))
        bcfg["buffer_by_factor"] = {}
        bt = run_backtest(st, z, bcfg, start_idx=warmup)
        m = bt["metrics"]
        return {
            "RankIC": ic_mean, "ICIR": icir,
            "扣费年化": m["年化收益"], "超额vs300": m["超额年化_vs沪深300"],
            "IR_vs300": m["IR_vs沪深300"], "最大回撤": m["最大回撤"],
            "超额最大回撤": m.get("超额最大回撤_vs沪深300", np.nan),
            "年化单边换手": m["年化单边换手"], "年均成本率": m["年均成本率"],
            "平均持仓数": m["平均持仓数"], "rebalance_days": reb, "buffer": buffer,
        }, bt, ics

    # 校验与上一轮 run_one_factor 完全一致
    z_ia = get_z("ideal_amp")
    chk, _, _ = eval_z(z_ia, 20, 400)
    print(f"[verify] ideal_amp eval_z: IC={chk['RankIC']:.4f} (expect 0.0420), ex300={chk['超额vs300']:.4f} (expect 0.0039)", flush=True)

    # 1. 主表
    main_specs = [
        ("ideal_amp", True, True, "市值+行业", "交易行为切割(精确)"),
        ("wcut_rev_amt", True, True, "市值+行业", "交易行为切割(近似变体)"),
        ("wcut_mhigh_amt", True, True, "市值+行业", "交易行为切割(近似M_high)"),
        ("wcut_rev_vol", True, True, "市值+行业", "交易行为切割(近似变体)"),
        ("slo_crowd_days", True, True, "市值+行业", "融券空头"),
        ("slo_chg20", True, True, "市值+行业", "融券空头"),
        ("slo_net_ratio20", True, True, "市值+行业", "融券空头"),
        ("ind_mom20", True, False, "仅市值(不洗行业信号)", "行业动量映射"),
        ("ind_mom60", True, False, "仅市值(不洗行业信号)", "行业动量映射"),
        ("ind_crowd20", True, False, "仅市值(不洗行业信号)", "行业抱团拥挤"),
        ("ind_mom_lowcrowd", True, False, "仅市值(不洗行业信号)", "行业复合映射"),
        ("net_issuance_250", True, True, "市值+行业", "股本净发行"),
        ("net_issuance_120", True, True, "市值+行业", "股本净发行"),
        ("rev20", True, True, "市值+行业", "基准参照"),
        ("vol60", True, True, "市值+行业", "基准参照"),
        ("dividend_yield", True, True, "市值+行业", "基准参照"),
        ("four_low_corr", True, True, "市值+行业", "基准参照"),
    ]
    from lab.factors import FACTORY
    rows = []
    meta_pack = {}
    for name, ns, ni, tag, grp in main_specs:
        z = get_z(name, ns, ni)
        met, bt, ics = eval_z(z, 20, 400)
        r = {"因子": name, "类别": grp, "方向": FACTORY[name]["direction"], "说明": FACTORY[name]["desc"],
             "中性化口径": tag, "rebalance_days": 20, "buffer": 400}
        r.update(met)
        r["ic_win_rate"] = float(np.mean(np.array(ics) > 0))
        rows.append(r)
        meta_pack[name] = {"bt": bt, "ics": pd.Series(ics, index=pd.to_datetime(st.dates[np.arange(warmup, N_TOTAL - 22, 20)[:len(ics)]]))}
        print(f"[main] {name:20s} IC={r['RankIC']:+.4f} ICIR={r['ICIR']:+.3f} ex={r['超额vs300']:+.2%} turn={r['年化单边换手']:.0%}", flush=True)
    df_main = pd.DataFrame(rows)

    # 行业因子默认行业中性化对照
    aux_rows = []
    for nm in ["ind_mom20", "ind_crowd20"]:
        z = get_z(nm, True, True)
        met, _, _ = eval_z(z, 20, 400)
        aux_rows.append({"因子": nm, "口径": "市值+行业中性化(默认)", **met})
    df_aux = pd.DataFrame(aux_rows)

    # 2. 降换手网格（理想振幅、成交额切割反转、行业拥挤、融券变化）
    grid_specs = [
        ("ideal_amp", get_z("ideal_amp", True, True)),
        ("wcut_rev_amt", get_z("wcut_rev_amt", True, True)),
        ("ind_crowd20", get_z("ind_crowd20", True, False)),
        ("slo_chg20", get_z("slo_chg20", True, True)),
    ]
    grows = []
    grid_nav = {}
    for nm, z in grid_specs:
        for reb in [20, 40, 60]:
            for buf in [400, 600, 800]:
                met, bt, _ = eval_z(z, reb, buf)
                grows.append({"因子": nm, **met})
                grid_nav[f"{nm}|r{reb}_b{buf}"] = (bt["nav"], met["超额vs300"], met["年化单边换手"])
        print(f"[grid] {nm} done", flush=True)
    df_grid = pd.DataFrame(grows)

    # 3. 相关性矩阵（预处理后的 z 截面相关）
    def cross_corr(a, b):
        cs = []
        for t in range(200, a.shape[0] - 5, 20):
            ok = np.isfinite(a[t]) & np.isfinite(b[t])
            if ok.sum() > 80 and np.std(a[t, ok]) > 1e-9 and np.std(b[t, ok]) > 1e-9:
                cs.append(np.corrcoef(a[t, ok], b[t, ok])[0, 1])
        return float(np.mean(cs)) if cs else 0.0

    new13 = [s[0] for s in main_specs[:13]]
    refs = ["rev20", "dividend_yield", "vol60", "ivol60", "bp", "four_low_corr"]
    cols = new13 + refs
    cm = pd.DataFrame(index=cols, columns=cols, dtype=float)
    zref = {c: get_z(c, True, True) for c in refs}
    for c1 in cols:
        for c2 in cols:
            a = get_z(c1, True, False) if (c1.startswith("ind_")) else get_z(c1, True, True)
            b = get_z(c2, True, False) if (c2.startswith("ind_")) else get_z(c2, True, True)
            cm.loc[c1, c2] = cross_corr(a, b)
    cm.to_csv(f"{OUT}/corr_matrix.csv", encoding="utf-8-sig")
    print("[corr] done", flush=True)

    # 4. 复合增量测试（固定逻辑组合，看能否叠加到现有王牌）
    comp_specs = [
        ("ideal_amp + ind_crowd20(低拥挤) 等权", (z_cache[("ideal_amp", True, True)] + z_cache[("ind_crowd20", True, False)]) / 2.0),
        ("ideal_amp + vol60 等权", (z_cache[("ideal_amp", True, True)] + z_cache[("vol60", True, True)]) / 2.0),
        ("four_low_corr + ideal_amp 等权", (z_cache[("four_low_corr", True, True)] + z_cache[("ideal_amp", True, True)]) / 2.0),
        ("four_low_corr + ideal_amp + ind_crowd20 (2:1:1)", (2 * z_cache[("four_low_corr", True, True)] + z_cache[("ideal_amp", True, True)] + z_cache[("ind_crowd20", True, False)]) / 4.0),
    ]
    crows = []
    comp_nav = {}
    for label, zc in comp_specs:
        zc2 = O.cs_zscore(zc.astype(np.float32))
        for reb, buf in [(20, 400), (40, 600), (60, 600)]:
            met, bt, _ = eval_z(zc2, reb, buf)
            crows.append({"组合": label, **met})
            comp_nav[f"{label}|r{reb}_b{buf}"] = bt["nav"]
        print(f"[comp] {label} done", flush=True)
    df_comp = pd.DataFrame(crows)

    # 基准组合的 nav（用 run_one_factor 完整跑一遍保证 bt['nav'] 字段结构齐全）
    df_main.to_csv(f"{OUT}/leaderboard_main.csv", index=False, encoding="utf-8-sig")
    df_aux.to_csv(f"{OUT}/leaderboard_aux.csv", index=False, encoding="utf-8-sig")
    df_grid.to_csv(f"{OUT}/turnover_grid.csv", index=False, encoding="utf-8-sig")
    df_comp.to_csv(f"{OUT}/composite_tests.csv", index=False, encoding="utf-8-sig")

    with open(f"{OUT}/report_data.pkl", "wb") as f:
        pickle.dump({
            "main": df_main, "aux": df_aux, "grid": df_grid, "corr": cm, "comp": df_comp,
            "meta_pack": meta_pack, "grid_nav": grid_nav, "comp_nav": comp_nav,
            "dates": st.dates, "bench": st.bench["000300.SH"].reindex(st.dates).ffill(),
        }, f)
    print(f"\n[ALL DONE] {time.time()-t0:.0f}s", flush=True)
    print("\n=== COMPOSITES ===")
    print(df_comp[["组合", "rebalance_days", "buffer", "RankIC", "ICIR", "超额vs300", "IR_vs300", "最大回撤", "年化单边换手"]].to_string(index=False))
    print("\n=== GRID ideal_amp / wcut_rev_amt / ind_crowd20 / slo_chg20 ===")
    print(df_grid[["因子", "rebalance_days", "buffer", "RankIC", "ICIR", "超额vs300", "IR_vs300", "年化单边换手"]].to_string(index=False))


if __name__ == "__main__":
    main()
