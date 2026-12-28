# -*- coding: utf-8 -*-
"""七个方向中现有本地数据可直接计算的因子实测（零新数据下载）。"""
import copy
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pandas as pd
import yaml

from lab.data import DataStore
from lab.evaluate import run_one_factor
from lab.factors import compute_factor

OUT = "/workspace/quantdb_lab/output_local7"
os.makedirs(OUT, exist_ok=True)


def summarize(res, extra=""):
    m = res["metrics"]
    return {
        "因子": res["name"], "方向": res["direction"], "说明": res.get("desc", "") or "",
        "中性化口径": extra or ("市值+行业" if res["fc"]["neutral_ind"] else ("仅市值" if res["fc"]["neutral_size"] else "无")),
        "RankIC": res["ic_mean"], "ICIR": res["icir"],
        "扣费年化": m["年化收益"], "超额vs300": m["超额年化_vs沪深300"],
        "IR_vs300": m["IR_vs沪深300"], "最大回撤": m["最大回撤"],
        "超额最大回撤": m.get("超额最大回撤_vs沪深300", np.nan),
        "年化单边换手": m["年化单边换手"], "年均成本率": m["年均成本率"],
        "平均持仓数": m["平均持仓数"],
        "_res": res,
    }


def main():
    t0 = time.time()
    with open("configs/config.yaml", encoding="utf-8") as f:
        base_cfg = yaml.safe_load(f)
    st = DataStore(base_cfg["data"]["dir"], universe="csi800", cache_size=40)
    st.init_universe()
    print(f"[data] loaded in {time.time()-t0:.1f}s", flush=True)

    # 统一固定 buffer=400（全局默认）与 rebalance=20，保证横向可比
    cfg_std = copy.deepcopy(base_cfg)
    cfg_std["backtest"]["buffer"] = 400
    cfg_std["backtest"]["buffer_by_factor"] = {}
    cfg_std["factor"]["neutral_size"] = True
    cfg_std["factor"]["neutral_ind"] = True

    cfg_noind = copy.deepcopy(cfg_std)
    cfg_noind["factor"]["neutral_ind"] = False

    # (name, cfg, 口径标签, 是否计入主排行)
    tasks = [
        ("ideal_amp", cfg_std, "市值+行业", True),
        ("wcut_rev_amt", cfg_std, "市值+行业", True),
        ("wcut_mhigh_amt", cfg_std, "市值+行业", True),
        ("wcut_rev_vol", cfg_std, "市值+行业", True),
        ("slo_crowd_days", cfg_std, "市值+行业", True),
        ("slo_chg20", cfg_std, "市值+行业", True),
        ("slo_net_ratio20", cfg_std, "市值+行业", True),
        ("ind_mom20", cfg_noind, "仅市值(行业动量不可做行业中性)", True),
        ("ind_mom60", cfg_noind, "仅市值(行业动量不可做行业中性)", True),
        ("ind_crowd20", cfg_noind, "仅市值(行业拥挤不可做行业中性)", True),
        ("ind_mom_lowcrowd", cfg_noind, "仅市值(行业复合不可做行业中性)", True),
        ("net_issuance_250", cfg_std, "市值+行业", True),
        ("net_issuance_120", cfg_std, "市值+行业", True),
        # 行业因子在默认(含行业中性)口径下的对照 —— 不计入主排行
        ("ind_mom20", cfg_std, "市值+行业(对照:洗掉行业信号)", False),
        ("ind_crowd20", cfg_std, "市值+行业(对照:洗掉行业信号)", False),
        # 参照基准
        ("rev20", cfg_std, "市值+行业(基准参照)", True),
        ("vol60", cfg_std, "市值+行业(基准参照)", True),
        ("dividend_yield", cfg_std, "市值+行业(基准参照)", True),
        ("four_low_corr", cfg_std, "市值+行业(基准参照)", True),
    ]

    rows_main, rows_aux = [], []
    raw_scores = {}
    # 用 pickle 保存各回测净值便于画报告图（避免存巨大矩阵）
    import pickle
    nav_pack = {}
    yearly_pack = {}

    for name, cfg, tag, is_main in tasks:
        r = run_one_factor(st, cfg, name)
        r["fc"] = dict(cfg["factor"])
        s = summarize(r, tag)
        label = f"{name}|{tag}" if not is_main else name
        nav_pack[label] = (r["nav"], r.get("metrics", {}).get("buffer", 400))
        yearly_pack[label] = r["yearly"]
        s["因子"] = label if not is_main else name
        (rows_main if is_main else rows_aux).append(s)
        print(f"[done] {s['因子'][:30]:30s} IC={s['RankIC']:+.4f} ICIR={s['ICIR']:+.3f} "
              f"ex300={s['超额vs300']:+.2%} turn={s['年化单边换手']:.0%} time={time.time()-t0:.0f}s", flush=True)

    # 额外：为横向对比公平，把基准因子的旧默认 b250 也算一列？不需要，报告注明统一 b400 口径。
    # 对排名前几个有效且换手偏高的因子测 buffer=600 的敏感性（预先固定规则：所有超额>1%的新因子测 b600）
    sens_rows = []
    cfg_b600 = copy.deepcopy(cfg_std)
    cfg_b600["backtest"]["buffer"] = 600
    cfg_b600_ind = copy.deepcopy(cfg_noind)
    cfg_b600_ind["backtest"]["buffer"] = 600
    tested_names = set()
    for s in rows_main:
        nm = s["因子"].split("|")[0]
        if s["超额vs300"] > 0.01 and nm not in tested_names:
            tested_names.add(nm)
            c = cfg_b600_ind if nm.startswith("ind_") else cfg_b600
            r6 = run_one_factor(st, c, nm)
            r6["fc"] = dict(c["factor"])
            s6 = summarize(r6, "b600敏感性")
            s6["因子"] = f"{nm} (b600)"
            sens_rows.append(s6)
            nav_pack[s6["因子"]] = (r6["nav"], 600)
            print(f"[b600] {nm}: turn={s6['年化单边换手']:.0%} ex300={s6['超额vs300']:+.2%}", flush=True)

    # 新因子与现有代表因子的截面相关矩阵（在各自中性化后打分 z 上算）
    existing = {}
    for nm in ["dividend_yield", "bp", "ivol60", "four_low_corr"]:
        r = run_one_factor(st, cfg_std, nm)
        existing[nm] = r["z"]

    # 截面相关辅助
    def cross_corr(a, b):
        cs = []
        for t in range(200, a.shape[0] - 5, 20):
            ok = np.isfinite(a[t]) & np.isfinite(b[t])
            if ok.sum() > 80 and np.std(a[t, ok]) > 1e-9 and np.std(b[t, ok]) > 1e-9:
                cs.append(np.corrcoef(a[t, ok], b[t, ok])[0, 1])
        return float(np.mean(cs)) if cs else 0.0

    # 计算预处理后的打分矩阵 z（与 evaluate.py 中公式一致），供相关性/复合分析
    np.savez_compressed(f"{OUT}/scores_std.npz", **zmap)
    with open(f"{OUT}/z_cfg_map.json", "w", encoding="utf-8") as f:
        json.dump(z_cfg_map, f, ensure_ascii=False)
    from lab.factors import compute_factor as cf
    from lab import ops as O
    main_names = [s["因子"] for s in rows_main if "|" not in s["因子"] and s["因子"] not in ("rev20", "vol60", "dividend_yield", "four_low_corr")]
    zmap = dict(existing)
    z_cfg_map = {}
    for name, cfg, tag, is_main in tasks:
        if is_main and name not in zmap:
            fc = cfg["factor"]
            raw = cf(st._ctx, name, mask_elig=True)
            zmap[name] = O.preprocess(raw, st.lnmv, st.ind_codes, method="zscore",
                                      neutral_size=fc.get("neutral_size", False),
                                      neutral_ind=fc.get("neutral_ind", False))
            z_cfg_map[name] = (fc.get("neutral_size", True), fc.get("neutral_ind", True))
    cols = main_names + ["rev20", "dividend_yield", "ivol60", "bp", "four_low_corr"]
    corr_mat = pd.DataFrame(index=cols, columns=cols, dtype=float)
    for c1 in cols:
        for c2 in cols:
            corr_mat.loc[c1, c2] = cross_corr(zmap[c1], zmap[c2])
    corr_mat.to_csv(f"{OUT}/corr_matrix.csv", encoding="utf-8-sig")

    df_main = pd.DataFrame(rows_main).drop(columns=["_res"])
    df_aux = pd.DataFrame(rows_aux).drop(columns=["_res"])
    df_sens = pd.DataFrame(sens_rows).drop(columns=["_res"]) if sens_rows else pd.DataFrame()
    df_main.to_csv(f"{OUT}/leaderboard_main.csv", index=False, encoding="utf-8-sig")
    df_aux.to_csv(f"{OUT}/leaderboard_aux.csv", index=False, encoding="utf-8-sig")
    if not df_sens.empty:
        df_sens.to_csv(f"{OUT}/buffer600_sensitivity.csv", index=False, encoding="utf-8-sig")

    with open(f"{OUT}/nav_pack.pkl", "wb") as f:
        pickle.dump({"nav": nav_pack, "yearly": yearly_pack, "dates": st.dates}, f)

    print("\n=== MAIN LEADERBOARD ===")
    print(df_main[["因子", "RankIC", "ICIR", "扣费年化", "超额vs300", "IR_vs300", "最大回撤", "年化单边换手"]].to_string(index=False))
    print("\n=== AUX (行业因子默认中性化对照) ===")
    print(df_aux[["因子", "RankIC", "ICIR", "超额vs300", "年化单边换手"]].to_string(index=False))
    if not df_sens.empty:
        print("\n=== b600 SENSITIVITY ===")
        print(df_sens[["因子", "RankIC", "超额vs300", "IR_vs300", "年化单边换手"]].to_string(index=False))


if __name__ == "__main__":
    main()
