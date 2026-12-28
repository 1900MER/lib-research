# -*- coding: utf-8 -*-
"""财务小表 + 近一年5分钟线 全量因子与策略实测脚本（统一框架入口 run_one_factor）。

实验设计：
- 财务主区间：2018-05-02 ~ 2026-12-25（所有21个财务因子均具备历史季度基数）。
  主表统一 reb=20, buffer=400，同时把四个低相关日频老因子拉到同一区间同参数对照。
- 财务参数网格：(reb, buffer) in {(20,400),(40,600),(60,600),(60,800)}。
- 分钟主区间：12个分钟因子全部有效的首个交易日（约2026-01-28）~ 数据末日（2026-12-25）。
  网格：reb in {5,10,20} × buffer in {200,400,600}，并把7个日频/复合老因子放在同一起点同一参数对照。
- 相关性、年度超额、分钟因子与现有组合的增量复合。
"""
import copy
import os
import pickle
import time

import numpy as np
import pandas as pd

from lab.data import DataStore
from lab.factors import compute_factor, FACTORY
from lab import ops as O
from lab.evaluate import run_one_factor, rank_ic_matrix

OUT = "/workspace/quantdb_lab/output_fin_min"
os.makedirs(OUT, exist_ok=True)

FIN_NAMES = [
    "np_q_yoy", "ded_np_q_yoy", "rev_q_yoy", "sue_np_4", "sue_np_8", "sur_rev_4", "sue_pead_combo",
    "apr_ttm", "ocf_assets_ttm", "fcf_yield", "ocf_rev_ttm", "ocf_liab_ttm",
    "gpmd_q", "gm_ttm_chg", "opm_ytd_chg", "at_ttm_chg", "asset_growth", "rd_intensity",
    "quality_cash_combo", "holder_chg1", "holder_chg2",
]
MIN_NAMES = [
    "smart_money_10", "apm_20", "m_open_vol30", "m_open_ret20", "m_tail_vol20", "m_tail_ret20",
    "m_vwap_dev20", "m_skew20", "m_downvol_ratio20", "m_rv20", "m_pv_corr20", "m_bigvol_rev20",
]
FIN_BENCH = ["dividend_yield", "bp", "vol60", "ivol60", "four_low_corr", "amp_div_lowvol"]
MIN_BENCH = ["dividend_yield", "vol60", "ivol60", "rev20", "ideal_amp", "four_low_corr", "amp_div_lowvol"]


def make_cfg(cfg, reb=20, buf=400):
    c = copy.deepcopy(cfg)
    c["backtest"]["rebalance_days"] = int(reb)
    c["backtest"]["buffer"] = int(buf)
    c["backtest"]["buffer_by_factor"] = {}
    return c


def pack_row(res, group, extra_tag="", reb=None, buf=None):
    m = res["metrics"]
    m1 = res["metrics"]
    reb_v = int(reb if reb is not None else m["rebalance_days"])
    buf_v = int(buf if buf is not None else m["buffer"])
    return {
        "分组": group, "因子": res["name"], "标签": extra_tag or res["name"],
        "调仓日": reb_v, "buffer": buf_v, "方向": res["direction"],
        "起始日": res["start_date"], "RankIC": res["ic_mean"], "ICIR": res["icir"],
        "IC胜率": res["ic_win_rate"], "扣费年化": m["年化收益"],
        "超额vs300": m["超额年化_vs沪深300"], "IR_vs300": m["IR_vs沪深300"],
        "超额vs500": m["超额年化_vs中证500"], "IR_vs500": m["IR_vs中证500"],
        "最大回撤": m["最大回撤"], "年化单边换手": m["年化单边换手"],
        "年均成本率": m["年均成本率"], "平均持仓数": m["平均持仓数"],
        "覆盖率": res["coverage"],
    }


def std_z(store, raw_oriented):
    z = O.preprocess(raw_oriented, store.lnmv, store.ind_codes, method="zscore", neutral_size=True, neutral_ind=True)
    return np.where(np.isfinite(z), z, np.nan).astype(np.float32)


def cross_corr_mat(zmap, names, start_idx, end_idx):
    out = pd.DataFrame(np.eye(len(names)), index=names, columns=names, dtype=float)
    for i, a in enumerate(names):
        for j in range(i + 1, len(names)):
            b = names[j]
            za, zb = zmap[a], zmap[b]
            cs = []
            for t in range(start_idx, end_idx, 20):
                x, y = za[t], zb[t]
                ok = np.isfinite(x) & np.isfinite(y)
                if ok.sum() > 60:
                    cs.append(np.corrcoef(x[ok], y[ok])[0, 1])
            v = float(np.mean(cs)) if cs else np.nan
            out.iloc[i, j] = out.iloc[j, i] = v
    return out


def eval_comp(store, cfg, label, score_mat, start_idx, reb=20, buf=600, out_pickle=None):
    r = run_one_factor(store, make_cfg(cfg, reb, buf), label, precomputed=score_mat,
                       start_idx=start_idx, label=label)
    return r


def main():
    t_start = time.time()
    cfg = {
        "data": {"dir": "/workspace/quantdb_data", "universe": "csi800"},
        "factor": {"preprocess": "zscore", "neutral_size": True, "neutral_ind": True},
        "backtest": {"topk": 100, "buffer": 400, "rebalance_days": 20, "weight_band": 0.05,
                     "warmup": 160, "init_cash": 10000000.0, "commission": 0.0003,
                     "slippage": 0.001, "ma200_timing": False, "bear_exposure": 0.30, "ma_window": 200},
    }
    store = DataStore(cfg["data"]["dir"], universe="csi800", cache_size=80)
    store.init_universe()
    T, N = store.adj_close.shape

    data = {"meta": {}, "fin_main": [], "fin_grid": [], "min_grid": [], "comp_rows": [], "navs": {}, "yearly": {}}
    z_fin = {}
    raw_min_cache = {}
    z_min = {}

    # ================= 第一部分：财务因子 =================
    start_fin = int(np.where(store.dates >= pd.Timestamp("2018-05-02"))[0][0])
    end_fin = T
    data["meta"]["start_fin_date"] = str(store.dates[start_fin].strftime("%Y-%m-%d"))
    data["meta"]["start_fin_idx"] = start_fin
    data["meta"]["end_date"] = str(store.dates[-1].strftime("%Y-%m-%d"))
    print(f"[FIN] common window {store.dates[start_fin].date()} ~ {store.dates[-1].date()} ({end_fin-start_fin} trading days)", flush=True)

    for nm in FIN_NAMES:
        c = make_cfg(cfg, 20, 400)
        r = run_one_factor(store, c, nm, start_idx=start_fin)
        data["fin_main"].append(pack_row(r, "财务因子"))
        raw_o = compute_factor(store._ctx, nm, mask_elig=True)
        z_fin[nm] = std_z(store, raw_o)
        if nm in ("np_q_yoy", "rev_q_yoy", "sue_np_4", "sue_np_8", "sue_pead_combo", "apr_ttm",
                  "ocf_assets_ttm", "fcf_yield", "gm_ttm_chg", "gpmd_q", "holder_chg1", "quality_cash_combo"):
            data["navs"][f"{nm}|r20_b400"] = r["nav"]
            data["yearly"][nm] = r["yearly"]
        print(f"[FIN main] {nm:22s} IC={r['ic_mean']:+.4f} ICIR={r['icir']:+.3f} ex300={r['metrics']['超额年化_vs沪深300']:+.2%} turn={r['metrics']['年化单边换手']:.0%}", flush=True)

    # 同区间老因子基准
    for nm in FIN_BENCH:
        r = run_one_factor(store, make_cfg(cfg, 20, 400), nm, start_idx=start_fin)
        data["fin_main"].append(pack_row(r, "对照老因子"))
        z_fin[nm] = std_z(store, compute_factor(store._ctx, nm, mask_elig=True))
        data["navs"][f"{nm}|r20_b400"] = r["nav"]
        data["yearly"][nm] = r["yearly"]
        print(f"[BENCH fin] {nm:20s} IC={r['ic_mean']:+.4f} ex300={r['metrics']['超额年化_vs沪深300']:+.2%} turn={r['metrics']['年化单边换手']:.0%}", flush=True)

    # 参数网格（4组）
    for reb, buf in [(40, 600), (60, 600), (60, 800)]:
        for nm in FIN_NAMES:
            r = run_one_factor(store, make_cfg(cfg, reb, buf), nm, start_idx=start_fin)
            data["fin_grid"].append(pack_row(r, "财务参数网格"))
        print(f"[FIN grid] reb={reb} buf={buf} done ({time.time()-t_start:.0f}s)", flush=True)

    # 相关性矩阵（21 财务 + 4 代表老因子）
    corr_cols = FIN_NAMES + ["dividend_yield", "bp", "four_low_corr", "amp_div_lowvol"]
    data["corr_fin"] = cross_corr_mat(z_fin, corr_cols, start_fin, end_fin)
    data["corr_fin"].to_csv(f"{OUT}/fin_corr_matrix.csv", encoding="utf-8-sig")

    pd.DataFrame(data["fin_main"]).to_csv(f"{OUT}/fin_main_leaderboard.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(data["fin_grid"]).to_csv(f"{OUT}/fin_param_grid.csv", index=False, encoding="utf-8-sig")

    # 财务复合增量实验：用 z_fin（已方向化+中性化）等权组合，测与 amp_div_lowvol / four_low_corr 融合
    # 按主表表现挑财务内代表性低相关项做预设复合（非全排列寻优）
    combos_fin = {
        "PEAD组(净利同比+营收同比+SUE4)": ["np_q_yoy", "rev_q_yoy", "sue_np_4"],
        "现金流质量组(OCF资产+低应计+FCF)": ["ocf_assets_ttm", "apr_ttm", "fcf_yield"],
        "盈利边际组(SUE4+毛利率TTM变动+资产周转变动)": ["sue_np_4", "gm_ttm_chg", "at_ttm_chg"],
        "红利价值+现金流质量(amp_div_lowvol+现金流组)": ["__amp_div_lowvol__", "ocf_assets_ttm", "apr_ttm", "fcf_yield"],
        "王牌四因子+SUE4+现金流组": ["__four_low_corr__", "sue_np_4", "ocf_assets_ttm", "apr_ttm"],
        "amp_div_lowvol+现金流质量复合": ["__amp_div_lowvol__", "quality_cash_combo"],
    }
    for cname, members in combos_fin.items():
        mats = []
        for m in members:
            if m == "__amp_div_lowvol__":
                mats.append(z_fin["amp_div_lowvol"])
            elif m == "__four_low_corr__":
                mats.append(z_fin["four_low_corr"])
            else:
                mats.append(z_fin[m])
        score = np.nanmean(np.stack(mats, axis=0), axis=0).astype(np.float32)
        score = np.where(np.isfinite(score), score, np.nan)
        for reb, buf in [(20, 400), (40, 600), (60, 600)]:
            r = eval_comp(store, cfg, cname, score, start_fin, reb=reb, buf=buf)
            tag = f"{cname}|r{reb}_b{buf}"
            data["comp_rows"].append(pack_row(r, "财务复合增量", extra_tag=tag, reb=reb, buf=buf))
            data["navs"][tag] = r["nav"]
            data["yearly"][tag] = r["yearly"]
            print(f"[FIN comp] {tag:58s} ex300={r['metrics']['超额年化_vs沪深300']:+.2%} IR={r['metrics']['IR_vs沪深300']:.2f} turn={r['metrics']['年化单边换手']:.0%}", flush=True)
    pd.DataFrame(data["comp_rows"]).to_csv(f"{OUT}/fin_composites.csv", index=False, encoding="utf-8-sig")

    # ================= 第二部分：分钟线因子 =================
    # 找到12个分钟因子全部有 >=500 只可投有效值的首个交易日
    min_raw_dict = {}
    for nm in MIN_NAMES:
        t1 = time.time()
        m = compute_factor(store._ctx, nm, mask_elig=True)
        min_raw_dict[nm] = m
        print(f"[MIN compute] {nm} computed in {time.time()-t1:.1f}s", flush=True)

    min_dates_start = store.dates.get_loc(pd.Timestamp("2026-01-05"))
    valid_rows = []
    for t in range(min_dates_start, T):
        ok_all = all(np.isfinite(min_raw_dict[nm][t]).sum() >= 500 for nm in MIN_NAMES)
        if ok_all:
            valid_rows.append(t)
    start_min = int(valid_rows[0]) if valid_rows else int(np.where(store.dates >= pd.Timestamp("2026-01-28"))[0][0])
    data["meta"]["start_min_date"] = str(store.dates[start_min].strftime("%Y-%m-%d"))
    data["meta"]["start_min_idx"] = start_min
    data["meta"]["min_trading_days"] = int(T - start_min)
    print(f"[MIN] common start {store.dates[start_min].date()} (idx={start_min}), trading days={T-start_min}", flush=True)

    for nm in MIN_NAMES:
        z_min[nm] = std_z(store, min_raw_dict[nm])

    # 网格 reb {5,10,20} x buffer {200,400,600}
    for reb in (5, 10, 20):
        for buf in (200, 400, 600):
            for nm in MIN_NAMES:
                r = run_one_factor(store, make_cfg(cfg, reb, buf), nm, start_idx=start_min)
                data["min_grid"].append(pack_row(r, "分钟因子网格"))
            # 同参数日频对照
            for bn in MIN_BENCH:
                r = run_one_factor(store, make_cfg(cfg, reb, buf), bn, start_idx=start_min)
                data["min_grid"].append(pack_row(r, "同区间日频对照"))
            print(f"[MIN grid] reb={reb} buf={buf} done ({time.time()-t_start:.0f}s)", flush=True)

    pd.DataFrame(data["min_grid"]).to_csv(f"{OUT}/min_param_grid.csv", index=False, encoding="utf-8-sig")

    # 分钟因子额外用 5日持有期全截面 IC（每5日非重叠取样）提高统计观测数
    fwd5 = store.fwd_open_return(5)
    idx5 = np.arange(start_min, T - 7, 5)
    ic5_rows = []
    for nm in MIN_NAMES:
        ics, _, _, _, _ = rank_ic_matrix(z_min[nm], fwd5, idx5)
        ic5_rows.append({
            "因子": nm, "先验方向": FACTORY[nm]["direction"], "观测截面数(每5日非重叠)": len(ics),
            "5日RankIC": float(np.mean(ics)) if len(ics) else np.nan,
            "5日RankICIR": float(np.mean(ics) / np.std(ics, ddof=1)) if len(ics) > 1 else np.nan,
            "IC>0占比": float(np.mean(np.array(ics) > 0)) if len(ics) else np.nan,
        })
    data["min_ic5"] = pd.DataFrame(ic5_rows)
    data["min_ic5"].to_csv(f"{OUT}/min_ic5.csv", index=False, encoding="utf-8-sig")

    # 分钟相关性矩阵
    data["corr_min"] = cross_corr_mat(z_min, MIN_NAMES + ["ideal_amp", "rev20", "vol60"], start_min, end_fin)
    data["corr_min"].to_csv(f"{OUT}/min_corr_matrix.csv", encoding="utf-8-sig")

    # 分钟代表因子净值与组合：选各组代表性因子 + 组合测试（在5/10/20日下统一 b400）
    # 单因子代表净值（b400, reb10）
    for nm in MIN_NAMES:
        r = run_one_factor(store, make_cfg(cfg, 10, 400), nm, start_idx=start_min)
        data["navs"][f"min10|{nm}"] = r["nav"]
    for bn in ["amp_div_lowvol", "four_low_corr", "vol60", "dividend_yield"]:
        r = run_one_factor(store, make_cfg(cfg, 10, 400), bn, start_idx=start_min)
        data["navs"][f"min10|{bn}"] = r["nav"]

    # 预设分钟复合（等权）：聪明钱+APM（开源双雄）、高频反转/量价/聪明钱组合、以及与日频红利低波叠加
    min_combos = {
        "聪明钱+APM": ["smart_money_10", "apm_20"],
        "聪明钱+开盘半小时量占比+尾盘收益反向": ["smart_money_10", "m_open_vol30", "m_tail_ret20"],
        "分钟量价相关+量能切割反转+聪明钱": ["m_pv_corr20", "m_bigvol_rev20", "smart_money_10"],
    }
    min_comp_rows = []
    for cname, mlist in min_combos.items():
        sc = np.nanmean(np.stack([z_min[m] for m in mlist], axis=0), axis=0).astype(np.float32)
        sc = np.where(np.isfinite(sc), sc, np.nan)
        for reb in (5, 10, 20):
            for buf in (200, 400, 600):
                r = eval_comp(store, cfg, cname, sc, start_min, reb=reb, buf=buf)
                tag = f"{cname}|r{reb}_b{buf}"
                min_comp_rows.append(pack_row(r, "分钟复合", extra_tag=tag, reb=reb, buf=buf))
                data["navs"][tag] = r["nav"]
    # 与日频红利低波复合（50/50）看分钟信号能否给主力组合加分
    for cname, mlist in min_combos.items():
        sc_m = np.nanmean(np.stack([z_min[m] for m in mlist], axis=0), axis=0)
        for w_min in (0.3, 0.5):
            sc = (w_min * O.cs_zscore(sc_m) + (1 - w_min) * z_min["amp_div_lowvol"]).astype(np.float32)
            sc = np.where(np.isfinite(sc), sc, np.nan)
            for reb, buf in [(10, 400), (20, 600)]:
                r = eval_comp(store, cfg, f"{cname}×{w_min}+红利低波", sc, start_min, reb=reb, buf=buf)
                tag = f"min_blend|{cname}|w{w_min}|r{reb}_b{buf}"
                min_comp_rows.append(pack_row(r, "分钟+日频融合", extra_tag=tag, reb=reb, buf=buf))
                data["navs"][tag] = r["nav"]
    pd.DataFrame(min_comp_rows).to_csv(f"{OUT}/min_composites.csv", index=False, encoding="utf-8-sig")

    with open(f"{OUT}/report_data.pkl", "wb") as f:
        pickle.dump(data, f)
    print(f"[ALL DONE] elapsed={time.time()-t_start:.0f}s", flush=True)


if __name__ == "__main__":
    main()
