# -*- coding: utf-8 -*-
"""补齐复合组合、相关性矩阵、净值序列落盘，并用官方 run_one_factor 复验注册因子。"""
import copy
import os
import pickle
import time

import numpy as np
import pandas as pd

from lab.data import DataStore
from lab.factors import compute_factor, FACTORY
from lab import ops as O
from lab.evaluate import run_one_factor

OUT = "/workspace/quantdb_lab/output_fin_min"


def make_cfg(cfg, reb=20, buf=400):
    c = copy.deepcopy(cfg)
    c["backtest"]["rebalance_days"] = int(reb)
    c["backtest"]["buffer"] = int(buf)
    c["backtest"]["buffer_by_factor"] = {}
    return c


def pack_row(res, group, extra_tag="", reb=None, buf=None):
    m = res["metrics"]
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
    z = O.preprocess(raw_oriented, store.lnmv, store.ind_codes, method="zscore",
                     neutral_size=True, neutral_ind=True)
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


def main():
    t0 = time.time()
    cfg = {
        "data": {"dir": "/workspace/quantdb_data", "universe": "csi800"},
        "factor": {"preprocess": "zscore", "neutral_size": True, "neutral_ind": True},
        "backtest": {"topk": 100, "buffer": 400, "rebalance_days": 20, "weight_band": 0.05,
                     "warmup": 160, "init_cash": 10000000.0, "commission": 0.0003,
                     "slippage": 0.001, "ma200_timing": False, "bear_exposure": 0.30, "ma_window": 200},
    }
    store = DataStore(cfg["data"]["dir"], universe="csi800", cache_size=80)
    store.init_universe()
    T = len(store.dates)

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

    data = {}
    data["meta"] = {
        "start_fin_date": "2018-05-02",
        "start_fin_idx": int(np.where(store.dates >= pd.Timestamp("2018-05-02"))[0][0]),
        "start_min_date": "2026-01-28",
        "start_min_idx": store.dates.get_loc(pd.Timestamp("2026-01-28")),
        "end_date": str(store.dates[-1].strftime("%Y-%m-%d")),
        "min_trading_days": int(T - store.dates.get_loc(pd.Timestamp("2026-01-28"))),
    }
    start_fin, start_min = data["meta"]["start_fin_idx"], data["meta"]["start_min_idx"]

    # 读入已落盘表格
    data["fin_main"] = pd.read_csv(f"{OUT}/fin_main_leaderboard.csv").to_dict("records")
    data["fin_grid"] = pd.read_csv(f"{OUT}/fin_param_grid.csv").to_dict("records")
    data["min_grid"] = pd.read_csv(f"{OUT}/min_param_grid.csv").to_dict("records")
    data["corr_fin"] = pd.read_csv(f"{OUT}/fin_corr_matrix.csv", index_col=0)
    data["min_ic5"] = pd.read_csv(f"{OUT}/min_ic5.csv")
    data["comp_fin_1"] = pd.read_csv(f"{OUT}/fin_composites.csv").to_dict("records")

    # 基准区间涨跌（解释为什么超额高但绝对收益低）
    bench_rets = {}
    for label, sidx in [("fin", start_fin), ("min", start_min)]:
        bench_rets[label] = {}
        for col in ["沪深300", "中证500", "中证1000"]:
            b = store.bench[{"沪深300": "000300.SH", "中证500": "000905.SH", "中证1000": "000852.SH"}[col]].reindex(store.dates).ffill().values
            seg = b[sidx:]
            # 复合年化
            n_yr = len(seg) / 242.0
            ann = float((seg[-1] / seg[0]) ** (1.0 / n_yr) - 1.0)
            tot = float(seg[-1] / seg[0] - 1.0)
            bench_rets[label][col] = {"累计收益": tot, "年化收益": ann}
    data["bench_rets"] = bench_rets
    print("[bench rets]", bench_rets, flush=True)

    # z 矩阵
    z_fin = {}
    for nm in set(FIN_NAMES + ["dividend_yield", "bp", "vol60", "ivol60", "four_low_corr", "amp_div_lowvol"]):
        z_fin[nm] = std_z(store, compute_factor(store._ctx, nm, mask_elig=True))
    data["navs"], data["yearly"] = {}, {}

    # 财务主表重点净值
    for nm in ["ocf_rev_ttm", "fcf_yield", "apr_ttm", "holder_chg1", "sue_np_4", "quality_cash_combo",
               "four_low_corr", "amp_div_lowvol", "dividend_yield", "bp", "ivol60", "np_q_yoy", "gm_ttm_chg"]:
        r = run_one_factor(store, make_cfg(cfg, 20, 400), nm, start_idx=start_fin)
        data["navs"][f"{nm}|r20_b400"] = r["nav"]
        data["yearly"][nm] = r["yearly"]
    # ocf_rev_ttm 平台期净值
    for reb, buf in [(20, 400), (40, 600), (60, 600), (40, 400), (60, 800)]:
        r = run_one_factor(store, make_cfg(cfg, reb, buf), "ocf_rev_ttm", start_idx=start_fin)
        tag = f"ocf_rev_ttm|r{reb}_b{buf}"
        data["navs"][tag] = r["nav"]
        data["yearly"][tag] = r["yearly"]

    # 官方入口复验注册的新财务复合因子 + 补充围绕 ocf_rev_ttm 的增量组合
    official_rows = []
    for nm in ["cash_flow_trio", "div_amp_cash"]:
        for reb, buf in [(20, 400), (40, 600), (60, 600)]:
            r = run_one_factor(store, make_cfg(cfg, reb, buf), nm, start_idx=start_fin)
            official_rows.append(pack_row(r, "官方注册复合因子"))
            tag = f"{nm}|r{reb}_b{buf}"
            data["navs"][tag] = r["nav"]
            data["yearly"][tag] = r["yearly"]
            print(f"[official] {tag} ex={r['metrics']['超额年化_vs沪深300']:+.2%} IR={r['metrics']['IR_vs沪深300']:.2f} turn={r['metrics']['年化单边换手']:.0%} dd={r['metrics']['最大回撤']:.1%}", flush=True)
    # ocf_rev_ttm 与 four_low_corr / holder 组合（precomputed 截面 z 等权，走 evaluate 内部 preprocess）
    extra_fin_combos = {
        "four_low_corr + ocf_rev_ttm 各半": ["four_low_corr", "ocf_rev_ttm"],
        "four_low_corr + 现金流三剑客 各半": ["four_low_corr", "cash_flow_trio_z"],
        "红利股息率 + ocf_rev_ttm + fcf_yield": ["dividend_yield", "ocf_rev_ttm", "fcf_yield"],
        "amp_div_lowvol + ocf_rev_ttm + holder_chg1": ["amp_div_lowvol", "ocf_rev_ttm", "holder_chg1"],
    }
    z_fin["cash_flow_trio_z"] = std_z(store, compute_factor(store._ctx, "cash_flow_trio", mask_elig=True))
    extra_rows = []
    for cname, ms in extra_fin_combos.items():
        sc = np.nanmean(np.stack([z_fin[m] for m in ms], axis=0), axis=0).astype(np.float32)
        sc = np.where(np.isfinite(sc), sc, np.nan)
        for reb, buf in [(20, 400), (40, 600), (60, 600)]:
            r = run_one_factor(store, make_cfg(cfg, reb, buf), cname, precomputed=sc, start_idx=start_fin)
            tag = f"{cname}|r{reb}_b{buf}"
            extra_rows.append(pack_row(r, "现金流增量组合", extra_tag=tag, reb=reb, buf=buf))
            data["navs"][tag] = r["nav"]
            print(f"[extra fin comp] {tag} ex={r['metrics']['超额年化_vs沪深300']:+.2%} IR={r['metrics']['IR_vs沪深300']:.2f} turn={r['metrics']['年化单边换手']:.0%} dd={r['metrics']['最大回撤']:.1%}", flush=True)
    data["official_fin_comp"] = official_rows
    data["extra_fin_comp"] = extra_rows
    pd.DataFrame(official_rows).to_csv(f"{OUT}/official_fin_composites.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(extra_rows).to_csv(f"{OUT}/extra_fin_composites.csv", index=False, encoding="utf-8-sig")
    # 合并第一阶段的 comp_fin_1 净值（挑重要几条补算，省时间）
    for label in ["红利价值+现金流质量(amp_div_lowvol+现金流组)|r20_b400",
                  "王牌四因子+SUE4+现金流组|r20_b400",
                  "amp_div_lowvol+现金流质量复合|r60_b600"]:
        cname, rb = label.rsplit("|", 1)
        reb, buf = int(rb.split("_b")[0][1:]), int(rb.split("_b")[1])
        # 直接用已存 official 或重算对应 precomputed 太细，略过非核心净值（报告用 official/extra 净值画图）
    # 相关性：把官方复合也加入财务相关性展示副本

    # ================= 分钟部分：z_min、相关性、复合与净值 =================
    min_raw = {}
    z_min = {}
    for nm in MIN_NAMES:
        min_raw[nm] = compute_factor(store._ctx, nm, mask_elig=True)
        z_min[nm] = std_z(store, min_raw[nm])
    for extra in ["ideal_amp", "rev20", "vol60", "dividend_yield", "amp_div_lowvol", "four_low_corr"]:
        z_min[extra] = std_z(store, compute_factor(store._ctx, extra, mask_elig=True))

    data["corr_min"] = cross_corr_mat(z_min, MIN_NAMES + ["ideal_amp", "rev20", "vol60"], start_min, T)
    data["corr_min"].to_csv(f"{OUT}/min_corr_matrix.csv", encoding="utf-8-sig")
    print(f"[min corr] done at {time.time()-t0:.0f}s", flush=True)

    # 相关性查看：m_open_vol30 与 vol60 / dividend_yield / m_rv20 的相关
    print("corr(m_open_vol30, vol60)=", data["corr_min"].loc["m_open_vol30", "vol60"], flush=True)

    # 代表分钟单因子与基准在 r10_b400 净值
    for nm in MIN_NAMES + ["amp_div_lowvol", "four_low_corr", "dividend_yield", "vol60"]:
        r = run_one_factor(store, make_cfg(cfg, 10, 400), nm, start_idx=start_min)
        data["navs"][f"min10|{nm}"] = r["nav"]
    # 重点分钟因子多参数净值（用于平台期说明）
    for nm in ["m_open_vol30", "m_bigvol_rev20", "m_rv20"]:
        for reb, buf in [(5, 200), (10, 400), (20, 400), (20, 600)]:
            r = run_one_factor(store, make_cfg(cfg, reb, buf), nm, start_idx=start_min)
            data["navs"][f"{nm}|r{reb}_b{buf}"] = r["nav"]

    min_combos = {
        "文献组合：聪明钱+APM": ["smart_money_10", "apm_20"],
        "本轮有效组：早盘低拥挤+分钟量能反转": ["m_open_vol30", "m_bigvol_rev20"],
        "本轮低波组：早盘低拥挤+高频低波RV": ["m_open_vol30", "m_rv20"],
        "三合一：早盘低拥挤+量能反转+高频低波": ["m_open_vol30", "m_bigvol_rev20", "m_rv20"],
    }
    min_comp_rows = []
    for cname, mlist in min_combos.items():
        sc = np.nanmean(np.stack([z_min[m] for m in mlist], axis=0), axis=0).astype(np.float32)
        sc = np.where(np.isfinite(sc), sc, np.nan)
        for reb in (5, 10, 20):
            for buf in (200, 400, 600):
                r = run_one_factor(store, make_cfg(cfg, reb, buf), cname, precomputed=sc, start_idx=start_min)
                tag = f"{cname}|r{reb}_b{buf}"
                min_comp_rows.append(pack_row(r, "分钟复合", extra_tag=tag, reb=reb, buf=buf))
                data["navs"][tag] = r["nav"]
    # 与红利低波融合（50/50 与 30/70）
    for cname, mlist in min_combos.items():
        sc_m = np.nanmean(np.stack([z_min[m] for m in mlist], axis=0), axis=0)
        for w_min in (0.3, 0.5):
            sc = (w_min * O.cs_zscore(sc_m) + (1 - w_min) * z_min["amp_div_lowvol"]).astype(np.float32)
            sc = np.where(np.isfinite(sc), sc, np.nan)
            for reb, buf in [(10, 400), (20, 600)]:
                r = run_one_factor(store, make_cfg(cfg, reb, buf), f"{cname}×{w_min}+红利低波", precomputed=sc, start_idx=start_min)
                tag = f"min_blend|{cname}|w{w_min}|r{reb}_b{buf}"
                min_comp_rows.append(pack_row(r, "分钟+红利低波融合", extra_tag=tag, reb=reb, buf=buf))
                data["navs"][tag] = r["nav"]
    # 融合基准本身在 r10b400 / r20b600 的精确对照
    for reb, buf in [(10, 400), (20, 600)]:
        r = run_one_factor(store, make_cfg(cfg, reb, buf), "amp_div_lowvol", start_idx=start_min)
        data["navs"][f"amp_div_lowvol|r{reb}_b{buf}"] = r["nav"]

    data["min_comp_rows"] = min_comp_rows
    pd.DataFrame(min_comp_rows).to_csv(f"{OUT}/min_composites.csv", index=False, encoding="utf-8-sig")

    # 保存财务相关性补充矩阵（含注册复合 cash_flow_trio）
    data["corr_fin2"] = cross_corr_mat({**z_fin, "cash_flow_trio": z_fin["cash_flow_trio_z"]},
                                      ["ocf_rev_ttm", "fcf_yield", "apr_ttm", "holder_chg1", "sue_np_4", "cash_flow_trio",
                                       "dividend_yield", "four_low_corr", "amp_div_lowvol"], start_fin, T)
    data["corr_fin2"].to_csv(f"{OUT}/fin_corr_key.csv", encoding="utf-8-sig")

    with open(f"{OUT}/report_data.pkl", "wb") as f:
        pickle.dump(data, f)
    print(f"[PART2 DONE] elapsed={time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
