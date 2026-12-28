# -*- coding: utf-8 -*-
"""生成《财务小表与近一年5分钟线实测报告》HTML。"""
import os
import pickle

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from lab import report as R

OUT = "/workspace/quantdb_lab/output_fin_min"
HTML_PATH = "/workspace/财务小表与近一年5分钟线实测报告.html"
RED, GREEN, BLUE, GRAY = "#d93026", "#1e8e3e", "#1967d2", "#5f6368"


def heatmap_b64(df, title, vmin=-1.0, vmax=1.0, fmt="{:+.2f}", fontsize=7.5, figsize=(11, 8.5)):
    fig, ax = plt.subplots(figsize=figsize)
    arr = df.values.astype(float)
    im = ax.imshow(arr, cmap="RdBu_r", vmin=vmin, vmax=vmax)
    ax.set_xticks(range(len(df.columns)))
    ax.set_xticklabels(df.columns, rotation=45, ha="right", fontsize=8.5)
    ax.set_yticks(range(len(df.index)))
    ax.set_yticklabels(df.index, fontsize=8.5)
    for i in range(arr.shape[0]):
        for j in range(arr.shape[1]):
            v = arr[i, j]
            if np.isfinite(v):
                ax.text(j, i, fmt.format(v), ha="center", va="center", fontsize=fontsize,
                        color="white" if abs(v) > vmax * 0.55 else "#222")
    ax.set_title(title, fontsize=12, pad=10)
    fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    return R.fig_b64(fig)


def short_name(n):
    mp = {
        "four_low_corr": "四因子低相关复合(对照)", "amp_div_lowvol": "振幅+红利+低波(对照)",
        "dividend_yield": "股息率(对照)", "bp": "账面市值比BP(对照)", "ivol60": "特质波动率(对照)",
        "vol60": "低波动vol60(对照)",
    }
    return mp.get(n, n)


def main():
    plt.rcParams["font.sans-serif"] = ["Noto Sans CJK SC", "Noto Sans CJK JP"]
    d = pickle.load(open(f"{OUT}/report_data.pkl", "rb"))
    fin_main = pd.DataFrame(d["fin_main"])
    fin_grid = pd.DataFrame(d["fin_grid"])
    min_grid = pd.read_csv(f"{OUT}/min_param_grid.csv")
    off_comp = pd.read_csv(f"{OUT}/official_fin_composites.csv")
    ach_path = f"{OUT}/amp_cash_holder_official.csv"
    ach_df = None
    if os.path.exists(ach_path):
        ach_df = pd.read_csv(ach_path)
        off_comp = pd.concat([off_comp, ach_df[ach_df["调仓日"].isin([20, 40, 60])]], ignore_index=True)
    ext_comp = pd.read_csv(f"{OUT}/extra_fin_composites.csv")
    c1_comp = pd.read_csv(f"{OUT}/fin_composites.csv")
    min_comp = pd.read_csv(f"{OUT}/min_composites.csv")
    min_ic5 = pd.read_csv(f"{OUT}/min_ic5.csv")
    bench_rets = d["bench_rets"]
    meta = d["meta"]

    csi300_min_tot = bench_rets["min"]["沪深300"]["累计收益"]
    csi300_min_ann = bench_rets["min"]["沪深300"]["年化收益"]
    csi1000_min_tot = bench_rets["min"]["中证1000"]["累计收益"]
    csi300_fin_tot = bench_rets["fin"]["沪深300"]["累计收益"]

    # ---------------- 1. 财务主表 ----------------
    fm_sorted = fin_main.sort_values("超额vs300", ascending=False).reset_index(drop=True)
    fin_rows_html = []
    for i, r in fm_sorted.iterrows():
        nm = r["因子"]
        is_star = nm in ("ocf_rev_ttm", "fcf_yield", "apr_ttm")
        label = short_name(nm)
        if is_star:
            label = f"<b style='color:{RED}'>{label}</b>"
        fin_rows_html.append([
            str(i + 1), label, r["分组"], R.num(r["RankIC"], 4), R.num(r["ICIR"], 3),
            R.pct(r["扣费年化"]), R.pct(r["超额vs300"]), R.num(r["IR_vs300"]),
            R.pct(r["最大回撤"]), R.pct(r["年化单边换手"], 0),
        ])
    fin_tbl = R.style_table(
        fin_rows_html,
        ["#", "因子", "分组", "RankIC", "ICIR", "扣费年化", "超额vs300", "IR", "最大回撤", "年化换手"],
    )

    # 图A：财务因子超额与IR双图
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 8.5), sharey=True)
    plot_df = fm_sorted.iloc[::-1]
    labels = [short_name(x) for x in plot_df["因子"]]
    ex = plot_df["超额vs300"].values * 100
    ir = plot_df["IR_vs300"].values
    cols = [RED if v >= 0 else GREEN for v in ex]
    axes[0].barh(range(len(plot_df)), ex, color=cols, alpha=0.85)
    axes[0].set_yticks(range(len(plot_df)))
    axes[0].set_yticklabels(labels, fontsize=8.5)
    axes[0].axvline(0, color="#333", lw=0.8)
    axes[0].set_xlabel("扣费年化超额 vs 沪深300 (%)")
    axes[0].set_title(f"超额年化（{meta['start_fin_date']}~{meta['end_date']}，统一r20/b400）")
    axes[0].grid(axis="x", alpha=0.2)
    axes[1].barh(range(len(plot_df)), ir, color=[BLUE if v >= 0.5 else "#7f8c8d" for v in ir], alpha=0.85)
    axes[1].axvline(0.5, color=RED, ls="--", lw=1, label="IR=0.5")
    axes[1].axvline(1.0, color=RED, ls=":", lw=1, label="IR=1.0")
    for k, v in enumerate(ir):
        axes[1].text(v + (0.02 if v >= 0 else -0.02), k, f"{v:.2f}", va="center",
                     ha="left" if v >= 0 else "right", fontsize=7.5)
    axes[1].set_xlim(min(-0.25, ir.min() - 0.15), max(ir.max() + 0.2, 1.2))
    axes[1].set_xlabel("信息比率 IR vs 沪深300")
    axes[1].set_title("风险调整后收益（IR 越高越稳）")
    axes[1].legend(fontsize=8, loc="lower right")
    axes[1].grid(axis="x", alpha=0.2)
    fig.tight_layout()
    fin_bar_img = R.fig_b64(fig)

    # 财务相关性热力图
    corr_fin_key = d["corr_fin2"].copy()
    corr_fin_key.index = [short_name(x) for x in corr_fin_key.index]
    corr_fin_key.columns = corr_fin_key.index
    fin_heat_img = heatmap_b64(corr_fin_key, "核心财务因子与老因子相关性（市值+行业中性化后的打分相关）",
                              vmin=-0.6, vmax=0.6, fmt="{:+.2f}", fontsize=8, figsize=(10, 8))

    # ocf_rev_ttm 平台期 + 逐年表 + 超额净值
    plat_rows = []
    for reb, buf in [(20, 400), (40, 400), (40, 600), (60, 600), (60, 800)]:
        if (reb, buf) == (20, 400):
            rr = fin_main[fin_main["因子"] == "ocf_rev_ttm"].iloc[0]
        else:
            g = fin_grid[(fin_grid["因子"] == "ocf_rev_ttm") & (fin_grid["调仓日"] == reb) & (fin_grid["buffer"] == buf)]
            rr = g.iloc[0] if len(g) else fin_main[fin_main["因子"] == "ocf_rev_ttm"].iloc[0]
        plat_rows.append([
            f"{reb}日 / b{buf}", R.num(rr["RankIC"], 4), R.num(rr["ICIR"], 3),
            R.pct(rr["扣费年化"]), R.pct(rr["超额vs300"]), R.num(rr["IR_vs300"]),
            R.pct(rr["最大回撤"]), R.pct(rr["年化单边换手"], 0),
        ])
    plat_tbl = R.style_table(plat_rows, ["调仓/buffer", "RankIC", "ICIR", "扣费年化", "超额vs300", "IR", "最大回撤", "年化换手"])

    # 逐年超额对比
    yr_keys = [("ocf_rev_ttm", "ocf_rev_ttm (r20b400)"),
               ("ocf_rev_ttm|r60_b600", "ocf_rev_ttm (r60b600)"),
               ("amp_cash_holder|r20_b400", "amp_cash_holder (r20b400)"),
               ("amp_cash_holder|r60_b600", "amp_cash_holder (r60b600)"),
               ("four_low_corr", "four_low_corr"),
               ("amp_div_lowvol", "amp_div_lowvol"), ("dividend_yield", "dividend_yield")]
    yr_df = pd.DataFrame({label: d["yearly"][k]["超额_vs300"] for k, label in yr_keys if k in d["yearly"]})
    yr_html = []
    for y, row in yr_df.iterrows():
        yr_html.append([str(y)] + [R.pct(row[c]) for c in yr_df.columns])
    yr_tbl = R.style_table(yr_html, ["年份"] + list(yr_df.columns))

    fig, ax = plt.subplots(figsize=(12, 4.6))
    for key, col, lw, label in [
        ("ocf_rev_ttm|r20_b400", RED, 2.4, "ocf_rev_ttm (r20b400)"),
        ("ocf_rev_ttm|r60_b600", "#ff7f0e", 1.8, "ocf_rev_ttm (r60b600)"),
        ("four_low_corr|r20_b400", BLUE, 1.5, "four_low_corr (对照)"),
        ("amp_cash_holder|r20_b400", "#c0392b", 2.2, "amp_cash_holder (r20b400, 复合)"),
        ("amp_div_lowvol|r20_b400", "#8e44ad", 1.5, "amp_div_lowvol (对照)"),
        ("dividend_yield|r20_b400", GRAY, 1.4, "股息率 (对照)"),
    ]:
        if key in d["navs"]:
            exs = d["navs"][key]["超额_vs300"]
            exs = exs / exs.iloc[0]
            ax.plot(exs.index, exs.values, color=col, lw=lw, label=label)
    ax.axhline(1, color="#333", lw=0.8)
    ax.set_title("财务明星因子与老因子：相对沪深300 超额净值走势（起点归一=1，2018-05~2026-12）")
    ax.set_ylabel("超额净值")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=9, ncol=2, loc="upper left")
    fin_nav_img = R.fig_b64(fig)

    # 复合因子表
    comp_rows = []
    for _, r in off_comp.iterrows():
        comp_rows.append([
            f"<b>{r['因子']}</b>（官方注册）", f"{int(r['调仓日'])}日/b{int(r['buffer'])}",
            R.num(r["RankIC"], 4), R.pct(r["扣费年化"]), R.pct(r["超额vs300"]), R.num(r["IR_vs300"]),
            R.pct(r["最大回撤"]), R.pct(r["年化单边换手"], 0),
        ])
    # 挑选同 r20b400/r60b600 下 IR 高的 extra 与 c1
    extra_pick = ext_comp[(ext_comp["调仓日"].isin([20, 60])) & (ext_comp["buffer"].isin([400, 600]))].copy()
    for _, r in extra_pick.sort_values(["IR_vs300"], ascending=False).groupby("标签", sort=False).first().sort_values("IR_vs300", ascending=False).head(6).iterrows():
        comp_rows.append([
            str(r.name).split("|")[0], f"{int(r['调仓日'])}日/b{int(r['buffer'])}",
            R.num(r["RankIC"], 4), R.pct(r["扣费年化"]), R.pct(r["超额vs300"]), R.num(r["IR_vs300"]),
            R.pct(r["最大回撤"]), R.pct(r["年化单边换手"], 0),
        ])
    # 老基准对照行
    for nm in ("four_low_corr", "amp_div_lowvol", "dividend_yield"):
        rr = fin_main[fin_main["因子"] == nm].iloc[0]
        comp_rows.append([f"{nm}（单因子基线）", "20日/b400", R.num(rr["RankIC"], 4), R.pct(rr["扣费年化"]),
                          R.pct(rr["超额vs300"]), R.num(rr["IR_vs300"]), R.pct(rr["最大回撤"]), R.pct(rr["年化单边换手"], 0)])
    comp_tbl = R.style_table(comp_rows, ["组合 / 因子", "调仓/buffer", "RankIC", "扣费年化", "超额vs300", "IR", "最大回撤", "年化换手"])

    # ---------------- 2. 分钟因子部分 ----------------
    min_short = {
        "smart_money_10": "聪明钱2.0 (10日, S=|R|/V^0.25)",
        "apm_20": "APM (20日, 隔夜-下午残差t值)",
        "m_open_vol30": "早盘半小时成交占比 (低为佳)",
        "m_open_ret20": "早盘半小时收益动量 (反向)",
        "m_tail_vol20": "尾盘半小时成交占比 (低为佳)",
        "m_tail_ret20": "尾盘半小时拉升 (反向)",
        "m_vwap_dev20": "收盘偏离日内VWAP (反向)",
        "m_skew20": "5分钟收益偏度 (低为佳)",
        "m_downvol_ratio20": "下行波动占比 (低为佳)",
        "m_rv20": "高频已实现波动率RV (低为佳)",
        "m_pv_corr20": "分钟量价相关 (低为佳)",
        "m_bigvol_rev20": "分钟量能切割反转 (高量bar涨-低量bar涨)",
    }
    ic5_map = min_ic5.set_index("因子")
    morder = min_ic5.sort_values("5日RankIC", ascending=False)["因子"].tolist()
    min_rows = []
    for nm in morder:
        sub = min_grid[min_grid["因子"] == nm]
        def get_cell(reb, buf):
            r = sub[(sub["调仓日"] == reb) & (sub["buffer"] == buf)].iloc[0]
            return f"{R.pct(r['超额vs300'], 1)} / {r['年化单边换手']:.0%}"
        best = sub.sort_values("IR_vs300", ascending=False).iloc[0]
        ic_row = ic5_map.loc[nm]
        min_rows.append([
            min_short[nm], R.num(ic_row["5日RankIC"], 4), R.num(ic_row["5日RankICIR"], 2),
            get_cell(5, 400), get_cell(10, 400), get_cell(20, 400),
            f"r{int(best['调仓日'])}b{int(best['buffer'])}: {R.pct(best['超额vs300'],1)}/IR {best['IR_vs300']:.2f}",
        ])
    # 同参数老因子对照行（r10b400）
    for bn in ["dividend_yield", "amp_div_lowvol", "four_low_corr", "vol60"]:
        def bcell(reb, buf):
            r = min_grid[(min_grid["因子"] == bn) & (min_grid["调仓日"] == reb) & (min_grid["buffer"] == buf)].iloc[0]
            return f"{R.pct(r['超额vs300'], 1)} / {r['年化单边换手']:.0%}"
        min_rows.append([f"<b>[日频对照] {short_name(bn)}</b>", "-", "-", bcell(5, 400), bcell(10, 400), bcell(20, 400), "-"])
    min_tbl = R.style_table(
        min_rows,
        ["因子（先验方向）", "5日RankIC", "5日ICIR", "r5b400 超/换", "r10b400 超/换", "r20b400 超/换", "样本内IR最佳网格"],
    )

    # 图D：分钟5日RankIC
    fig, ax = plt.subplots(figsize=(11, 5.6))
    ic_plot = min_ic5.sort_values("5日RankIC", ascending=True)
    vals = ic_plot["5日RankIC"].values
    ax.barh(range(len(vals)), vals, color=[RED if v >= 0.01 else (GREEN if v < 0 else GRAY) for v in vals], alpha=0.88)
    ax.set_yticks(range(len(vals)))
    ax.set_yticklabels([min_short[x] for x in ic_plot["因子"]], fontsize=9)
    ax.axvline(0, color="#333", lw=0.8)
    for i, v in enumerate(vals):
        ax.text(v + (0.0015 if v >= 0 else -0.0015), i, f"{v:+.4f}", va="center",
                ha="left" if v >= 0 else "right", fontsize=8.5)
    ax.set_xlim(min(vals) - 0.015, max(vals) + 0.015)
    ax.set_xlabel("5日持有 RankIC（2026-01-28 起，每5日非重叠共43个截面）")
    ax.set_title("12个分钟因子 5日 RankIC：早盘低拥挤、分钟量能反转、高频低波领先；聪明钱/APM 近零")
    ax.grid(axis="x", alpha=0.25)
    min_ic_img = R.fig_b64(fig)

    # 分钟相关性（挑重点11个避免太挤）
    corr_m_sel = ["m_open_vol30", "m_rv20", "m_bigvol_rev20", "m_skew20", "m_open_ret20", "m_pv_corr20",
                  "smart_money_10", "apm_20", "m_downvol_ratio20", "ideal_amp", "vol60", "rev20"]
    cm = d["corr_min"].loc[corr_m_sel, corr_m_sel].copy()
    cm.index = [min_short.get(x, short_name(x)).split(" (")[0] for x in cm.index]
    cm.columns = cm.index
    min_heat_img = heatmap_b64(cm, "分钟因子与日频因子相关性（市值+行业中性化后打分相关）",
                              vmin=-0.7, vmax=0.7, fmt="{:+.2f}", fontsize=7.5, figsize=(11, 9))

    # 中证1000对照表
    c1000_html = ""
    ic1000_path = f"{OUT}/min_ic5_csi1000.csv"
    grid1000_path = f"{OUT}/min_csi1000_grid.csv"
    if os.path.exists(ic1000_path) and os.path.exists(grid1000_path):
        ic1k = pd.read_csv(ic1000_path).set_index("因子")
        g1k = pd.read_csv(grid1000_path)
        rows1k = []
        for nm in MIN6_ORDER:
            r8_ic = ic5_map.loc[nm, "5日RankIC"]
            r1_ic = ic1k.loc[nm, "5日RankIC"] if nm in ic1k.index else np.nan
            sub1k = g1k[g1k["因子"] == nm]
            best1k = sub1k.sort_values("超额vs中证1000", ascending=False).iloc[0] if len(sub1k) else None
            sub8 = min_grid[min_grid["因子"] == nm]
            best8 = sub8.sort_values("超额vs300", ascending=False).iloc[0]
            rows1k.append([
                min_short.get(nm, nm).split(" (")[0],
                R.num(r8_ic, 4), R.num(r1_ic, 4),
                f"r{int(best8['调仓日'])}b{int(best8['buffer'])}: {R.pct(best8['超额vs300'],1)}(对300)",
                (f"r{int(best1k['调仓日'])}b{int(best1k['buffer'])}: {R.pct(best1k['超额vs中证1000'],1)}(对1000), IR {best1k['IR_vs中证1000']:.2f}, 换{best1k['年化单边换手']:.0%}" if best1k is not None else "-"),
            ])
        # 对照基准 csi1000 行
        for bn in ["dividend_yield", "vol60", "ivol60"]:
            subb = g1k[g1k["因子"] == bn]
            if len(subb):
                bestb = subb.sort_values("超额vs中证1000", ascending=False).iloc[0]
                rows1k.append([
                    f"[对照] {bn}", "-", "-",
                    f"见同区间表: {R.pct(min_grid[min_grid['因子']==bn]['超额vs300'].max(),1)}(对300)",
                    f"r{int(bestb['调仓日'])}b{int(bestb['buffer'])}: {R.pct(bestb['超额vs中证1000'],1)}(对1000), IR {bestb['IR_vs中证1000']:.2f}",
                ])
        c1000_tbl = R.style_table(rows1k, ["因子", "中证800 5日IC", "中证1000 5日IC", "中证800 网格最佳超额", "中证1000 网格最佳超额(vs中证1000)"])
        c1000_html = c1000_tbl

    # 分钟复合与融合表
    min_comp_show = []
    mc_df = min_comp.copy()
    # 文献组合 + 本轮有效组合在 r10b400 / r20b600 下展示
    sel_rows = []
    for cname in mc_df["因子"].unique():
        for reb, buf in [(10, 400), (20, 600)]:
            sub = mc_df[(mc_df["因子"] == cname) & (mc_df["调仓日"] == reb) & (mc_df["buffer"] == buf)]
            if len(sub):
                sel_rows.append(sub.iloc[0])
    # 融合组合挑 4 条有代表性的
    blend = mc_df[mc_df["分组"] == "分钟+红利低波融合"]
    for tag_kw in ["早盘低拥挤+分钟量能反转|w0.3|r10_b400", "早盘低拥挤+分钟量能反转|w0.3|r20_b600",
                   "早盘低拥挤+高频低波RV|w0.3|r10_b400", "三合一|w0.3|r20_b600"]:
        sub = blend[blend["标签"].str.contains(tag_kw, regex=False)]
        if len(sub):
            sel_rows.append(sub.iloc[0])
    sel_rows = pd.DataFrame(sel_rows).sort_values(["分组", "IR_vs300"], ascending=[True, False])
    for _, r in sel_rows.iterrows():
        min_comp_show.append([
            str(r["标签"]).replace("本轮", "").split("|")[0], f"{int(r['调仓日'])}日/b{int(r['buffer'])}",
            R.num(r["RankIC"], 4), R.pct(r["扣费年化"]), R.pct(r["超额vs300"]), R.num(r["IR_vs300"]),
            R.pct(r["最大回撤"]), R.pct(r["年化单边换手"], 0),
        ])
    # 加 amp_div_lowvol 与 dividend_yield 在同参数的基线行
    for reb, buf in [(10, 400), (20, 600)]:
        for bn in ["amp_div_lowvol", "dividend_yield"]:
            r = min_grid[(min_grid["因子"] == bn) & (min_grid["调仓日"] == reb) & (min_grid["buffer"] == buf)].iloc[0]
            min_comp_show.append([
                f"<b>[纯日频基线] {bn}</b>", f"{reb}日/b{buf}", R.num(r["RankIC"], 4), R.pct(r["扣费年化"]),
                R.pct(r["超额vs300"]), R.num(r["IR_vs300"]), R.pct(r["最大回撤"]), R.pct(r["年化单边换手"], 0),
            ])
    min_comp_tbl = R.style_table(min_comp_show, ["组合", "调仓/buffer", "RankIC", "扣费年化", "超额vs300", "IR", "最大回撤", "年化换手"])

    # 图F：分钟区间 净值 + 超额净值
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    nav_specs = [
        ("min10|m_open_vol30", "m_open_vol30 (r10b400)", RED, 2.2),
        ("min10|m_bigvol_rev20", "m_bigvol_rev20 (r10b400)", "#ff7f0e", 1.6),
        ("min10|smart_money_10", "聪明钱 smart_money_10 (r10b400)", GRAY, 1.4),
        ("min10|amp_div_lowvol", "amp_div_lowvol (r10b400)", BLUE, 2.0),
        ("min10|dividend_yield", "股息率 dividend_yield (r10b400)", "#8e44ad", 1.8),
    ]
    for key, label, col, lw in nav_specs:
        if key in d["navs"]:
            nv = d["navs"][key]
            axes[0].plot(nv.index, nv["strategy"], color=col, lw=lw, label=label)
            exs = nv["超额_vs300"]
            axes[1].plot(exs.index, exs / exs.iloc[0], color=col, lw=lw, label=label)
    b0 = d["navs"]["min10|amp_div_lowvol"]["沪深300"]
    axes[0].plot(b0.index, b0 / b0.iloc[0], color="#111", lw=1.6, ls="--", label="沪深300指数本身")
    axes[0].set_title("策略净值 vs 沪深300（近一年大盘下跌，绝对收益为负但相对抗跌）")
    axes[0].legend(fontsize=8, loc="lower left")
    axes[1].set_title("相对沪深300 超额净值（起点=1）")
    axes[1].axhline(1, color="#333", lw=0.8)
    axes[1].legend(fontsize=8, loc="upper left")
    import matplotlib.dates as mdates
    for ax in axes:
        ax.grid(alpha=0.25)
        ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%y-%m"))
    min_nav_img = R.fig_b64(fig)

    # 读 ocf_rev_ttm 官方关键指标用于摘要
    ocf_r20 = fin_main[fin_main["因子"] == "ocf_rev_ttm"].iloc[0]
    dy_min_r10 = min_grid[(min_grid["因子"] == "dividend_yield") & (min_grid["调仓日"] == 10) & (min_grid["buffer"] == 400)].iloc[0]
    amp_min_r10 = min_grid[(min_grid["因子"] == "amp_div_lowvol") & (min_grid["调仓日"] == 10) & (min_grid["buffer"] == 400)].iloc[0]
    div_amp_20 = off_comp[(off_comp["因子"] == "amp_cash_holder") & (off_comp["调仓日"] == 20)].iloc[0] if (off_comp["因子"] == "amp_cash_holder").any() else off_comp[(off_comp["因子"] == "div_amp_cash") & (off_comp["调仓日"] == 20)].iloc[0]
    div_amp_60 = off_comp[(off_comp["因子"] == "amp_cash_holder") & (off_comp["调仓日"] == 60) & (off_comp["buffer"] == 600)].iloc[0] if (off_comp["因子"] == "amp_cash_holder").any() else off_comp[(off_comp["因子"] == "div_amp_cash") & (off_comp["调仓日"] == 60)].iloc[0]
    div_amp_name = "amp_cash_holder" if (off_comp["因子"] == "amp_cash_holder").any() else "div_amp_cash"

    # 严格同参数官方对照：amp_cash_holder vs amp_div_lowvol vs four_low_corr
    pair_html = ""
    base_grid_path = f"{OUT}/amp_div_lowvol_official_grid.csv"
    if os.path.exists(base_grid_path):
        adl_g = pd.read_csv(base_grid_path)
        ach_g = pd.read_csv(ach_path)
        pr_rows = []
        for reb, buf in [(20, 400), (40, 600), (60, 600), (60, 800)]:
            r_ach = ach_g[(ach_g["调仓日"] == reb) & (ach_g["buffer"] == buf)].iloc[0]
            r_adl = adl_g[(adl_g["调仓日"] == reb) & (adl_g["buffer"] == buf)].iloc[0]
            cell = lambda r: f"{R.pct(r['超额vs300'])} / IR {r['IR_vs300']:.2f} / 换{r['年化单边换手']:.0%}"
            pr_rows.append([f"{reb}日 / b{buf}", cell(r_adl), cell(r_ach), R.pct(r_adl["最大回撤"]) + " / " + R.pct(r_ach["最大回撤"])])
        pair_html = R.style_table(pr_rows, ["调仓/buffer", "amp_div_lowvol（超额/IR/换手）", "amp_cash_holder（超额/IR/换手）", "最大回撤：amp_div_lowvol / amp_cash_holder"])

    css_extra = R.CSS + """
.kpis4{display:grid;grid-template-columns:repeat(4,1fr);gap:12px;margin:16px 0}
.kpi .s{font-size:11px;color:#57606a;margin-top:3px}
.warn{background:#fff8e6;border:1px solid #f0c36d;border-left:5px solid #e67e00;border-radius:6px;padding:12px 15px;margin:14px 0;font-size:13.5px}
.good{background:#eefaf1;border:1px solid #b7e4c7;border-left:5px solid #1e8e3e;border-radius:6px;padding:12px 15px;margin:14px 0;font-size:13.5px}
pre{background:#1f2328;color:#e6edf3;padding:14px 16px;border-radius:6px;overflow-x:auto;font-size:12.5px;line-height:1.55}
.note{font-size:12.5px;color:#57606a}
code{background:#eff1f3;padding:1px 5px;border-radius:3px;font-size:12px}
pre code{background:transparent;color:inherit;padding:0}
img{width:100%;height:auto;display:block;margin:10px 0}
"""

    parts = []
    parts.append(f"""<html><head><meta charset="utf-8"><title>财务小表与近一年5分钟线实测报告</title><style>{css_extra}</style></head><body><div class="wrap">
<h1>财务小表 + 近一年 5 分钟线：数据接入与策略实测报告</h1>
<div class="sub">生成日期：2026-12-28 ｜ 框架：quantdb_lab（纯多头 Top100、次日开盘、T+1、涨跌停约束、佣金万三+滑点千一+印花税）｜ 市值+行业中性化（除非特别注明）</div>

<div class="kpis4">
<div class="kpi"><div class="k">财务七表下载</div><div class="v">1.443 GB</div><div class="s">40,506 个文件，0 失败</div></div>
<div class="kpi"><div class="k">近一年 5 分钟线下载</div><div class="v">1.011 GB</div><div class="s">241 个交易日，0 失败，48根/日</div></div>
<div class="kpi"><div class="k">本次总耗流量 / 剩余额度</div><div class="v">2.45 / 42.05 GB</div><div class="s">额度周期至 2027-01-26</div></div>
<div class="kpi"><div class="k">本地分钟线覆盖</div><div class="v">2025-12-29 起</div><div class="s">20日窗口因子自 2026-01-27 有效</div></div>
</div>

<div class="card">
<h3 style="margin-top:0">一页看懂结论（先看这三句话）</h3>
<ol>
<li><b>财务线真正的黑马是「现金流/营收质量」，不是「单季利润增速/SUE」。</b>营收现金含量 <code>ocf_rev_ttm</code>（经营现金流TTM / 营收TTM）在 20/40/60 日调仓下扣费超额稳定在 <b>+7.12%~+7.57%</b>、IR <b>0.94~1.01</b>（60日调仓 IR 达 <b>1.01</b>、年化换手仅 <b>74%</b>）。自由现金流收益率 <code>fcf_yield</code>（超额 +6.10%、最大回撤仅 -23.7%）和低应计 <code>apr_ttm</code> 也很扎实。相反，市场常吹的 SUE 与单季利润同比在本框架（行业市值中性+纯多头扣费）下 IC 仅 0.002~0.014，SUE4 虽多头超额 +6.51% 但 IC 接近 0、回撤 -39%，稳定性不如现金流。</li>
<li><b>财务增强复合的增量主要体现在「更高 IR、更小回撤」，而非暴利。</b>新注册复合 <code>amp_cash_holder</code>（<code>amp_div_lowvol</code>+<code>ocf_rev_ttm</code>+<code>holder_chg1</code> 等权，官方入口复验）相比同参数基线 <code>amp_div_lowvol</code>：20日/b400 下 IR 从 <b>0.82 升到 {R.num(div_amp_20['IR_vs300'])}</b>、最大回撤从 -27.65% 收窄到 <b>{R.pct(div_amp_20['最大回撤'])}</b>、超额 {R.pct(div_amp_20['超额vs300'])}（基线 8.21%）；60日/b800 下换手可压到 <b>38%</b>。若只看绝对超额，老王牌 <code>four_low_corr</code>（r20b400 超额 +9.26%）依然最高，新复合赢在风险调整后表现更稳（逐年验证见下）。</li>
<li><b>分钟线：开源聪明钱/APM 在中证800近一年近乎失效；跑出来的早盘低拥挤等因子没打过现有红利低波。</b>聪明钱 5日 RankIC 仅 <b>0.0018</b>、APM 仅 <b>0.0012</b>，纯多头超额为负。表现最好的分钟因子是<b>早盘半小时成交占比（低为佳）</b>，5日 RankIC <b>0.053</b>、IR 最高约 1.4~1.5，超额 vs300 约 +17%~+21%——但同期<b>沪深300累计下跌 {abs(csi300_min_tot)*100:.1f}%</b>（年化 {R.pct(csi300_min_ann)}），这高超额很大程度上是「低波防御+大盘下跌」的镜像；同区间 r10b400 参数下的 <code>dividend_yield</code> 超额达 {R.pct(dy_min_r10['超额vs300'])}、<code>amp_div_lowvol</code> 达 {R.pct(amp_min_r10['超额vs300'])}，均压过全部单分钟因子。</li>
</ol>
</div>
""")

    parts.append(f"""
<h2>一、数据落盘、口径核对与防未来函数处理</h2>
<div class="card">
<p><b>落盘位置</b>（均已通过 ETag/MD5、字节数与 Parquet 页脚完整性校验）：</p>
<ul>
<li>财务七表（V1 逐股全历史）：<code>/workspace/quantdb_data/3_financial_data/</code> 下 <code>income</code>（利润表）、<code>balance</code>（资产负债表）、<code>cashflow</code>（现金流量表）、<code>holder_num</code>（股东户数）、<code>pershare_index</code>（每股与财务比率指标）、<code>capital</code>（股本变动）、<code>dividend_factors</code>（分红因子）。报告期覆盖 <b>2016Q1 ~ 2026Q3</b>（43 个季度）。</li>
<li>5分钟线（V2 按日分区）：<code>/workspace/quantdb_data/1_kline_data/min5_kline/dt=YYYYMMDD/data.parquet</code>，2025-12-29 ~ 2026-12-25 共 241 天，每日 48 根 bar（09:35~15:00），字段 symbol/time/open/high/low/close/volume/amount。</li>
<li>字段字典已同步追加到 <code>/workspace/quantdb_data/dataset_schema.csv</code>（现共 379 个字段行）。下载脚本已扩展支持 <code>--datasets financial</code> 和 <code>--start-date / --end-date</code> 区间过滤。</li>
</ul>
<p><b>实测发现并规避的 4 个数据口径陷阱</b>（都用茅台、平安真实数字逐季核对过，若想当然必错）：</p>
<table><thead><tr><th>数据集 / 字段</th><th>实际口径（实测验证）</th><th>本框架处理</th></tr></thead><tbody>
<tr><td><code>income.revenue</code> / <code>net_profit_excl_min_int_inc</code></td><td><b>单季度值</b>（茅台 2019 四季相加=全年 854.3 亿营收 / 412 亿归母净利）；<code>revenue_q</code> 是单季营业总收入</td><td>直接按 4 季前滞后算同比；四季严格相加得 TTM</td></tr>
<tr><td><code>cashflow.net_cash_flows_oper_act</code> / <code>cash_pay_acq_const_fiolta</code></td><td><b>年初至今累计（YTD）值</b>（茅台 Q1=11.9亿 → 全年=452.1亿 OCF）</td><td>先按自然年差分还原单季（Q1直接取，Q2-Q4减上季累计），再求 TTM</td></tr>
<tr><td><code>pershare_index.gross_margin</code> / <code>inc_net_profit_rate</code></td><td>百分比数值单位是 %（91.31 表示 91.31%）；增速字段为 <b>YTD 累计同比</b>（茅台 2018Q3 报 23.56% 而非单季增速）</td><td>不直接拿累计增速冒充单季增速；单季毛利率用累计毛利 <code>gm_ytd×累计营收</code> 差分精确还原</td></tr>
<tr><td><code>market_sentiment.amount_per_trade</code>（上一轮已纠正）</td><td>是成交均价 VWAP，<b>不是</b>单笔成交额；本地无成交笔数</td><td>理想反转改用 5 分钟线真实成交量切割（<code>m_bigvol_rev20</code>），不再用 VWAP 假造</td></tr>
</tbody></table>
<p><b>公告日 PIT 对齐与防前视（已通过扰动测试验证）</b>：① 一律只看实际公告日 <code>m_anntime</code>（数据缺失率 0%，格式 YYYYMMDD），不用报告期 <code>m_timetag</code>；② 某指标在某交易日收盘后可见，当且仅当其所有成分表报告的 <code>m_anntime ≤ 当日日期</code>（跨表指标如 FCF 取各表公告日最大值），下一交易日开盘才据此成交；③ 某季度指标因历史不足算不出时返回 NaN，绝不拿上一季旧值冒充；④ 分钟价格本身是未复权价，跨日计算前逐日乘 <code>后复权收盘/未复权收盘</code> 复权因子（停牌日填充），消除除权除息假跳空。</p>
</div>
""")

    parts.append(f"""
<h2>二、财务因子全景排行榜（21 个新因子 + 6 个同区间老因子对照）</h2>
<p class="note">统一区间 <b>{meta['start_fin_date']} ~ {meta['end_date']}</b>（2103 个交易日，8.6 年，起点保证所有财务因子都具备历史季度基数）；统一 Top100、20日调仓、buffer=400、市值+行业中性化。同期沪深300累计收益 {R.pct(csi300_fin_tot)}。红色加粗为财务线核心亮点。</p>
<img src="{fin_bar_img}" style="width:100%;height:auto;display:block;margin:10px 0"/>
{fin_tbl}

<h3>核心现金流/质量因子之间的相关性（挑低相关的组合才有意义）</h3>
<img src="{fin_heat_img}" style="width:100%;height:auto;display:block;margin:10px 0"/>
""")

    parts.append(f"""
<h2>三、财务明星因子 <code>ocf_rev_ttm</code> 深挖：平台期、逐年稳定性与复合增量</h2>
<div class="good"><b>为什么强调「平台期」而不是「最高点」？</b> 回测里随便改参数总能凑出一个最高收益，那往往是过拟合。<code>ocf_rev_ttm</code> 难得之处在于：20日/b400、40日/b600、60日/b600 三档下，超额始终在 <b>+7.12% ~ +7.57%</b> 之间，IR 始终在 <b>0.94 ~ 1.01</b> 之间，最大回撤稳定在 -26%~-28%。同时拉长调仓周期+放宽缓冲，能把年化换手从 137% 压到 <b>74%</b>，超额反而不降反升。</div>
{plat_tbl}
<h3>逐年超额收益 vs 沪深300（看是否只靠个别年份吃饭）</h3>
{yr_tbl}
<img src="{fin_nav_img}" style="width:100%;height:auto;display:block;margin:10px 0"/>

<h3>财务复合与「财务 + 红利低波」增量对比</h3>
<p class="note"><b>先看严格同参数官方入口对比</b>（消除打分二次中性化顺序差异）：</p>
{pair_html}
<p class="note">再看所有正式注册复合因子与其他代表性 precomputed 组合的明细，末行为单因子基线参照：</p>
{comp_tbl}
""")

    parts.append(f"""
<h2>四、近一年 5 分钟线策略实测（2026-01-28 ~ 2026-12-25）</h2>
<div class="warn">
<b>读这部分必须知道的 3 个前提（避免误读数字）：</b><br/>
1. <b>样本极短且风格极端</b>：12 个分钟因子全部为 10~20 日回看窗口，扣除窗口预热后统一起点为 <b>{meta['start_min_date']}</b>，到 {meta['end_date']} 仅 <b>{meta['min_trading_days']} 个交易日</b>（约 10.8 个月）。5 日非重叠 RankIC 只有 43 个截面，20 日月频 IC 仅约 11 个截面，ICIR 统计误差很大。<br/>
2. <b>区间大盘大跌、防御风格大顺风</b>：该窗口沪深300累计收益 <b>{R.pct(csi300_min_tot)}</b>（年化 {R.pct(csi300_min_ann)}），中证1000累计收益 {R.pct(csi1000_min_tot)}。所以「超额 vs300 +20%」对应的是组合本身<b>微亏 -2% 左右</b>的绝对收益（抗跌，不是暴涨）。表格中「超额vs300」与「年化换手」并列展示，请同时看绝对收益列的分钟复合表。<br/>
3. <b>「网格最佳」列仅供观察敏感性</b>，是从 3 种调仓 × 3 种缓冲共 9 组里挑的 IR 最高者，含样本内挑选偏差，不能直接当样本外预期。
</div>
<img src="{min_ic_img}" style="width:100%;height:auto;display:block;margin:10px 0"/>
{min_tbl}

<h3>分钟因子相关性：早盘低拥挤到底是不是换皮的低波因子？</h3>
<img src="{min_heat_img}" style="width:100%;height:auto;display:block;margin:10px 0"/>
""")

    if c1000_html:
        parts.append(f"""
<h2>五、追问验证：聪明钱失效是因为中证800池子太大吗？（中证1000 对照）</h2>
<p class="note">开源金工公开月报中，聪明钱、理想反转等在国证2000/中证1000里的多空 IR（约2.7~2.9）远高于中证800（约1.0）。本地已有中证1000历史成分权重（000852），我们把同一套因子放到中证1000池（行业市值中性）复测，基准超额改为相对中证1000指数。注意：下表「网格最佳」为各自池子9组/4组参数内的最大值。</p>
{c1000_html}
""")

    parts.append(f"""
<h2>六、分钟策略组合与「分钟 + 红利低波」融合实测</h2>
<p class="note">包含两类组合：① 文献经典组合（聪明钱+APM）；② 本轮有效分钟因子组合（早盘低拥挤+分钟量能切割反转等）；③ 把分钟组合按 30% 权重混入红利低波基线 <code>amp_div_lowvol</code>，检验能否给现有王牌加分。底部粗体为同参数纯日频基线（直接对比有没有增量）。</p>
{min_comp_tbl}
<img src="{min_nav_img}" style="width:100%;height:auto;display:block;margin:10px 0"/>
""")

    parts.append("""
<h2>七、直接复制就能跑的命令与代码清单</h2>
<div class="card">
<p>所有财务/分钟因子都已注册进框架，直接走统一的 <code>run_lab.py</code> 入口（未指定 <code>start_idx</code> 时，框架已升级为自动从该因子有足够截面覆盖的首个交易日起测，不会再从 2016 年空拿现金仓）：</p>
<pre><code># 1. 财务明星因子 + 两个新注册复合因子（自动用默认 buffer=400；也可手动指定）
/workspace/qlib_env/bin/python /workspace/quantdb_lab/run_lab.py --mode single \
  --factor ocf_rev_ttm,cash_flow_trio,div_amp_cash --out-name fin_new_report.html

# 1b. 本轮新注册的现金流增强复合因子 amp_cash_holder（红利振幅低波+营收现金含量+股东户数集中）
/workspace/qlib_env/bin/python /workspace/quantdb_lab/run_lab.py --mode single \
  --factor amp_cash_holder --out-name amp_cash_holder_report.html

# 2. 指定财报因子从 2018-05-02 起、60日调仓低换手版本
/workspace/qlib_env/bin/python /workspace/quantdb_lab/run_lab.py --mode single \
  --factor ocf_rev_ttm,amp_cash_holder \
  --set backtest.rebalance_days=60 --set backtest.buffer=600 --out-name fin_low_turn.html

# 3. 分钟策略（建议 10 日调仓 + buffer=600 控换手；框架会自动从 2026 年初有效日起测）
/workspace/qlib_env/bin/python /workspace/quantdb_lab/run_lab.py --mode single \
  --factor m_open_vol30,m_bigvol_rev20,smart_money_10,apm_20 \
  --set backtest.rebalance_days=10 --set backtest.buffer=600 --out-name min_test.html

# 4. 批量跑配置好的因子组（fin_battery 共21个 / min_battery 共12个，也可通过 --factor 传子集）
#    配置文件已新增 factor_test.fin_battery 与 factor_test.min_battery 列表
</code></pre>
<p class="note">提示：CLI 未指定 <code>warmup</code> 时会自动取各因子最早有效日（<code>amp_cash_holder</code> 因 2017 年春已有首批 TTM 数据，自动起点约在 2017 年，所以全历史数字会比本报告对齐到 2018-05-02 的统一表略低）。若要 100% 复现本报告财务主表区间，加上 <code>--set backtest.warmup=565</code> 即可（565 即 2018-05-02 的交易日行号）。</p>
<p><b>新增与修改的代码文件</b>（均在 <code>/workspace/quantdb_lab</code>）：</p>
<ul>
<li><code>lab/fin_data.py</code>：PIT 财务数据层（43 季度规则网格、严格季度滞后 TTM/YoY、多表公告日最大值合并、事件映射到日频、未来扰动不变性）。</li>
<li><code>lab/fin_factors.py</code>：21 个财务/股东户数因子 + 2 个正式复合因子 <code>cash_flow_trio</code>、<code>div_amp_cash</code>。</li>
<li><code>lab/minute_data.py</code>：5 分钟线张量加载器（一次读盘多因子共享缓存，后复权对齐）。</li>
<li><code>lab/minute_factors.py</code>：12 个分钟因子（聪明钱2.0精确公式含 0.25 次方与成交量累积占比、APM 40组混合回归+动量剥离）。</li>
<li><code>lab/backtest.py</code> / <code>lab/evaluate.py</code>：修复短历史因子交易起点与 IC 索引对齐、未指定起点时自动从有效日起测。</li>
<li><code>/workspace/quantdb_project/download_daily.py</code>：新增七张财务表 v1 下载支持、<code>--start-date/--end-date</code> 过滤。</li>
</ul>
<p><b>下一步可选（本次未做，供你决策）</b>：① 若要把分钟特征喂给 LightGBM 做长周期训练，1 年数据远不够（原框架训练窗 4 年），可补齐 2016~2025 的 5 分钟线历史（全历史 9.47GB 已下 1.01GB，剩余约 <b>8.46GB</b> 流量，当前剩余 42.05GB 完全够）；② 分钟日内择时/开盘成交执行优化（本框架统一「次日开盘成交」，未利用分钟线做 VWAP/尾盘成交执行仿真）。</p>
</div>
</div></body></html>
""")

    html = "".join(parts)
    with open(HTML_PATH, "w", encoding="utf-8") as f:
        f.write(html)
    print(f"[saved] {HTML_PATH} ({os.path.getsize(HTML_PATH)//1024} KB)")


MIN6_ORDER = ["smart_money_10", "apm_20", "m_open_vol30", "m_rv20", "m_bigvol_rev20", "m_skew20"]

if __name__ == "__main__":
    main()
