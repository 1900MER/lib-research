# -*- coding: utf-8 -*-
"""生成《七方向本地零下载因子实测报告.html》。"""
import os
import pickle
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from lab import report as R

OUT = "/workspace/quantdb_lab/output_local7"
HTML_PATH = "/workspace/七方向本地可直接做因子实测报告.html"


def main():
    d = pickle.load(open(f"{OUT}/report_data.pkl", "rb"))
    oc = pd.read_csv(f"{OUT}/official_composite_factors.csv")
    oi = pd.read_csv(f"{OUT}/official_ind_crowd.csv")
    import pickle as pk
    ocn = pk.load(open(f"{OUT}/official_comp_nav.pkl", "rb"))
    oin = pk.load(open(f"{OUT}/official_ind_nav.pkl", "rb"))

    df_main, df_aux, df_grid, cm, df_comp = d["main"], d["aux"], d["grid"], d["corr"], d["comp"]

    # ---------- 图 1：排行榜 ----------
    sub = df_main.copy()
    show = sub[sub["类别"] != "基准参照"].copy()
    bench = sub[sub["类别"] == "基准参照"]
    fig, axes = plt.subplots(1, 3, figsize=(16, 6.2), sharey=True)
    labels = show["因子"].tolist()
    y = np.arange(len(labels))
    colors = ["#c0392b" if v > 0 else "#95a5a6" for v in show["超额vs300"]]
    axes[0].barh(y, show["RankIC"], color="#2980b9", alpha=0.85)
    axes[0].set_title("RankIC（方向调整后）")
    for i, v in enumerate(show["RankIC"]):
        axes[0].text(v + (0.001 if v >= 0 else -0.001), i, f"{v:.3f}", va="center", fontsize=9,
                     ha="left" if v >= 0 else "right")
    axes[1].barh(y, show["ICIR"], color="#16a085", alpha=0.85)
    axes[1].set_title("ICIR（越高越稳）")
    for i, v in enumerate(show["ICIR"]):
        axes[1].text(v + (0.015 if v >= 0 else -0.015), i, f"{v:.2f}", va="center", fontsize=9,
                     ha="left" if v >= 0 else "right")
    axes[2].barh(y, show["超额vs300"] * 100, color=colors, alpha=0.85)
    axes[2].axvline(0, color="#333", lw=0.8)
    axes[2].set_title("扣费超额 vs 沪深300 (%)｜b400/20日调仓")
    for i, v in enumerate(show["超额vs300"] * 100):
        axes[2].text(v + (0.12 if v >= 0 else -0.12), i, f"{v:+.2f}%", va="center", fontsize=9,
                     ha="left" if v >= 0 else "right")
    axes[2].set_yticks(y)
    axes[2].set_yticklabels(labels, fontsize=10)
    axes[2].invert_yaxis()
    for ax in axes:
        ax.grid(axis="x", alpha=0.25)
        ax.margins(x=0.2)
    fig.tight_layout()
    fig1 = R.fig_b64(fig)

    # ---------- 图 2：相关性热力图 ----------
    heat_cols = ["ideal_amp", "wcut_rev_amt", "wcut_mhigh_amt", "slo_crowd_days", "slo_chg20",
                 "slo_net_ratio20", "ind_mom60", "ind_crowd20", "net_issuance_120",
                 "dividend_yield", "vol60", "four_low_corr"]
    hm = cm.loc[heat_cols, heat_cols].values.astype(float)
    fig, ax = plt.subplots(figsize=(11.5, 9.2))
    im = ax.imshow(hm, cmap="RdBu_r", vmin=-0.8, vmax=0.8)
    ax.set_xticks(range(len(heat_cols)))
    ax.set_xticklabels(heat_cols, rotation=45, ha="right", fontsize=9.5)
    ax.set_yticks(range(len(heat_cols)))
    ax.set_yticklabels(heat_cols, fontsize=9.5)
    for i in range(len(heat_cols)):
        for j in range(len(heat_cols)):
            v = hm[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8.5,
                    color="white" if abs(v) > 0.55 else "#222")
    ax.set_title("新因子与现有代表因子的截面相关均值（预处理打分 z 上计算；ind_* 保留行业间差异）", fontsize=12, pad=12)
    fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
    fig.tight_layout()
    fig2 = R.fig_b64(fig)

    # ---------- 图 3：降换手权衡散点 ----------
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    for ax, nm, title, ns_ind in [
        (axes[0], "ideal_amp", "理想振幅 ideal_amp：ICIR 高但单做多头超额薄", True),
        (axes[1], "wcut_rev_amt", "成交额切割反转 wcut_rev_amt", True),
        (axes[2], "ind_crowd20", "行业成交拥挤度 ind_crowd20（低拥挤看多）", False),
    ]:
        g = df_grid[df_grid["因子"] == nm]
        for reb, col, mk in [(20, "#e67e22", "o"), (40, "#2980b9", "s"), (60, "#27ae60", "^")]:
            gg = g[g["rebalance_days"] == reb].sort_values("buffer")
            ax.plot(gg["年化单边换手"] * 100, gg["超额vs300"] * 100, color=col, marker=mk, lw=1.8,
                    label=f"{reb}日调仓（buffer {int(gg['buffer'].min())}→{int(gg['buffer'].max())}）")
            offsets = {400: (7, -12), 600: (-30, 9), 800: (7, 8)}
            for _, r in gg.iterrows():
                b = int(r["buffer"])
                ax.annotate(f"b{b}", (r["年化单边换手"] * 100, r["超额vs300"] * 100),
                            textcoords="offset points", xytext=offsets.get(b, (5, 5)),
                            fontsize=8.5, color=col, fontweight="bold")
        ax.axhline(0, color="#777", ls="--", lw=0.8)
        ax.set_xlabel("年化单边换手 (%)")
        ax.set_ylabel("扣费超额 vs 沪深300 (%)")
        ax.set_title(title, fontsize=11)
        ax.margins(x=0.14, y=0.22)
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8.5, loc={"ideal_amp": "lower left", "wcut_rev_amt": "lower right", "ind_crowd20": "center right"}[nm])
    fig.tight_layout()
    fig3 = R.fig_b64(fig)

    # ---------- 图 4：优质复合 vs 基准超额净值曲线 ----------
    fig, axes = plt.subplots(2, 1, figsize=(13, 8.5), sharex=True, gridspec_kw={"height_ratios": [1.1, 1]})
    plot_list = [
        ("amp_div_lowvol 理想振幅+红利+低波 (60日/b600，换手54%)", ocn["navs"]["amp_div_lowvol|r60_b600"], "#c0392b", 2.3),
        ("amp_vol60 理想振幅+低波 (60日/b600，换手69%)", ocn["navs"]["amp_vol60|r60_b600"], "#e67e22", 1.8),
        ("four_low_corr 原王牌四因子 (20日/b400，换手78%)", d["meta_pack"]["four_low_corr"]["bt"]["nav"], "#2980b9", 1.6),
        ("dividend_yield 股息率 (20日/b400，换手99%)", d["meta_pack"]["dividend_yield"]["bt"]["nav"], "#7f8c8d", 1.4),
    ]
    for label, nav, col, lw in plot_list:
        axes[0].plot(nav.index, nav["strategy"], label=label, color=col, lw=lw)
        ex = nav["超额_vs300"] / nav["超额_vs300"].iloc[0]
        axes[1].plot(ex.index, ex, label=label.split(" (")[0], color=col, lw=lw)
    axes[0].set_ylabel("策略净值")
    axes[0].set_title("策略绝对净值（纯多头、扣费）", fontsize=12)
    axes[0].legend(fontsize=9, loc="upper left", ncol=2)
    axes[0].grid(alpha=0.25)
    axes[1].axhline(1.0, color="#555", lw=0.8, ls="--")
    axes[1].set_ylabel("相对沪深300超额净值")
    axes[1].set_title("相对沪深300 的超额净值（越稳定上行越好）", fontsize=12)
    axes[1].legend(fontsize=9, loc="upper left")
    axes[1].grid(alpha=0.25)
    fig.tight_layout()
    fig4 = R.fig_b64(fig)

    # ---------- 表格拼装 ----------
    mrows = []
    for _, r in df_main.iterrows():
        highlight = ""
        if r["因子"] in ("ideal_amp", "ind_crowd20"):
            mrows.append([f"<b>{r['因子']}</b>", r["类别"], r["中性化口径"].split("(")[0], R.num(r["RankIC"], 4),
                          R.num(r["ICIR"]), R.pct(r["扣费年化"]), R.pct(r["超额vs300"]), R.num(r["IR_vs300"]),
                          R.pct(r["最大回撤"]), R.pct(r["年化单边换手"], 0)])
        else:
            mrows.append([r["因子"], r["类别"], r["中性化口径"].split("(")[0], R.num(r["RankIC"], 4),
                          R.num(r["ICIR"]), R.pct(r["扣费年化"]), R.pct(r["超额vs300"]), R.num(r["IR_vs300"]),
                          R.pct(r["最大回撤"]), R.pct(r["年化单边换手"], 0)])
    main_tbl = R.style_table(mrows, ["因子", "方向类别", "中性化", "RankIC", "ICIR", "扣费年化", "超额vs300", "IR", "最大回撤", "年化换手"])

    # 方向 A 明细表
    a_names = ["ideal_amp", "wcut_rev_amt", "wcut_mhigh_amt", "wcut_rev_vol", "rev20"]
    a_rows = []
    for nm in a_names:
        r = df_main[df_main["因子"] == nm].iloc[0]
        a_rows.append([f"<code>{nm}</code>", r["说明"], R.num(r["RankIC"], 4), R.num(r["ICIR"]),
                       R.pct(r["超额vs300"]), R.pct(r["年化单边换手"], 0), R.pct(r["年均成本率"])])
    tbl_a = R.style_table(a_rows, ["因子", "构建方式", "RankIC", "ICIR", "扣费超额", "换手", "年均成本"])

    # 降换手网格挑选关键几行
    g_rows = []
    for nm in ["ideal_amp", "wcut_rev_amt", "ind_crowd20", "slo_chg20"]:
        gg = df_grid[df_grid["因子"] == nm]
        for _, r in gg.iterrows():
            mark = " ✓" if (nm == "ind_crowd20" and r["rebalance_days"] == 60 and r["buffer"] == 800) else ""
            g_rows.append([nm + mark, int(r["rebalance_days"]), int(r["buffer"]), R.num(r["RankIC"], 4),
                           R.num(r["ICIR"]), R.pct(r["超额vs300"]), R.num(r["IR_vs300"]), R.pct(r["年化单边换手"], 0)])
    tbl_grid = R.style_table(g_rows, ["因子", "调仓周期(日)", "buffer", "RankIC", "ICIR", "扣费超额", "IR", "年化换手"])

    # 官方复合因子表
    c_rows = []
    for _, r in oc.iterrows():
        c_rows.append([f"<code>{r['因子']}</code>", int(r["调仓日"]), int(r["buffer"]), R.num(r["RankIC"], 4),
                       R.num(r["ICIR"]), R.pct(r["扣费年化"]), R.pct(r["超额vs300"]), R.num(r["IR_vs300"]),
                       R.pct(r["最大回撤"]), R.pct(r["年化单边换手"], 0)])
    # 加上参照基准行
    for nm, label in [("four_low_corr", "four_low_corr (原四因子王牌)"), ("dividend_yield", "dividend_yield (股息率)")]:
        r = df_main[df_main["因子"] == nm].iloc[0]
        c_rows.append([f"<b>{label}</b>", 20, 400, R.num(r["RankIC"], 4), R.num(r["ICIR"]), R.pct(r["扣费年化"]),
                       R.pct(r["超额vs300"]), R.num(r["IR_vs300"]), R.pct(r["最大回撤"]), R.pct(r["年化单边换手"], 0)])
    tbl_comp_off = R.style_table(c_rows, ["因子(均已注册进框架)", "调仓日", "buffer", "RankIC", "ICIR", "扣费年化", "超额vs300", "IR", "最大回撤", "年化换手"])

    # 逐年超额表（amp_div_lowvol / amp_vol60 60b600 vs four_low_corr / vol60）
    ydf = pd.DataFrame({
        "amp_div_lowvol (60日/b600)": ocn["yearly"]["amp_div_lowvol|r60_b600"],
        "amp_vol60 (60日/b600)": ocn["yearly"]["amp_vol60|r60_b600"],
        "ind_crowd20 (40日/b800)": oin["yearly"]["ind_crowd20|r40_b800"],
        "four_low_corr (20日/b400)": d["meta_pack"]["four_low_corr"]["bt"]["yearly"]["超额_vs300"],
        "vol60 (20日/b400)": d["meta_pack"]["vol60"]["bt"]["yearly"]["超额_vs300"],
    })
    ydf.index = ydf.index.astype(int)
    yrows = []
    for y, r in ydf.iterrows():
        yrows.append([int(y)] + [R.pct(v) for v in r.values])
    tbl_yearly = R.style_table(yrows, ["年份"] + list(ydf.columns))

    oi_rows = [[int(r["调仓日"]), int(r["buffer"]), R.num(r["RankIC"], 4), R.num(r["ICIR"]),
                R.pct(r["超额vs300"]), R.num(r["IR_vs300"]), R.pct(r["最大回撤"]), R.pct(r["年化单边换手"], 0)]
               for _, r in oi.iterrows()]
    tbl_oi = R.style_table(oi_rows, ["调仓日", "buffer", "RankIC", "ICIR", "扣费超额", "IR", "最大回撤", "年化换手"])

    css = R.CSS + """
    .warn { background:#fff8e6; border-left:5px solid #e67e22; padding:14px 18px; border-radius:6px; margin:14px 0; }
    .good { background:#eafaf1; border-left:5px solid #27ae60; padding:14px 18px; border-radius:6px; margin:14px 0; }
    .bad { background:#fdedec; border-left:5px solid #c0392b; padding:14px 18px; border-radius:6px; margin:14px 0; }
    .kpi-grid { display:grid; grid-template-columns:repeat(4,1fr); gap:12px; margin:16px 0; }
    .kpi { background:#f8f9fa; border:1px solid #e5e8e8; border-radius:8px; padding:12px 14px; }
    .kpi .v { font-size:22px; font-weight:700; color:#c0392b; }
    .kpi .t { font-size:12px; color:#555; margin-top:4px; }
    pre.cmd { background:#2c3e50; color:#ecf0f1; padding:12px 14px; border-radius:6px; overflow-x:auto; font-size:13px; }
    table td { vertical-align:top; }
    """

    html = f"""<!DOCTYPE html>
<html lang="zh-CN"><head><meta charset="utf-8"><title>七方向本地可直接做因子实测报告</title><style>{css}</style></head>
<body><div class="wrap">
<h1>七个方向里"现有数据直接能做"的因子：实现与实测报告</h1>
<p class="note">测试时间：2026-12-28｜数据源：本地 QuantDB 已下载数据（<b>零新数据下载、零流量消耗</b>）｜股票池：中证800｜区间：2016-08-26 ~ 2026-12-25（warmup=160 交易日后起算）</p>

<div class="warn">
<h3 style="margin-top:0">⚠️ 先纠正我上一轮的一个数据错误（重要）</h3>
<p>上一轮我说情绪表 <code>market_sentiment.amount_per_trade</code> 是"平均单笔成交额（均值约22万/笔）"，可以用来做理想反转切割。<b>这次实测核对后发现它是错的</b>：这个字段实际是<b>当日成交均价（VWAP）</b>——例如贵州茅台当天值 1507.76（收盘价 1500.93）、平安银行当天值 11.79（收盘价 11.77），且 <code>成交额 ÷ (该字段 × 成交量)</code> 恒等于 0.0001。</p>
<p>本地 K 线表只有 <code>volume</code>（股数）和 <code>amount</code>（成交额），<b>没有"成交笔数"</b>，因此算不出真正的"单笔成交额"。</p>
<ul style="margin-bottom:0">
<li><b>理想振幅</b>：不依赖该字段，按开源原版公式（振幅=最高/最低−1，按收盘价高低取各 25% 交易日）<b>100% 精确复刻</b>，且通过了 1220 个抽样股票日的逐笔手算核对（误差 &lt; 1e-8）与未来函数检验。</li>
<li><b>理想反转</b>：用本地真有的"成交额 / 成交量"做切割，作为<b>近似变体</b>测试（报告里明确写近似，不冒充开源原版单笔成交额口径）。</li>
</ul>
</div>

<h2>一、一页看懂结论</h2>
<div class="kpi-grid">
  <div class="kpi"><div class="v">13 个</div><div class="t">本地零下载新因子全部实测<br>（含 4 个方向、7 个细分口径）</div></div>
  <div class="kpi"><div class="v">ICIR 0.73</div><div class="t">理想振幅 ideal_amp<br>IC 最稳，但单做超额仅 +0.39%</div></div>
  <div class="kpi"><div class="v">ICIR 1.06</div><div class="t">amp_vol60（振幅+低波）<br>60日调仓+b600：超额 +6.13%、换手 69%</div></div>
  <div class="kpi"><div class="v">超额 +6.40%</div><div class="t">amp_div_lowvol（振幅+红利+低波）<br>60日/b600：换手 54%、回撤 -32.7%</div></div>
</div>

<div class="good">
<b>本轮真正值得拿走的成果：</b>
<ol style="margin-bottom:0">
<li><b>理想振幅 <code>ideal_amp</code> 是最好的"新配料"，但不是好的"单菜"</b>：单因子 ICIR 0.727 非常扎实，与现有因子的相关性极低（与低波 vol60 相关仅 0.225、与红利股息率仅 0.060、与 BP 仅 0.047），但单买它多头换手 479%、扣费超额只有 +0.39%。把它加进低波/红利组合后产生了明显的<b>化学反应</b>：注册成框架正式因子 <code>amp_vol60</code> 和 <code>amp_div_lowvol</code> 后，ICIR 冲到 <b>1.06 / 1.00</b>，扣费超额到 <b>+6.1% / +6.4%</b>，换手压到 <b>54%~69%</b>。</li>
<li><b>行业方向里，"低拥挤"比"追动量"靠谱</b>：行业 20/60 日动量的 RankIC 是负的（-0.011），多头超额靠趋势大年硬扛（2018/2022/2024 大亏）；而<b>行业成交拥挤度反向指标 <code>ind_crowd20</code>（避开成交占比异常放大的过热行业）</b> RankIC +0.031，宽缓冲 60 日调仓 + b800 下<b>换手仅 38.7%、超额 +3.95%</b>。注意它不能开行业中性化（否则行业间信号被洗成精确 0）。</li>
<li><b>近似理想反转有边际改进，但不够当主力</b>：成交额切割反转 IC 0.033 / ICIR 0.50，确实强于传统 20 日反转（IC 0.019 / ICIR 0.18），且它的多头主力贡献来自高成交额日腿（M_high），与开源结论一致；但和 rev20 相关 0.54、单腿 M_high 与 rev20 相关 0.84，降换手后超额仅 +1%~2%，只能算"加强版反转"而非新 alpha。</li>
<li><b>融券端与股本净发行暂不建议当主力</b>：融券信号与现有因子相关极低（-0.01~0.14，是真·低相关），但 IC 太弱（0.003~0.015）且 2016–2019 覆盖率仅 45%~53%，只适合观察或当辅助过滤；250 日净发行 IC≈0，120 日净发行 RankIC 仅 0.003。</li>
</ol>
</div>

<h2>二、七个方向：哪些本地直接做了，哪些做不了？</h2>
{R.style_table([
 ["A. 交易行为切割", "理想振幅（精确版）+ 成交额/成交量切割反转 3 个变体", "已测", "聪明钱、APM 需分钟线，本次未测"],
 ["B. 盈利质量与现金流", "应计利润、毛利率变动、FCF 收益率等", "未做（缺表）", "需下载 income/cashflow/balance 财务小表"],
 ["C. 业绩超预期 PEAD", "SUE/SUR、单季利润增速等", "未做（缺表）", "需下载 income 利润表并按公告日对齐"],
 ["D. 筹码与融券空头", "融券拥挤天数、融券20日变化率、20日净融券卖出占比", "已测（3 个）", "股东户数需下载 holder_num 小表"],
 ["E. 分钟线高频量价", "早盘集中度、分钟波动结构等", "未做（缺数据）", "需下载 min5_kline（流量消耗大）"],
 ["F. 行业动量与抱团映射", "行业 20/60 日动量、行业成交抱团拥挤度、动量×低拥挤复合", "已测（4 个）", "本地申万一级行业归属直接聚合，零下载"],
 ["G. 学术经典投资异象", "股本净发行/稀释 250 日 & 120 日（剔除送转除权跳变）", "已测（2 个）", "资产增长率 AG 需 balance 表"],
], ["原方向", "本轮用本地数据实测的内容", "状态", "未做部分的原因 / 数据门槛"])}

<h3>统一回测口径（与之前所有报告完全一致）</h3>
<p>纯多头 Top100、信号日收盘打分 → 次日开盘成交、涨跌停与 T+1 限制、佣金万三 + 滑点千一 + 印花税、<b>20 日调仓 + buffer=400</b>。除行业映射因子外全部做<b>市值 + 申万一级行业中性化</b>。所有基准因子（rev20、vol60、dividend_yield、four_low_corr）也按同一 b400 口径重跑以便公平对比（如股息率 b400 为 +5.53%，与 b600 的 +4.86% 或 b250 的 +5.82% 差异来自缓冲宽度）。</p>

<img src="{fig1}" style="width:100%"/>

<h2>三、13 个新因子主排行榜（统一 b400 / 20 日调仓）</h2>
{main_tbl}
<p class="note">注：方向均已按先验设为"分数越大越看多"（direction 乘进原始值后计算 RankIC）。行业映射 4 个因子因信号在行业之间，关闭行业中性化（仅做市值中性），单独标注。</p>

<h2>四、分方向细看：公式、证据与原因</h2>
<h3>方向 A：交易行为切割 —— 理想振幅 IC 极稳，近似反转强于传统反转但换手高</h3>
{tbl_a}
<ul>
<li><b>理想振幅 <code>ideal_amp</code></b>：过去 20 天振幅 <code>high/low − 1</code>，按收盘价高低取最高 5 天均值 <code>V_high</code> 与最低 5 天均值 <code>V_low</code>，因子 = <code>V_high − V_low</code>（方向负向，高位剧烈震荡=出货）。实测 RankIC +0.0420、<b>ICIR +0.727</b>（对比全场单因子极高的稳定性），但换手 479% 带来年均约 3%+ 的交易成本。降换手实验（下图左）显示：即便把换手压到 47%~65%，单因子超额也只有 -0.7%~+1.5%——说明它的预测力更多体现在<b>整体截面的多空价差</b>上，而不是 Top100 尾部精选。但它的截面打分极稳、与低波/价值几乎不相关，所以作为复合配料极好（见第五节）。</li>
<li><b>成交额切割反转 <code>wcut_rev_amt</code></b>：过去 20 天按<b>当日成交额</b>排，最高 10 天收益之和 − 最低 10 天收益之和（方向负向）。RankIC +0.0333、ICIR 0.496，明显优于传统 <code>rev20</code>（RankIC +0.0192、ICIR 0.183）。高成交额日单腿 <code>wcut_mhigh_amt</code> 的 RankIC（0.0334）跟两腿差值几乎一样，且它与 rev20 相关 0.84（整体切割版与 rev20 相关 0.54）——<b>验证了开源"反转之力主要来自高成交活跃日的 M_high 腿"的机理，但本地用成交额近似切割仍没能摆脱反转因子高换手、多头弱的宿命</b>。</li>
</ul>

<h3>方向 F：行业动量与抱团映射 —— 为什么不能开行业中性化？低拥挤为什么有效？</h3>
<div class="bad">
<b>实测验证了一个机制细节</b>：把行业因子开上框架默认的"行业中性化"（<code>neutral_ind=True</code>）后，<code>ind_mom20</code> 和 <code>ind_crowd20</code> 的 RankIC 精确变成了 <b>0.0000</b>，换手率从 529% 掉到 69%（只剩涨跌停等被动调仓）。原因：同行业所有股票的原始打分完全相同，OLS 行业虚拟变量回归会把行业均值 100% 减掉，残差全部归零，截面排序退化成纯噪音。因此<b>任何行业层面信号都必须关掉行业中性化</b>（在框架里设 <code>--set factor.neutral_ind=false</code>）。
</div>
<p>关掉行业中性化后：</p>
<ul>
<li><b>行业动量 <code>ind_mom20/60</code></b>：RankIC 为负（-0.011），即"上个月强的行业下个月整体未必继续强"。虽然 r20/b400 多头超额有 +3.11%/+6.04%，但看逐年超额：<code>ind_mom60</code> 在 2018 年 -16.3%、2022 年 -8.7%、2024 年 -4.8%，收益高度依赖 2021（+28.3%）、2023（+25.2%）、2025–2026 等行业趋势大年，<b>趋势市赚、轮动市亏</b>，ICIR 只有 -0.06，不是可靠的稳定 alpha。</li>
<li><b>行业成交拥挤度 <code>ind_crowd20</code>（低拥挤加分）</b>：逻辑是"某行业成交额占全市场的比重，如果近期显著高于过去半年常态（20 日均值/120 日均值的对数差偏大），说明资金过度抱团、交易拥挤，未来容易瓦解回撤"。实测在 b800 宽缓冲下表现稳健：</li>
</ul>
{tbl_oi}
<p class="note">注：行业拥挤度因子在默认配置下 buffer=400，若只用默认配置跑建议加参数 <code>--set factor.neutral_ind=false --set backtest.rebalance_days=40 --set backtest.buffer=800</code>。它的年化换手在 b800 下只有 39%~45%，扣费超额 +3.3%~+3.9%。</p>

<h3>方向 D 与方向 G：融券空头、股本净发行</h3>
{R.style_table([
 ["slo_crowd_days", "融券余量 / 20日均成交量（空头可卖天数）", "+0.0034", "+0.055", "+1.04%", "120%", "宽缓冲 b600 后换手 67%、超额 +2.48%，但 IC 近乎 0"],
 ["slo_chg20", "融券余量 20 日变化率", "+0.0090", "+0.111", "+2.09%", "490%", "降换手网格最优 r60b600 超额 +3.42%（换手 76%）或 r40b800 +3.50%（换手 45%），但 RankIC 仅 0.006~0.009，收益与 IC 脱节，不作主力"],
 ["slo_net_ratio20", "20 日融券净卖出股数 / 流通股本", "+0.0151", "+0.268", "+1.00%", "532%", "融券端里 IC 最好的一个，但仍偏弱、换手高；且受 2024 融券新规制度性冲击"],
 ["net_issuance_250 / 120", "对数股本扩张扣除送转跳变后的累计稀释", "-0.001 / +0.003", "-0.02 / +0.04", "+0.22% / +3.36%", "109% / 192%", "长期窗口失效，120 日 RankIC 近 0；120 日多头超额可能来自避开定增解禁股的局部效应，样本内不稳"],
], ["因子", "含义", "RankIC", "ICIR", "b400扣费超额", "b400换手", "评价与原因"])}

<img src="{fig2}" style="width:100%"/>

<h2>五、核心亮点：把理想振幅加进稳健组合，ICIR 与扣费超额双升</h2>
<p>理想振幅与现有主力的低相关性是本轮最宝贵的资产：与 <code>vol60</code> 相关仅 <b>0.225</b>、与 <code>ivol60</code> 0.251、与 <code>dividend_yield</code> 0.060、与 <code>bp</code> 0.047、与 <code>four_low_corr</code> 整体也只有 <b>0.144</b>。低相关意味着它的信息是"新信息"，而不是低波或反转的换皮。</p>
<p>我将两个逻辑清晰的复合正式注册进了框架（直接 <code>--factor</code> 可用）：</p>
<ul>
<li><code>amp_vol60</code> = 理想振幅(负向 z) 与 低波动 vol60(负向 z) 等权</li>
<li><code>amp_div_lowvol</code> = 理想振幅(负向 z) + 股息率 z + 低波动(负向 z) 三等权（红利提供估值底仓保护，理想振幅提供交易行为增量）</li>
</ul>
{tbl_comp_off}
<p class="note">粗体基准行仍为默认 b400/20日口径作对照。注意：60日调仓+b600 是在固定网格（调仓 {20,40,60} × buffer {400,600,800}）上选出的<b>平台期参数</b>，ICIR 和超额比 20 日口径好是"信号衰减慢 + 成本下降"共同作用的结果，但仍含一定样本内参数选择成分，建议视为候选增强策略而非无风险结论。</p>

<img src="{fig4}" style="width:100%"/>

<h3>逐年超额 vs 沪深300（看风格周期与稳定性）</h3>
{tbl_yearly}
<p class="note">诚实的风险提示：这组低波+红利+振幅组合本质仍带"低估值、低波动、偏大盘防御"的风格底色，因此在 <b>2017–2019、2025</b> 这类成长/蓝筹极致风格年份超额偏弱（个别年份 -3%~-9%），在 2021–2024、2026 等风格扩散或防御占优年份超额显著。它不是全天候 10% 超额机器，但相比原基准，IC 稳定性（ICIR≈1.0）和回撤控制（最大回撤 -32.7% vs 原四因子 -33.1%、股息率 -30.5%，在 20 日基准上 IR 也有竞争力）表现更好。</p>

<h3>附：四个代表因子的降换手网格明细</h3>
<img src="{fig3}" style="width:100%"/>
<details><summary style="cursor:pointer;font-weight:600;margin:8px 0">点击展开完整 36 行网格表</summary>{tbl_grid}</details>

<h2>六、怎么直接跑起来（命令直接复制）</h2>
<pre class="cmd"># 1) 测新的复合因子（默认 20 日调仓；想要报告里的低换手版本加 --set）
/workspace/qlib_env/bin/python /workspace/quantdb_lab/run_lab.py --mode single \\
  --factor amp_vol60,amp_div_lowvol,ideal_amp

# 报告里的低换手表现（60日调仓 + buffer 600）：
/workspace/qlib_env/bin/python /workspace/quantdb_lab/run_lab.py --mode single \\
  --factor amp_div_lowvol,amp_vol60 \\
  --set backtest.rebalance_days=60 --set backtest.buffer=600

# 2) 测行业拥挤度（切记必须关掉行业中性化！）
/workspace/qlib_env/bin/python /workspace/quantdb_lab/run_lab.py --mode single \\
  --factor ind_crowd20 \\
  --set factor.neutral_ind=false --set backtest.rebalance_days=40 --set backtest.buffer=800</pre>

<h2>七、下一步建议（仍由你拍板，不擅自下载）</h2>
<ul>
<li><b>最值得继续验证的是这批低换手复合因子的样本外稳健性</b>：比如只用 2016–2022 定参数、2023–2026 样本外检验，或接入你已有的 ML（LightGBM）把 <code>ideal_amp</code>、<code>ind_crowd20</code> 加进特征池，看能否把 ML 综合因子的 IC 和回撤再抬一截。</li>
<li><b>如果愿意花 1~2GB 月度流量（剩余额度充足）</b>，优先补 <code>income</code>、<code>cashflow</code>、<code>balance</code>、<code>holder_num</code> 四张财务小表，把之前没测的<b>方向 B（应计利润/毛利率变动/FCF）和方向 C（单季利润增速/SUE 超预期）</b>补上——财报驱动因子天然低换手（20%~50%），跟本轮验证出的低换手复合路线最搭。</li>
</ul>
<p class="note">复现脚本：<code>lab/factors.py</code>（新增 13 个本地因子 + 2 个复合因子）、<code>run_local_followup.py</code>（主表/网格/相关性/复合计算）、<code>build_local7_report.py</code>（本报告）。原始数据表位于 <code>/workspace/quantdb_lab/output_local7/*.csv</code>。</p>
</div></body></html>"""

    with open(HTML_PATH, "w", encoding="utf-8") as f:
        f.write(html)
    print(f"[done] {HTML_PATH} ({os.path.getsize(HTML_PATH)//1024} KB)")


if __name__ == "__main__":
    main()
