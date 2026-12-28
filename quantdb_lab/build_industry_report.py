# -*- coding: utf-8 -*-
"""生成《业界验证有效因子 + CGO 实现与实测》自包含 HTML 报告。"""
import os
import pickle
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import numpy as np
import pandas as pd

from lab import report as R

style_table = R.style_table

FONT_PATH = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
if os.path.exists(FONT_PATH):
    fm.fontManager.addfont(FONT_PATH)
    plt.rcParams["font.sans-serif"] = ["Noto Sans CJK JP"]
plt.rcParams["axes.unicode_minus"] = False

OUT = "/workspace/quantdb_lab/output_industry"
HTML_PATH = "/workspace/业界有效因子与CGO实测报告.html"


def load():
    with open(f"{OUT}/results.pkl", "rb") as f:
        d = pickle.load(f)
    with open(f"{OUT}/sensitivity.pkl", "rb") as f:
        s = pickle.load(f)
    return d, s


def nav_chart(results):
    by = {r["name"]: r for r in results}
    keys = ["dividend_yield", "div_lowvol_bp", "four_low_corr", "ivol60", "nonlinear_mv", "cgo_100", "cgo_resid_rev20", "dividend_yield"]
    fig, ax = plt.subplots(figsize=(12, 4.8))
    colors = {"dividend_yield": "#d93026", "div_lowvol_bp": "#ff7a45", "four_low_corr": "#7b61ff",
              "ivol60": "#3370ff", "nonlinear_mv": "#2da44e", "cgo_100": "#999999", "cgo_resid_rev20": "#b0b0b0"}
    for k in ["dividend_yield", "div_lowvol_bp", "four_low_corr", "ivol60", "nonlinear_mv", "cgo_100", "cgo_resid_rev20"]:
        if k not in by:
            continue
        r = by[k]
        ex = r["nav"]["超额_vs300"]
        ax.plot(ex.index, ex.values, lw=1.8 if k in ("four_low_corr", "div_lowvol_bp", "dividend_yield", "cgo_100") else 1.2,
                color=colors[k], label=f"{k} ({r['metrics']['超额年化_vs沪深300']:+.2%})", alpha=0.95)
    ax.axhline(1, color="#333", ls="--", lw=0.8)
    ax.set_title("相对沪深300超额净值（同一回测引擎、扣费后，全部从 2016-08 起）")
    ax.legend(loc="upper left", fontsize=9, ncol=2); ax.grid(alpha=0.25)
    return R.fig_b64(fig)


def corr_heatmap(corr):
    keys = ["cgo_100", "cgo_60", "cgo_20", "cgo_resid_rev20", "rev20", "rev60",
            "dividend_yield", "bp", "ep_ttm", "vol60", "ivol60", "nonlinear_mv", "turnover20", "skew60"]
    keys = [k for k in keys if k in corr.index]
    sub = corr.loc[keys, keys]
    fig, ax = plt.subplots(figsize=(9.5, 8))
    im = ax.imshow(sub.values, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(keys))); ax.set_yticks(range(len(keys)))
    ax.set_xticklabels(keys, rotation=55, ha="right", fontsize=9)
    ax.set_yticklabels(keys, fontsize=9)
    for i in range(len(keys)):
        for j in range(len(keys)):
            v = sub.values[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7.5,
                    color="white" if abs(v) > 0.55 else "#222")
    ax.set_title("预处理后因子横截面秩相关（均值）")
    fig.colorbar(im, ax=ax, shrink=0.8)
    return R.fig_b64(fig)


def sens_chart(df):
    piv = df.pivot(index="场景", columns="因子", values="超额300")
    order = ["S1 默认:800/中性/20日", "S2 800/不中性/20日", "S3 800/中性/周频5日",
             "S4 800/不中性/周频5日", "S5 中证1000/中性/周频", "S6 中证1000/不中性/周频", "S7 全A/不中性/周频"]
    piv = piv.reindex([o for o in order if o in piv.index])
    fig, ax = plt.subplots(figsize=(12, 4.6))
    x = np.arange(len(piv))
    w = 0.2
    colors = {"cgo_100": "#d93026", "cgo_20": "#ff7a45", "cgo_resid_rev20": "#7b61ff", "rev20": "#3370ff"}
    for i, col in enumerate(["cgo_100", "cgo_20", "cgo_resid_rev20", "rev20"]):
        if col in piv:
            ax.bar(x + (i - 1.5) * w, piv[col].values * 100, width=w, label=col, color=colors[col])
    ax.axhline(0, color="#333", lw=0.8)
    ax.set_xticks(x); ax.set_xticklabels(piv.index, rotation=18, ha="right", fontsize=9)
    ax.set_ylabel("扣费超额年化 vs 沪深300 (%)")
    ax.set_title("CGO 口径敏感性：换中性化/调仓频率/股票池后是否变有效？")
    ax.legend(fontsize=9); ax.grid(alpha=0.25, axis="y")
    return R.fig_b64(fig)


def main():
    d, s = load()
    df = d["df"]
    corr = d["corr"]
    sens = s["df"]
    four = s["four"]

    # 排行榜
    head = df.head(15)
    rows = [[i + 1, r["因子"], r["方向"], R.pct(r["扣费年化收益"]), R.pct(r["超额年化vs沪深300"]),
             R.num(r["IR_vs沪深300"]), R.pct(r["最大回撤"]), R.pct(r["年化单边换手"]),
             R.num(r["RankIC"], 4), R.num(r["ICIR"])] for i, (_, r) in enumerate(head.iterrows())]
    rank_tbl = R.style_table(rows, ["#", "因子", "方向", "扣费年化", "超额vs300", "IR", "最大回撤", "年化换手", "RankIC", "ICIR"], align_right_from=2)

    # CGO 家族
    cgo = df[df["因子"].isin(["cgo_20", "cgo_60", "cgo_100", "cgo_120", "cgo_disp100", "cgo_resid_rev20"])].copy()
    crows = [[r["因子"], r["方向"], R.num(r["RankIC"], 4), R.num(r["ICIR"]),
              R.pct(r["扣费年化收益"]), R.pct(r["超额年化vs沪深300"]), R.pct(r["年化单边换手"])]
             for _, r in cgo.iterrows()]
    cgo_tbl = R.style_table(crows, ["因子", "方向", "RankIC", "ICIR", "扣费年化", "超额vs300", "年化换手"])

    # 敏感性
    srows = [[r["场景"], r["因子"], R.num(r["RankIC"], 4), R.pct(r["超额300"]),
              R.pct(r["换手"]), R.pct(r["成本率"])] for _, r in sens.iterrows()]
    sens_tbl = R.style_table(srows, ["场景", "因子", "RankIC", "扣费超额vs300", "年化换手", "年均成本率"], align_right_from=2)

    # 复合对比
    by = {r["name"]: r for r in d["results"]}
    comp_names = ["dividend_yield", "bp", "vol60", "div_lowvol_bp", "quality_div_lowvol", "cgo_div_lowvol"]
    crows2 = []
    for k in comp_names + ["four_low_corr"]:
        r = four if k == "four_low_corr" else by[k]
        m = r["metrics"]
        crows2.append([k, R.num(r["ic_mean"], 4), R.num(r["icir"]), R.pct(m["年化收益"]),
                       R.pct(m["超额年化_vs沪深300"]), R.num(m["IR_vs沪深300"]),
                       R.pct(m["最大回撤"]), R.pct(m["年化单边换手"])])
    comp_tbl = style_table(crows2, ["因子/组合", "RankIC", "ICIR", "扣费年化", "超额vs300", "IR", "最大回撤", "年化换手"])
    ivol60_ex = by["ivol60"]["metrics"]["超额年化_vs沪深300"]
    four_img, _ = R.plot_factor_detail(four, {"topk": 100, "buffer": 250, "rebalance_days": 20}, "factor_four_low_corr")
    four["nav"].to_csv(f"{OUT}/factor_four_low_corr_nav.csv", encoding="utf-8-sig")
    s7 = sens[(sens["场景"].str.startswith("S7")) & (sens["因子"] == "cgo_100")].iloc[0]
    s1 = sens[(sens["场景"].str.startswith("S1")) & (sens["因子"] == "cgo_100")].iloc[0]

    # 相关性关键数字
    c = corr
    cgo_rev20 = c.loc["cgo_100", "rev20"]
    cgo_rev60 = c.loc["cgo_100", "rev60"]
    cgo_div = c.loc["cgo_100", "dividend_yield"]
    cgo_bp = c.loc["cgo_100", "bp"]
    vol_ivol = c.loc["vol60", "ivol60"]

    industry_tbl = style_table([
        ["稳健底仓型", "股息率 dividend_yield", "中信证券《红利扩容，底仓提效》：2013年以来红利低波相对中证全指年化超额 6.08pct", R.pct(by['dividend_yield']['metrics']['超额年化_vs沪深300'])],
        ["稳健底仓型", "低估值 bp / ep_ttm", "Barra Value；A股长期最稳的价值锚，熊市抗压", R.pct(by['bp']['metrics']['超额年化_vs沪深300']) + ' / ' + R.pct(by['ep_ttm']['metrics']['超额年化_vs沪深300'])],
        ["稳健底仓型", "低波动 vol60 / 特质波动 ivol60", "Ang et al.(2006) IVOL；财通证券(2026)调整特质波动多头超额 6.73%", R.pct(by['vol60']['metrics']['超额年化_vs沪深300']) + ' / ' + R.pct(ivol60_ex)],
        ["稳健底仓型", "非线性市值 nonlinear_mv", "Barra Nonlinear Size；RankIC≈0 但多头超额稳定、换手仅 73%", R.pct(by['nonlinear_mv']['metrics']['超额年化_vs沪深300'])],
        ["量价增强型", "低换手 turnover20 / Amihud", "Barra Liquidity；A股近一年流动性与波动率因子持续居前（中信建投跟踪）", R.pct(by['turnover20']['metrics']['超额年化_vs沪深300'])],
        ["量价增强型", "量价背离 corr_pv20 / corr_rank_pv20", "WorldQuant/Alpha158 里的量价相关类；ICIR 高但换手极高", R.pct(by['corr_pv20']['metrics']['超额年化_vs沪深300'])],
        ["量价增强型", "融资买入过热 margin_overheat", "杠杆资金拥挤度反向；本轮 ICIR 0.59", R.pct(by['margin_overheat']['metrics']['超额年化_vs沪深300'])],
        ["行为金融型", "CGO(资本利得突出量)", "Grinblatt & Han(2005)；广发金工(2024)低频 IC -4.2%、多头年化 18.8%", '<b>' + R.pct(by['cgo_100']['metrics']['超额年化_vs沪深300']) + '（本口径失效，见第三节）</b>'],
        ["行为金融型", "筹码成本分歧度 cgo_disp100", "CGO 参考价格的加权离散度；本轮新检验", R.pct(by['cgo_disp100']['metrics']['超额年化_vs沪深300'])],
        ["质量/成长型", "ROE / 净利率 / 营收增速", "Barra Earnings & Growth；A股弱有效、方向稳，适合做组合压舱石", R.pct(by['roe_ttm']['metrics']['超额年化_vs沪深300']) + ' / ' + R.pct(by['net_margin']['metrics']['超额年化_vs沪深300'])],
        ["复合型(推荐)", "红利+低波+BP / 四因子低相关复合", "中信证券：红利+低波+质量+估值长期稳健；低相关叠加降噪", '<b>' + R.pct(by['div_lowvol_bp']['metrics']['超额年化_vs沪深300']) + ' / ' + R.pct(four['metrics']['超额年化_vs沪深300']) + '</b>'],
    ], ["档位", "因子", "业界依据", "本轮实测超额vs300"])

    parts = [f"""<html><head><meta charset='utf-8'><title>业界有效因子与 CGO 实测报告</title><style>{R.CSS}</style></head><body><div class='wrap'>
<h1>业界验证有效的因子：逐条实测 + CGO 完整实现与检验</h1>
<p class='sub'>生成时间 {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M')} · 中证800历史成分股 · 2016-08 起 · 市值+行业中性化 · 2%/98%去极值+z-score · Top100+缓冲250 · 每20交易日调仓 · 次日开盘 · 佣金万三+滑点千一 · 全部为<b>纯多头</b></p>

<div class='card'>
<h2>一、先说结论（不绕弯）</h2>
<ul>
<li><b>最稳的不是某个"神奇单因子"，而是红利 / 低波 / 价值 / 非线性市值这四类低相关稳健风格。</b>本次 33 个因子 + 1 个复合组合同口径实测，扣费后超额沪深300最高的是 <code>dividend_yield</code> <b>+5.82%</b>，紧随其后的是三因子等权复合 <code>div_lowvol_bp</code> <b>+5.75%</b>（RankIC 从 0.0425 提到 <b>0.0612</b>，信息比率 0.59），四因子低相关复合 <code>four_low_corr</code> <b>{R.pct(four['metrics']['超额年化_vs沪深300'])}</b>。</li>
<li><b>CGO 我完整实现了（20/60/100/120日 + 成本分歧度 + 去反转残差），实测结论：在这套真实扣费口径下，CGO 本体不赚钱，不建议单独用。</b>四个窗口扣费超额为 <b>-1.19% ~ -1.65%</b>，年化单边换手高达 <b>374%~759%</b>，微弱 RankIC 全被交易成本吃掉；把 20 日涨幅从 CGO 里剔除后（<code>cgo_resid_rev20</code>）RankIC 转负 -0.0082、超额 -4.22%，说明 <b>CGO 的选股信息几乎全部来自短期反转</b>。</li>
<li><b>但 CGO 的派生成分「筹码成本分歧度」<code>cgo_disp100</code> 有效</b>：超额 <b>+1.20%</b>、换手 278%、回撤 -33.3%，且与 CGO 本体相关仅 -0.09，是一个相对独立的新信息。</li>
<li><b>为什么你一个个试都没效果：</b>不是没找到好因子，而是①单因子 RankIC 普遍只有 0.02~0.06，②高频变动的因子的换手 400%~800%、年均成本 2%~3%，把毛超额吃光，③很多"新因子"其实是同一个因子换皮（下表相关系数），④研报口径（周频、全A、不中性化、不扣费或多空）与你的口径不一致。</li>
</ul>
</div>

<div class='card'>
<h2>二、业界验证有效的因子清单（附出处与本轮实测）</h2>
<p class='sub'>按"长期稳健性"分三档；出处为公开研报/经典文献，实测列为本框架同口径扣费后超额年化 vs 沪深300。</p>
{industry_tbl}
</div>"""]

    parts.append(f"""
<div class='card'>
<h2>三、CGO 专题：完整实现 + 参数/口径检验</h2>
<h3>3.1 它到底在算什么</h3>
<p>CGO = Capital Gains Overhang（资本利得突出量），来自 Grinblatt &amp; Han (2005) 的前景理论与处置效应：
投资者<b>「急着卖赚钱的股票、死抱着套牢的股票」</b>。所以要先估算「现在还持仓的人的平均成本」即参考价格 RP，
再看现价相对这个成本是浮盈还是浮亏：</p>
<pre>换手率 V(t) = volume(t) / circulating_capital(t)          # t 日新换手的筹码占比
权重 w(t-n) = V(t-n) × ∏[s=1..n-1] (1 - V(t-n+s))         # n 日前买入且一直没卖出的概率
RP(t) = Σ w(t-n) × P(t-n) / Σ w(t-n)                     # 换手率加权平均成本
CGO(t) = ( Close(t) - RP(t) ) / RP(t)                    # 持仓者平均浮盈率</pre>
<p>实现要点（都在 <code>lab/factors.py</code> 的 <code>_cgo_components</code>）：
① 价格 P 用<b>复权 VWAP</b> = 未复权成交额×10⁴/成交量 ×(后复权收盘价/未复权收盘价)，与复权收盘价同口径，避免除权跳变；
② 用 <code>logS = cumsum(log(1-V))</code> 的对数累积乘积算生存概率 <code>exp(logS_t - logS_(t-n))</code>，避免连乘数值下溢；
③ <b>全程只用 t 日及之前数据</b>，无未来函数；④ 方向设为 <code>direction=-1</code>（CGO 越低=套牢盘越重=越看多），与广发/华宝研报一致。</p>
<p class='note'><b>研报复现情况：</b>广发金工《资本利得突出量的多频率测算》(2024) 用全A、周频、不中性化，低频 CGO IC 均值 -4.2%、多头年化 18.8%、多空 28%；
华宝证券《基于行为金融学的行为因子构建与测试》则明确指出 <b>CGO_80d 与 20 日反转的相关系数高达 0.82，剔除反转后多空累积收益归零</b>。下面用你的数据验证这两件事。</p>
<h3>3.2 参数敏感性（20 / 60 / 100 / 120 日 + 残差版 + 分歧度）</h3>
{cgo_tbl}
<p class='sub'>四个窗口全部跑输，窗口越长换手越低、但 IC 也越弱；方向符合研报（RankIC 为正 = -CGO 与未来收益同向），信号本身没反，是<b>幅度太弱 + 换手太高</b>。</p>
<h3>3.3 相关性证据：CGO 与反转是不是同一个因子？</h3>
<p>预处理后横截面秩相关均值：<code>cgo_100</code> 与 <code>rev20</code> = <b>{cgo_rev20:.2f}</b>，与 <code>rev60</code> = <b>{cgo_rev60:.2f}</b>；
而与 <code>dividend_yield</code> = {cgo_div:.2f}、<code>bp</code> = {cgo_bp:.2f} 几乎无关。
把 rev20 从 cgo_100 中横截面 OLS 剔除得到 <code>cgo_resid_rev20</code>，RankIC 直接翻负到 <b>-0.0082</b>、超额 <b>-4.22%</b> ——
<b>实证复现了华宝的结论：CGO 在这个口径下就是反转因子的换皮，没有独立 Alpha。</b></p>
<img src="{corr_heatmap(corr)}"/>
<h3>3.4 口径敏感性：为什么研报说有效，我这里却是负的？</h3>
{sens_tbl}
<img src="{sens_chart(sens)}"/>
<p class='note'><b>读法（关键证据）：</b>在 S7「全A / 不中性 / 周频」下，<code>cgo_100</code> 的 RankIC 升到 <b>{R.num(s7['RankIC'],4)}</b>，
说明<b>信号本身确实存在</b>，与广发研报 IC -4.2% 方向一致；但同期年化单边换手 <b>{R.pct(s7['换手'],0)}</b>、年均成本率 <b>{R.pct(s7['成本率'],2)}</b>，
扣费后年化收益 {R.pct(s7['扣费年化'])}、超额 {R.pct(s7['超额300'])}。
而在默认中证800/中性/20日口径（S1）成本率只有 {R.pct(s1['成本率'],2)}，IC 也降到 {R.num(s1['RankIC'],4)}。
<b>7 种口径里 CGO 扣费超额全部为负（唯一例外 S2 的 +0.10%≈0）</b>：研报的「多头年化 18.8%」是<b>毛收益 / 全市场周频等权</b>口径，
一旦落到次日开盘成交、涨跌停约束、万三佣金+千一滑点的真实多头组合上，CGO 的微弱信号全被换手成本吞掉。
这也解释了为什么<b>低频稳健因子（红利、BP、低波、非线性市值）才是能长期留下的东西</b>。</p>
</div>
""")

    parts.append(f"""
<div class='card'>
<h2>四、全部 {len(df)} 个因子排行榜（扣费后超额 vs 沪深300，前 15）</h2>
{rank_tbl}
<img src="{d['img']}"/>
<h3>净值对比：强势因子 / 复合 vs CGO</h3>
<img src="{nav_chart(d['results'])}"/>
</div>

<div class='card'>
<h2>五、真正能提升效果的做法：低相关因子复合</h2>
<p>你一个个试没效果的根本原因是<b>单因子信噪比太低</b>。把相关性低、逻辑互补的因子先各自截面 z-score 再等权相加，
相当于给信号做平均降噪：RankIC 从 0.0425（股息单因子）升到 <b>0.0612</b>（红利+低波+BP），而换手几乎不变。</p>
{comp_tbl}
<img src="{four_img}"/>
<p class='sub'><code>four_low_corr</code> = z(股息率) − z(60日波动) + z(BP) − z((ln市值−均值)²)，四项等权。
其中 <code>vol60</code> 与 <code>ivol60</code> 相关高达 {vol_ivol:.2f}，属于同一类信息，<b>不要同时塞进组合假装分散</b>；
真正低相关的是：红利 ↔ BP(0.34) ↔ 低波(0.31) ↔ 非线性市值(≈0) ↔ CGO/反转(≈0)。</p>
</div>

<div class='card'>
<h2>六、给你的实操结论</h2>
<ol>
<li><b>别再逐个盲试单因子了。</b>先固定「红利 + 低波 + BP + 非线性市值」这类低相关稳健底仓，把换手率压到 100% 左右（当前成本约 0.4%/年），再考虑加量价增强项。</li>
<li><b>要加量价项，先看换手。</b><code>corr_pv20</code> / <code>corr_rank_pv20</code> 的 RankIC 和 ICIR 都很漂亮（0.046 / 0.59），但年化换手 658%，年均成本 3%，扣费后只剩 +2.87%。要么把调仓周期拉长、加大 buffer，要么只在信号极值时才换仓。</li>
<li><b>CGO 怎么用：</b>不建议单独作多头排序因子——7 种口径实测全部跑输，即使换成周频+中小盘也只是把 IC 做高、同时把换手推到 1600%+、成本抬到 4%~5%，扣费后更差。可以考虑的用法是把它当「低 CGO（套牢盘）」<b>状态标签做分层</b>（广发报告的用法：低 CGO 组里按小市值选、高 CGO 组里按低振幅选），或改用本轮验证出的 <code>cgo_disp100</code> 成本分歧度作辅助项。</li>
<li><b>想要更强，靠 ML 融合而不是挑单因子：</b>框架里的 Walk-Forward LightGBM 已把这些因子统一喂进去，历史实测 RankIC 0.051、超额 +5.00%，可作参考基线。</li>
</ol>
<p class='sub'>命令备忘：<code>/workspace/qlib_env/bin/python run_lab.py --mode single --factor cgo_100</code> ·
<code>--factor div_lowvol_bp,four_low_corr,ivol60</code> · <code>--set factor.neutral_ind=false --set backtest.rebalance_days=5</code></p>
</div>
</div></body></html>""")

    with open(HTML_PATH, "w", encoding="utf-8") as f:
        f.write("".join(parts))
    print(f"[done] {HTML_PATH} ({os.path.getsize(HTML_PATH)//1024} KB)")

if __name__ == "__main__":
    main()
