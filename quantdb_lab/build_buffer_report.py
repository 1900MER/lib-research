# -*- coding: utf-8 -*-
"""生成《持有缓冲区降换手实测报告.html》（自包含 HTML，图表 base64 内嵌）。"""
import os
import sys
import pickle

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from lab import report as R

plt.rcParams["font.sans-serif"] = ["Noto Serif CJK SC", "Noto Sans CJK SC", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

OUT = "/workspace/quantdb_lab/output_buffer"
HTML_OUT = "/workspace/持有缓冲区降换手实测报告.html"

df_cmp = pd.read_csv(f"{OUT}/old_vs_new_default.csv")
df_s1 = pd.read_csv(f"{OUT}/s1_buffer_sweep.csv")
df_s2 = pd.read_csv(f"{OUT}/s2_reb_buffer_grid.csv")
df_s3 = pd.read_csv(f"{OUT}/s3_weight_band.csv")
df_ml = pd.read_csv(f"{OUT}/ml_buffer_sweep.csv")
with open(f"{OUT}/nav_store.pkl", "rb") as f:
    nav_store = pickle.load(f)
with open(f"{OUT}/ml_navs.pkl", "rb") as f:
    ml_navs = pickle.load(f)

CN = {
    "four_low_corr": "四因子复合(红利+低波+BP+非线性市值)",
    "div_lowvol_bp": "三因子复合(红利+低波+BP)",
    "dividend_yield": "股息率", "bp": "市净率倒数BP", "nonlinear_mv": "非线性市值",
    "vol60": "低波动vol60", "ivol60": "特质波动率ivol60", "margin_overheat": "融资买入过热",
    "turnover20": "低换手率turnover20", "corr_pv20": "量价背离corr_pv20",
    "rev20": "20日反转rev20", "cgo_100": "CGO(100日)",
}


def make_tradeoff_fig():
    picks = [("ivol60", 600), ("vol60", 600), ("four_low_corr", 400), ("corr_pv20", 600)]
    bvals = [100, 150, 250, 400, 600, 800]
    xlabels = ["100\n(1倍·无缓冲)", "150\n(1.5倍)", "250\n(2.5倍·旧默认)", "400\n(4倍)", "600\n(6倍)", "800\n(8倍)"]
    fig, axes = plt.subplots(2, 2, figsize=(14, 9), dpi=110)
    for ax, (name, new_b) in zip(axes.flatten(), picks):
        sub = df_s1[(df_s1["因子"] == name) & (df_s1["buffer"].isin(bvals))].set_index("buffer").loc[bvals]
        x = np.arange(len(bvals))
        ax.bar(x, sub["年化单边换手"] * 100, color="#b8d8ee", edgecolor="#7fb3d5", width=0.62, label="年化单边换手%(左轴)")
        ax.set_ylabel("年化单边换手 (%)", fontsize=10)
        ax.set_xticks(x)
        ax.set_xticklabels(xlabels, fontsize=8)
        ax.grid(axis="y", alpha=0.2)
        ax2 = ax.twinx()
        ax2.plot(x, sub["超额vs300"] * 100, color="#c0392b", marker="o", lw=2.2, ms=6, label="扣费超额vs300%(右轴)")
        ax2.axhline(0, color="#999", lw=0.7, ls="--")
        ax2.set_ylabel("扣费超额年化 vs 沪深300 (%)", color="#c0392b", fontsize=10)
        # 标出新默认点
        idx_new = bvals.index(new_b)
        ax2.scatter([idx_new], [sub.loc[new_b, "超额vs300"] * 100], marker="*", s=320, color="#f39c12",
                    edgecolor="#b9770e", zorder=6, label=f"新默认 b={new_b}")
        ax.set_title(f"{name}（{CN[name]}）  Top100、调仓20日不变", fontsize=11)
        h1, l1 = ax.get_legend_handles_labels()
        h2, l2 = ax2.get_legend_handles_labels()
        ax.legend(h1 + h2, l1 + l2, fontsize=8, loc="upper left")
    fig.suptitle("持有缓冲区宽度与「换手率-扣费超额」的权衡（橙星 = 已写入配置的新默认）", fontsize=14)
    fig.tight_layout()
    return R.fig_b64(fig)


def make_nav_fig():
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.8), dpi=110)
    ax = axes[0]
    specs = [("ivol60|b250_r20", "b=250 旧默认(换手202%,超额+3.30%)", "#7f8c8d", 2.2, "-"),
             ("ivol60|b1000_r20", "b=1000 超宽(换手63%,超额+5.08%)", "#2980b9", 1.4, "-"),
             ("ivol60|b600_r20", "b=600 新默认(换手87%,超额+7.75%)", "#c0392b", 2.4, "-"),
             ("ivol60|b600_r40", "b=600 + 40日调仓", "#e67e22", 1.8, "--")]
    for k, lbl, c, lw, ls in specs:
        nav = nav_store[k]
        ex = nav["超额_vs300"]
        ax.plot(ex.index, ex.values, color=c, lw=lw, ls=ls, label=lbl)
    ax.axhline(1.0, color="#aaa", lw=0.8)
    ax.set_title("特质波动率 ivol60：宽缓冲前后超额沪深300净值", fontsize=11)
    ax.legend(fontsize=8, loc="upper left")
    ax.grid(alpha=0.25)

    ax = axes[1]
    m_specs = [("reb20_b250", "b=250 旧默认(换手399%)", "#7f8c8d", 2.2, "-"),
               ("reb20_b400", "b=400(换手242%)", "#2980b9", 1.5, "-"),
               ("reb20_b600", "b=600 新默认(换手122%)", "#c0392b", 2.4, "-"),
               ("reb60_b600", "b=600 + 60日调仓(换手71%)", "#e67e22", 1.8, "--")]
    m_ex = {(20, 250): (399, 2.77), (20, 400): (242, 3.82), (20, 600): (122, 4.50), (60, 600): (71, 4.56)}
    for k, lbl, c, lw, ls in m_specs:
        nav = ml_navs[k]
        ex = nav["超额_vs300"]
        ax.plot(ex.index, ex.values, color=c, lw=lw, ls=ls, label=lbl)
    ax.axhline(1.0, color="#aaa", lw=0.8)
    ax.set_title("ML 合成因子(28特征LightGBM)：宽缓冲前后超额沪深300净值", fontsize=11)
    ax.legend(fontsize=8, loc="upper left")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    return R.fig_b64(fig)


def flow_svg():
    def rect(x, y, w, h, fill, stroke, text_lines, fs=13, color="#222", rx=10):
        s = f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="{fill}" stroke="{stroke}" stroke-width="1.8"/>'
        n = len(text_lines)
        for i, t in enumerate(text_lines):
            ty = y + h / 2 - (n - 1) * (fs + 3) / 2 + i * (fs + 3) + fs * 0.35
            s += f'<text x="{x + w/2}" y="{ty}" text-anchor="middle" font-size="{fs}" fill="{color}" font-family="Noto Sans CJK SC, Microsoft YaHei, sans-serif">{t}</text>'
        return s

    def arrow(x1, y1, x2, y2, label="", lx=None, ly=None, color="#555"):
        s = f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{color}" stroke-width="2" marker-end="url(#arr)"/>'
        if label:
            lx = (x1 + x2) / 2 if lx is None else lx
            ly = (y1 + y2) / 2 - 6 if ly is None else ly
            s += f'<text x="{lx}" y="{ly}" text-anchor="middle" font-size="12.5" fill="{color}" font-family="Noto Sans CJK SC, sans-serif" font-weight="bold">{label}</text>'
        return s

    svg = ['<svg viewBox="0 0 1120 760" xmlns="http://www.w3.org/2000/svg" style="width:100%;max-width:1120px;background:#fafbfd;border-radius:10px;">']
    svg.append('''<defs><marker id="arr" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
      <path d="M 0 0 L 10 5 L 0 10 z" fill="#555"/></marker></defs>''')

    # 第一行
    svg.append(rect(30, 30, 240, 62, "#eaf3fd", "#3370ff", ["① 因子打分矩阵 z(T,N)", "仅信号日收盘前数据，已中性化"]))
    svg.append(rect(340, 30, 250, 62, "#eaf3fd", "#3370ff", ["② 可投池内横截面排名", "rank(j)=1..M，日均 M≈694 只"]))
    svg.append(rect(660, 30, 210, 62, "#fff4e5", "#e67e22", ["③ 读取老持仓 H", "昨日实际持有股票"]))
    svg.append(arrow(270, 61, 340, 61, "取 t 日打分", ly=50))
    svg.append(arrow(590, 61, 660, 61, "对照持仓", ly=50))
    svg.append(arrow(765, 92, 765, 150, "逐只检查老持仓 j 的 rank(j)", lx=880, ly=126))

    # 判断框（用菱形多边形）
    svg.append('<polygon points="765,145 1010,205 765,265 520,205" fill="#fef9e7" stroke="#d4ac0d" stroke-width="2"/>')
    svg.append('<text x="765" y="200" text-anchor="middle" font-size="14" font-weight="bold" fill="#7d6608" font-family="Noto Sans CJK SC, sans-serif">rank(j) ≤ buffer ？</text>')
    svg.append('<text x="765" y="221" text-anchor="middle" font-size="12" fill="#7d6608" font-family="Noto Sans CJK SC, sans-serif">（且未跌停/未停牌可正常卖出）</text>')

    # 左右分支
    svg.append(arrow(560, 245, 290, 310, "是：排名≤buffer，保留！", lx=385, ly=272, color="#1e8449"))
    svg.append(arrow(970, 245, 945, 310, "", color="#c0392b"))
    svg.append('<rect x="946" y="262" width="118" height="22" fill="#fafbfd"/>')
    svg.append('<text x="1005" y="278" text-anchor="middle" font-size="12.5" fill="#c0392b" font-weight="bold" font-family="Noto Sans CJK SC, sans-serif">否：跌出缓冲区</text>')
    svg.append(rect(120, 310, 310, 66, "#eafaf1", "#27ae60", ["④a 放入保留名单 keep_old", "哪怕今天有新股排名比它高，也不卖它"], color="#145a32"))
    svg.append(rect(770, 310, 310, 66, "#fdedec", "#e74c3c", ["④b 放入卖出名单", "开盘可卖则卖出（跌停则强制顺延保留）"], color="#7b241c"))

    # 补充跌出可投池规则
    svg.append(rect(70, 430, 270, 66, "#f4f6f7", "#7f8c8d", ["注：跌出股票池/变ST/新股过滤", "排名记为 N+10≈1525，正常清出"], fs=11.5))

    # 汇合生成目标
    svg.append(arrow(275, 376, 470, 442, "", color="#555"))
    svg.append(arrow(925, 376, 740, 442, "", color="#c0392b"))
    svg.append('<rect x="845" y="393" width="116" height="22" fill="#fafbfd"/>')
    svg.append('<text x="903" y="409" text-anchor="middle" font-size="12.5" fill="#c0392b" font-weight="bold" font-family="Noto Sans CJK SC, sans-serif">腾出资金与仓位</text>')
    svg.append(rect(340, 442, 560, 68, "#ebdef0", "#8e44ad", ["⑤ 生成目标名单 target（最多 TopK=100 只）", "先按排名放入 keep_old（超100只时留前100名老股），再用排名最靠前的新股补满空位"], fs=13, color="#4a235a"))
    svg.append(arrow(620, 510, 620, 566))

    # 权重微调 + 成交
    svg.append(rect(340, 566, 560, 76, "#eaf2f8", "#2e86c1", ["⑥ 次日开盘先卖后买 + 权重微调检查", "目标权重 slot = 净值 / TopK；仅当偏离超过 weight_band（默认5%）才减/补", "例如 weight_band=0.05：涨到1.05%就减回1%，改0.5则涨到1.5%才减"], fs=12, color="#1b4f72"))
    svg.append(arrow(620, 642, 620, 692))

    # 持有循环
    svg.append(rect(340, 692, 560, 50, "#e8f8f5", "#16a085", ["⑦ 持有至下一调仓日（每 rebalance_days=20 个交易日）"], fs=13, color="#0e6655"))
    # 回流线（最外侧绕行，从下方进入方块②，不穿任何盒子）
    svg.append('<polyline points="340,717 18,717 18,128 465,128 465,92" fill="none" stroke="#16a085" stroke-width="2" stroke-dasharray="6,4" marker-end="url(#arr)"/>')
    svg.append('<rect x="160" y="115" width="230" height="24" fill="#fafbfd"/>')
    svg.append('<text x="275" y="132" text-anchor="middle" font-size="12.5" fill="#0e6655" font-weight="bold" font-family="Noto Sans CJK SC, sans-serif">20个交易日后重新打分排名，循环往复</text>')
    svg.append("</svg>")
    return "".join(svg)


def main():
    # 新旧对照表（含 ML 新默认）
    rows_cmp = []
    for _, r in df_cmp.iterrows():
        b_old, b_new = int(r["旧buffer"]), int(r["新buffer"])
        rows_cmp.append([
            f"{r['因子']}", CN.get(r["因子"], ""), f"{b_old} → {b_new}",
            f"{r['旧换手']:.0%}", f"<b>{r['新换手']:.0%}</b>", f"-{r['换手降幅']*100:.0f}%",
            R.pct(r["旧超额vs300"]), f"<b>{R.pct(r['新超额vs300'])}</b>",
            f"{r['旧IR']:.2f} → {r['新IR']:.2f}",
            R.pct(r["旧成本率"]) + " → " + R.pct(r["新成本率"]),
        ])
    # ML 两行（b600@20 与 b600@60）
    ml_base = df_ml[(df_ml["rebalance_days"] == 20) & (df_ml["buffer"] == 250)].iloc[0]
    for _, mrow in df_ml[((df_ml["rebalance_days"] == 20) & (df_ml["buffer"] == 600)) |
                         ((df_ml["rebalance_days"] == 60) & (df_ml["buffer"] == 600))].iterrows():
        reb_lbl = f"{int(mrow['rebalance_days'])}日" if int(mrow["rebalance_days"]) != 20 else "20日(默认不变)"
        rows_cmp.append([
            f"<b>ml_prediction</b> (调仓{reb_lbl})", "机器学习综合因子", f"250 → {int(mrow['buffer'])}",
            f"{ml_base['年化单边换手']:.0%}", f"<b>{mrow['年化单边换手']:.0%}</b>",
            f"-{(1-mrow['年化单边换手']/ml_base['年化单边换手'])*100:.0f}%",
            R.pct(ml_base["超额vs300"]), f"<b>{R.pct(mrow['超额vs300'])}</b>",
            f"{ml_base['IR_vs300']:.2f} → {mrow['IR_vs300']:.2f}",
            R.pct(ml_base["年均成本率"]) + " → " + R.pct(mrow["年均成本率"]),
        ])
    cmp_tbl = R.style_table(rows_cmp, ["因子", "说明", "buffer 变化", "旧换手", "新换手", "换手降幅",
                                        "旧超额vs300", "新超额vs300", "IR 变化", "年均成本率 变化"])

    # S1 全量扫描宽表：每个因子一行，列出各 buffer 下的「换手 / 超额」
    bcols = [100, 250, 400, 600, 800, 1200]
    s1_rows = []
    for f in FACTORS_ORDER:
        sub = df_s1[df_s1["因子"] == f].set_index("buffer")
        row = [f"{f}", f"{CN.get(f, '')}"]
        for b in bcols:
            r = sub.loc[b]
            row.append(f"{r['年化单边换手']:.0%}<br><span style='color:#c0392b;font-weight:bold'>{R.pct(r['超额vs300'])}</span>")
        s1_rows.append(row)
    s1_tbl = R.style_table(s1_rows, ["因子", "说明", "b=100(无缓冲)", "b=250(旧默认)", "b=400", "b=600", "b=800", "b=1200"])
    # 单元格带 <br>，确认 style_table 不转义（检查）
    # 若 style_table 直接 f-string 拼接（项目一贯写法），<br> 正常生效

    # 换手拆解表（b=100 / b=250 / b=600 下，换股卖出 vs 权重微调）
    dec_rows = []
    for f in ["four_low_corr", "dividend_yield", "vol60", "ivol60", "corr_pv20", "rev20"]:
        sub = df_s1[df_s1["因子"] == f].set_index("buffer")
        for b in [100, 250, 600]:
            r = sub.loc[b]
            dec_rows.append([
                f"{f}" if b == 100 else "", f"b={b}",
                f"{r['年化单边换手']:.1%}",
                f"{r['其中_换股卖出']:.1%}", f"{r['其中_权重微调']:.1%}",
                R.pct(r["超额vs300"]), R.pct(r["年均成本率"]),
            ])
    dec_tbl = R.style_table(dec_rows, ["因子", "buffer", "年化单边换手(合计)", "其中：换股卖出贡献", "其中：权重微调贡献", "扣费超额vs300", "年均成本率"])

    # ivol60 跨调仓周期稳健性表
    iv = df_s2[(df_s2["因子"] == "ivol60") & (df_s2["buffer"].isin([100, 250, 400, 600]))]
    iv_rows = []
    for b in [100, 250, 400, 600]:
        sub = iv[iv["buffer"] == b].set_index("rebalance_days")
        iv_rows.append([
            f"b={b}" + ("（旧默认）" if b == 250 else ("（新默认）" if b == 600 else "")),
            *[f"{sub.loc[reb, '年化单边换手']:.0%} / <b>{R.pct(sub.loc[reb, '超额vs300'])}</b>" for reb in [10, 20, 40, 60]],
        ])
    iv_tbl = R.style_table(iv_rows, ["buffer", "10日调仓：换手/超额", "20日调仓：换手/超额", "40日调仓：换手/超额", "60日调仓：换手/超额"])

    # ivol60 逐年超额（直接从净值序列计算几何年度超额）
    yr_rows = []
    ex_old = nav_store["ivol60|b250_r20"]["超额_vs300"]
    ex_new = nav_store["ivol60|b600_r20"]["超额_vs300"]
    yo = ex_old.resample("YE").last() / pd.concat([pd.Series([1.0], index=[ex_old.index[0]]), ex_old.resample("YE").last()]).iloc[:-1].values - 1
    # 上面简便写法容易错位，用标准函数
    from lab.backtest import yearly_returns
    yo = yearly_returns(ex_old)
    yn = yearly_returns(ex_new)
    for y in yo.index:
        diff = yn.loc[y] - yo.loc[y]
        yr_rows.append([str(y), R.pct(yo.loc[y]), f"<b>{R.pct(yn.loc[y])}</b>",
                        f"<span style='color:{'#c0392b' if diff >= 0 else '#1e8449'}'>{diff*100:+.1f}pct</span>"])
    yr_tbl = R.style_table(yr_rows, ["年份", "ivol60 旧默认(b250)超额", "ivol60 新默认(b600)超额", "超额改善"])

    # ML buffer 扫描表
    ml_rows = []
    for reb in [20, 40, 60]:
        for b in [100, 250, 400, 600, 800]:
            r = df_ml[(df_ml["rebalance_days"] == reb) & (df_ml["buffer"] == b)].iloc[0]
            ml_rows.append([
                f"{reb}日" if b == 100 else "", f"b={b}" + ("（旧默认）" if (reb == 20 and b == 250) else ("（新默认）" if (reb == 20 and b == 600) else "")),
                R.pct(r["年化单边换手"], 1), R.pct(r["扣费年化"]), f"<b>{R.pct(r['超额vs300'])}</b>",
                R.num(r["IR_vs300"]), R.pct(r["最大回撤"]), R.pct(r["年均成本率"]),
            ])
    ml_tbl = R.style_table(ml_rows, ["调仓周期", "buffer", "年化单边换手", "扣费年化收益", "超额vs300", "IR", "最大回撤", "年均成本率"])

    # 联合方案推荐表（想进一步压换手）
    adv_specs = [
        ("four_low_corr", 20, 400, "保持20日调仓，只改宽缓冲"),
        ("four_low_corr", 60, 250, "60日调仓 + 原缓冲250（换手73%）"),
        ("div_lowvol_bp", 60, 600, "60日调仓 + b600（换手45%）"),
        ("dividend_yield", 60, 250, "60日调仓 + b250（换手76%，超额+6.39%）"),
        ("vol60", 60, 600, "60日调仓 + b600（换手53%，超额+5.88%）"),
        ("corr_pv20", 60, 400, "60日调仓 + b400（换手176%，超额+4.12%）"),
        ("corr_pv20", 20, 600, "保持20日调仓，b600（换手162%）"),
    ]
    adv_rows = []
    for f, reb, b, note in adv_specs:
        r = df_s2[(df_s2["因子"] == f) & (df_s2["rebalance_days"] == reb) & (df_s2["buffer"] == b)].iloc[0]
        base = df_s2[(df_s2["因子"] == f) & (df_s2["rebalance_days"] == 20) & (df_s2["buffer"] == 250)].iloc[0]
        adv_rows.append([f, note, f"{base['年化单边换手']:.0%} → <b>{r['年化单边换手']:.0%}</b>",
                         f"{R.pct(base['超额vs300'])} → <b>{R.pct(r['超额vs300'])}</b>",
                         f"{base['IR_vs300']:.2f} → <b>{r['IR_vs300']:.2f}</b>", R.pct(r["最大回撤"])])
    adv_tbl = R.style_table(adv_rows, ["因子", "方案说明", "换手(旧→新)", "扣费超额vs300(旧→新)", "IR(旧→新)", "新方案最大回撤"])

    # weight_band 补充实验表（b600 / 现状0.05 vs 0.2 vs 0.5）
    wb_rows = []
    for f in ["four_low_corr", "ivol60", "vol60", "corr_pv20"]:
        sub = df_s3[(df_s3["因子"] == f) & (df_s3["buffer"] == 600)].set_index("weight_band")
        for wb in [0.05, 0.2, 0.5]:
            r = sub.loc[wb]
            wb_rows.append([
                f if wb == 0.05 else "", "b=600", f"weight_band={wb}" + ("（默认现状）" if wb == 0.05 else ""),
                R.pct(r["年化单边换手"], 1), R.pct(r["其中_权重微调"], 1), R.pct(r["超额vs300"]), R.num(r["IR_vs300"]),
            ])
    wb_tbl = R.style_table(wb_rows, ["因子", "buffer", "权重微调阈值", "年化单边换手", "其中权重微调换手", "扣费超额vs300", "IR"])

    tradeoff_img = make_tradeoff_fig()
    nav_img = make_nav_fig()

    html = f"""<!DOCTYPE html>
<html lang="zh-CN"><head><meta charset="utf-8"><title>持有缓冲区降换手实测报告</title>
<style>{R.CSS}
.box {{ border:1px solid #dde3ec; border-radius:10px; padding:14px 18px; background:#f8fafc; margin:12px 0; }}
.kpi-grid {{ display:grid; grid-template-columns:repeat(3,1fr); gap:14px; margin:16px 0; }}
.kpi {{ background:linear-gradient(135deg,#fff,#f3f7ff); border:1px solid #cfe0f7; border-radius:12px; padding:16px 18px; }}
.kpi h4 {{ margin:0 0 8px; color:#2c3e50; font-size:14px; }}
.kpi .big {{ font-size:24px; font-weight:800; color:#c0392b; margin:4px 0; }}
.kpi p {{ margin:4px 0; font-size:12.5px; color:#555; line-height:1.5; }}
code {{ background:#eef2f7; padding:2px 6px; border-radius:4px; font-size:12.5px; }}
pre {{ background:#263238; color:#eceff1; padding:14px 18px; border-radius:8px; overflow-x:auto; font-size:13px; line-height:1.6; }}
</style></head><body><div class="wrap">
<h1>持有缓冲区（Buffer）降换手实测报告</h1>
<p class="sub">测试区间：2016-07-22 ~ 2026-12-25（预热160个交易日后统一起算） · 中证800历史成分可投池（日均有效可投约 694 只） · Top100 纯多头 · 次日开盘成交 · 扣佣金万三+滑点千一+印花税 · 市值+行业中性化</p>

<div class="kpi-grid">
  <div class="kpi"><h4>最大惊喜：特质波动率 ivol60</h4><div class="big">换手 202% → 87%</div><p>超额沪深300 反而从 <b>+3.30% → +7.75%</b>，IR 从 0.36 升到 <b>0.80</b>，最大回撤 -34.9% → -32.3%。buffer 250 → 600。</p></div>
  <div class="kpi"><h4>机器学习综合因子 ML</h4><div class="big">换手 399% → 122%</div><p>超额沪深300 从 <b>+2.77% → +4.50%</b>，回撤 -46.0% → -40.3%，年均交易成本 1.56% → 0.50%。buffer 250 → 600。</p></div>
  <div class="kpi"><h4>高换手代表：20日反转 rev20</h4><div class="big">换手 765% → 68%</div><p>buffer 250 → 800（覆盖绝大多数可投池）。扣费超额从 <b>-2.41% 转正到 +1.21%</b>，成本率从 2.61% 降到 0.26%。</p></div>
</div>

<div class="card">
<h2>一、结论与已经帮你改好的配置</h2>
<p><b>结论：</b>之前换手率降不下来，核心不是回测引擎没有缓冲区，而是 <b>buffer=250 对排名变化快的因子太窄了</b>——在日均只有约 694 只有效打分的可投池里，第 250 名只是前 36% 的位置；20 日反转、量价背离这类因子的 Top100 股票过 20 天常常掉到三四百名，于是照样被卖掉换股。把缓冲区放宽到 <b>400~600</b>（即排名还在全池前 57%~86% 就不卖），换手立刻断崖式下降，而且在<b>低波动/特质波动/机器学习打分</b>上，因为减少了追涨排名噪音和交易费，扣费超额收益反而显著更高。</p>
<p><b>已落地的修改（默认开箱即用）：</b></p>
<ul>
<li><code>configs/config.yaml</code>：全局默认 <code>buffer</code> 从 <code>250</code> 提高到 <code>400</code>（未单独配置的因子统一享受 4 倍宽度缓冲）；新增 <code>buffer_by_factor</code> 专属缓冲区映射（下列实测平台期数值），对 <code>vol60 / ivol60 / margin_overheat / turnover20 / corr_pv20 / cgo_*</code> 设为 <code>600</code>，<code>rev20</code> 设为 <code>800</code>，<code>four_low_corr / div_lowvol_bp</code> 设为 <code>400</code>，<code>ml_prediction</code> 设为 <code>600</code>。</li>
<li><code>lab/evaluate.py</code> + <code>lab/pipeline.py</code>：自动按因子匹配专属 buffer；若你在命令行显式传 <code>--set backtest.buffer=xxx</code>，则清空专属映射、全部听命令行的。</li>
<li><code>lab/backtest.py</code>：新增可配置的权重微调阈值 <code>weight_band</code>（默认 <code>0.05</code> 与原行为完全一致），并把换手拆解成「换股卖出」和「权重微调」两部分写进 metrics 方便诊断。</li>
<li><code>lab/report.py</code>：单因子报告标题显示该因子<b>实际使用</b>的 buffer；批量排行榜 CSV 新增「缓冲buffer」列。已通过官方入口 <code>run_lab.py</code> 实测验证。</li>
</ul>
{cash_warn()}
<h3>新旧默认配置同口径对照（调仓周期仍固定 20 日不变，只改持有缓冲区）</h3>
{cmp_tbl}
<p class="note">注：<code>dividend_yield</code>（股息率）和 <code>bp</code> 本身换手就不高，跟随新的全局默认 buffer=400 后换手进一步降到 99% / 77%（股息率超额从 +5.82% 微降至 +5.53%，BP 几乎不变）。若你想让股息率保留最高超额 +5.82%，可在 <code>buffer_by_factor</code> 里加一行 <code>dividend_yield: 250</code>。ML 第二行展示了「b=600 + 60日调仓」的进阶组合（调仓周期本身也放宽了）。</p>
<pre># 直接跑（自动使用新默认/专属 buffer）
/workspace/qlib_env/bin/python /workspace/quantdb_lab/run_lab.py --mode single --factor ivol60,vol60,four_low_corr

# 临时想测无缓冲或别的 buffer（会自动覆盖 buffer_by_factor，所有因子统一用这个值）
/workspace/qlib_env/bin/python /workspace/quantdb_lab/run_lab.py --mode single --factor ivol60 --set backtest.buffer=600</pre>
</div>

<div class="card">
<h2>二、持有缓冲区到底怎么工作（方块流程图 + 具体数字例子）</h2>
{flow_svg()}
<h3>举个 5 只股票的直观例子：为什么 buffer 能拦住换手</h3>
<p>假设 <b>TopK = 3</b>（只持有 3 只股票），你手里目前拿着 <b>A、B、C</b>。今天最新打分出来，全市场排名前 5 名依次是：<b>D(第1)、E(第2)、A(第3)、B(第4)、F(第5)</b>，而你的老持仓 <b>C 掉到了第 12 名</b>。</p>
{R.style_table([
 ["buffer = 3（无缓冲）", "A(3)≤3 留；B(4)&gt;3 卖；C(12)&gt;3 卖", "卖掉 B、C，买入排名最高的新股 D、E", "<b>{D, E, A}</b>（换掉2只）"],
 ["buffer = 5", "A(3)、B(4) 都 ≤5 → 都留；只有 C(12)&gt;5 卖", "只卖 C，腾出的位置买排名最高的新股 D", "<b>{A, B, D}</b>（只换1只）"],
 ["buffer = 12（宽缓冲）", "A、B、C 的排名 3/4/12 全都 ≤12 → 全留", "一只都不卖，也不需要买新股", "<b>{A, B, C}</b>（零换股）"],
], ["buffer 设置", "逐只检查老持仓排名", "换仓动作", "调仓后持仓"]) }
<div class="box"><b>最关键的一个反直觉点（看 buffer=5 那一行）：</b>新股 E 明明排第 2 名，比老持仓 B（排第 4）更靠前，<b>但框架不会用 E 去替换 B</b>！因为规则是「先照顾老持仓：只要老持仓还在前 buffer 名就留下，剩下的空位才按排名从新面孔里挑」。这正是「持有缓冲区」能降换手的本质——<b>放弃对排名的精细追逐，只把跌出容忍线的股票换掉</b>。</div>
</div>

<div class="card">
<h2>三、为什么光调 buffer 不能把换手降到 0：换手的两个来源拆解</h2>
<p>我在回测引擎里把每次调仓成交额拆开统计，发现换手来自两块：<b>① 换股卖出</b>（把跌出缓冲区的股票整只卖掉换新股）和 <b>② 权重微调</b>（不换股，只是把涨多了的股票减回等权 1%、跌多了的补回 1%）。</p>
{dec_tbl}
<ul>
<li><b>窄缓冲（b=100/250）时，换手 95% 以上来自换股</b>：比如 <code>ivol60</code> 在 b=250 时换手 201.9%，其中换股卖出贡献 191.5%，权重微调只有 5.9%。这时加大 buffer 效果立竿见影。</li>
<li><b>宽缓冲（b=600）时，换股被大幅减少，权重微调占比自然凸显</b>：<code>ivol60</code> b=600 时总换手 87.5%，其中换股 66.1%、权重微调 16.7%。这也是为什么宽缓冲下换手不会降到零——老持仓涨涨跌跌偏离等权，每 20 天还会有少量再平衡交易（想进一步压这部分，见第六节 <code>weight_band</code>）。</li>
<li><b>还有一个重要物理上限：可投池只有约 694 只股票。</b>中证800 过滤 ST、新股、停牌后，每天平均只有 ~694 只股票有有效因子排名。当 buffer 调到 800、1000、1200 时，结果完全一样（比如 <code>ivol60</code> b=800 与 b=1200 换手都是 63.25%、超额都是 +5.08%），因为所有仍在可投池内的老持仓排名都 ≤694，全被留下了；只有跌出可投池（排名变成 N+10≈1525）的股票才会被清出。而把 buffer 设到 2000（超过 1525）会把已经跌出可投池的股票也强行留住，<b>不建议超过 1500</b>。</li>
</ul>
</div>

<div class="card">
<h2>四、12 个代表因子完整 buffer 扫描（调仓周期固定 20 日）</h2>
<p class="sub">下表每个格子第一行是「年化单边换手」，红色粗体第二行是「扣费后超额沪深300 年化」。</p>
{render_s1_grid()}
<img src="{tradeoff_img}" style="width:100%;margin-top:10px;border-radius:8px;"/>
</div>

<div class="card">
<h2>五、明星案例深挖：是偶然尖峰还是稳健平台？</h2>
<h3>1）特质波动率 ivol60：b=600 在 10/20/40/60 日所有调仓频率下都显著更好</h3>
<p><code>ivol60</code> 衡量剔除市场联动后的残余波动（低波动异象），方向为低 IVOL 看多。它的本质是<b>慢变量</b>，但每天滚动 60 日窗口会让短期名次上下抖动。旧默认 b=250 把「只是名次从第 80 滑到第 200、但本质仍是低波股」的持仓频繁卖掉，去追刚挤进前 100 的股票；改成 b=500~600 后，把这类无效抖动过滤掉了。</p>
{iv_tbl}
<p class="note">可以看到 b=600 下，无论 10 日、20 日、40 日还是 60 日调仓，超额年化都稳定在 <b>+6.51% ~ +7.75%</b>（旧默认 b=250 只有 +3.03% ~ +3.30%）。另外保守一点的 b=500 在 20 日调仓下换手 109.9%、超额 +7.07%、IR 0.74，也处在同一高平台上。需要客观指出：b=600 覆盖全池前 85%，持有篮子更“宽容”——它不再追求严格的 Top100 精选，而是用更宽的排名门槛换取长期拿住低特质波动股票的篮子收益。</p>
<h4>ivol60 逐年超额对比（相对沪深300，几何年度收益）</h4>
{yr_tbl}
<img src="{nav_img}" style="width:100%;margin-top:8px;border-radius:8px;"/>
<h3>2）机器学习综合因子：换手同样砍掉近七成，超额、回撤双改善</h3>
<p>用与之前完全相同的 28 特征 Walk-Forward LightGBM 重新训练（基线 b=250 完美复现了旧报告：换手 399.22%、超额 +2.77%、IR 0.341），唯一改 buffer：</p>
{ml_tbl}
<p class="note">解读：ML 预测分每天由滚动训练的模型给出，排名稳定性比单因子好，但 250 的缓冲仍让它每 20 天换掉约 1/3 的持仓（年换手近 4 倍），每年白交 1.56% 的成本。把 buffer 放宽到 600，年成本降到 0.50%，扣费超额几乎翻倍。若再拉长调仓到 60 日（b=600），换手可进一步压到 <b>70.7%</b>，超额 <b>+4.56%</b>、IR <b>0.57</b>。</p>
</div>

<div class="card">
<h2>六、如果还想把换手压得更低：另外两个旋钮（进阶可选，未强行改默认）</h2>
<h3>旋钮 A：调仓周期 rebalance_days × buffer 联合调整</h3>
<p>本次核心实验严格保持你原来的 20 日调仓不变，只改 buffer。如果你想把组合年化换手进一步压到 <b>40%~60%</b> 区间，可以把调仓周期从 20 日拉长到 40~60 日，配合适度 buffer（以下是 S2 联合网格 4×6 共 288 组回测里挑出的稳健组合）：</p>
{adv_tbl}
<p class="note">注意：拉长调仓周期并非对所有因子都更好——<code>corr_pv20</code>（量价背离）是快信号，拉到 60 日调仓只有在配合 b=400 时超额才提升（+4.12%），拉到 b=600 反而因信号过时而回落到 +2.46%。所以框架默认仍保持 20 日调仓，只把稳健的 buffer 调好。</p>

<h3>旋钮 B：权重微调阈值 weight_band（本次新增参数，默认 0.05 不变）</h3>
<p>引擎默认每 20 天把持仓尽量拉回等权（目标每只占组合净值 1/topk），偏离超过 <code>weight_band</code>（默认 5%）就交易。把它放宽到 0.2（偏离 20% 才动）或 0.5（偏离 50% 才动），可以让好股票「让利润奔跑」，不必刚涨一点就被卖掉。</p>
{wb_tbl}
<p class="note">实测例子：<code>vol60</code> 在 b=600 + weight_band=0.5 时，换手从 80% 进一步降到 <b>66.9%</b>，超额还微升到 <b>+6.40%</b>，IR 0.73；<code>four_low_corr</code> 在 b=250 + weight_band=0.5 时，换手 106%→94%，超额 +5.82%→+6.01%。<b>避坑提示：weight_band 必须小于 1</b>（比如 0.05~0.5）；设为 1.0 时「目标权重 &gt; 目标权重×1.0」永远不成立，会导致初始建仓都无法买入（我们实验中已观察到该边界现象，正常使用 0.05~0.5 不会触发）。</p>
</div>

<div class="card">
<h2>七、客观边界与使用建议（不吹参数）</h2>
<ul>
<li><b>缓冲区解决的是「成本与无效换仓」，不能凭空给差因子变出 Alpha。</b>CGO 家族就是最清楚的例子：<code>cgo_100</code> 把 buffer 从 250 放宽到 600 后，换手从 410% 暴降到 144%（成本率 1.39%→0.47%），超额从 -1.65% 改善到 -0.98%；但 <code>cgo_20/60/120</code> 虽然换手也降了六七成，超额仍在 -1.8%~-2.8% 之间。说明 CGO 在月度以上频率下的反转暴露本身 alpha 太薄，<b>降换手只能止血，不能救活信号本身</b>。</li>
<li><b>不要过度拟合单个数字。</b>ivol60 的 b=600（超额 +7.75%）比 b=700（超额 +6.14%）高出一截，说明 600 附近有一定参数敏感性。看好它的低波逻辑时，建议把它理解为「b=500~600 这个区间整体比 b=250 好」，而不是精确押注 600 这一点。</li>
<li><b>宽缓冲 ≠ 不风控。</b>所有推荐 buffer（250~800）都远小于跌出可投池的惩罚名次（~1525），所以一旦某只持仓股变成 ST、跌出指数成分池或被新股规则过滤，依然会被正常卖出，不会死拿垃圾股。</li>
<li><b>推荐直接使用的稳健组合：</b>想要低换手又高弹性，优先看 <code>ivol60</code>（新默认 b600，换手 87%、超额 +7.75%）和 <code>four_low_corr</code>（新默认 b400，换手 78%、超额 +5.93%，IR 0.61 更均衡、回撤更可控）。</li>
</ul>
<p class="sub">产出文件：扫描数据 CSV 位于 <code>/workspace/quantdb_lab/output_buffer/</code>（s1_buffer_sweep.csv / s2_reb_buffer_grid.csv / s3_weight_band.csv / ml_buffer_sweep.csv / old_vs_new_default.csv），官方入口验证报告：<code>/workspace/quantdb_lab/output/buffer_per_factor_verify.html</code>。复现脚本：<code>run_buffer_sweep.py</code>、<code>run_ml_buffer.py</code>、<code>build_buffer_report.py</code>。</p>
</div>

</div></body></html>"""

    with open(HTML_OUT, "w", encoding="utf-8") as f:
        f.write(html)
    print(f"[done] {HTML_OUT} ({os.path.getsize(HTML_OUT)//1024} KB)")


def cash_warn():
    return """<div class="box" style="background:#fff8e6;border-color:#f0c36d;">
<b>⚠️ 一处口径说明（保证你看到的数字口径一致）：</b>本次所有实验回测起点统一固定为 warmup=160（2016-07-22），与《业界有效因子与CGO实测报告》完全一致；ML 因子因样本外预测需要训练历史，起点为 2017-12-20（与旧 ML 报告一致，基线已分毫不差复现）。新配置只改了 buffer（及全局默认 weight_band=0.05），<b>Top100、20日调仓、中性化、交易费率全部保持原样</b>。</div>"""


def render_s1_grid():
    bcols = [100, 250, 400, 600, 800, 1200]
    rows_html = ['<table><thead><tr><th>因子</th><th>说明</th>' +
                 "".join(f"<th>b={b}" + ("<br>(无缓冲)" if b == 100 else ("<br>(旧默认)" if b == 250 else "")) + "</th>" for b in bcols) +
                 "</tr></thead><tbody>"]
    for f in FACTORS_ORDER:
        sub = df_s1[df_s1["因子"] == f].set_index("buffer")
        rows_html.append(f"<tr><td style='text-align:left'>{f}</td><td style='text-align:left'>{CN.get(f, '')}</td>")
        for b in bcols:
            r = sub.loc[b]
            style = "background:#fff3cd;font-weight:bold;" if (f in ("ivol60", "vol60", "margin_overheat", "turnover20", "corr_pv20", "cgo_100") and b == 600) else ""
            rows_html.append(f"<td style='text-align:center;{style}'>{r['年化单边换手']:.0%}<br><span style='color:#c0392b'>{R.pct(r['超额vs300'])}</span></td>")
        rows_html.append("</tr>")
    rows_html.append("</tbody></table>")
    return "".join(rows_html)


FACTORS_ORDER = ["four_low_corr", "div_lowvol_bp", "dividend_yield", "bp", "nonlinear_mv",
                 "vol60", "ivol60", "margin_overheat", "turnover20",
                 "corr_pv20", "rev20", "cgo_100"]

if __name__ == "__main__":
    main()
