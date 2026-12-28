# -*- coding: utf-8 -*-
"""生成《全量因子收益统一排名与公式总表》HTML 报告。"""
import base64, io, os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
font_manager.fontManager.addfont("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
plt.rcParams["font.sans-serif"] = ["Noto Sans CJK SC", "Noto Sans CJK JP", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

OUT = "/workspace/quantdb_lab/output_ranking"
d = pd.read_csv(f"{OUT}/full_ranking_raw.csv", encoding="utf-8-sig")

def pct(x, digits=2):
    return "—" if pd.isna(x) else f"{x*100:+.{digits}f}%"
def num(x, digits=2):
    return "—" if pd.isna(x) else f"{x:.{digits}f}"

# 主榜A剔除近一年才有的分钟因子（起点2018前8年空仓，年化会被严重稀释失真）
A = d[(d["榜"] == "A") & (d["类别"] != "分钟高频")].sort_values("超额vs300", ascending=False).reset_index(drop=True)
B = d[d["榜"] == "B"].sort_values("超额vs300", ascending=False).reset_index(drop=True)

def png_b64(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=130, bbox_inches="tight")
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode()

# 图1：主榜A Top25 超额vs300
top = A.head(25).iloc[::-1]
fig, ax = plt.subplots(figsize=(10, 8.5))
colors = ["#d62728" if v >= 0 else "#2ca02c" for v in top["超额vs300"]]
ax.barh(top["因子"], top["超额vs300"]*100, color=colors, alpha=0.85)
ax.axvline(0, color="#333", lw=0.8)
ax.set_xlabel("扣费后纯多头年化超额 vs 沪深300 (%)")
ax.set_title("主榜 A（2018-05-02 起）Top25 因子：超额收益排名")
ax.grid(axis="x", alpha=0.25)
for y, v in enumerate(top["超额vs300"]):
    ax.text(v*100 + (0.12 if v >= 0 else -0.12), y, f"{v*100:+.1f}%", va="center",
            ha="left" if v >= 0 else "right", fontsize=8)
img1 = png_b64(fig)

# 图2：主榜A 收益 vs 换手散点
fig, ax = plt.subplots(figsize=(9, 5.5))
ax.scatter(A["年化单边换手"]*100, A["超额vs300"]*100, c="#1f77b4", alpha=0.6, s=32, edgecolors="none")
hi = A[A["超额vs300"] >= 0.05]
for _, r in hi.iterrows():
    ax.annotate(r["因子"], (r["年化单边换手"]*100, r["超额vs300"]*100), fontsize=7, alpha=0.85)
ax.axhline(0, color="#999", lw=0.8)
ax.set_xlabel("年化单边换手 (%)")
ax.set_ylabel("扣费后年化超额 vs 沪深300 (%)")
ax.set_title("主榜 A：收益—换手分布（右上角为高收益低换手）")
ax.grid(alpha=0.25)
img2 = png_b64(fig)

# 图3：副榜B Top20
topb = B.head(20).iloc[::-1]
fig, ax = plt.subplots(figsize=(10, 7))
colors = ["#d62728" if v >= 0 else "#2ca02c" for v in topb["超额vs300"]]
ax.barh(topb["因子"], topb["超额vs300"]*100, color=colors, alpha=0.85)
ax.axvline(0, color="#333", lw=0.8)
ax.set_xlabel("扣费后纯多头年化超额 vs 沪深300 (%)")
ax.set_title("副榜 B（2026-01-28 起，近一年）Top20 因子")
ax.grid(axis="x", alpha=0.25)
for y, v in enumerate(topb["超额vs300"]):
    ax.text(v*100 + (0.3 if v >= 0 else -0.3), y, f"{v*100:+.1f}%", va="center",
            ha="left" if v >= 0 else "right", fontsize=8)
img3 = png_b64(fig)

def table(df, rank=True, show_start=False):
    head = ["#", "因子", "类别", "方向", "扣费年化", "超额vs300", "IR_vs300", "RankIC", "ICIR",
            "最大回撤", "年化换手", "公式 / 定义"]
    if show_start:
        head.insert(2, "起始日")
    out = ["<table><thead><tr>" + "".join(f"<th>{h}</th>" for h in head) + "</tr></thead><tbody>"]
    for i, r in df.iterrows():
        cells = [str(i+1) if rank else "", f"<b>{r['因子']}</b>", r.get("类别", ""),
                 "多" if r["方向"] == 1 else "空/反", pct(r["扣费年化"]),
                 f"<b style='color:{'#c0392b' if r['超额vs300']>=0 else '#27ae60'}'>{pct(r['超额vs300'])}</b>",
                 num(r["IR_vs300"]), num(r["RankIC"], 4), num(r["ICIR"]),
                 pct(r["最大回撤"]), pct(r["年化单边换手"], 0), r["公式"]]
        if show_start:
            cells.insert(2, r.get("起始日", ""))
        out.append("<tr>" + "".join(f"<td>{c}</td>" for c in cells) + "</tr>")
    out.append("</tbody></table>")
    return "\n".join(out)

html = f"""<!DOCTYPE html><html lang="zh-CN"><head><meta charset="utf-8">
<title>全量因子收益统一排名与公式总表</title>
<style>
body{{font-family:-apple-system,"Segoe UI","PingFang SC","Microsoft YaHei",sans-serif;margin:0;padding:28px 40px;color:#222;background:#fafafa;line-height:1.6}}
h1{{font-size:26px;margin:0 0 6px}} h2{{font-size:19px;margin:32px 0 10px;border-left:4px solid #c0392b;padding-left:10px}}
.sub{{color:#666;font-size:13px;margin-bottom:18px}}
.meta{{background:#fff;border:1px solid #e5e5e5;border-radius:8px;padding:14px 18px;font-size:13px;margin:14px 0}}
.meta b{{color:#c0392b}}
table{{border-collapse:collapse;width:100%;background:#fff;font-size:12px;margin:10px 0 20px}}
th{{background:#2c3e50;color:#fff;padding:8px 7px;text-align:left;white-space:nowrap;position:sticky;top:0}}
td{{border-bottom:1px solid #eee;padding:6px 7px;vertical-align:top}}
tr:nth-child(even) td{{background:#f7f9fb}}
td:last-child{{min-width:340px;color:#444}}
.figure{{background:#fff;border:1px solid #e5e5e5;border-radius:8px;padding:10px;margin:14px 0;text-align:center}}
.figure img{{max-width:100%}}
.note{{background:#fff8e6;border-left:4px solid #e67e22;padding:10px 14px;font-size:13px;margin:12px 0}}
</style></head><body>
<h1>全量因子收益统一排名与公式总表</h1>
<div class="sub">quantdb_lab · 共 {len(FACTORY) if False else len(set(d['因子']))} 个已注册因子 · 唯一变因子，其余全流程固定 · 纯多头 Top100 扣费口径</div>

<div class="meta">
<b>统一回测口径</b>：中证800 可投池 &nbsp;|&nbsp; Top100 等权 &nbsp;|&nbsp; 调仓 20 日、buffer 400（老持仓排名 ≤400 继续持有）&nbsp;|&nbsp; 次日开盘成交、T+1 &nbsp;|&nbsp; 佣金万三 + 滑点千一 + 印花税 &nbsp;|&nbsp; 2%/98% 去极值 + z-score + 市值/行业中性化 &nbsp;|&nbsp; 基准沪深300，<b>仅展示纯多头超额，无多空收益</b>。<br>
<b>排名指标</b>：按「扣费后纯多头年化超额 vs 沪深300」从高到低排序；「方向」中 <b>多</b>=因子值越大越看多，<b>空/反</b>=因子值越小越看多（已乘方向系数）。
</div>

<div class="note">
两个榜区别仅在<b>回测起点</b>：主榜 A 从 <b>2018-05-02</b> 起（财务 PIT 数据可用起点，日频+财务+复合共 {len(A)} 项，约 8.6 年，长样本更稳健；12 个分钟因子因前 8 年无数据、空仓会稀释年化，故只在副榜 B 排名）；副榜 B 从 <b>2026-01-28</b> 起（近一年 5 分钟线可用起点，含 12 个分钟因子全部 {len(B)} 项，样本短且该区间沪深300累计 -17.3%，防御性因子超额虚高，仅作横向对照）。<b>请勿跨榜直接比较绝对收益数值</b>，只看各自榜内排名。
</div>

<h2>主榜 A · 2018-05-02 起（全历史 + 财务，{len(A)} 项）</h2>
<div class="figure"><img src="data:image/png;base64,{img1}"></div>
<div class="figure"><img src="data:image/png;base64,{img2}"></div>
{table(A)}

<h2>副榜 B · 2026-01-28 起（含分钟因子，{len(B)} 项）</h2>
<div class="figure"><img src="data:image/png;base64,{img3}"></div>
{table(B, show_start=False)}
</body></html>"""

with open(f"{OUT}/全量因子收益排名与公式总表.html", "w", encoding="utf-8") as f:
    f.write(html)
print("报告已生成:", f"{OUT}/全量因子收益排名与公式总表.html", "A=", len(A), "B=", len(B))
print("\n=== 主榜A Top20 ===")
print(A[["因子","扣费年化","超额vs300","IR_vs300","年化单边换手"]].head(20).to_string(index=False))
