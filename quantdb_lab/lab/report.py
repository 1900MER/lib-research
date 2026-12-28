# -*- coding: utf-8 -*-
"""HTML 报告生成（自包含单文件，图片 base64 内嵌）与 CSV/JSON 落盘。"""
import base64
import io
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import numpy as np
import pandas as pd

FONT_PATH = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
if os.path.exists(FONT_PATH):
    fm.fontManager.addfont(FONT_PATH)
    plt.rcParams["font.sans-serif"] = ["Noto Sans CJK JP"]
plt.rcParams["axes.unicode_minus"] = False


def fig_b64(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=125, bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    return "data:image/png;base64," + base64.b64encode(buf.read()).decode("ascii")


def pct(x, digits=2):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "-"
    return f"{x*100:.{digits}f}%"


def num(x, digits=2):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "-"
    return f"{x:.{digits}f}"


def style_table(rows, headers, align_right_from=1):
    th = "".join(f"<th>{h}</th>" for h in headers)
    trs = []
    for r in rows:
        tds = "".join(
            f'<td class="{"num" if i >= align_right_from else ""}">{c}</td>' for i, c in enumerate(r)
        )
        trs.append(f"<tr>{tds}</tr>")
    return f"<table><thead><tr>{th}</tr></thead><tbody>{''.join(trs)}</tbody></table>"


CSS = """
body{font-family:-apple-system,'Noto Sans CJK SC','PingFang SC','Microsoft YaHei',sans-serif;background:#f6f8fa;color:#1f2328;margin:0;padding:24px;line-height:1.55}
.wrap{max-width:1220px;margin:0 auto}
h1{font-size:26px;margin:0 0 8px}
h2{font-size:20px;margin:30px 0 12px;padding-bottom:6px;border-bottom:2px solid #d93026}
h3{font-size:16px;margin:20px 0 8px}
.sub{color:#57606a;font-size:13px}
.card{background:#fff;border:1px solid #d0d7de;border-radius:8px;padding:16px 18px;margin-bottom:16px}
.kpis{display:grid;grid-template-columns:repeat(6,1fr);gap:12px;margin:16px 0}
.kpi{background:#fff;border:1px solid #d0d7de;border-top:3px solid #d93026;border-radius:6px;padding:10px 12px}
.kpi .v{font-size:21px;font-weight:700;margin-top:2px}
.kpi .k{font-size:12px;color:#57606a}
table{border-collapse:collapse;width:100%;font-size:12.5px;background:#fff}
th{background:#f0f3f6;text-align:left;padding:8px 9px;border-bottom:1px solid #d0d7de;white-space:nowrap}
td{padding:7px 9px;border-bottom:1px solid #f0f1f3}
td.num{text-align:right;font-variant-numeric:tabular-nums}
tr:hover td{background:#fff8f7}
img{max-width:100%;border:1px solid #eaecef;border-radius:6px;background:#fff;margin:6px 0}
code,pre{font-family:ui-monospace,Menlo,Consolas,monospace;background:#f0f3f6;border-radius:4px;font-size:12px}
pre{padding:12px;overflow-x:auto}
.badge{display:inline-block;padding:2px 8px;border-radius:10px;background:#fff0ee;color:#d93026;font-size:12px;font-weight:600}
.note{background:#fffbe6;border-left:4px solid #f0b429;padding:10px 14px;border-radius:4px;font-size:13px;margin:12px 0}
"""


def plot_factor_detail(res, bt_cfg, out_prefix):
    bt_cfg = res.get("bt_cfg", bt_cfg)
    nav = res["nav"]
    fig, axes = plt.subplots(3, 1, figsize=(12, 10), sharex=True, gridspec_kw={"height_ratios": [2.8, 1.8, 1.4]})
    ax = axes[0]
    ax.plot(nav.index, nav["strategy"], color="#d93026", lw=1.9, label="多头策略（扣费后）")
    ax.plot(nav.index, nav["沪深300"], color="#333", lw=1.2, label="沪深300")
    ax.plot(nav.index, nav["中证500"], color="#3370ff", lw=1.1, label="中证500")
    ax.set_title(f"{res['label']}（{res['name']}）纯多头组合净值 · Top{bt_cfg['topk']} 缓冲{bt_cfg['buffer']} 每{bt_cfg['rebalance_days']}日调仓")
    ax.legend(loc="upper left"); ax.grid(alpha=0.25); ax.set_ylabel("净值")

    ax = axes[1]
    ax.plot(nav.index, nav["超额_vs300"], color="#d93026", lw=1.4, label="相对沪深300超额净值")
    ax.plot(nav.index, nav["strategy"] / nav["中证500"], color="#3370ff", lw=1.1, alpha=0.8, label="相对中证500超额净值")
    ax.axhline(1, color="#999", ls="--", lw=0.8); ax.legend(loc="upper left"); ax.grid(alpha=0.25); ax.set_ylabel("超额净值")

    ax = axes[2]
    dd = nav["strategy"] / nav["strategy"].cummax() - 1
    ax.fill_between(dd.index, dd.values * 100, 0, color="#d93026", alpha=0.3)
    ax.set_ylabel("回撤 (%)"); ax.grid(alpha=0.25)
    img1 = fig_b64(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12, 3.8))
    ic = res["ic_series"]
    axes[0].bar(ic.index, ic.values * 100, color=["#d93026" if v >= 0 else "#2da44e" for v in ic.values], width=12)
    axes[0].axhline(ic.mean() * 100, color="#333", ls="-", lw=1, label=f"均值 {ic.mean():.3f}")
    axes[0].set_title(f"调仓期 RankIC 序列（均值 {ic.mean():.3f}，ICIR {res['icir']:.2f}）")
    axes[0].set_ylabel("RankIC (%)"); axes[0].legend(); axes[0].grid(alpha=0.25)

    layers = res["layer_ann_gross"]
    axes[1].bar(["Q1(低分)", "Q2", "Q3", "Q4", "Q5(高分)"], [v * 100 for v in layers],
                color=["#2da44e", "#7bc96f", "#999", "#ff8a65", "#d93026"])
    axes[1].set_title("五分层多头年化毛收益（值越大=预期越好）")
    axes[1].set_ylabel("年化收益 (%)"); axes[1].grid(alpha=0.25, axis="y")
    img2 = fig_b64(fig)
    return img1, img2


def res_detail_html(res, bt_cfg, out_dir, tag):
    bt_cfg = res.get("bt_cfg", bt_cfg)
    os.makedirs(out_dir, exist_ok=True)
    res["nav"].to_csv(f"{out_dir}/{tag}_nav.csv", encoding="utf-8-sig")
    res["yearly"].to_csv(f"{out_dir}/{tag}_yearly.csv", encoding="utf-8-sig")
    res["holdings"].to_csv(f"{out_dir}/{tag}_holdings.csv", index=False, encoding="utf-8-sig")
    res["ic_series"].to_frame("rank_ic").to_csv(f"{out_dir}/{tag}_ic.csv", encoding="utf-8-sig")

    m = res["metrics"]
    img1, img2 = plot_factor_detail(res, bt_cfg, tag)
    kpis = [
        ("年化收益（扣费）", pct(m["年化收益"])), ("超额年化 vs 沪深300", pct(m["超额年化_vs沪深300"])),
        ("最大回撤", pct(m["最大回撤"])), ("IR vs 沪深300", num(m["IR_vs沪深300"])),
        ("RankIC / ICIR", f"{num(res['ic_mean'],3)} / {num(res['icir'],2)}"), ("年化单边换手", pct(m["年化单边换手"])),
    ]
    kpi_html = '<div class="kpis">' + "".join(f'<div class="kpi"><div class="k">{k}</div><div class="v">{v}</div></div>' for k, v in kpis) + "</div>"

    rows = [
        ["年化收益（扣费）", pct(m["年化收益"]), "年化波动", pct(m["年化波动"]), "夏普比率", num(m["夏普"])],
        ["相对沪深300超额年化", pct(m["超额年化_vs沪深300"]), "超额最大回撤", pct(m["超额最大回撤_vs沪深300"]), "信息比率IR", num(m["IR_vs沪深300"])],
        ["相对中证500超额年化", pct(m["超额年化_vs中证500"]), "信息比率IR(vs500)", num(m["IR_vs中证500"]), "年均成本率", pct(m["年均成本率"])],
        ["累计收益", pct(m["累计收益"]), "最大回撤", pct(m["最大回撤"]), "平均持仓数", num(m["平均持仓数"], 1)],
        ["多头Top10%年化毛收益", pct(res["top10_ann_ret_gross"]), "Top10%超额沪深300(毛)", pct(res["top10_ann_excess_vs300_gross"]), "IC胜率", pct(res["ic_win_rate"])],
    ]
    metric_tbl = style_table(rows, ["指标", "值", "指标", "值", "指标", "值"], align_right_from=99)

    yr_rows = []
    for idx, r in res["yearly"].iterrows():
        yr_rows.append([str(idx), pct(r["策略"]), pct(r["沪深300"]), pct(r["中证500"]), pct(r["超额_vs300"])])
    yr_html = style_table(yr_rows, ["年份", "策略", "沪深300", "中证500", "超额 vs 沪深300"])

    top_rows = [[i + 1, h["symbol"], h["name"], h["industry"], pct(h["weight"])] for i, (_, h) in enumerate(res["holdings"].head(20).iterrows())]
    hold_html = style_table(top_rows, ["#", "代码", "名称", "申万一级行业", "权重"])

    layer_str = " / ".join(pct(v) for v in res["layer_ann_gross"])
    return f"""
    <div class="card">
      <h3>{res['label']} <span class="badge">{res['name']}</span></h3>
      <p class="sub">回测区间 {res.get('start_date','')} 起 · 方向 direction={res['direction']} · {res['desc']} · 全流程耗时 {res['elapsed']}s</p>
      {kpi_html}
      <img src="{img1}"/>
      <img src="{img2}"/>
      <p class="sub">五分层年化毛收益 Q1→Q5：{layer_str}（Q5 为最高分多头层；正 IC 且 Q5&gt;Q1 为佳）</p>
      <h3>核心指标汇总</h3>{metric_tbl}
      <h3>分年度收益</h3>{yr_html}
      <h3>最新一期持仓 Top20</h3>{hold_html}
    </div>"""


def plot_battery(results, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    df_rows = []
    for r in results:
        m = r["metrics"]
        df_rows.append({
            "因子": r["label"], "名称": r["name"], "方向": r["direction"],
            "扣费年化收益": m["年化收益"], "超额年化vs沪深300": m["超额年化_vs沪深300"],
            "超额年化vs中证500": m["超额年化_vs中证500"], "IR_vs沪深300": m["IR_vs沪深300"],
            "夏普": m["夏普"], "最大回撤": m["最大回撤"],
            "年化单边换手": m["年化单边换手"], "年均成本率": m["年均成本率"],
            "RankIC": r["ic_mean"], "ICIR": r["icir"],
            "Top10多头毛年化超额vs300": r["top10_ann_excess_vs300_gross"],
            "五分层年化Q5-Q1(毛)": r["layer_ann_gross"][-1] - r["layer_ann_gross"][0],
            "缓冲buffer": m.get("buffer"),
        })
    df = pd.DataFrame(df_rows).sort_values("超额年化vs沪深300", ascending=False).reset_index(drop=True)
    df.to_csv(f"{out_dir}/factor_leaderboard.csv", index=False, encoding="utf-8-sig")

    top_n = min(6, len(results))
    best = sorted(results, key=lambda x: x["metrics"]["超额年化_vs沪深300"], reverse=True)[:top_n]
    fig, axes = plt.subplots(2, 1, figsize=(12, 9))
    for r in best:
        nav = r["nav"]
        ex = nav["超额_vs300"]
        axes[0].plot(ex.index, ex.values, lw=1.4, label=f"{r['label']} ({ex.iloc[-1]-1:+.0%})")
    axes[0].set_title(f"超额年化最高的 Top{top_n} 因子：相对沪深300超额净值（扣费后）")
    axes[0].legend(fontsize=9); axes[0].grid(alpha=0.25)

    s = df.sort_values("超额年化vs沪深300")
    axes[1].barh(s["因子"] + "(" + s["名称"] + ")", s["超额年化vs沪深300"] * 100,
                 color=["#d93026" if v >= 0 else "#2da44e" for v in s["超额年化vs沪深300"]])
    axes[1].axvline(0, color="#333", lw=0.8)
    axes[1].set_title("全部参评因子：扣费后超额年化 vs 沪深300 (%)")
    axes[1].tick_params(axis="y", labelsize=8); axes[1].grid(alpha=0.25, axis="x")
    img = fig_b64(fig)
    return df, img


def build_html(meta, factor_results=None, battery_df=None, battery_img=None, ml_res=None, ml_meta=None, ml_best_single=None, extra_html=""):
    bt_cfg = meta["bt_cfg"]
    fc = meta["fc"]
    parts = [f"<html><head><meta charset='utf-8'><title>{meta['title']}</title><style>{CSS}</style></head><body><div class='wrap'>"]
    parts.append(f"<h1>{meta['title']}</h1><p class='sub'>{meta['subtitle']}</p>")

    parts.append(f"""<div class='card'>
    <b>固定回测框架（所有被测对象唯一不变的部分）</b>：
    股票池 = {meta['universe_desc']}；可投资过滤 = 按真实上市日期上市满一年、收盘价≥3元、20日均成交额≥5000万元、剔除疑似ST（60日内多次5%涨停且未突破5.5%）及名称ST标的；<br/>
    因子预处理 = {fc.get('preprocess','zscore')}去极值标准化 + 市值中性化={fc.get('neutral_size')} + 行业中性化={fc.get('neutral_ind')}；
    调仓 = 每 {bt_cfg['rebalance_days']} 个交易日，信号日收盘算分 → 次日开盘成交，Top {bt_cfg['topk']} 等权 + 持有缓冲区降换手（默认 buffer={bt_cfg.get('buffer')}，专属配置按 buffer_by_factor 生效，各因子明细图标题显示实际值）；权重偏离目标超过 {bt_cfg.get('weight_band', 0.05)*100:.0f}% 才微调；<br/>
    交易约束 = T+1、开盘涨停不可买/跌停不可卖/停牌不可交易（后复权开盘缺口判定消除分红假跌停）；成本 = 佣金 {bt_cfg['commission']*1e4:.0f}bp/边 + 滑点 {bt_cfg['slippage']*1e4:.0f}bp/边 + 印花税（2023-08-28 前千一、后万五）；
    MA200 仓位控制 = {bt_cfg.get('ma200_timing', False)}。<br/>
    <span class='sub'>IC 口径：信号日 t 收盘 → t+1 开盘买入 → t+1+{bt_cfg['rebalance_days']} 开盘卖出的持有期收益，与回测调仓周期严格对齐。</span>
    </div>""")

    if battery_df is not None:
        parts.append("<h2>一、因子池批量测试排行榜（同一套流程，仅因子不同）</h2><div class='card'>")
        parts.append("<p>排序依据：<b>扣费后超额年化（相对沪深300）</b>。方向 direction 均为先验设定，没有根据回测结果事后翻转。</p>")
        rows = []
        for i, r in battery_df.iterrows():
            rows.append([
                i + 1, r["因子"], r["名称"], r["方向"], pct(r["扣费年化收益"]), pct(r["超额年化vs沪深300"]),
                pct(r["超额年化vs中证500"]), num(r["IR_vs沪深300"]), num(r["夏普"]), pct(r["最大回撤"]),
                pct(r["年化单边换手"]), num(r["RankIC"], 3), num(r["ICIR"]), pct(r["Top10多头毛年化超额vs300"]),
            ])
        parts.append(style_table(rows, ["排名", "因子", "标识", "方向", "扣费年化", "超额(vs300)", "超额(vs500)", "IR(vs300)", "夏普", "最大回撤", "年换手", "RankIC", "ICIR", "Top10%毛超额(vs300)"]))
        parts.append(f"<img src='{battery_img}'/>")
        parts.append("<div class='note'>正 RankIC 不等于扣费后纯多头赚钱：高换手因子在每年约 2%~3% 的成本拖累下容易由正转负，且 Top 组若偏小市值会跑输沪深300。请同时看超额(vs500)、换手率与最大回撤。</div></div>")

    if factor_results:
        parts.append("<h2>二、单因子全流程明细</h2>")
        for r in factor_results:
            parts.append(res_detail_html(r, bt_cfg, meta["out_dir"], f"factor_{r['name']}"))

    if ml_res is not None and ml_meta is not None:
        parts.append("<h2>三、机器学习全流程（Walk-Forward 滚动训练）</h2>")
        parts.append(f"""<div class='card'>
        <p>模型 <code>{ml_meta['model_type']}</code>，特征数 <b>{len(ml_meta['features'])}</b>（来自上述因子注册库，全截面标准化后输入）；
        标签 = 未来 <b>{ml_meta['horizon']}</b> 日开盘到开盘收益（口径：{ml_meta['label_type']}，截面标准化）；
        训练窗口 = {ml_meta['train_years']} 年滚动，每 {ml_meta['retrain_months']} 个月重训一次，每 {ml_meta['sample_step']} 个交易日抽样截面；
        防泄露 embargo = 预测起点前额外留出 {ml_meta['embargo_days']} 个交易日隔离带，训练集内另切验证集做 early stopping。<br/>
        训练与回测耗时 <b>{ml_meta['elapsed_sec']}s</b>。ML 产出的预测分数被当作一个普通因子，原封不动送入上面同一台回测引擎（含完全相同的股票池、成本、涨跌停和成交规则）。<br/>
        <b>区间一致性保证</b>：ML 样本外回测从首个模型预测日 <b>{ml_meta['predict_start_date']}</b>（至少攒满 {ml_meta['min_train_days']} 个交易日训练历史后）起算，下方所有对比单因子的净值与 IC 也严格截取同一区间重算。</p>
        """)
        imp = ml_meta["feature_importance"]
        fig, ax = plt.subplots(figsize=(9, max(4, len(imp) * 0.24)))
        df_imp = pd.DataFrame(imp).iloc[::-1]
        ax.barh(df_imp["feature"], df_imp["importance"], color="#d93026", alpha=0.85)
        ax.set_title("LightGBM 特征重要性（各折归一化后均值）"); ax.grid(alpha=0.25, axis="x")
        parts.append(f"<img src='{fig_b64(fig)}'/>")

        fold_rows = [[f["区间"], f["训练截止"], f"{f['训练样本数']:,}", f["最佳迭代轮数"], f"{f['耗时s']}"] for f in ml_meta["folds"]]
        parts.append("<h3>各滚动折训练窗口与隔离期核验（训练截止日早于预测区间起点至少 horizon+embargo 天）</h3>")
        parts.append(style_table(fold_rows, ["样本外预测区间", "训练最后样本日", "训练样本数", "早停最佳轮数", "耗时(s)"]))
        parts.append("</div>")
        parts.append(res_detail_html(ml_res, bt_cfg, meta["out_dir"], "ml_prediction"))
        parts.append(ml_res["_comparison_html"])

    parts.append(extra_html)
    parts.append(f"<p class='sub'>生成时间：{meta['gen_time']} · quantdb_lab · 数据根目录：{meta['data_dir']}</p></div></body></html>")
    return "".join(parts)
