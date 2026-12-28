"""报告模块：生成净值/超额/成本图表并输出自包含 HTML 报告（图片 base64 内嵌）。"""
from pathlib import Path
import base64
import io
import html

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

# 注册中文字体
_FONT_PATH = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
font_manager.fontManager.addfont(_FONT_PATH)
plt.rcParams["font.family"] = font_manager.FontProperties(fname=_FONT_PATH).get_name()
plt.rcParams["axes.unicode_minus"] = False

PALETTE = ["#d93026", "#3370ff", "#ff8800", "#2ba471", "#7b61ff", "#e05297", "#666666", "#b37feb"]


def _fig_b64(fig) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=130, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode()


def make_charts(results: list[dict]) -> dict:
    charts = {}
    # 图1：全部策略净值对比
    fig, ax = plt.subplots(figsize=(11, 5.2))
    for i, r in enumerate(results):
        nav = r["navs"]
        ax.plot(nav.index, nav["strategy_nav"], label=r["name"], color=PALETTE[i % len(PALETTE)], lw=1.6)
    bn = results[0]["navs"]["benchmark_nav"]
    ax.plot(bn.index, bn.values, label="沪深300基准", color="#888888", lw=1.4, ls="--")
    ax.set_title("各策略多头组合净值对比（纯多头 TopkDropout，含交易成本）")
    ax.set_ylabel("净值（起点=1）")
    ax.legend(ncol=4, fontsize=9)
    ax.grid(alpha=0.25)
    charts["nav_all"] = _fig_b64(fig)

    # 图2：非流动性三兄弟对比
    trio = [r for r in results if r["name"] in ("illiq_raw", "illiq_size_neutral", "illiq_full_neutral")]
    if trio:
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
        for i, r in enumerate(trio):
            nav = r["navs"]
            lbl = {"illiq_raw": "原始非流动性", "illiq_size_neutral": "+市值中性化",
                   "illiq_full_neutral": "+市值与行业中性化"}[r["name"]]
            axes[0].plot(nav.index, nav["strategy_nav"], label=lbl, color=PALETTE[i], lw=1.8)
            axes[1].plot(nav.index, nav["excess_nav"], label=lbl, color=PALETTE[i], lw=1.8)
        bn = trio[0]["navs"]["benchmark_nav"]
        axes[0].plot(bn.index, bn.values, label="沪深300", color="#888", ls="--", lw=1.2)
        axes[1].axhline(1.0, color="#888", ls="--", lw=1.2)
        axes[0].set_title("同一因子的三种处理：组合净值")
        axes[1].set_title("同一因子的三种处理：相对沪深300超额净值")
        for a in axes:
            a.legend(fontsize=9); a.grid(alpha=0.25); a.axhline(1.0, color="#ccc", lw=0.8)
        charts["trio"] = _fig_b64(fig)

    # 图3：年化超额 vs 年化成本拖累/换手
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
    names = [r["name"] for r in results]
    ex = [r["perf"]["超额年化"] * 100 for r in results]
    tc = [r["perf"]["年化成本拖累"] * 100 for r in results]
    x = np.arange(len(names))
    axes[0].bar(x, ex, color=["#d93026" if v >= 0 else "#2ba471" for v in ex], alpha=0.85)
    axes[0].set_title("多头组合超额年化（%，相对沪深300）")
    axes[0].set_xticks(x); axes[0].set_xticklabels(names, rotation=25, ha="right", fontsize=8.5)
    for i, v in enumerate(ex):
        axes[0].text(i, v + (0.6 if v >= 0 else -1.8), f"{v:.1f}", ha="center", fontsize=9)
    axes[0].grid(axis="y", alpha=0.25)
    axes[1].bar(x, tc, color="#ff8800", alpha=0.85)
    axes[1].set_title("年化交易成本拖累（%，佣金+印花税）")
    axes[1].set_xticks(x); axes[1].set_xticklabels(names, rotation=25, ha="right", fontsize=8.5)
    for i, v in enumerate(tc):
        axes[1].text(i, v + 0.2, f"{v:.1f}", ha="center", fontsize=9)
    axes[1].grid(axis="y", alpha=0.25)
    charts["excess_cost"] = _fig_b64(fig)
    return charts


ARCH_SVG = """
<svg viewBox="0 0 1160 520" xmlns="http://www.w3.org/2000/svg" style="width:100%;height:auto;background:#fff;border-radius:8px;border:1px solid #e5e8ef">
<defs>
  <marker id="arr" markerWidth="10" markerHeight="10" refX="8" refY="3" orient="auto" markerUnits="strokeWidth">
    <path d="M0,0 L0,6 L9,3 z" fill="#3370ff"/>
  </marker>
</defs>
<style>
  .box{fill:#f4f7ff;stroke:#3370ff;stroke-width:1.6;rx:10}
  .box2{fill:#fff7f0;stroke:#ff8800;stroke-width:1.6}
  .t{font:700 15px 'Noto Sans CJK SC','PingFang SC','Microsoft YaHei',sans-serif;fill:#1f2329}
  .s{font:12px 'Noto Sans CJK SC','PingFang SC','Microsoft YaHei',sans-serif;fill:#4e5969}
  .l{font:12px 'Noto Sans CJK SC','PingFang SC','Microsoft YaHei',sans-serif;fill:#3370ff;font-weight:600}
  .ln{stroke:#3370ff;stroke-width:1.8;fill:none;marker-end:url(#arr)}
</style>
<text x="20" y="30" class="t" font-size="17">qlib 回测框架执行流与数据流（方块=模块，箭头=执行方向，连线文字=传递的数据）</text>

<!-- 第一行 -->
<rect x="20" y="70" width="190" height="100" class="box" rx="10"/>
<text x="115" y="108" text-anchor="middle" class="t">① 配置层</text>
<text x="115" y="130" text-anchor="middle" class="s">configs/*.yaml</text>
<text x="115" y="150" text-anchor="middle" class="s">因子/权重/成本/区间</text>

<rect x="300" y="70" width="210" height="100" class="box" rx="10"/>
<text x="405" y="105" text-anchor="middle" class="t">② 数据层</text>
<text x="405" y="127" text-anchor="middle" class="s">DataProvider</text>
<text x="115" y="0" class="s"></text>
<text x="405" y="147" text-anchor="middle" class="s">D.features 批量表达式</text>

<rect x="600" y="70" width="230" height="100" class="box2" rx="10"/>
<text x="715" y="105" text-anchor="middle" class="t">③ 截面预处理层</text>
<text x="715" y="127" text-anchor="middle" class="s">process_one_factor</text>
<text x="715" y="147" text-anchor="middle" class="s">去极值/市值与行业中性化/z值</text>

<rect x="920" y="70" width="220" height="100" class="box" rx="10"/>
<text x="1030" y="105" text-anchor="middle" class="t">④ 信号模型层</text>
<text x="1030" y="127" text-anchor="middle" class="s">线性合成 / LightGBM</text>
<text x="1030" y="147" text-anchor="middle" class="s">train-valid 切分防未来</text>

<!-- 右列向下 -->
<rect x="920" y="300" width="220" height="100" class="box" rx="10"/>
<text x="1030" y="335" text-anchor="middle" class="t">⑤ 组合构建层</text>
<text x="1030" y="357" text-anchor="middle" class="s">TopkDropoutStrategy</text>
<text x="1030" y="377" text-anchor="middle" class="s">topk / n_drop 纯多头</text>

<rect x="600" y="300" width="230" height="100" class="box" rx="10"/>
<text x="715" y="335" text-anchor="middle" class="t">⑥ 撮合执行层</text>
<text x="715" y="357" text-anchor="middle" class="s">backtest_daily + Exchange</text>
<text x="715" y="377" text-anchor="middle" class="s">涨跌停限制 / 佣金印花税</text>

<rect x="300" y="300" width="210" height="100" class="box" rx="10"/>
<text x="405" y="335" text-anchor="middle" class="t">⑦ 绩效分析层</text>
<text x="405" y="357" text-anchor="middle" class="s">metrics.py</text>
<text x="405" y="377" text-anchor="middle" class="s">年化/超额/回撤/换手/IC</text>

<rect x="20" y="300" width="190" height="100" class="box" rx="10"/>
<text x="115" y="335" text-anchor="middle" class="t">⑧ 报告输出层</text>
<text x="115" y="357" text-anchor="middle" class="s">report.py</text>
<text x="115" y="377" text-anchor="middle" class="s">CSV / JSON / HTML图</text>

<!-- 箭头第一行 -->
<line x1="210" y1="120" x2="296" y2="120" class="ln"/>
<text x="253" y="108" text-anchor="middle" class="l">配置</text>

<line x1="510" y1="120" x2="596" y2="120" class="ln"/>
<text x="553" y="100" text-anchor="middle" class="l">原始因子</text>
<text x="553" y="114" text-anchor="middle" class="l">市值/行业</text>

<line x1="830" y1="120" x2="916" y2="120" class="ln"/>
<text x="873" y="100" text-anchor="middle" class="l">标准化</text>
<text x="873" y="114" text-anchor="middle" class="l">因子矩阵</text>

<!-- 右侧竖直 -->
<line x1="1030" y1="170" x2="1030" y2="296" class="ln"/>
<text x="1090" y="218" text-anchor="middle" class="l">每日打分</text>
<text x="1090" y="236" text-anchor="middle" class="l">(日期,股票)</text>

<!-- 第二行 右->左 -->
<line x1="920" y1="350" x2="834" y2="350" class="ln"/>
<text x="877" y="336" text-anchor="middle" class="l">买卖订单</text>

<line x1="600" y1="350" x2="514" y2="350" class="ln"/>
<text x="557" y="328" text-anchor="middle" class="l">日净值</text>
<text x="557" y="344" text-anchor="middle" class="l">成本/换手</text>

<line x1="300" y1="350" x2="214" y2="350" class="ln"/>
<text x="257" y="336" text-anchor="middle" class="l">绩效指标</text>

<!-- 配置对预处理与模型的作用虚线 -->
<path d="M115,70 L115,45 L715,45 L715,66" class="ln" stroke-dasharray="5 4"/>
<text x="415" y="40" text-anchor="middle" class="l">下发各因子的中性化开关与窗口</text>

<text x="20" y="460" class="s">外部输入：qlib 本地 .bin 行情库（原始数据源）→ ② 数据层；训练标签 label = T+1收盘至T+2收盘收益（仅训练/验证期使用）→ ④ 信号模型层</text>
</svg>
"""


def _pct(v, digits=2):
    cls = "pos" if v >= 0 else "neg"
    return f"<span class='{cls}'>{v*100:.{digits}f}%</span>"


def _num(v, digits=2):
    return f"{v:.{digits}f}"


def generate_html_report(results: list[dict], out_dir: str) -> str:
    from .pipeline import __file__ as _pf  # noqa: F401 确保包正常
    charts = make_charts(results)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    # 主绩效表（只展示多头与相对基准超额，不展示多空对冲）
    cols = [
        ("策略", lambda r: f"<b>{r['name']}</b>"),
        ("策略说明", lambda r: html.escape(r["desc"])),
        ("累计收益", lambda r: _pct(r["perf"]["累计收益"])),
        ("年化收益", lambda r: _pct(r["perf"]["年化收益"])),
        ("超额年化", lambda r: _pct(r["perf"]["超额年化"])),
        ("年化波动", lambda r: _pct(r["perf"]["年化波动"])),
        ("夏普", lambda r: _num(r["perf"]["夏普比率"])),
        ("最大回撤", lambda r: _pct(r["perf"]["最大回撤"])),
        ("信息比率", lambda r: _num(r["perf"]["信息比率"])),
        ("超额最大回撤", lambda r: _pct(r["perf"]["超额最大回撤"])),
        ("月胜率", lambda r: _pct(r["perf"]["月胜率"], 1)),
        ("年化换手(双边)", lambda r: f"{r['perf']['年化换手率(双边)']:.1f}x"),
        ("年化成本拖累", lambda r: _pct(r["perf"]["年化成本拖累"])),
    ]
    rows_html = "".join("<tr>" + "".join(f"<td>{fn(r)}</td>" for _, fn in cols) + "</tr>" for r in results)
    head_html = "".join(f"<th>{h}</th>" for h, _ in cols)

    # 因子 IC 与市值暴露表
    ic_rows = ""
    for r in results:
        for _, row in r["ic"].iterrows():
            ic_rows += (f"<tr><td>{r['name']}</td><td class='mono'>{row['因子']}</td>"
                        f"<td>{html.escape(row['预处理'])}</td>"
                        f"<td>{row['原始RankIC']:.4f}</td><td>{row['处理后RankIC']:.4f}</td><td>{row['处理后ICIR']:.3f}</td>"
                        f"<td class='neg'>{row['原始值与ln市值相关']:.3f}</td><td>{row['处理后值与ln市值相关']:.3f}</td></tr>")

    # 年度收益表
    yr_map = {}
    for r in results:
        for _, y in r["yearly"].iterrows():
            yr_map.setdefault(int(y["年份"]), {})[r["name"]] = (y["策略收益"], y["超额"])
    yr_html = ""
    for year in sorted(yr_map):
        cells = "".join(f"<td>{_pct(a)} / 超额 {_pct(b)}</td>" for a, b in yr_map[year].values())
        yr_html += f"<tr><td>{year}</td>{cells}</tr>"

    model_blocks = "".join(
        f"<p><b>{r['name']}</b>：{html.escape(r['model_info'])}</p>" for r in results if "lgbm" in r["name"]
    )

    doc = f"""<!DOCTYPE html><html lang="zh-CN"><head><meta charset="utf-8"><title>qlib 回测框架 · 多策略实测报告</title>
<style>
body{{font-family:-apple-system,BlinkMacSystemFont,"Segoe UI","PingFang SC","Microsoft YaHei",sans-serif;margin:0;padding:28px 36px;background:#f7f8fa;color:#1f2329;line-height:1.62}}
h1{{font-size:25px;margin:0 0 6px}}
.meta{{color:#646a73;font-size:13px;margin-bottom:20px}}
h2{{font-size:18px;margin:28px 0 8px;border-left:4px solid #3370ff;padding-left:10px}}
h3{{font-size:15px;margin:18px 0 6px;color:#3370ff}}
table{{border-collapse:collapse;width:100%;background:#fff;font-size:12px;box-shadow:0 1px 3px rgba(0,0,0,.06);margin:10px 0}}
th{{background:#eef2f8;text-align:left;padding:8px 9px;font-weight:600;white-space:nowrap}}
td{{padding:7px 9px;border-top:1px solid #f0f1f3;vertical-align:top}}
.pos{{color:#d93026;font-weight:700}}
.neg{{color:#2ba471}}
.mono,code{{font-family:ui-monospace,Menlo,Consolas,monospace;font-size:11.5px}}
code{{background:#eef1f6;padding:1px 5px;border-radius:3px}}
pre{{background:#1f2329;color:#e8ecf3;padding:14px 16px;border-radius:6px;overflow-x:auto;font-size:12.5px;line-height:1.6}}
img{{width:100%;border-radius:6px;border:1px solid #e5e8ef;background:#fff;margin:8px 0}}
.note{{background:#fff8e6;border:1px solid #ffe0a3;border-radius:6px;padding:12px 16px;font-size:13px;margin:14px 0;color:#6b4e00}}
.good{{background:#eefbf4;border:1px solid #a9e6c4;border-radius:6px;padding:12px 16px;font-size:13px;margin:14px 0;color:#1b5e38}}
</style></head><body>
<h1>qlib 回测框架 · 多策略实测报告</h1>
<div class="meta">框架目录：<code>/workspace/qlib_backtest_framework</code> ｜ qlib 0.9.7 + LightGBM ｜ 组合方式：TopkDropout <b>纯多头</b>（topk=8, n_drop=2），初始资金 1000 万，佣金万五（买）/ 千一点五（卖）+ 最低 5 元 ｜ 本报告只列多头收益与相对基准超额，不列多空收益。</div>

<div class="note"><b>数据与区间说明</b>：35 只 A 股蓝筹（剔除沪深300指数本身），回测区间 <b>2023-01-03 ~ 2024-03-26</b>（297 个交易日，35 只股票在该区间 100% 完整无缺失，无幸存者偏差）。基准沪深300 同期累计 <b>-8.85%</b>（年化 -7.27%，熊市环境，故组合超额普遍为正）。另 14 只股票原数据止于 2024-03-26，baostock 当前拉黑本机 IP，未强行补数以免引入幸存者偏差。</div>

<h2>一、框架分层架构与数据流</h2>
{ARCH_SVG}

<h2>二、6 个策略回测结果总表</h2>
<table><tr>{head_html}</tr>{rows_html}</table>
<img src="data:image/png;base64,{charts['nav_all']}" alt="净值对比">
<img src="data:image/png;base64,{charts['excess_cost']}" alt="超额与成本">

<h2>三、核心实验：非流动性因子「中性化前 vs 中性化后」</h2>
<p>用同一个 21 日非流动性因子（`illiq_track_1d`，与之前 BigQuant 的 BQF_11424 同为长江轨迹非流动性的日线形式），只做一件事——改变市值/行业中性的处理，其他条件（股票池、区间、持仓数、成本）完全不变：</p>
<img src="data:image/png;base64,{charts['trio']}" alt="中性化对比">
<ul>
<li><b>市值暴露剥离效果</b>：原始因子与 ln(流通市值) 的截面相关性为 <b class='neg'>-0.755</b>（负号表示盘子越小因子值越高，印证它本质是半个小市值因子）。市值中性化后，这一相关性变成 <b>0.000</b>——残差与市值正交，市值信息被彻底洗掉。</li>
<li><b>多头组合表现</b>：非流动性原始多头区间累计 <b class='neg'>-2.35%</b>（最大回撤 -33.39%）；做市值中性化后变成累计 <b class='pos'>+18.43%</b>、超额年化 <b class='pos'>+23.78%</b>、信息比率 2.38、月胜率 78.6%，最大回撤收窄到 -21.64%。再叠加行业中性化后累计 +9.59%，仍优于原始未处理版。</li>
<li><b>注意换手率上升</b>：市值是个慢变量，未中性化时排名被市值「锚定」所以换手低（15.7x）；剥掉市值后剩下的是变化更快的残差，年化双边换手升到 34.4x。中性化不是免费午餐，但它把不稳定的风格 Beta 换成了更纯的选股 Alpha（本区间验证）。</li>
</ul>
<div class="note">提醒：股票池只有 35 只大盘蓝筹，样本小、回测期仅约 15 个月，上述数字用来说明<b>方法论差异</b>（市值中性化消除风格干扰）足够，不能直接外推到全市场实盘收益。</div>

<h2>四、因子预测力与市值暴露明细（RankIC 仅衡量相关性，非收益）</h2>
<table><tr><th>所属策略</th><th>因子</th><th>预处理</th><th>原始RankIC</th><th>处理后RankIC</th><th>处理后ICIR</th><th>原始值与ln市值相关</th><th>处理后值与ln市值相关</th></tr>
{ic_rows}</table>

<h2>五、分年度表现</h2>
<table><tr><th>年份</th>{''.join(f'<th>{r["name"]}</th>' for r in results)}</tr>{yr_html}</table>

<h2>六、机器学习策略为什么表现一般（真实诊断）</h2>
{model_blocks}
<ul>
<li><b>早停只走了 8 轮</b>：LightGBM 在验证集（2022 年）上第 8 棵树之后损失就不再下降——这组特征在 2016–2021 学到的关系，到了 2022 年几乎没有延续性，模型本身处于欠拟合/弱信号状态。</li>
<li><b>换手极高</b>：年化双边换手 116.8x（topk=8、n_drop=2 下每日频繁换仓），带来约 <b>11.6%</b> 的年化成本拖累，几乎吞掉了全部超额。</li>
<li><b>改进方向（框架内直接可改）</b>：增大 n_drop 约束换手（如 topk=10、n_drop=1）、用更多因子（如 qlib 内置 Alpha158 表达式）与行业市值中性化标签、调整训练窗口滚动重训（rolling），配置里改几行即可重跑对比。</li>
</ul>

<h2>七、框架怎么自己用、怎么扩展</h2>
<h3>目录结构</h3>
<pre>/workspace/qlib_backtest_framework/
├── run.py                     # 命令行入口（--all / --name / --config）
├── configs/
│   ├── base.yaml              # 数据路径、回测区间、训练区间、交易成本、基准等全局配置
│   ├── illiq_raw.yaml         # 非流动性原始
│   ├── illiq_size_neutral.yaml# 非流动性 + 市值中性化
│   ├── illiq_full_neutral.yaml# 非流动性 + 市值+行业中性化
│   ├── momentum20.yaml        # 20日动量
│   ├── combo_neutral_blend.yaml # 4因子线性等权
│   └── lgbm_multifactor.yaml  # LightGBM 多因子
├── data/industry_map.csv      # 股票代码 → 行业映射（行业中性化用）
├── framework/
│   ├── config.py              # YAML 加载与继承合并（extends）
│   ├── factors.py             # 内置因子表达式库（FACTORS 字典，可自行添加）
│   ├── data.py                # 批量取数 + 标签生成 + pickle 缓存
│   ├── preprocess.py          # 去极值 / 市值与行业中性化(OLS/岭回归残差) / 标准化
│   ├── models.py              # 线性合成 / LightGBM 训练预测 / RankIC 工具
│   ├── engine.py              # TopkDropout 纯多头组合 + backtest_daily 撮合
│   ├── metrics.py             # 多头绩效、净值、超额、回撤、换手、成本（无多空）
│   ├── pipeline.py            # 把上述模块串成一条策略流水线
│   └── report.py              # 画图与本 HTML 报告
└── outputs/&lt;策略名&gt;/          # 每次运行自动落盘 report.csv / nav.csv / metrics.json / ic.csv</pre>

<h3>3 种常用操作</h3>
<pre># 1. 运行全部策略 / 指定策略（用框架专用虚拟环境）
source /workspace/bq_env/activate_bq.sh >/dev/null 2>&amp;1  # 不需要，直接用 qlib_env 即可
/workspace/qlib_env/bin/python /workspace/qlib_backtest_framework/run.py --all
/workspace/qlib_env/bin/python /workspace/qlib_backtest_framework/run.py --name illiq_raw illiq_size_neutral

# 2. 加一个新因子：在 framework/factors.py 的 FACTORS 加一行表达式，然后在 YAML 引用
#    （注意 qlib 表达式不支持一元负号，反向用 direction: -1 表示）
"turnover_std20": {{"expr": "Std($turn, 20)", "direction": -1, "desc": "换手率波动"}}

# 3. 新建一个策略 YAML（例如自定义「低换手 + 低估值」组合），存到 configs/my_combo.yaml：
extends: base.yaml
name: my_combo
desc: 低换手与低估值组合
factors:
  - name: turn20
    direction: -1
    preprocess: {{winsorize: true, neutralize: [mktcap], standardize: true}}
  - name: bp
    direction: 1
    preprocess: {{winsorize: true, neutralize: [], standardize: true}}
signal: {{type: blend, weights: [0.6, 0.4]}}
portfolio: {{topk: 10, n_drop: 2}}
# 然后运行：python run.py --name my_combo</pre>

<div class="note">已知边界：① 框架目前用日线级别 qlib 表达式（5 分钟非流动性需要分钟数据，本地 .bin 目前只有日线）；② 行业中性化在 35 只小股票池上行业较稀疏，代码中用了岭回归（默认惩罚系数 1.0，可在 base.yaml 的 <code>industry_ridge</code> 调整），全市场 5000 只股票时可设为很小值退化为普通 OLS；③ 想要 2024-04 之后的更长区间，需要先用其他数据源补齐 14 只股票历史并重新 dump_bin。</div>
</body></html>"""
    out_file = out / "framework_report.html"
    out_file.write_text(doc, encoding="utf-8")
    return str(out_file)
