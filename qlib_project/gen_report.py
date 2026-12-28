# -*- coding: utf-8 -*-
"""整合 qlib 介绍 / 部署记录 / 策略 / 回测结果，生成可视化 HTML 报告。"""
import markdown
from pathlib import Path

ROOT = Path(__file__).parent
RESULTS = ROOT / "results"
OUT = Path("/workspace/qlib量化平台_部署与策略报告.html")

intro_md = (ROOT / "README_qlib.md").read_text(encoding="utf-8")
intro_html = markdown.markdown(intro_md, extensions=["tables", "fenced_code"])

def read_analysis(name):
    p = RESULTS / f"{name}_analysis.txt"
    return p.read_text(encoding="utf-8") if p.exists() else None

def read_report_tail(name):
    p = RESULTS / f"{name}_report.csv"
    if not p.exists():
        return None
    lines = p.read_text(encoding="utf-8").strip().split("\n")
    return "\n".join(lines[:6]), len(lines) - 1

strategies = []
for key, report_key, title, desc in [
    ("LightGBM+Alpha158策略", "lgbm", "策略一：LightGBM + Alpha158 因子选股", "微软官方招牌工作流：158 个日频因子预测未来收益，Topk8/Drop2 选股，2017-2020 训练、2023-2025 回测。"),
    ("横截面20日动量策略", "momentum", "策略二：横截面 20 日动量选股", "无需训练的纯规则策略：以过去 20 日收益率作为打分，每期选动量最强的 10 只，作为对照基准。"),
]:
    a = read_analysis(key)
    r = read_report_tail(report_key)
    strategies.append((title, desc, a, r))

strategy_html = ""
for title, desc, a, r in strategies:
    status = "✅ 回测完成" if a else "⚠️ 未产出结果"
    panel = f'<div class="card"><h3>{title} <span class="pill">{status}</span></h3><p class="desc">{desc}</p>'
    if a:
        panel += f'<pre class="metrics">{a}</pre>'
    else:
        panel += '<p class="warn">该策略未生成回测结果（可能数据源或运行环境限制）。</p>'
    if r:
        sample, nrows = r
        panel += f'<p class="small">回测记录共 {nrows} 个交易日，绩效明细已保存至 results 目录。</p>'
    panel += '</div>'
    strategy_html += panel

html = f"""<!DOCTYPE html><html lang="zh-CN"><head><meta charset="UTF-8">
<meta name="viewport" content="width=device-width,initial-scale=1.0">
<title>Qlib 量化平台部署与策略报告</title>
<style>
:root{{--bg:#0d1117;--card:#161b22;--border:#30363d;--txt:#e6edf3;--sub:#8b949e;--accent:#58a6ff;--gold:#e3b341;--green:#3fb950;--red:#f85149}}
*{{box-sizing:border-box}}body{{margin:0;background:var(--bg);color:var(--txt);font-family:-apple-system,"Segoe UI","PingFang SC","Microsoft YaHei",sans-serif;line-height:1.7;font-size:15px}}
.wrap{{max-width:1080px;margin:0 auto;padding:36px 22px 70px}}
h1{{font-size:32px;margin:0 0 6px}}h1 .em{{color:var(--accent)}}
.lead{{color:var(--sub);font-size:15px;margin-bottom:10px}}
.banner{{background:linear-gradient(135deg,#161b22,#1c2536);border:1px solid var(--border);border-radius:12px;padding:22px 26px;margin-bottom:28px}}
.meta{{display:flex;gap:12px;flex-wrap:wrap;margin-top:16px}}
.meta span{{background:#21262d;border:1px solid var(--border);padding:5px 12px;border-radius:18px;font-size:12.5px;color:#c9d1d9}}
h2{{font-size:23px;border-left:4px solid var(--accent);padding-left:12px;margin-top:42px}}
.intro{{background:var(--card);border:1px solid var(--border);border-radius:10px;padding:8px 24px}}
.intro h1,.intro h2,.intro h3{{border:none;padding-left:0;font-size:20px;margin-top:22px}}
.intro h1{{display:none}}
.intro table{{width:100%;border-collapse:collapse;margin:14px 0;font-size:13.5px}}
.intro th,.intro td{{border:1px solid var(--border);padding:8px 10px;text-align:left}}
.intro th{{background:#1c2128;color:var(--sub)}}
.intro pre{{background:#0d1117;border:1px solid var(--border);border-radius:8px;padding:14px;overflow-x:auto;color:#c9d1d9;font-size:12.5px}}
.intro code{{background:#21262d;padding:1px 5px;border-radius:4px;color:#79c0ff}}
.card{{background:var(--card);border:1px solid var(--border);border-radius:10px;padding:18px 22px;margin:16px 0}}
.card h3{{margin:0 0 6px;font-size:17px}}
.pill{{font-size:12px;padding:3px 10px;border-radius:12px;background:#1f3a24;color:var(--green);font-weight:500}}
.desc{{color:var(--sub);font-size:13.5px;margin:4px 0 12px}}
.metrics{{background:#0d1117;border:1px solid var(--border);border-radius:8px;padding:14px;font-size:12.5px;color:#c9d1d9;white-space:pre-wrap;overflow-x:auto}}
.warn{{color:var(--gold);font-size:13px}}
.small{{color:var(--sub);font-size:12px;margin-top:10px}}
.step{{counter-reset:s}}
.step li{{background:var(--card);border:1px solid var(--border);border-radius:8px;padding:12px 16px;margin:9px 0;list-style:none;position:relative;padding-left:56px}}
.step li:before{{counter-increment:s;content:counter(s);position:absolute;left:14px;top:12px;background:var(--accent);color:#0d1117;width:26px;height:26px;border-radius:50%;text-align:center;line-height:26px;font-weight:700;font-size:13px}}
.foot{{margin-top:44px;color:var(--sub);font-size:12px;border-top:1px solid var(--border);padding-top:18px}}
</style></head><body><div class="wrap">
<div class="banner">
<h1>Qlib <span class="em">量化平台</span>部署与策略报告</h1>
<div class="lead">Microsoft Qlib 介绍 · 本地部署实录 · 量化策略与回测绩效</div>
<div class="meta">
<span>📅 部署日期：2026-12-11</span>
<span>🐍 Python 3.11 / qlib 0.9.7</span>
<span>📊 数据源：baostock 后复权日线</span>
<span>🎯 标的池：沪深300成分 + 云南锗业(002428)</span>
</div></div>

<h2>一、Qlib 介绍</h2>
<div class="intro">{intro_html}</div>

<h2>二、本地部署过程</h2>
<ol class="step">
<li>创建独立虚拟环境 <code>qlib_env</code>，安装 <code>pyqlib==0.9.7 / lightgbm / baostock / fire</code></li>
<li>因官方数据集与东财/雅虎接口在本环境不可达，改用 <b>baostock</b> 拉取 88 只 A 股 2016–2025 后复权日线（含量、额、换手、估值），并抓取沪深300指数作回测基准</li>
<li>下载 qlib 官方 <code>dump_bin.py</code>，将 CSV 转为 qlib 二进制行情库（calendars / instruments / features），完成 <code>qlib.init()</code></li>
<li>编写三个策略脚本并跑通回测，绩效结果存于 <code>results/</code></li>
</ol>

<h2>三、量化策略与回测绩效</h2>
{strategy_html}

<h2>四、交付物清单</h2>
<div class="card">
<table style="width:100%;border-collapse:collapse;font-size:13.5px">
<tr><th style="text-align:left;padding:6px;border-bottom:1px solid var(--border)">文件</th><th style="text-align:left;padding:6px;border-bottom:1px solid var(--border)">说明</th></tr>
<tr><td style="padding:6px"><code>qlib_env/</code></td><td style="padding:6px">Python 虚拟环境（含 qlib 及全部依赖）</td></tr>
<tr><td style="padding:6px"><code>qlib_project/fetch_data.py</code></td><td style="padding:6px">baostock 数据抓取脚本（带自动重连）</td></tr>
<tr><td style="padding:6px"><code>qlib_project/dump_bin.py</code></td><td style="padding:6px">qlib 官方数据格式转换脚本</td></tr>
<tr><td style="padding:6px"><code>qlib_project/qlib_data/cn_data/</code></td><td style="padding:6px">转换后的 qlib 二进制行情库</td></tr>
<tr><td style="padding:6px"><code>qlib_project/strategy_lgbm.py</code></td><td style="padding:6px">LightGBM + Alpha158 策略</td></tr>
<tr><td style="padding:6px"><code>qlib_project/strategy_momentum.py</code></td><td style="padding:6px">横截面动量策略</td></tr>
<tr><td style="padding:6px"><code>qlib_project/results/</code></td><td style="padding:6px">回测绩效与分析结果</td></tr>
</table></div>

<div class="foot">
说明：回测结果基于 2016–2025 历史数据，仅为框架演示，不构成投资建议。估值/成交假设为日频收盘价撮合，含手续费与涨跌停限制。绩效数字随数据源与参数变化。
</div></div></body></html>"""

OUT.write_text(html, encoding="utf-8")
print(f"report written: {OUT} ({len(html)} chars)")
