# -*- coding: utf-8 -*-
"""根据 pipeline_trace.json 生成"一条数据流穿过每一层"的可视化文档。"""
import json
from pathlib import Path

ROOT = Path(__file__).parent
snap = json.load(open(ROOT / "results" / "pipeline_trace.json"))
OUT = Path("/workspace/qlib数据流全链路详解.html")

# 用一条具体数据串起来：以 2023-01-03 这天、SH600519 贵州茅台 为例
layers = [
    {
        "n": 0, "name": "数据源层 (baostock)", "mod": "fetch_data.py",
        "color": "#8b949e",
        "in": "股票代码 sh.600519 + 日期区间 2016~2025",
        "do": "调 baostock 接口, 拉后复权日线, 存成 CSV(每行一天, 含开高低收/量/额/换手/估值)",
        "out": "date=2023-01-03, open=1531.7, close=1530.7, volume=260万, turn=0.2072 ...",
        "code": "bs.query_history_k_data_plus('sh.600519', 'date,open,high,low,close,volume,amount,turn...', adjustflag='2')",
        "note": "原材料。数据源可用 baostock/akshare/Wind 替换。",
    },
    {
        "n": 1, "name": "数据层 (Data Server)", "mod": "dump_bin.py → .bin",
        "color": "#58a6ff",
        "in": "所有股票的 CSV 文件",
        "do": "把每张表按字段拆成二进制列存 .bin, 生成交易日历 calendars/day.txt 和标的清单 instruments/all.txt",
        "out": snap["L1_data_raw"]["输出样例"],
        "code": "D.features(['sh600519'], ['$open','$close','$volume','$turn'], ...)",
        "note": f"落盘字段: {', '.join(snap['L1_data_raw']['字段'])}。形状 {snap['L1_data_raw']['全量形状']}。",
    },
    {
        "n": 2, "name": "数据集层 (表达式引擎)", "mod": "D.features 表达式",
        "color": "#79c0ff",
        "in": "原始字段 $close / $volume / $high / $low",
        "do": "用表达式现算衍生因子——这些因子原始 K 线里并不存在",
        "out": snap["L2_dataset_factor"]["输出样例"],
        "code": "['$close/Ref($close,5)-1', 'Mean($volume,20)', 'Std($close,10)']",
        "note": "5日动量/20日均量/波动率都是这一层算出来的。",
    },
    {
        "n": 3, "name": "数据集层 (DataHandler/Dataset)", "mod": "Alpha158",
        "color": "#a5d6ff",
        "in": "原始字段 + 158 条预置表达式",
        "do": "批量算 158 因子 + 定义标签 + 标准化(CSZScoreNorm) + 去空 + 切分 train/valid/test",
        "out": f"{snap['L3_alpha158']['输出-训练特征']}\n标签样例: LABEL0 = 未来2日收益\n因子样例: {', '.join(snap['L3_alpha158']['因子名样例'])}",
        "code": "DatasetH(handler=Alpha158(...), segments={train,valid,test})",
        "note": f"切分: {snap['L3_alpha158']['切分']}。这一层就是上次说的\"菜谱\"。",
    },
    {
        "n": 4, "name": "模型层 (LGBModel)", "mod": "LightGBM",
        "color": "#d2a8ff",
        "in": "训练特征 34367×158 + 标签 LABEL0",
        "do": "LightGBM 回归, 最小化 MSE, early stopping, 学到\"因子→未来收益\"的映射",
        "out": "2023-01-03 横截面预测分数(越高=越看好):\n" + snap["L4_model"]["输出样例-某日Top5"] + "\n最低3只:\n" + snap["L4_model"]["输出样例-某日Bottom3"],
        "code": "model.fit(dataset); pred = model.predict(dataset, segment='test')",
        "note": "输出是每只股票一个'预期收益分数', 供策略层排序。",
    },
    {
        "n": 5, "name": "策略层 (TopkDropoutStrategy)", "mod": "选股策略",
        "color": "#ff7b72",
        "in": "模型预测分数(如 SZ000858=0.0185)",
        "do": "把分数翻译成交易决策: 选分数最高的 topk 只持有, 每期换掉 n_drop 只打分变差的",
        "out": snap["L5_strategy"]["输出"],
        "code": "TopkDropoutStrategy(signal=pred, topk=8, n_drop=2)",
        "note": "参数 topk=8, n_drop=2。这一层决定\"买什么/卖什么/各买多少\"。",
    },
    {
        "n": 6, "name": "交易执行层 (Executor)", "mod": "回测撮合",
        "color": "#ffa657",
        "in": "策略交易决策 + 当日行情价格",
        "do": "按收盘价撮合成交, 扣手续费(开0.05%/平0.15%), 检查涨跌停, 逐日更新现金/持仓/净值",
        "out": snap["L6_executor"]["输出-净值样例"],
        "code": "backtest_daily(strategy=..., benchmark='SH000300', exchange_kwargs={...})",
        "note": f"输出字段: {', '.join(snap['L6_executor']['输出字段'][:8])}...。完整回测 722 个交易日。",
    },
    {
        "n": 7, "name": "分析层 (risk_analysis / 自算)", "mod": "绩效评估",
        "color": "#3fb950",
        "in": "执行层输出的逐日净值 report",
        "do": "由净值序列算收益与风险指标: 累计/年化收益、波动、夏普、最大回撤、超额、信息比率",
        "out": snap["L7_analysis"]["输出"],
        "code": "calc_metrics.py: 年化收益=(期末/期初)^(242/交易日数)-1; 夏普=年化收益/年化波动",
        "note": "回答\"这个策略好不好\"。结果: 年化6.68%, 夏普0.72, 超额+0.47%。",
    },
]

def esc(s):
    return str(s).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")

cards = ""
for L in layers:
    cards += f"""
    <div class="layer" style="--c:{L['color']}">
      <div class="lnum">{L['n']}</div>
      <div class="lbody">
        <div class="lhead"><span class="lname">{L['name']}</span><span class="lmod">{L['mod']}</span></div>
        <div class="flow">
          <div class="fcell"><div class="flabel">📥 输入</div><pre>{esc(L['in'])}</pre></div>
          <div class="arrow">→</div>
          <div class="fcell fdo"><div class="flabel">⚙️ 干什么</div><pre>{esc(L['do'])}</pre></div>
          <div class="arrow">→</div>
          <div class="fcell"><div class="flabel">📤 输出</div><pre>{esc(L['out'])}</pre></div>
        </div>
        <div class="lcode"><code>{esc(L['code'])}</code></div>
        <div class="lnote">💡 {L['note']}</div>
      </div>
    </div>"""

html = f"""<!DOCTYPE html><html lang="zh-CN"><head><meta charset="UTF-8">
<meta name="viewport" content="width=device-width,initial-scale=1.0">
<title>Qlib 数据流全链路详解</title>
<style>
:root{{--bg:#0d1117;--card:#161b22;--border:#30363d;--txt:#e6edf3;--sub:#8b949e}}
*{{box-sizing:border-box}}body{{margin:0;background:var(--bg);color:var(--txt);font-family:-apple-system,"Segoe UI","PingFang SC","Microsoft YaHei",sans-serif;line-height:1.6;font-size:14px}}
.wrap{{max-width:1240px;margin:0 auto;padding:34px 22px 70px}}
h1{{font-size:30px;margin:0 0 6px}}h1 .em{{color:#58a6ff}}
.lead{{color:var(--sub);font-size:14px;margin-bottom:8px}}
.banner{{background:linear-gradient(135deg,#161b22,#1c2536);border:1px solid var(--border);border-radius:12px;padding:20px 24px;margin-bottom:26px}}
.thread{{background:#132133;border:1px dashed #2d4a6b;border-radius:8px;padding:12px 16px;margin-top:14px;color:#a5d6ff;font-size:13px}}
.thread b{{color:#e3b341}}
.layer{{position:relative;background:var(--card);border:1px solid var(--border);border-left:4px solid var(--c);border-radius:10px;margin:14px 0;padding:14px 18px 14px 58px}}
.layer:not(:last-child):after{{content:"↓";position:absolute;left:26px;bottom:-20px;color:var(--c);font-size:20px;font-weight:bold}}
.lnum{{position:absolute;left:14px;top:16px;width:30px;height:30px;background:var(--c);color:#0d1117;border-radius:50%;text-align:center;line-height:30px;font-weight:800;font-size:14px}}
.lhead{{display:flex;align-items:baseline;gap:12px;flex-wrap:wrap;margin-bottom:10px}}
.lname{{font-size:16px;font-weight:700;color:var(--c)}}
.lmod{{font-size:12px;color:var(--sub);background:#21262d;padding:2px 9px;border-radius:10px}}
.flow{{display:grid;grid-template-columns:1fr 24px 1.25fr 24px 1fr;gap:6px;align-items:stretch}}
.fcell{{background:#0d1117;border:1px solid var(--border);border-radius:7px;padding:8px 10px;min-width:0}}
.fdo{{border-color:var(--c)}}
.flabel{{font-size:11px;color:var(--c);font-weight:700;margin-bottom:4px}}
.fcell pre{{margin:0;white-space:pre-wrap;word-break:break-all;font-size:11.5px;color:#c9d1d9;font-family:"SF Mono",Consolas,monospace;line-height:1.5;max-height:150px;overflow-y:auto}}
.arrow{{display:flex;align-items:center;justify-content:center;color:var(--c);font-size:18px}}
.lcode{{margin-top:9px;background:#1c2128;border-radius:6px;padding:7px 11px;font-size:11.5px;overflow-x:auto}}
.lcode code{{color:#79c0ff;font-family:"SF Mono",Consolas,monospace}}
.lnote{{margin-top:8px;color:var(--sub);font-size:12px}}
h2{{font-size:21px;border-left:4px solid #58a6ff;padding-left:12px;margin-top:36px}}
table{{width:100%;border-collapse:collapse;font-size:13px;background:var(--card);border:1px solid var(--border);border-radius:8px;overflow:hidden}}
th,td{{padding:9px 12px;text-align:left;border-top:1px solid var(--border)}}
th{{background:#1c2128;color:var(--sub)}}
.foot{{margin-top:40px;color:var(--sub);font-size:12px;border-top:1px solid var(--border);padding-top:16px}}
@media(max-width:900px){{.flow{{grid-template-columns:1fr}}.arrow{{transform:rotate(90deg);padding:4px 0}}}}
</style></head><body><div class="wrap">
<div class="banner">
<h1>Qlib <span class="em">数据流全链路</span>详解</h1>
<div class="lead">追踪一条真实数据穿过每一层：从 baostock 原始行情 → 因子 → 预测 → 选股 → 成交 → 绩效。每层展示"输入什么 / 干什么 / 输出什么"。</div>
<div class="thread">🧵 <b>贯穿全程的这条数据</b>：以 <b>2023-01-03</b> 交易日、<b>贵州茅台 sh600519</b>（收盘 1530.7）为例。它从 CSV 的一行，一路变成模型分数、持仓决策、账户净值，最后成为"年化 6.68%"这个数字。</div>
</div>

<h2>一、逐层数据流（8 层管道）</h2>
{cards}

<h2>二、一句话总结每层本质</h2>
<table>
<tr><th>层</th><th>本质角色</th><th>产物</th></tr>
<tr><td>数据源</td><td>原材料供应商</td><td>CSV 行情表</td></tr>
<tr><td>数据层</td><td>仓库管理员（按字段存二进制）</td><td>.bin 文件 + 日历 + 标的清单</td></tr>
<tr><td>表达式引擎</td><td>计算器（现场算衍生因子）</td><td>动量/波动率等因子</td></tr>
<tr><td>Dataset</td><td>菜谱（选料+切片+标准化）</td><td>158 因子矩阵 + 标签 + train/test</td></tr>
<tr><td>模型层</td><td>预测器（学因子→收益的映射）</td><td>每只股票的预期收益分数</td></tr>
<tr><td>策略层</td><td>决策者（分数→买卖指令）</td><td>目标持仓 + 调仓单</td></tr>
<tr><td>执行层</td><td>撮合员（按价成交+记账）</td><td>逐日净值 + 成交记录</td></tr>
<tr><td>分析层</td><td>裁判（净值→好坏评价）</td><td>收益率/夏普/回撤等指标</td></tr>
</table>

<div class="foot">说明：以上快照均来自本次真实部署（qlib 0.9.7 + baostock 数据 + LightGBM），数值为实际运行结果。舆情数据若要接入，从第 1 层增加 sentiment.day.bin 字段，即可在第 2~3 层用 $sentiment 表达式引用，成为模型特征。</div>
</div></body></html>"""

OUT.write_text(html, encoding="utf-8")
print(f"pipeline doc written: {OUT} ({len(html)} chars)")
