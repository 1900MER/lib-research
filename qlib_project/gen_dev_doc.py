# -*- coding: utf-8 -*-
import markdown
from pathlib import Path
ROOT = Path(__file__).parent
OUT = Path("/workspace/qlib自建策略与因子开发指南.html")
md = (ROOT / "README_strategy_dev.md").read_text(encoding="utf-8")
body = markdown.markdown(md, extensions=["tables", "fenced_code"])
html = f"""<!DOCTYPE html><html lang="zh-CN"><head><meta charset="UTF-8">
<meta name="viewport" content="width=device-width,initial-scale=1.0"><title>Qlib 自建策略与因子开发指南</title>
<style>
:root{{--bg:#0d1117;--card:#161b22;--bd:#30363d;--tx:#e6edf3;--sub:#8b949e;--ac:#58a6ff;--gold:#e3b341}}
*{{box-sizing:border-box}}body{{margin:0;background:var(--bg);color:var(--tx);font-family:-apple-system,"Segoe UI","PingFang SC","Microsoft YaHei",sans-serif;line-height:1.75;font-size:15px}}
.wrap{{max-width:1000px;margin:0 auto;padding:36px 24px 70px}}
h1{{font-size:30px;margin:0 0 4px}}h1 .em{{color:var(--ac)}}
.banner{{background:linear-gradient(135deg,#161b22,#1c2536);border:1px solid var(--bd);border-radius:12px;padding:20px 24px;margin-bottom:24px}}
.lead{{color:var(--sub);font-size:14px}}
.content{{background:var(--card);border:1px solid var(--bd);border-radius:10px;padding:10px 26px}}
.content h1{{display:none}}
.content h2{{font-size:21px;border-left:4px solid var(--ac);padding-left:12px;margin-top:30px}}
.content h3{{font-size:17px;color:var(--gold);margin-top:24px}}
.content table{{width:100%;border-collapse:collapse;margin:14px 0;font-size:13.5px}}
.content th,.content td{{border:1px solid var(--bd);padding:8px 11px;text-align:left}}
.content th{{background:#1c2128;color:var(--sub)}}
.content pre{{background:#0d1117;border:1px solid var(--bd);border-radius:8px;padding:14px;overflow-x:auto;font-size:12.5px;color:#c9d1d9;line-height:1.6}}
.content code{{background:#21262d;color:#79c0ff;padding:1px 5px;border-radius:4px;font-size:12.5px}}
.content pre code{{background:none;color:#c9d1d9;padding:0}}
.content blockquote{{border-left:4px solid var(--gold);background:#1c2128;margin:12px 0;padding:8px 16px;color:#c9d1d9}}
.foot{{margin-top:26px;color:var(--sub);font-size:12px}}
</style></head><body><div class="wrap">
<div class="banner"><h1>Qlib <span class="em">自建策略与因子开发</span>指南</h1>
<div class="lead">Dataset vs DataHandler · 现成因子库 vs 自定义因子 · 6 步开发流程 · 全部基于本次真实部署实测</div></div>
<div class="content">{body}</div>
<div class="foot">配套代码：qlib_project/strategy_custom_factor.py（自定义9因子，已跑通）· strategy_lgbm.py（Alpha158）· strategy_momentum.py（纯表达式）</div>
</div></body></html>"""
OUT.write_text(html, encoding="utf-8")
print("written:", OUT, len(html))
