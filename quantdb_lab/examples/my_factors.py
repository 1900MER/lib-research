# -*- coding: utf-8 -*-
"""自定义因子示例文件。通过 --plugin examples/my_factors.py --factor low_mv_div 加载。

只需实现：给定 ctx，返回 shape=(T, N) 的原始因子矩阵（未做去极值/中性化，框架统一处理）。
"""
from lab.factors import register
from lab import ops as O


@register("low_mv_div", direction=1, desc="小市值 + 高股息 示例复合因子", category="自定义")
def low_mv_div(ctx, w_div=1.0, w_mv=1.0):
    # 股息率直接取估值表
    div = ctx.get("valuation", "dividend_rate")
    # 市值已在 ctx.lnmv（ln 总市值），小市值给正向：取负号
    z_div = O.cs_zscore(div)
    z_mv = O.cs_zscore(-ctx.lnmv)
    return w_div * z_div + w_mv * z_mv


@register("rev_plus_vol", direction=1, desc="20日反转 + 低波动 示例复合因子", category="自定义")
def rev_plus_vol(ctx):
    c = ctx.adj_close
    rev = -(c / O.delay(c, 20) - 1.0)
    vol = O.ts_std(ctx.ret1, 20)
    return O.cs_zscore(rev) - O.cs_zscore(vol)
