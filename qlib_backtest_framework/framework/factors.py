"""内置因子表达式库（全部为 qlib 表达式，直接交给 D.features 计算）。

扩展方式：在 FACTORS 字典加一条，或在策略 YAML 的 factors 项里直接写 expr 字段。
direction 约定：direction=1 表示「值越大未来收益越高」；direction=-1 表示「值越小越好」。
框架会统一乘以 direction，使所有因子最终都变成「越大越买」，配置里不需要写负号。
"""

FACTORS = {
    # ---- 流动性 / 非流动性（长江证券轨迹变动类思想的日线近似）----
    "illiq_track_1d": {
        "expr": "Sum(Abs($close/Ref($close,1)-1), 21) / (Sum($amount, 21)/100000000)",
        "direction": 1,
        "desc": "21日轨迹非流动性：累计绝对日收益 ÷ 累计成交额(亿元)，越大越难成交",
    },
    "amihud21": {
        "expr": "Mean(Abs($close/Ref($close,1)-1) / ($amount/100000000), 21)",
        "direction": 1,
        "desc": "经典 Amihud 非流动性：日|收益|/日成交额 的21日均值",
    },
    # ---- 动量 / 反转 ----
    "mom20": {
        "expr": "$close/Ref($close,21)-1",
        "direction": 1,
        "desc": "20日动量（过去20日收益率）",
    },
    "rev5": {
        "expr": "$close/Ref($close,6)-1",
        "direction": -1,
        "desc": "5日短期反转（direction=-1，跌多了买）",
    },
    # ---- 风险 / 交易行为 ----
    "vol20": {
        "expr": "Std($close/Ref($close,1)-1, 20)",
        "direction": -1,
        "desc": "20日日收益波动率（低波动异象，direction=-1）",
    },
    "turn20": {
        "expr": "Mean($turn, 20)",
        "direction": -1,
        "desc": "20日平均换手率（%），低换手溢价（direction=-1）",
    },
    # ---- 估值 ----
    "bp": {
        "expr": "1/$pb",
        "direction": 1,
        "desc": "账面市值比 BP = 1/PB，高 BP = 低估值",
    },
    # ---- 量价相关性 ----
    "corr_pv": {
        "expr": "Corr($close, $volume, 10)",
        "direction": -1,
        "desc": "10日收盘价与成交量相关系数（量价背离为正向）",
    },
    # ---- 市值暴露本身（可作风格暴露也可作因子）----
    "ln_mktcap": {
        "expr": "Log($amount*100/$turn)",
        "direction": -1,
        "desc": "ln(流通市值)，流通市值由 成交额÷换手率 反推，单位元",
    },
}
