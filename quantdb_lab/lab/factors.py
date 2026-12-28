# -*- coding: utf-8 -*-
"""因子注册表。

如何新增自己的因子（唯一需要动的地方）：
1. 在这里或任意一个 .py 文件里用 `@register("my_factor", direction=1, desc="...")` 注册函数；
   函数接收 (ctx, **params)，返回 shape = (T, N) 的原始因子矩阵（方向由 direction 统一处理）。
2. 运行时通过 `--factor my_factor` 或 `--battery` 或配置文件指定即可，回测/ML 代码零改动。
3. `direction=+1` 表示值越大越看多，`direction=-1` 表示值越小越看多（先验设定，不做事后翻转）。

ctx 常用接口：
- ctx.get("daily_backward", "close") / ctx.get("valuation", "pe_ttm") ... 原始字段矩阵
- ctx.adj_open, ctx.adj_close, ctx.lnmv, ctx.elig, ctx.dates, ctx.symbols
- ctx.cols(dataset, field) 与 ctx.store 共享底层 LRU 缓存
"""
import numpy as np
import pandas as pd

from . import ops as O

FACTORY = {}


def register(name, direction=1, desc="", category="", params_default=None):
    def deco(fn):
        FACTORY[name] = {
            "name": name, "fn": fn, "direction": int(direction), "desc": desc,
            "category": category, "params_default": params_default or {},
        }
        return fn
    return deco


class FactorContext:
    """把 DataStore 包装成因子计算上下文，并做窗口派生量的轻量缓存。"""

    def __init__(self, store, elig_override=None):
        self.store = store
        self.dates = store.dates
        self.symbols = store.symbols
        self.elig = store.elig_base if elig_override is None else elig_override
        self.lnmv = store.lnmv
        self.ind_codes = store.ind_codes
        self._derived = {}

    def get(self, dataset, field):
        return self.store.get(dataset, field)

    @property
    def adj_open(self):
        return self.store.adj_open

    @property
    def adj_close(self):
        return self.store.adj_close

    def derived(self, key, fn):
        if key not in self._derived:
            self._derived[key] = fn()
        return self._derived[key]

    # 常用预缓存序列
    @property
    def ret1(self):
        return self.derived("ret1", lambda: pd.DataFrame(self.adj_close).pct_change(fill_method=None).values.astype(np.float32))


# =====================================================================
# 1. 估值类（valuation）
# =====================================================================
@register("ep_ttm", 1, "盈利收益率 = 归母净利TTM / 总市值（亏损股自然为负，排名连续）", "估值")
def f_ep(ctx):
    return ctx.get("valuation", "net_profit_ttm") / np.maximum(ctx.get("valuation", "total_mv"), 1.0)


@register("bp", 1, "账面市值比 = 净资产 / 总市值（PB 倒数等价）", "估值")
def f_bp(ctx):
    return ctx.get("valuation", "equity") / np.maximum(ctx.get("valuation", "total_mv"), 1.0)


@register("sp_ttm", 1, "营收市值比 = 营收TTM / 总市值（PS 倒数）", "估值")
def f_sp(ctx):
    return ctx.get("valuation", "revenue_ttm") / np.maximum(ctx.get("valuation", "total_mv"), 1.0)


@register("dividend_yield", 1, "股息率（估值表 dividend_rate）", "估值")
def f_div(ctx):
    return ctx.get("valuation", "dividend_rate")


@register("small_mv", -1, "小市值因子 ln(总市值)", "估值/市值")
def f_small(ctx):
    return ctx.lnmv


@register("ep_minus_spread", 1, "高盈利+高股息复合（纯示例复合因子）", "复合示例")
def f_combo_example(ctx, w1=0.5, w2=0.5):
    a = O.cs_zscore(np.where(ctx.get("valuation", "pe_ttm") > 0, 1.0 / np.maximum(ctx.get("valuation", "pe_ttm"), 1e-4), np.nan))
    b = O.cs_zscore(ctx.get("valuation", "dividend_rate"))
    return w1 * a + w2 * b


# =====================================================================
# 2. 量价动量 / 反转 / 波动 / 流动性（K 线）
# =====================================================================
@register("rev5", -1, "5日反转：过去5日涨幅（跌得多未来看多）", "动量反转")
def f_rev5(ctx):
    return O.pct_change(ctx.adj_close, 5)


@register("rev20", -1, "20日反转：过去20日涨幅", "动量反转")
def f_rev20(ctx):
    return O.pct_change(ctx.adj_close, 20)


@register("rev60", -1, "60日反转：过去60日涨幅", "动量反转")
def f_rev60(ctx):
    return O.pct_change(ctx.adj_close, 60)


@register("mom_20_120", 1, "中期动量：过去20~120日涨幅（剔除近一月）", "动量反转")
def f_mom(ctx):
    c = ctx.adj_close
    return O.delay(c, 20) / np.maximum(O.delay(c, 120), 1e-6) - 1.0


@register("overnight_ret20", -1, "隔夜累计收益20日（A股隔夜溢价偏反向）", "量价")
def f_on(ctx):
    gap = ctx.adj_open / np.vstack([np.full((1, ctx.adj_close.shape[1]), np.nan, np.float32), ctx.adj_close[:-1]]) - 1.0
    return O.ts_mean(np.clip(gap, -0.2, 0.2), 20)


@register("intraday_ret20", -1, "日内累计收益20日（收盘/开盘-1的20日均值）", "量价")
def f_id(ctx):
    return O.ts_mean(ctx.adj_close / np.maximum(ctx.adj_open, 1e-6) - 1.0, 20)


@register("vol20", -1, "低波动：20日日收益率标准差", "波动")
def f_vol20(ctx):
    return O.ts_std(ctx.ret1, 20)


@register("vol60", -1, "低波动：60日日收益率标准差", "波动")
def f_vol60(ctx):
    return O.ts_std(ctx.ret1, 60)


@register("max_ret20", -1, "彩票效应MAX：近20日最大单日涨幅", "波动")
def f_maxret(ctx):
    return O.ts_max(np.clip(ctx.ret1, -0.2, 0.2), 20)


@register("turnover20", -1, "低换手：20日均换手率（成交量/流通股本）", "流动性")
def f_turn20(ctx):
    vol = ctx.get("daily_unadjusted", "volume")
    cap = ctx.get("valuation", "circulating_capital")
    return O.ts_mean(vol / np.maximum(cap, 1.0), 20)


@register("turnover_chg", -1, "低异常放量：10日均成交额 / 120日均成交额", "流动性")
def f_turn_chg(ctx):
    amt = ctx.get("daily_unadjusted", "amount")
    return O.ts_mean(amt, 10) / np.maximum(O.ts_mean(amt, 120), 1e-6)


@register("amihud", 1, "Amihud 非流动性：|日收益|/成交额(亿元) 的20日均值", "流动性")
def f_amihud(ctx):
    amt_yi = ctx.get("daily_unadjusted", "amount") / 1e4  # 万元 -> 亿元
    return O.ts_mean(np.abs(ctx.ret1) / np.maximum(amt_yi, 1e-6), 20)


@register("corr_pv10", -1, "量价背离：收盘价与成交额10日相关系数", "量价")
def f_cpv10(ctx):
    return O.ts_corr(ctx.adj_close, ctx.get("daily_unadjusted", "amount"), 10)


@register("corr_pv20", -1, "量价背离：收盘价与成交额20日相关系数", "量价")
def f_cpv20(ctx):
    return O.ts_corr(ctx.adj_close, ctx.get("daily_unadjusted", "amount"), 20)


# =====================================================================
# 3. 技术指标表（technical_indicators）
# =====================================================================
@register("rsi6", -1, "RSI(6) 超买超卖反转（越小越超卖）", "技术指标表")
def f_rsi6(ctx):
    return ctx.get("tech", "rsi_6")


@register("rsi14", -1, "RSI(14) 超买超卖反转", "技术指标表")
def f_rsi14(ctx):
    return ctx.get("tech", "rsi_14")


@register("bias20", -1, "20日均线乖离率（ma_gap_20，百分比）", "技术指标表")
def f_bias20(ctx):
    return ctx.get("tech", "ma_gap_20")


@register("macd_hist", 1, "MACD 柱（趋势动能）", "技术指标表")
def f_macd(ctx):
    return ctx.get("tech", "macd_hist")


@register("vol_ratio20", -1, "量比 vol_to_ma20（当日成交量/20日均量）", "技术指标表")
def f_volratio(ctx):
    return ctx.get("tech", "vol_to_ma20")


@register("beta20", -1, "beta_20（防御低 beta）", "技术指标表")
def f_beta(ctx):
    return ctx.get("tech", "beta_20")


# =====================================================================
# 4. 市场情绪表（market_sentiment）
# =====================================================================
@register("buy_pressure", 1, "买盘压力 buy_pressure 的5日均值", "市场情绪表")
def f_bp_s(ctx):
    return O.ts_mean(ctx.get("sentiment", "buy_pressure"), 5)


@register("sell_pressure", -1, "卖盘压力 sell_pressure 的5日均值", "市场情绪表")
def f_sp_s(ctx):
    return O.ts_mean(ctx.get("sentiment", "sell_pressure"), 5)


@register("upper_shadow", -1, "上影线比例 upper_shadow 的5日均值", "市场情绪表")
def f_us(ctx):
    return O.ts_mean(ctx.get("sentiment", "upper_shadow"), 5)


@register("am_pm_trend", 1, "日内上下午强弱 am_pm_trend 的5日均值", "市场情绪表")
def f_amt(ctx):
    return O.ts_mean(ctx.get("sentiment", "am_pm_trend"), 5)


@register("senti_low_amp", -1, "低振幅 price_range 的20日均值（市场情绪表口径）", "市场情绪表")
def f_amp(ctx):
    return O.ts_mean(ctx.get("sentiment", "price_range"), 20)


# =====================================================================
# 5. 融资融券表（margin_trading）
# =====================================================================
@register("margin_net_inflow", 1, "融资净买入占流通市值比（5日均值，两融T+1披露无未来函数）", "融资融券")
def f_m_net(ctx):
    fin_net = ctx.get("margin", "finance_net")  # 万元
    fmv = ctx.get("valuation", "float_mv") / 1e4  # 元 -> 万元
    return O.ts_mean(fin_net / np.maximum(fmv, 1e-6), 5)


@register("margin_chg20", -1, "融资余额20日变化率（杠杆资金过热反向）", "融资融券")
def f_m_chg(ctx):
    return O.pct_change(ctx.get("margin", "finance_balance"), 20)


@register("margin_overheat", -1, "融资买入热度：5日均融资买入额/流通市值", "融资融券")
def f_m_hot(ctx):
    buy = ctx.get("margin", "finance_buy")
    fmv = ctx.get("valuation", "float_mv") / 1e4
    return O.ts_mean(buy / np.maximum(fmv, 1e-6), 5)


# =====================================================================
# 6. 业界验证有效的因子（行为金融 CGO / 质量 / 成长 / 风险 / 复合）
# =====================================================================
def _delay_f64(x, n):
    out = np.full(x.shape, np.nan, dtype=np.float64)
    if n > 0:
        out[n:] = x[:-n]
    return out


def _cgo_components(ctx, window=100):
    """Grinblatt & Han (2005) 资本利得突出量 CGO 的参考价格 RP 与离散度。

    换手率 V_t = volume_t / circulating_capital_t，表示 t 日买入且持有到今天的筹码占比；
    n 日前买入且至今未卖出的概率权重 = V_{t-n} * prod_{s=1}^{n-1}(1 - V_{t-n+s})。
    用 log 累积乘积 S_t = prod_{s<=t}(1-V_s) 做稳定递推：surv = exp(logS_t - logS_{t-n})。
    价格用「复权 VWAP」= 未复权成交额/成交量 * (后复权收盘价/未复权收盘价)，
    与 adj_close 同口径，避免除权除息跳变；全程只用 t 日及之前数据，无未来函数。
    """
    return ctx.derived(f"_cgo_components_{window}", lambda: _cgo_components_raw(ctx, window))


def _cgo_components_raw(ctx, window=100):
    vol = ctx.get("daily_unadjusted", "volume")
    cap = ctx.get("valuation", "circulating_capital")
    amt = ctx.get("daily_unadjusted", "amount")  # 万元
    raw_close = ctx.get("daily_unadjusted", "close")
    adj_close = ctx.adj_close.astype(np.float64)
    V = np.clip(vol / np.maximum(cap, 1.0), 0.0, 0.99).astype(np.float64)
    V = np.where(np.isfinite(V), V, 0.0)
    vwap_raw = amt * 1e4 / np.maximum(vol, 1.0)
    adj_fac = adj_close / np.maximum(raw_close.astype(np.float64), 1e-6)
    P = vwap_raw * adj_fac
    logS = np.cumsum(np.log1p(-V), axis=0)  # (T,N)
    num = np.zeros_like(P)
    den = np.zeros_like(P)
    num2 = np.zeros_like(P)
    for j in range(int(window)):
        Vj = _delay_f64(V, j)
        Pj = _delay_f64(P, j)
        surv = 1.0 if j == 0 else np.exp(np.clip(logS - _delay_f64(logS, j), -50.0, 0.0))
        w = Vj * surv
        ok = np.isfinite(Vj) & np.isfinite(Pj) & (Vj > 0) & np.isfinite(surv)
        w = np.where(ok, w, 0.0)
        num += w * np.where(np.isfinite(Pj), Pj, 0.0)
        num2 += w * np.where(np.isfinite(Pj), Pj * Pj, 0.0)
        den += w
    with np.errstate(invalid="ignore", divide="ignore"):
        RP = np.where(den > 1e-8, num / den, np.nan)
        var = np.where(den > 1e-8, num2 / den - RP * RP, np.nan)
        disp = np.sqrt(np.maximum(var, 0.0)) / np.maximum(RP, 1e-6)
    return RP, disp


def _cs_ols_resid(y, x):
    """逐截面 OLS：y = a + b*x + e，返回残差 e（与 x 正交）。"""
    y = np.asarray(y, dtype=np.float64)
    x = np.asarray(x, dtype=np.float64)
    m = np.isfinite(y) & np.isfinite(x)
    cnt = np.maximum(m.sum(axis=1), 1)
    xm = np.where(m, x, 0.0).sum(axis=1) / cnt
    ym = np.where(m, y, 0.0).sum(axis=1) / cnt
    xc = np.where(m, x - xm[:, None], 0.0)
    yc = np.where(m, y - ym[:, None], 0.0)
    beta = (xc * yc).sum(axis=1) / np.maximum((xc * xc).sum(axis=1), 1e-12)
    res = yc - beta[:, None] * xc
    res[~m] = np.nan
    return res.astype(np.float32)


@register("cgo_20", -1, "CGO(20日)：现价相对换手率加权持仓成本 RP 的浮盈率，低 CGO(套牢盘)看多", "行为金融/CGO")
def f_cgo20(ctx):
    RP, _ = _cgo_components(ctx, 20)
    return ((ctx.adj_close.astype(np.float64) - RP) / np.maximum(RP, 1e-6)).astype(np.float32)


@register("cgo_60", -1, "CGO(60日)：抓 A 股短期处置效应的常用窗口", "行为金融/CGO")
def f_cgo60(ctx):
    RP, _ = _cgo_components(ctx, 60)
    return ((ctx.adj_close.astype(np.float64) - RP) / np.maximum(RP, 1e-6)).astype(np.float32)


@register("cgo_100", -1, "CGO(100日)：广发金工(2024)主推低频窗口，IC≈-4.2%", "行为金融/CGO")
def f_cgo100(ctx):
    RP, _ = _cgo_components(ctx, 100)
    return ((ctx.adj_close.astype(np.float64) - RP) / np.maximum(RP, 1e-6)).astype(np.float32)


@register("cgo_120", -1, "CGO(120日)：中文实证最优参考价格窗口", "行为金融/CGO")
def f_cgo120(ctx):
    RP, _ = _cgo_components(ctx, 120)
    return ((ctx.adj_close.astype(np.float64) - RP) / np.maximum(RP, 1e-6)).astype(np.float32)


@register("cgo_disp100", -1, "筹码成本分歧度：100日换手率加权成本的标准差/RP（CGO 波动版本）", "行为金融/CGO")
def f_cgo_disp(ctx):
    _, disp = _cgo_components(ctx, 100)
    return disp.astype(np.float32)


@register("cgo_resid_rev20", -1, "去反转残差 CGO(100)：横截面剔除 20 日涨幅后的 CGO，检验是否只是反转的壳", "行为金融/CGO")
def f_cgo_resid(ctx):
    RP, _ = _cgo_components(ctx, 100)
    cgo = ((ctx.adj_close.astype(np.float64) - RP) / np.maximum(RP, 1e-6)).astype(np.float32)
    return _cs_ols_resid(cgo, O.pct_change(ctx.adj_close, 20))


@register("roe_ttm", 1, "质量 ROE(TTM) = 归母净利TTM / 净资产", "质量")
def f_roe(ctx):
    return ctx.get("valuation", "net_profit_ttm") / np.maximum(ctx.get("valuation", "equity"), 1.0)


@register("net_margin", 1, "质量 净利率(TTM) = 归母净利TTM / 营收TTM", "质量")
def f_nm(ctx):
    return ctx.get("valuation", "net_profit_ttm") / np.maximum(ctx.get("valuation", "revenue_ttm"), 1.0)


@register("np_growth_yoy", 1, "成长：净利润TTM 同比(约242交易日，分母为正才保留)", "成长")
def f_npg(ctx):
    np_ttm = ctx.get("valuation", "net_profit_ttm")
    prev = O.delay(np_ttm, 242)
    return np.where(prev > 1e6, np_ttm / np.maximum(prev, 1e6) - 1.0, np.nan).astype(np.float32)


@register("rev_growth_yoy", 1, "成长：营收TTM 同比(约242交易日)", "成长")
def f_rvg(ctx):
    return O.pct_change(ctx.get("valuation", "revenue_ttm"), 242)


@register("earn_stable", -1, "盈余稳定性：近4季 TTM 净利润同比增速的波动(越小越稳)", "质量")
def f_est(ctx):
    np_ttm = ctx.get("valuation", "net_profit_ttm")
    gs = [np.clip(O.pct_change(np_ttm, 60 * k), -1.0, 2.0) for k in (1, 2, 3, 4)]
    return np.nanstd(np.stack(gs, axis=0), axis=0).astype(np.float32)


@register("ivol60", -1, "特质波动率 IVOL(60)：对全市场等权收益回归后的残差波动(Ang 2006)", "风险")
def f_ivol(ctx):
    r = ctx.ret1.astype(np.float64)
    mkt = np.nanmean(r, axis=1)
    M = np.repeat(mkt[:, None], r.shape[1], axis=1)
    cov = pd.DataFrame(r * M).rolling(60, min_periods=30).mean().values
    var = pd.DataFrame(M * M).rolling(60, min_periods=30).mean().values
    beta = cov / np.maximum(var, 1e-12)
    resid = r - beta * M
    return pd.DataFrame(resid).rolling(60, min_periods=30).std().values.astype(np.float32)


@register("downside_vol60", -1, "下行波动率：60日负收益的波动(只惩罚下跌)", "风险")
def f_dvol(ctx):
    neg = np.where(ctx.ret1 < 0, ctx.ret1, 0.0).astype(np.float32)
    return O.ts_std(neg, 60)


@register("skew60", -1, "收益偏度(60日)：低偏度/负偏度股票受彩票效应压制", "风险")
def f_skew(ctx):
    return pd.DataFrame(np.clip(ctx.ret1, -0.2, 0.2)).rolling(60, min_periods=30).skew().values.astype(np.float32)


@register("amp20", -1, "日内振幅(20日)：(high-low)/收盘价 均值，低振幅占优", "量价")
def f_amp20(ctx):
    hi = ctx.get("daily_unadjusted", "high")
    lo = ctx.get("daily_unadjusted", "low")
    cl = ctx.get("daily_unadjusted", "close")
    return O.ts_mean((hi - lo) / np.maximum(cl, 1e-6), 20)


@register("vwap_dev20", -1, "VWAP 偏离：后复权收盘价 / 20日复权VWAP - 1", "量价")
def f_vwapdev(ctx):
    vol = ctx.get("daily_unadjusted", "volume")
    amt = ctx.get("daily_unadjusted", "amount")
    raw_close = ctx.get("daily_unadjusted", "close")
    vwap = (amt * 1e4 / np.maximum(vol, 1.0)) * (ctx.adj_close / np.maximum(raw_close, 1e-6))
    return ctx.adj_close / np.maximum(O.ts_mean(vwap, 20), 1e-6) - 1.0


@register("slope60", -1, "价格路径斜率(60日)：log价对时间回归斜率/波动，路径偏高回落", "量价")
def f_slope(ctx):
    x = np.log(np.maximum(ctx.adj_close, 1e-6)).astype(np.float64)
    w = 60
    t = np.arange(w, dtype=np.float64)
    tc = t - t.mean()  # 窗口内相对位置的时间中心化
    den = float((tc * tc).sum())
    num = np.zeros_like(x)
    cnt = np.zeros(x.shape, dtype=np.float64)
    for j in range(w):
        xj = _delay_f64(x, j)
        ok = np.isfinite(xj)
        # lag=j 在窗口 [t-w+1..t] 中位于时间位置 w-1-j，其中心化权重为 tc[w-1-j] = -tc[j]
        num += np.where(ok, -tc[j] * xj, 0.0)
        cnt += ok
    slope = np.where(cnt >= 30, num / den, np.nan)
    sd = pd.DataFrame(x).rolling(w, min_periods=30).std().values
    return (slope / np.maximum(sd, 1e-6)).astype(np.float32)


@register("corr_rank_pv20", -1, "量价秩相关(20日)：收盘价与成交量的 Spearman 相关", "量价")
def f_crpv(ctx):
    c = pd.DataFrame(ctx.adj_close).rank(axis=1)
    v = pd.DataFrame(ctx.get("daily_unadjusted", "volume")).rank(axis=1)
    return c.rolling(20, min_periods=10).corr(v).values.astype(np.float32)


@register("vol_of_vol", -1, "波动率的波动：20日波动率相对120日的变化率(放大风险反向)", "风险")
def f_vov(ctx):
    return O.ts_std(ctx.ret1, 20) / np.maximum(O.ts_std(ctx.ret1, 120), 1e-6) - 1.0


@register("up_days20", -1, "趋势一致性：20日上涨天数占比(连涨易回撤)", "量价")
def f_updays(ctx):
    return O.ts_mean((ctx.ret1 > 0).astype(np.float32), 20)


@register("nonlinear_mv", -1, "非线性市值：市值偏离截面均值的平方(Barra 风格，中盘/极端市值反向)", "市值")
def f_nlmv(ctx):
    x = ctx.lnmv.astype(np.float64)
    m = np.nanmean(x, axis=1, keepdims=True)
    return ((x - m) ** 2).astype(np.float32)


# ---- 多因子等权复合（低相关信号叠加，直接走同一条回测流程） ----
@register("div_lowvol_bp", 1, "复合：红利 + 低波 + 价值 BP（中信证券验证最稳三类风格等权）", "复合")
def f_dlv(ctx):
    a = O.cs_zscore(ctx.get("valuation", "dividend_rate"))
    b = -O.cs_zscore(O.ts_std(ctx.ret1, 60))
    c = O.cs_zscore(ctx.get("valuation", "equity") / np.maximum(ctx.get("valuation", "total_mv"), 1.0))
    return ((a + b + c) / 3.0).astype(np.float32)


@register("quality_div_lowvol", 1, "复合：质量ROE + 红利 + 低波（红利质量底仓）", "复合")
def f_qdl(ctx):
    a = O.cs_zscore(ctx.get("valuation", "net_profit_ttm") / np.maximum(ctx.get("valuation", "equity"), 1.0))
    b = O.cs_zscore(ctx.get("valuation", "dividend_rate"))
    c = -O.cs_zscore(O.ts_std(ctx.ret1, 60))
    return ((a + b + c) / 3.0).astype(np.float32)


@register("cgo_div_lowvol", 1, "复合：低CGO(100) + 红利 + 低波（行为金融 + 稳健风格）", "复合")
def f_cdl(ctx):
    RP, _ = _cgo_components(ctx, 100)
    a = -O.cs_zscore(((ctx.adj_close.astype(np.float64) - RP) / np.maximum(RP, 1e-6)).astype(np.float32))
    b = O.cs_zscore(ctx.get("valuation", "dividend_rate"))
    c = -O.cs_zscore(O.ts_std(ctx.ret1, 60))
    return ((a + b + c) / 3.0).astype(np.float32)


@register("four_low_corr", 1, "复合：红利 + 低波 + 价值BP + 非线性市值（四类低相关稳健因子等权）", "复合")
def f_four(ctx):
    a = O.cs_zscore(ctx.get("valuation", "dividend_rate"))
    b = -O.cs_zscore(O.ts_std(ctx.ret1, 60))
    c = O.cs_zscore(ctx.get("valuation", "equity") / np.maximum(ctx.get("valuation", "total_mv"), 1.0))
    x = ctx.lnmv.astype(np.float64)
    d = -O.cs_zscore(((x - np.nanmean(x, axis=1, keepdims=True)) ** 2).astype(np.float32))
    return ((a + b + c + d) / 4.0).astype(np.float32)


# =====================================================================
# 七方向补充：现有本地数据可直接计算的因子（零新数据下载）
# 注意：QuantDB sentiment.amount_per_trade 实测为成交均价(VWAP)而非单笔成交额，
#       因此理想反转本体(按单笔成交额切割)不做假，改用成交额/成交量切割做近似变体并注明。
# =====================================================================
def _wcut_groups(val, key, w=20, k_high=10, k_low=10, min_cnt=15):
    """时间序列窗口切割：在 [t-w+1..t] 内按 key 排序，取 key 最高的 k_high 天与最低的 k_low 天。

    返回 (val 在高 key 组的和, val 在低 key 组的和)。仅使用 t 日及以前数据；NaN 自动屏蔽。
    min_cnt 要求窗口内有效天数下限（高低两组不重叠由 nh==k_high & nl==k_low 严格保证）。
    """
    from numpy.lib.stride_tricks import sliding_window_view
    T, N = val.shape
    out_h = np.full((T, N), np.nan, np.float64)
    out_l = np.full((T, N), np.nan, np.float64)
    for s in range(0, N, 200):
        e = min(N, s + 200)
        V = sliding_window_view(np.asarray(val[:, s:e], dtype=np.float64), w, axis=0)
        K = sliding_window_view(np.asarray(key[:, s:e], dtype=np.float64), w, axis=0)
        valid = np.isfinite(V) & np.isfinite(K)
        cnt = valid.sum(axis=-1)
        Vc = np.where(valid, V, 0.0)

        Kh = np.where(valid, K, -np.inf)
        idx_h = np.argsort(Kh, axis=-1, kind="stable")[..., -k_high:]
        hv = np.take_along_axis(valid, idx_h, axis=-1)
        vh = (np.take_along_axis(Vc, idx_h, axis=-1) * hv).sum(axis=-1)

        Kl = np.where(valid, K, np.inf)
        idx_l = np.argsort(Kl, axis=-1, kind="stable")[..., :k_low]
        lv = np.take_along_axis(valid, idx_l, axis=-1)
        vl = (np.take_along_axis(Vc, idx_l, axis=-1) * lv).sum(axis=-1)

        ok = (cnt >= min_cnt) & (hv.sum(axis=-1) == k_high) & (lv.sum(axis=-1) == k_low)
        out_h[w - 1:, s:e] = np.where(ok, vh, np.nan)
        out_l[w - 1:, s:e] = np.where(ok, vl, np.nan)
    return out_h.astype(np.float32), out_l.astype(np.float32)


def _ind_map_mean(ctx, arr, min_members=3):
    """按申万一级行业对个股矩阵 arr 做等权均值（限当日可投池内），再映射回个股。

    未知行业组的股票直接给 NaN（不把 70+ 只跨行业股票凑成一个假行业）。
    """
    codes = np.asarray(ctx.ind_codes)
    unk = (np.asarray(ctx.store.ind_names) == "未知")
    valid = ctx.elig & np.isfinite(arr)
    res = np.full(arr.shape, np.nan, dtype=np.float64)
    for g in np.unique(codes):
        col = (codes == g) & (~unk)
        if not col.any():
            continue
        sub = np.where(valid[:, col], arr[:, col], np.nan)
        with np.errstate(invalid="ignore"):
            gm = np.nanmean(sub, axis=1)
        gn = np.isfinite(sub).sum(axis=1)
        gm = np.where(gn >= min_members, gm, np.nan)
        res[:, col] = gm[:, None]
    return res.astype(np.float32)


# ---- 方向 A：交易行为切割（本地可行） ----
@register("ideal_amp", -1, "理想振幅(精确)：20日内高价5日振幅均值-低价5日振幅均值，振幅=high/low-1", "交易行为切割")
def f_ideal_amp(ctx):
    hi = ctx.get("daily_backward", "high")
    lo = ctx.get("daily_backward", "low")
    amp = (hi / np.maximum(lo, 1e-6) - 1.0).astype(np.float32)
    # 收盘价排序代表价态高低；用复权收盘价避免除权日错位
    cl = ctx.adj_close
    vh, vl = _wcut_groups(amp, cl, w=20, k_high=5, k_low=5, min_cnt=15)
    # 组内均值差 = 均值_high - 均值_low
    return (vh / 5.0 - vl / 5.0).astype(np.float32)


@register("wcut_rev_amt", -1, "成交额切割反转(近似理想反转)：20日内成交额最高10日收益和-最低10日收益和", "交易行为切割")
def f_wcut_rev_amt(ctx):
    amt = ctx.get("daily_unadjusted", "amount")
    mh, ml = _wcut_groups(ctx.ret1, amt, w=20, k_high=10, k_low=10, min_cnt=20)
    return (mh - ml).astype(np.float32)


@register("wcut_mhigh_amt", -1, "高成交额日反转单腿 M_high：20日内成交额最高10日的涨跌幅之和", "交易行为切割")
def f_wcut_mhigh_amt(ctx):
    amt = ctx.get("daily_unadjusted", "amount")
    mh, _ = _wcut_groups(ctx.ret1, amt, w=20, k_high=10, k_low=10, min_cnt=20)
    return mh


@register("wcut_rev_vol", -1, "成交量切割反转(兄弟变体)：20日内成交量最高10日收益和-最低10日收益和", "交易行为切割")
def f_wcut_rev_vol(ctx):
    vol = ctx.get("daily_unadjusted", "volume")
    mh, ml = _wcut_groups(ctx.ret1, vol, w=20, k_high=10, k_low=10, min_cnt=20)
    return (mh - ml).astype(np.float32)


# ---- 方向 D：融券空头行为（本地 margin 表） ----
@register("slo_crowd_days", -1, "融券拥挤可卖天数：融券余量(股)/20日均成交量(股)，越高代表空头积压越重", "融券空头")
def f_slo_days(ctx):
    with np.errstate(invalid="ignore", divide="ignore"):
        sv = ctx.get("margin", "slo_volume").astype(np.float64)
        vol_ma = O.ts_mean(ctx.get("daily_unadjusted", "volume"), 20).astype(np.float64)
        out = np.where(vol_ma > 0, sv / np.where(vol_ma > 0, vol_ma, 1.0), np.nan)
    return out.astype(np.float32)


@register("slo_chg20", -1, "融券余量20日变化率：slo_volume/delay(slo_volume,20)-1（仅前期余量>0时计算）", "融券空头")
def f_slo_chg20(ctx):
    with np.errstate(invalid="ignore", divide="ignore"):
        sv = ctx.get("margin", "slo_volume").astype(np.float64)
        prev = O.delay(sv, 20)
        out = np.where(prev > 0, sv / np.where(prev > 0, prev, 1.0) - 1.0, np.nan)
    return out.astype(np.float32)


@register("slo_net_ratio20", -1, "20日融券净卖出股数/流通股本：净融券卖出越多代表空头加仓越猛", "融券空头")
def f_slo_net20(ctx):
    with np.errstate(invalid="ignore", divide="ignore"):
        sn = ctx.get("margin", "slo_net")
        cc = ctx.get("valuation", "circulating_capital").astype(np.float64)
        s20 = O.ts_sum(sn, 20).astype(np.float64)
        out = np.where(cc > 0, s20 / np.where(cc > 0, cc, 1.0), np.nan)
    return out.astype(np.float32)


# ---- 方向 F：行业动量与抱团映射（本地申万一级 ind_codes） ----
# 注意：行业层面信息在行业之间，默认行业中性化会将其洗掉，回测需 neutral_ind=False 单独口径验证。
@register("ind_mom20", 1, "行业20日动量映射：所属申万一级行业内可投股近20日等权平均收益（需关行业中性化）", "行业映射")
def f_ind_mom20(ctx):
    r20 = O.pct_change(ctx.adj_close, 20)
    return _ind_map_mean(ctx, r20, min_members=3)


@register("ind_mom60", 1, "行业60日动量映射：所属申万一级行业内可投股近60日等权平均收益（需关行业中性化）", "行业映射")
def f_ind_mom60(ctx):
    r60 = O.pct_change(ctx.adj_close, 60)
    return _ind_map_mean(ctx, r60, min_members=3)


def _ind_crowd_raw(ctx, short=20, long=120):
    amt = ctx.get("daily_unadjusted", "amount").astype(np.float64)
    valid = ctx.elig & np.isfinite(amt) & (amt > 0)
    tot = np.where(valid, amt, 0.0).sum(axis=1, keepdims=True)
    codes = np.asarray(ctx.ind_codes)
    unk = (np.asarray(ctx.store.ind_names) == "未知")
    share_map = np.full(amt.shape, np.nan, dtype=np.float64)
    for g in np.unique(codes):
        col = (codes == g) & (~unk)
        if not col.any():
            continue
        ga = np.where(valid[:, col], amt[:, col], 0.0).sum(axis=1)
        share = np.where(tot[:, 0] > 0, ga / np.maximum(tot[:, 0], 1e-12), np.nan)
        lma = O.ts_mean(share[:, None], long)[:, 0]
        lma_s = pd.Series(lma).rolling(long, min_periods=long // 2).count().values
        val = np.where(lma > 0, np.log(np.maximum(O.ts_mean(share[:, None], short)[:, 0], 1e-12) / np.maximum(lma, 1e-12)), np.nan)
        val = np.where(np.isfinite(lma_s), val, np.nan)
        share_map[:, col] = val[:, None]
    return share_map.astype(np.float32)


@register("ind_crowd20", -1, "行业成交抱团拥挤度：行业成交额占比20日均值相对120日均值的log偏离（越高越拥挤）", "行业映射")
def f_ind_crowd(ctx):
    return _ind_crowd_raw(ctx, 20, 120)


@register("ind_mom_lowcrowd", 1, "行业动量×低拥挤复合：行业20日动量z分 - 行业成交拥挤度z分", "行业映射")
def f_ind_ml(ctx):
    mom = O.cs_zscore(_ind_map_mean(ctx, O.pct_change(ctx.adj_close, 20), 3))
    crw = O.cs_zscore(_ind_crowd_raw(ctx, 20, 120))
    out = np.where(np.isfinite(mom) & np.isfinite(crw), 0.5 * mom - 0.5 * crw, np.nan)
    return out.astype(np.float32)


# ---- 方向 G：股本净发行/稀释（本地 total_capital + 复权因子剔除送转） ----
def _net_issu_raw(ctx, w=250):
    tc = ctx.get("valuation", "total_capital").astype(np.float64)
    rc = ctx.get("daily_unadjusted", "close").astype(np.float64)
    af = ctx.adj_close.astype(np.float64) / np.maximum(rc, 1e-6)
    with np.errstate(invalid="ignore", divide="ignore"):
        dtc = np.diff(np.log(np.where(tc > 0, tc, np.nan)), axis=0, prepend=np.nan)
        daf = np.diff(np.log(np.where(af > 0, af, np.nan)), axis=0, prepend=np.nan)
    # 大额复权因子跳变(|daf|>=3%)视为送转除权：从股本变动中扣除同比例跳变；
    # 小额 daf 视为现金分红噪声不调整股本（现金分红不改变总股本）。
    net = np.where(np.abs(daf) >= 0.03, dtc - daf, dtc)
    net = np.where(np.abs(dtc) < 1e-6, 0.0, net)
    return O.ts_sum(net, w).astype(np.float32)


@register("net_issuance_250", -1, "净发行稀释(250日)：对数股本扩张扣除送转除权跳变后的累计（正值=净增发稀释）", "股本事件")
def f_ni250(ctx):
    return _net_issu_raw(ctx, 250)


@register("net_issuance_120", -1, "净发行稀释(120日)：半年窗口净增发/回购净额的对数股本变化", "股本事件")
def f_ni120(ctx):
    return _net_issu_raw(ctx, 120)


@register("amp_vol60", 1, "复合：理想振幅(低为佳)+低波动vol60 等权（交易行为+低波，截面相关仅0.22，实测ICIR高）", "复合")
def f_amp_vol60(ctx):
    a = -O.cs_zscore(f_ideal_amp(ctx))          # 理想振幅原始越小越好 -> 取负后越大越好
    b = -O.cs_zscore(O.ts_std(ctx.ret1, 60))    # 60日低波动
    return (0.5 * a + 0.5 * b).astype(np.float32)


@register("amp_div_lowvol", 1, "复合：理想振幅(低为佳)+股息率+低波动 三类等权（攻守兼顾）", "复合")
def f_amp_div(ctx):
    a = -O.cs_zscore(f_ideal_amp(ctx))
    b = O.cs_zscore(ctx.get("valuation", "dividend_rate"))
    c = -O.cs_zscore(O.ts_std(ctx.ret1, 60))
    return ((a + b + c) / 3.0).astype(np.float32)


# =====================================================================
# 统一调用入口
# =====================================================================
def compute_factor(ctx, name, params=None, direction_override=None, mask_elig=True):
    if name not in FACTORY:
        raise KeyError(f"未注册因子 '{name}'，可用因子: {', '.join(sorted(FACTORY))}")
    spec = FACTORY[name]
    kw = dict(spec["params_default"])
    if params:
        kw.update(params)
    raw = np.asarray(spec["fn"](ctx, **kw), dtype=np.float32)
    d = spec["direction"] if direction_override is None else int(direction_override)
    raw = raw * d
    if mask_elig:
        raw = np.where(ctx.elig, raw, np.nan)
    return raw


# 扩展因子模块（导入即注册到 FACTORY）
from . import minute_factors as _minute_factors  # noqa: E402,F401
try:
    from . import fin_factors as _fin_factors  # noqa: F401
except ImportError:
    pass
