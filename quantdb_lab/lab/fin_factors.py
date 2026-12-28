# -*- coding: utf-8 -*-
"""基本面财务因子库（PIT 公告日对齐，全部先在季度序列精算再映射到交易日）。

口径备忘（已用贵州茅台/平安银行真实数据逐季核对）：
- income：revenue / net_profit_excl_min_int_inc / deducted_net_profit / oper_profit 均为【单季度】值（元）。
- cashflow：net_cash_flows_oper_act / cash_pay_acq_const_fiolta 为【YTD累计】值（元），先差分还原单季再求 TTM。
- balance：时点存量科目（元），不做差分；平均资产 = (期末 + 4季前期末)/2。
- pershare_index：gross_margin / operating_profit_margin 为【YTD累计百分比】（91.31 = 91.31%）；
  单季毛利率用累计毛利 GP_cum = gm_ytd/100 × 累计营收 差分还原。
- holder_num：季末股东户数，按各期 m_anntime 对齐。
"""
import numpy as np

from . import ops as O
from .factors import register, compute_factor
from .fin_data import get_fin_daily


def _lag(x, k):
    out = np.full_like(x, np.nan)
    if k < x.shape[0]:
        out[k:] = x[:-k]
    return out


def _eff_inc(fp):
    return fp.eff["income"]


def _eff_bal(fp):
    return fp.eff["balance"]


def _eff_cf(fp):
    return fp.eff["cashflow"]


# ---------------- 季度级中间指标构建器（返回 val_q, eff_q 或日级再加工） ----------------

def _q_np_ttm(fp):
    inc = fp.eff["income"]
    return fp.ttm(fp.raw["income.net_profit_excl_min_int_inc"]), inc


def _q_ocf_ttm(fp):
    ocf_q = fp.ytd_to_q(fp.raw["cashflow.net_cash_flows_oper_act"])
    return fp.ttm(ocf_q), _eff_cf(fp)


def _q_rev_ttm(fp):
    return fp.ttm(fp.raw["income.revenue"]), _eff_inc(fp)


def _q_avg_assets(fp):
    a = fp.raw["balance.tot_assets"]
    return 0.5 * (a + _lag(a, 4)), _eff_bal(fp)


# ---------------- C 业绩超预期与单季成长 ----------------

@register("np_q_yoy", 1, "单季度归母净利同比增速(%)：income单季净利对4季前同季，基数取绝对值并截尾[-5,10]", "业绩超预期")
def f_np_q_yoy(ctx):
    def build(fp):
        x = fp.raw["income.net_profit_excl_min_int_inc"]
        b = _lag(x, 4)
        g = np.where(np.isfinite(b) & (np.abs(b) > 0), (x - b) / np.abs(b), np.nan)
        return np.clip(g, -5.0, 10.0), _eff_inc(fp)
    return get_fin_daily(ctx, "np_q_yoy", lambda fp: fp.to_daily(*build(fp)))


@register("ded_np_q_yoy", 1, "单季度扣非净利同比增速(倍率差)：扣非净利不受非经常损益粉饰，截尾[-5,10]", "业绩超预期")
def f_ded_np_q_yoy(ctx):
    def build(fp):
        x = fp.raw["income.deducted_net_profit"]
        b = _lag(x, 4)
        g = np.where(np.isfinite(b) & (np.abs(b) > 0), (x - b) / np.abs(b), np.nan)
        return np.clip(g, -5.0, 10.0), _eff_inc(fp)
    return get_fin_daily(ctx, "ded_np_q_yoy", lambda fp: fp.to_daily(*build(fp)))


@register("rev_q_yoy", 1, "单季度营业收入同比增速：income单季营收/4季前-1（基期>0，截尾[-2,5]）", "业绩超预期")
def f_rev_q_yoy(ctx):
    def build(fp):
        x = fp.raw["income.revenue"]
        b = _lag(x, 4)
        g = np.where(np.isfinite(b) & (b > 0), x / b - 1.0, np.nan)
        return np.clip(g, -2.0, 5.0), _eff_inc(fp)
    return get_fin_daily(ctx, "rev_q_yoy", lambda fp: fp.to_daily(*build(fp)))


@register("sue_np_4", 1, "标准化未预期盈余SUE4：最新单季净利增速偏离过去4季增速均值/标准差（不含当季）", "业绩超预期")
def f_sue_np_4(ctx):
    def build(fp):
        x = fp.raw["income.net_profit_excl_min_int_inc"]
        b = _lag(x, 4)
        g = np.clip(np.where(np.isfinite(b) & (np.abs(b) > 0), (x - b) / np.abs(b), np.nan), -5.0, 10.0)
        mu, sd, cnt = fp.roll_stats(g, 4, 3)
        sue = np.where(cnt >= 3, (g - mu) / np.maximum(sd, 0.05), np.nan)
        return sue, _eff_inc(fp)
    return get_fin_daily(ctx, "sue_np_4", lambda fp: fp.to_daily(*build(fp)))


@register("sue_np_8", 1, "标准化未预期盈余SUE8：最新单季净利增速偏离过去8季增速均值/标准差（min_cnt=4）", "业绩超预期")
def f_sue_np_8(ctx):
    def build(fp):
        x = fp.raw["income.net_profit_excl_min_int_inc"]
        b = _lag(x, 4)
        g = np.clip(np.where(np.isfinite(b) & (np.abs(b) > 0), (x - b) / np.abs(b), np.nan), -5.0, 10.0)
        mu, sd, cnt = fp.roll_stats(g, 8, 4)
        sue = np.where(cnt >= 4, (g - mu) / np.maximum(sd, 0.05), np.nan)
        return sue, _eff_inc(fp)
    return get_fin_daily(ctx, "sue_np_8", lambda fp: fp.to_daily(*build(fp)))


@register("sur_rev_4", 1, "营收超预期SUR4：单季营收同比增速偏离过去4季均值/标准差", "业绩超预期")
def f_sur_rev_4(ctx):
    def build(fp):
        x = fp.raw["income.revenue"]
        b = _lag(x, 4)
        g = np.clip(np.where(np.isfinite(b) & (b > 0), x / b - 1.0, np.nan), -2.0, 5.0)
        mu, sd, cnt = fp.roll_stats(g, 4, 3)
        sur = np.where(cnt >= 3, (g - mu) / np.maximum(sd, 0.03), np.nan)
        return sur, _eff_inc(fp)
    return get_fin_daily(ctx, "sur_rev_4", lambda fp: fp.to_daily(*build(fp)))


@register("sue_pead_combo", 1, "复合：单季净利同比+单季营收同比+SUE4 标准化等权（财报边际超预期综合）", "业绩超预期")
def f_sue_pead_combo(ctx):
    a = O.cs_zscore(compute_factor(ctx, "np_q_yoy", mask_elig=False))
    b = O.cs_zscore(compute_factor(ctx, "rev_q_yoy", mask_elig=False))
    c = O.cs_zscore(compute_factor(ctx, "sue_np_4", mask_elig=False))
    return ((a + b + c) / 3.0).astype(np.float32)


# ---------------- B 盈利质量与现金流 ----------------

@register("apr_ttm", -1, "应计利润占比APR(Sloan应计异象)：(净利TTM-经营现金流TTM)/平均总资产，越高利润水分越大", "盈利质量现金流")
def f_apr_ttm(ctx):
    def build(fp):
        np_t = fp.ttm(fp.raw["income.net_profit_excl_min_int_inc"])
        ocf_t = fp.ttm(fp.ytd_to_q(fp.raw["cashflow.net_cash_flows_oper_act"]))
        aa, eff_a = _q_avg_assets(fp)
        val = np.where(aa > 0, (np_t - ocf_t) / aa, np.nan)
        eff = fp.combine_eff([_eff_inc(fp), _eff_cf(fp), eff_a])
        return val, eff
    return get_fin_daily(ctx, "apr_ttm", lambda fp: fp.to_daily(*build(fp)))


@register("ocf_assets_ttm", 1, "现金流资产收益率：经营现金流净额TTM / 平均总资产（现金创造能力，适用全行业）", "盈利质量现金流")
def f_ocf_assets(ctx):
    def build(fp):
        ocf_t = fp.ttm(fp.ytd_to_q(fp.raw["cashflow.net_cash_flows_oper_act"]))
        aa, eff_a = _q_avg_assets(fp)
        val = np.where(aa > 0, ocf_t / aa, np.nan)
        return val, fp.combine_eff([_eff_cf(fp), eff_a])
    return get_fin_daily(ctx, "ocf_assets_ttm", lambda fp: fp.to_daily(*build(fp)))


@register("fcf_yield", 1, "自由现金流收益率FCF Yield：FCF(TTM经营现金流-资本开支) / 当日总市值", "盈利质量现金流")
def f_fcf_yield(ctx):
    def build_daily(fp):
        ocf_t = fp.ttm(fp.ytd_to_q(fp.raw["cashflow.net_cash_flows_oper_act"]))
        cap_t = fp.ttm(fp.ytd_to_q(fp.raw["cashflow.cash_pay_acq_const_fiolta"]))
        fcf_daily = fp.to_daily(ocf_t - cap_t, _eff_cf(fp))
        mv = ctx.get("valuation", "total_mv")
        return np.where(mv > 0, fcf_daily / mv, np.nan).astype(np.float32)
    return get_fin_daily(ctx, "fcf_yield_d", build_daily)


@register("ocf_rev_ttm", 1, "营收现金含量：经营现金流净额TTM / 营业收入TTM", "盈利质量现金流")
def f_ocf_rev(ctx):
    def build(fp):
        ocf_t = fp.ttm(fp.ytd_to_q(fp.raw["cashflow.net_cash_flows_oper_act"]))
        rev_t = fp.ttm(fp.raw["income.revenue"])
        val = np.where(rev_t > 0, ocf_t / rev_t, np.nan)
        return val, fp.combine_eff([_eff_cf(fp), _eff_inc(fp)])
    return get_fin_daily(ctx, "ocf_rev_ttm", lambda fp: fp.to_daily(*build(fp)))


@register("ocf_liab_ttm", 1, "现金流负债保障：经营现金流净额TTM / 期末总负债", "盈利质量现金流")
def f_ocf_liab(ctx):
    def build(fp):
        ocf_t = fp.ttm(fp.ytd_to_q(fp.raw["cashflow.net_cash_flows_oper_act"]))
        liab = fp.raw["balance.tot_liab"]
        val = np.where(liab > 0, ocf_t / liab, np.nan)
        return val, fp.combine_eff([_eff_cf(fp), _eff_bal(fp)])
    return get_fin_daily(ctx, "ocf_liab_ttm", lambda fp: fp.to_daily(*build(fp)))


def _gm_quarterly(fp):
    """从 YTD 毛利率(%) 与单季营收精确还原单季毛利与 TTM 毛利率(%)。"""
    rev = fp.raw["income.revenue"]  # 单季营收
    gm_ytd = fp.raw["pershare_index.gross_margin"] / 100.0
    Q = fp.Q
    rev_cum = np.full_like(rev, np.nan)
    for q in range(Q):
        qi = q % 4
        seg = rev[q - qi: q + 1]
        rev_cum[q] = np.where(np.isfinite(seg).all(axis=0), seg.sum(axis=0), np.nan)
    gp_cum = gm_ytd * rev_cum
    gp_q = fp.ytd_to_q(gp_cum)
    gm_q = np.where(rev > 0, gp_q / rev * 100.0, np.nan)
    gp_ttm = fp.ttm(gp_q)
    rev_ttm = fp.ttm(rev)
    gm_ttm = np.where(rev_ttm > 0, gp_ttm / rev_ttm * 100.0, np.nan)
    eff = fp.combine_eff([_eff_inc(fp), fp.eff["pershare_index"]])
    return gm_q, gm_ttm, eff


@register("gpmd_q", 1, "单季度毛利率同比变动(百分点)：由累计毛利差分精确还原单季毛利率，减去年同期（招商GPMD）", "盈利质量现金流")
def f_gpmd_q(ctx):
    def build(fp):
        gm_q, _, eff = _gm_quarterly(fp)
        chg = gm_q - _lag(gm_q, 4)
        return np.clip(chg, -30.0, 30.0), eff
    return get_fin_daily(ctx, "gpmd_q", lambda fp: fp.to_daily(*build(fp)))


@register("gm_ttm_chg", 1, "TTM毛利率同比变动(百分点)：毛利率TTM - 4季前毛利率TTM（比单季平滑抗噪）", "盈利质量现金流")
def f_gm_ttm_chg(ctx):
    def build(fp):
        _, gm_ttm, eff = _gm_quarterly(fp)
        chg = gm_ttm - _lag(gm_ttm, 4)
        return np.clip(chg, -30.0, 30.0), eff
    return get_fin_daily(ctx, "gm_ttm_chg", lambda fp: fp.to_daily(*build(fp)))


@register("opm_ytd_chg", 1, "营业利润率同比变动(百分点)：pershare营业利润率(YTD)同比差", "盈利质量现金流")
def f_opm_chg(ctx):
    def build(fp):
        opm = fp.raw["pershare_index.operating_profit_margin"]
        chg = opm - _lag(opm, 4)
        return np.clip(chg, -40.0, 40.0), fp.eff["pershare_index"]
    return get_fin_daily(ctx, "opm_ytd_chg", lambda fp: fp.to_daily(*build(fp)))


@register("at_ttm_chg", 1, "总资产周转率同比变动：营收TTM/平均总资产 的同比差（经营效率边际改善）", "盈利质量现金流")
def f_at_chg(ctx):
    def build(fp):
        rev_t = fp.ttm(fp.raw["income.revenue"])
        aa, eff_a = _q_avg_assets(fp)
        at = np.where(aa > 0, rev_t / aa, np.nan)
        chg = at - _lag(at, 4)
        return chg, fp.combine_eff([_eff_inc(fp), eff_a])
    return get_fin_daily(ctx, "at_ttm_chg", lambda fp: fp.to_daily(*build(fp)))


@register("asset_growth", -1, "总资产同比增长率(反向，Cooper投资异象)：tot_assets/4季前-1，扩张过快稀释回报", "盈利质量现金流")
def f_asset_growth(ctx):
    def build(fp):
        a = fp.raw["balance.tot_assets"]
        b = _lag(a, 4)
        g = np.where(b > 0, a / b - 1.0, np.nan)
        return np.clip(g, -1.0, 5.0), _eff_bal(fp)
    return get_fin_daily(ctx, "asset_growth", lambda fp: fp.to_daily(*build(fp)))


@register("rd_intensity", 1, "研发费用率：研发费用TTM / 营业收入TTM（部分行业为0，靠行业中性化比较同业）", "盈利质量现金流")
def f_rd_intensity(ctx):
    def build(fp):
        rd_t = fp.ttm(fp.raw["income.research_expenses"])
        rev_t = fp.ttm(fp.raw["income.revenue"])
        val = np.where(rev_t > 0, rd_t / rev_t, np.nan)
        return val, _eff_inc(fp)
    return get_fin_daily(ctx, "rd_intensity", lambda fp: fp.to_daily(*build(fp)))


@register("quality_cash_combo", 1, "复合：现金流资产收益率+低应计利润+FCF收益率+毛利率TTM改善 等权（财报质量多维度）", "盈利质量现金流")
def f_quality_cash_combo(ctx):
    a = O.cs_zscore(compute_factor(ctx, "ocf_assets_ttm", mask_elig=False))
    b = O.cs_zscore(compute_factor(ctx, "apr_ttm", mask_elig=False))
    c = O.cs_zscore(compute_factor(ctx, "fcf_yield", mask_elig=False))
    d = O.cs_zscore(compute_factor(ctx, "gm_ttm_chg", mask_elig=False))
    return ((a + b + c + d) / 4.0).astype(np.float32)


# ---------------- D 股东户数与筹码集中 ----------------

@register("holder_chg1", 1, "股东户数季度变动(户数减少看多)：(上期户数/本期户数 - 1)，按公告日对齐", "股东筹码")
def f_holder_chg1(ctx):
    def build(fp):
        h = fp.raw["holder_num.holder_num"]
        p = _lag(h, 1)
        chg = np.where((h > 0) & (p > 0), p / h - 1.0, np.nan)
        return np.clip(chg, -0.5, 0.5), fp.eff["holder_num"]
    return get_fin_daily(ctx, "holder_chg1", lambda fp: fp.to_daily(*build(fp)))


@register("holder_chg2", 1, "股东户数半年变动(反向集中度)：(两季度前户数/本期户数 - 1)，筹码持续集中看多", "股东筹码")
def f_holder_chg2(ctx):
    def build(fp):
        h = fp.raw["holder_num.holder_num"]
        p = _lag(h, 2)
        chg = np.where((h > 0) & (p > 0), p / h - 1.0, np.nan)
        return np.clip(chg, -0.6, 0.6), fp.eff["holder_num"]
    return get_fin_daily(ctx, "holder_chg2", lambda fp: fp.to_daily(*build(fp)))


# ---------------- 正式注册的财务/跨风格复合因子 ----------------

@register("cash_flow_trio", 1, "复合：营收现金含量OCF/Rev + 低应计APR + FCF自由现金流收益率 三类等权", "复合")
def f_cash_flow_trio(ctx):
    a = O.cs_zscore(compute_factor(ctx, "ocf_rev_ttm", mask_elig=False))
    b = O.cs_zscore(compute_factor(ctx, "apr_ttm", mask_elig=False))
    c = O.cs_zscore(compute_factor(ctx, "fcf_yield", mask_elig=False))
    return ((a + b + c) / 3.0).astype(np.float32)


@register("div_amp_cash", 1, "复合：红利振幅低波(amp_div_lowvol) 与 现金流三剑客 各50%权重融合", "复合")
def f_div_amp_cash(ctx):
    a = O.cs_zscore(compute_factor(ctx, "amp_div_lowvol", mask_elig=False))
    b = O.cs_zscore(compute_factor(ctx, "cash_flow_trio", mask_elig=False))
    return (0.5 * a + 0.5 * b).astype(np.float32)


@register("amp_cash_holder", 1, "复合：红利振幅低波(amp_div_lowvol) + 营收现金含量(ocf_rev_ttm) + 股东户数减少(holder_chg1) 等权", "复合")
def f_amp_cash_holder(ctx):
    a = O.cs_zscore(compute_factor(ctx, "amp_div_lowvol", mask_elig=False))
    b = O.cs_zscore(compute_factor(ctx, "ocf_rev_ttm", mask_elig=False))
    c = O.cs_zscore(compute_factor(ctx, "holder_chg1", mask_elig=False))
    return ((a + b + c) / 3.0).astype(np.float32)
