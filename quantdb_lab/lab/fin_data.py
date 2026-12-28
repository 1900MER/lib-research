# -*- coding: utf-8 -*-
"""PIT（Point-in-Time）财务数据层：季度规则网格 -> 按公告日展开到交易日网格。

防未来函数铁律：
1. 可见时间只看 m_anntime（实际公告日），绝不用报告期 m_timetag 充当可见日。
2. 某交易日可用的某季度数据，必须在「第一个 >= m_anntime 的交易日」收盘后才生效（次日开盘成交）。
3. 跨表指标（如 OCF/总资产、FCF/营收）的公告日取所有成分表公告日的最大值 max(eff_A, eff_B)。
4. 同一报告期多条记录（仅 holder_num 极少数存在）保留公告日晚者；某季度值算不出则为 NaN，不回填旧值。

季度网格：从全市场最早报告季度（2016Q1）到最晚（2026Q3）共 43 个规则季度。
所有 TTM / 同比 / 均值标准差都先在季度序列上用严格季度滞后计算，再映射到日频，避免用「60个交易日」近似一季的误差。
"""
import os

import duckdb
import numpy as np
import pandas as pd

FIN_SPECS = {
    "income": ["revenue", "revenue_q", "oper_profit", "net_profit_excl_min_int_inc", "deducted_net_profit", "research_expenses"],
    "balance": ["tot_assets", "tot_liab", "tot_shrhldr_eqy_excl_min_int", "cash_equivalents", "inventories",
                "account_receivable", "bill_receivable", "bills_and_accounts_receivable", "shortterm_loan", "accounts_payable", "fix_assets"],
    "cashflow": ["net_cash_flows_oper_act", "cash_pay_acq_const_fiolta", "goods_sale_and_service_render_cash"],
    "pershare_index": ["gross_margin", "operating_profit_margin", "total_asset_turnover", "net_roe", "s_fa_weighted_roe"],
    "holder_num": ["holder_num"],
}


def _parse_yyyymmdd(s):
    s = pd.Series(s).astype(str).str.replace(r"\D", "", regex=True).str.slice(0, 8)
    return pd.to_datetime(s, format="%Y%m%d", errors="coerce")


class FinPack:
    def __init__(self, store):
        self.store = store
        self.dates = store.dates
        self.symbols = list(store.symbols)
        self.T, self.N = len(self.dates), len(self.symbols)
        self.sym_to_j = {s: j for j, s in enumerate(self.symbols)}

        # 读取五张表原始行
        con = duckdb.connect()
        syms_df = pd.DataFrame({"symbol": self.symbols})
        con.register("_fin_syms", syms_df)
        raw_rows = {}
        all_min_q, all_max_q = None, None
        for ds, cols in FIN_SPECS.items():
            pattern = os.path.join(store.data_dir, f"3_financial_data/{ds}/*.parquet")
            avail = [r[0] for r in con.execute(
                f"DESCRIBE SELECT * FROM read_parquet('{pattern}', union_by_name=true)").fetchall()]
            use_cols = [c for c in cols if c in avail]
            sel = ", ".join(f'"{c}"' for c in use_cols)
            q = f"""
                SELECT Symbol, m_timetag, m_anntime, {sel}
                FROM read_parquet('{pattern}', union_by_name=true)
                WHERE Symbol IN (SELECT symbol FROM _fin_syms)
            """
            df = con.execute(q).fetchdf()
            df["symbol"] = df["Symbol"].astype(str).str.upper()
            df["period"] = _parse_yyyymmdd(df["m_timetag"])
            df["ann"] = _parse_yyyymmdd(df["m_anntime"])
            df = df.dropna(subset=["period", "ann"])
            # 公告日必须在回测交易日范围内（晚于最后交易日的视为尚未公告）
            eff = np.searchsorted(self.dates.values, df["ann"].values, side="left")
            df["eff_t"] = eff
            df = df[df["eff_t"] < self.T].copy()
            # 映射到规则季度 Period
            pq = pd.PeriodIndex(df["period"], freq="Q-DEC")
            df["pq"] = pq
            if all_min_q is None:
                all_min_q, all_max_q = pq.min(), pq.max()
            else:
                all_min_q = min(all_min_q, pq.min())
                all_max_q = max(all_max_q, pq.max())
            # 去重：同 symbol 同季度保留公告最晚者（同公告日保留后出现的）
            df = df.sort_values(["symbol", "pq", "ann"]).drop_duplicates(["symbol", "pq"], keep="last")
            df["j"] = df["symbol"].map(self.sym_to_j)
            df = df.dropna(subset=["j"])
            df["j"] = df["j"].astype(int)
            for c in use_cols:
                df[c] = pd.to_numeric(df[c], errors="coerce")
            raw_rows[ds] = (df, use_cols)

        con.unregister("_fin_syms")
        con.close()

        self.q_index = pd.period_range(all_min_q, all_max_q, freq="Q-DEC")
        self.Q = len(self.q_index)
        q_pos = {p: i for i, p in enumerate(self.q_index)}

        self.eff = {}      # dataset -> (Q, N) 该季度报告可见的交易日行索引（NaN 表示未公告）
        self.raw = {}      # "ds.field" -> (Q, N)
        for ds, (df, use_cols) in raw_rows.items():
            eq = np.full((self.Q, self.N), np.nan, dtype=np.float64)
            qq = df["pq"].map(q_pos).values.astype(int)
            jj = df["j"].values.astype(int)
            eq[qq, jj] = df["eff_t"].values
            self.eff[ds] = eq
            for c in use_cols:
                arr = np.full((self.Q, self.N), np.nan, dtype=np.float64)
                arr[qq, jj] = df[c].values
                self.raw[f"{ds}.{c}"] = arr

    # ---------------- 季度序列算子（沿 43 季严格滞后，NaN 自然传播） ----------------
    @staticmethod
    def lag(x, k):
        out = np.full_like(x, np.nan)
        if k < x.shape[0]:
            out[k:] = x[:-k]
        return out

    def ttm(self, x_q):
        """严格四季求和（缺任何一季即为 NaN）。"""
        return x_q + self.lag(x_q, 1) + self.lag(x_q, 2) + self.lag(x_q, 3)

    def ytd_to_q(self, x_ytd):
        """把年初至今累计值差分成单季度值（Q1 直接取，Q2-Q4 减去上季累计）。"""
        out = np.full_like(x_ytd, np.nan)
        for q in range(self.Q):
            qi = q % 4
            if qi == 0:
                out[q] = x_ytd[q]
            else:
                out[q] = x_ytd[q] - x_ytd[q - 1]
        return out

    @staticmethod
    def roll_stats(x, w, min_cnt):
        """过去 w 个季度（不含当期）的均值与样本标准差 -> mean(q), std(q), cnt(q)。"""
        Q, N = x.shape
        m = np.full((Q, N), np.nan)
        s = np.full((Q, N), np.nan)
        cnt = np.zeros((Q, N), dtype=int)
        for q in range(Q):
            lo = max(0, q - w)
            seg = x[lo:q]  # 不含 q 本身，避免当期超预期污染预期基准
            v = np.isfinite(seg)
            c = v.sum(axis=0)
            xf = np.where(v, seg, 0.0)
            mu = xf.sum(axis=0) / np.maximum(c, 1)
            var = (np.where(v, (seg - mu[None, :]) ** 2, 0.0)).sum(axis=0) / np.maximum(c - 1, 1)
            m[q] = np.where(c >= min_cnt, mu, np.nan)
            s[q] = np.where(c >= min_cnt, np.sqrt(var), np.nan)
            cnt[q] = c
        return m, s, cnt

    # ---------------- 映射到日频网格 ----------------
    def combine_eff(self, eff_list):
        """多表合并指标的公告日 = 各表公告日的最大值（全部已披露才可见）。"""
        st = np.stack([np.asarray(e, dtype=np.float64) for e in eff_list], axis=0)
        ok = np.isfinite(st)
        cnt = ok.sum(axis=0)
        mx = np.where(ok, st, -np.inf).max(axis=0)
        return np.where((cnt == len(eff_list)) & np.isfinite(mx), mx, np.nan)

    def to_daily(self, val_q, eff_q):
        """val_q: (Q,N) 季度指标；eff_q: (Q,N) 该指标对应该季度的公告可见日。
        规则：交易日 t 取「最新一个 eff_q <= t 的季度 q」对应的 val_q[q]（若 val_q[q] 为 NaN 则输出 NaN）。"""
        T, N = self.T, self.N
        M = np.zeros((T, N), dtype=np.int16)
        cols = np.arange(N)
        for q in range(self.Q):
            e = eff_q[q]
            ok = np.isfinite(e)
            rows = e[ok].astype(np.int64)
            jj = cols[ok]
            v = (rows >= 0) & (rows < T)
            M[rows[v], jj[v]] = q + 1
        M = np.maximum.accumulate(M, axis=0)
        qi = np.clip(M - 1, 0, self.Q - 1)
        taken = np.take_along_axis(np.asarray(val_q, dtype=np.float64), qi, axis=0)
        out = np.where(M > 0, taken, np.nan)
        return out.astype(np.float32)


def get_fin_pack(store):
    if not hasattr(store, "_fin_pack") or store._fin_pack is None:
        store._fin_pack = FinPack(store)
    return store._fin_pack


def get_fin_daily(ctx, key, builder):
    """在 ctx._derived 上缓存「季度指标 -> 日频矩阵」结果，避免多因子重复展开。"""
    ck = f"fin_daily_{key}"
    if ck not in ctx._derived:
        with np.errstate(invalid="ignore", divide="ignore"):
            ctx._derived[ck] = builder(get_fin_pack(ctx.store))
    return ctx._derived[ck]
