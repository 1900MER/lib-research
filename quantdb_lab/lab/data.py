# -*- coding: utf-8 -*-
"""数据层：DuckDB 读取本地 QuantDB Parquet -> 统一 (日期 T × 股票 N) float32 矩阵面板。

内存与速度设计：
- 只加载所需列、只保留股票池内代码，矩阵一律 float32（约 18MB/张 @ 中证800并集）。
- LRU 缓存最近用到的原始字段矩阵，滚动/截面计算产生的临时矩阵不长期驻留。
"""
import glob
import os
from collections import OrderedDict

import duckdb
import numpy as np
import pandas as pd

A_PREFIXES = ("600", "601", "603", "605", "688", "000", "001", "002", "003", "300", "301")

# 数据集 -> (相对路径 glob 模式, category 根下路径)
DATASET_GLOBS = {
    "daily_backward": "1_kline_data/daily_backward/*/*.parquet",
    "daily_forward": "1_kline_data/daily_forward/*/*.parquet",
    "daily_unadjusted": "1_kline_data/daily_unadjusted/*/*.parquet",
    "valuation": "5_technical_derived/valuation/*/*.parquet",
    "tech": "5_technical_derived/technical_indicators/*/*.parquet",
    "sentiment": "5_technical_derived/market_sentiment/*/*.parquet",
    "margin": "2_base_sector/margin_trading/*/*.parquet",
}


class DataStore:
    def __init__(self, data_dir, universe="csi800", cache_size=48):
        self.data_dir = data_dir
        self.universe_name = universe
        self.cache_size = cache_size
        self._cache = OrderedDict()
        self._con = duckdb.connect()

    # ------------------------------------------------------------------
    def _read_matrix(self, pattern, field, dates, symbols):
        pattern_full = os.path.join(self.data_dir, pattern)
        files = glob.glob(pattern_full)
        if not files:
            raise FileNotFoundError(pattern_full)
        s_df = pd.DataFrame({"symbol": symbols})
        self._con.register("_sym_filter", s_df)
        q = f"""
            SELECT CAST(time AS TIMESTAMP) AS time, symbol, CAST({field} AS DOUBLE) AS v
            FROM read_parquet('{pattern_full}', union_by_name=true)
            INNER JOIN _sym_filter USING (symbol)
            WHERE time >= DATE '{dates[0].strftime('%Y-%m-%d')}'
              AND time <= DATE '{dates[-1].strftime('%Y-%m-%d')}'
        """
        df = self._con.execute(q).fetchdf()
        self._con.unregister("_sym_filter")
        df["time"] = pd.to_datetime(df["time"]).dt.normalize()
        df["symbol"] = df["symbol"].str.upper()
        df = df.drop_duplicates(["time", "symbol"], keep="last")
        pv = df.pivot(index="time", columns="symbol", values="v")
        pv = pv.reindex(index=dates, columns=symbols).astype(np.float32)
        return pv

    # ------------------------------------------------------------------
    def init_universe(self):
        con = self._con
        base = self.data_dir
        # 交易日与基准指数以沪深300日历为准
        idx_df = con.execute(
            f"SELECT CAST(time AS TIMESTAMP) AS time, symbol, close FROM "
            f"read_parquet('{base}/1_kline_data/index_daily/*.parquet') "
            f"WHERE symbol IN ('000300.SH','000905.SH','000852.SH')"
        ).fetchdf()
        idx_df["time"] = pd.to_datetime(idx_df["time"]).dt.normalize()
        bench = idx_df.pivot(index="time", columns="symbol", values="close").sort_index()
        dates = bench.index

        info_path = os.path.join(base, "2_base_sector/instrument_detail/instrument_list.parquet")
        info = pd.read_parquet(info_path, columns=["Symbol", "Name", "sw_l1_code", "sw_l1_name", "J_start"])
        info["Symbol"] = info["Symbol"].str.upper()
        name_map = dict(zip(info["Symbol"], info["Name"]))
        ind_map = dict(zip(info["Symbol"], info["sw_l1_name"].fillna("未知")))

        uni_map = {"csi800": "000906", "csi300": "000300", "csi500": "000905", "csi1000": "000852"}
        if self.universe_name in uni_map:
            code = uni_map[self.universe_name]
            w = pd.read_parquet(os.path.join(base, "2_base_sector/index_weight_history", f"{code}.parquet"),
                                columns=["IndexCode", "Enddt", "Symbol", "Weight"])
            w = w[w["IndexCode"] == code].copy()
            w["date"] = pd.to_datetime(w["Enddt"].astype(str), format="%Y%m%d")
            w["Symbol"] = w["Symbol"].str.upper()
            mem = w.pivot(index="date", columns="Symbol", values="Weight") > 0
            mem = mem.reindex(index=dates).ffill(limit=5).fillna(False)
            symbols = sorted([s for s in mem.columns if s.startswith(A_PREFIXES)])
            mem = mem[symbols]
        elif self.universe_name == "all_a":
            symbols = sorted([s for s in info["Symbol"].unique() if s.startswith(A_PREFIXES)])
            mem = pd.DataFrame(True, index=dates, columns=symbols)
        else:
            raise ValueError(f"不支持的 universe: {self.universe_name} (可选 csi800/csi300/csi500/csi1000/all_a)")

        # 上市满 250 个自然日近似过滤：用首个非空行情日向后推 250 个交易日
        self.dates = dates
        self.symbols = symbols
        self.bench = bench
        self.mem = mem.values.astype(bool)
        self.name_map = name_map
        inds = pd.Series([ind_map.get(s, "未知") for s in symbols])
        self.ind_names = inds.values
        codes, uniques = pd.factorize(inds)
        self.ind_codes = codes.astype(np.int32)
        self.ind_unique = list(uniques)

        # 预加载核心行情矩阵（全区间）
        bo = self.get("daily_backward", "open")
        bc = self.get("daily_backward", "close")
        uc = self.get("daily_unadjusted", "close")
        vol = self.get("daily_unadjusted", "volume")
        amt = self.get("daily_unadjusted", "amount")
        mv = self.get("valuation", "total_mv")

        # 上市满一年过滤：直接用真实上市日期 J_start 计算自然日数，避免数据起点(2016-01-04)截断误判老股为新股
        start_map = dict(zip(info["Symbol"], info["J_start"]))
        start_str = pd.Series([str(start_map.get(s, "")).split(".")[0].zfill(8) for s in symbols])
        list_dt = pd.to_datetime(start_str, format="%Y%m%d", errors="coerce").fillna(pd.Timestamp("1990-01-01"))
        age_ok = dates.values[:, None] >= (list_dt.values + pd.Timedelta(days=365))[None, :]
        age = np.where(age_ok, 365, 0)  # 供 _build_elig 的 age>=250 判断（自然日 365 >= 250 等价）

        self.elig_base = self._build_elig(self.mem, uc, vol, amt, bc, age, symbols)
        self.lnmv = np.log(np.where(mv > 0, mv, np.nan)).astype(np.float32)

        # 交易可行性（开盘成交）
        T, N = bc.shape
        open_gap = bo / np.vstack([np.full((1, N), np.nan, np.float32), bc[:-1]]) - 1.0
        lim_row = np.array([0.20 if s.startswith(("688", "300", "301")) else 0.10 for s in symbols], np.float32)
        lim_mat = np.repeat(lim_row[None, :], T, axis=0)
        chi = np.array([s.startswith(("300", "301")) for s in symbols])
        after = dates >= pd.Timestamp("2020-08-24")
        lim_mat[np.ix_(~after, chi)] = 0.10

        can_base = np.isfinite(bo) & (bo > 0) & np.isfinite(vol) & (vol > 0)
        self.can_buy = can_base & (open_gap < lim_mat - 0.003)
        self.can_sell = can_base & (open_gap > -lim_mat + 0.003)
        self.adj_open = bo
        self.adj_close = bc
        from .factors import FactorContext
        self._ctx = FactorContext(self)

    def _build_elig(self, mem, raw_close, volume, amount, adj_close, age, symbols,
                    min_price=3.0, min_amt=5000.0):
        # amount 单位为万元（实测 000001 成交量 8009 万股 × 12.06 元 ≈ 9.66 亿元 = 96821 万元）
        # 故 min_amt=5000 对应近 20 日日均成交额 >= 5000 万元
        amt_roll = pd.DataFrame(amount).rolling(20, min_periods=10).mean().values
        ret1_signed = pd.DataFrame(adj_close).pct_change(fill_method=None).values
        # 主板 ST 的 5% 涨跌停特征：60 日内 >=2 次 +4.8%~+5.2% 涨停 且 60 日内从未出现 >5.5% 单日涨幅
        near_5pct = ((ret1_signed >= 0.048) & (ret1_signed <= 0.052)).astype(np.float32)
        cnt_5 = pd.DataFrame(near_5pct).rolling(60, min_periods=20).sum().values
        max_pos_60 = pd.DataFrame(ret1_signed).rolling(60, min_periods=20).max().values
        st_like = (cnt_5 >= 2) & (max_pos_60 <= 0.055)
        # 叠加名称 ST/*ST 辅助（当前名称含 ST 且 60 日内涨幅未突破 5.5%）
        cur_st = np.array([("ST" in str(self.name_map.get(s, "")).upper()) for s in symbols])[None, :]
        is_st = st_like | (cur_st & (max_pos_60 <= 0.055))
        return (mem & (age >= 250) & np.isfinite(raw_close) & (raw_close >= min_price)
                & (amt_roll >= min_amt) & np.isfinite(volume) & (volume > 0) & (~is_st)).astype(bool)

    # ------------------------------------------------------------------
    def get(self, dataset, field):
        key = (dataset, field)
        if key in self._cache:
            self._cache.move_to_end(key)
            return self._cache[key]
        pattern = DATASET_GLOBS[dataset]
        arr = self._read_matrix(pattern, field, self.dates, self.symbols).values.astype(np.float32)
        self._cache[key] = arr
        while len(self._cache) > self.cache_size:
            self._cache.popitem(last=False)
        return arr

    def fwd_open_return(self, horizon):
        """信号日 t 收盘出信号 -> t+1 开盘买入 -> t+1+horizon 开盘卖出的区间收益。"""
        bo = self.adj_open
        T = bo.shape[0]
        out = np.full(bo.shape, np.nan, np.float32)
        buy = bo[1:]                     # 对应 t = 0..T-2 的 t+1 开盘
        sell = bo[1 + horizon:]          # 对应 t = 0..T-horizon-2 的 t+1+horizon 开盘
        n = min(sell.shape[0], buy.shape[0])
        out[:n] = sell[:n] / buy[:n] - 1.0
        out[n:] = np.nan
        return out
