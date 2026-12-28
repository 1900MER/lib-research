# -*- coding: utf-8 -*-
"""5分钟线张量加载器：把 dt=YYYYMMDD/data.parquet 读成 (D, 48, N) 面板。

设计要点：
- 每个 DataStore 实例只读一次磁盘，缓存到 store._minute_pack，12个分钟因子共享。
- 分钟价格是未复权价，跨日计算收益前必须乘当日复权因子 adj_factor = 后复权收盘/未复权收盘，
  并对停牌日 adj_factor 做前向填充，避免除权除息造成假跳空。
- 保持原始网格 (T, N) 映射接口，分钟覆盖范围之外的交易日一律填 NaN，绝不回填历史。
"""
import glob
import os

import numpy as np
import pandas as pd

BAR_TIMES = [
    "09:35", "09:40", "09:45", "09:50", "09:55", "10:00", "10:05", "10:10",
    "10:15", "10:20", "10:25", "10:30", "10:35", "10:40", "10:45", "10:50",
    "10:55", "11:00", "11:05", "11:10", "11:15", "11:20", "11:25", "11:30",
    "13:05", "13:10", "13:15", "13:20", "13:25", "13:30", "13:35", "13:40",
    "13:45", "13:50", "13:55", "14:00", "14:05", "14:10", "14:15", "14:20",
    "14:25", "14:30", "14:35", "14:40", "14:45", "14:50", "14:55", "15:00",
]


def get_minute_pack(store):
    if hasattr(store, "_minute_pack") and store._minute_pack is not None:
        return store._minute_pack

    pattern = os.path.join(store.data_dir, "1_kline_data/min5_kline/dt=*/data.parquet")
    files = sorted(glob.glob(pattern))
    date_to_t = {d: i for i, d in enumerate(store.dates)}
    sym_to_j = {s: j for j, s in enumerate(store.symbols)}
    slot_map = {s: i for i, s in enumerate(BAR_TIMES)}

    day_rows = []
    for f in files:
        dt_str = os.path.basename(os.path.dirname(f)).split("=")[-1]
        dt = pd.Timestamp(f"{dt_str[:4]}-{dt_str[4:6]}-{dt_str[6:8]}")
        if dt in date_to_t:
            day_rows.append((dt, date_to_t[dt], f))
    day_rows.sort(key=lambda x: x[0])

    D, B, N = len(day_rows), 48, len(store.symbols)
    pack = {
        "dates": pd.DatetimeIndex([x[0] for x in day_rows]),
        "row_idx": np.array([x[1] for x in day_rows], dtype=np.int64),
        "bar_times": BAR_TIMES,
    }
    for k in ("open", "high", "low", "close", "vol", "amt"):
        pack[k] = np.full((D, B, N), np.nan, dtype=np.float32)

    for d, (dt, t_idx, f) in enumerate(day_rows):
        df = pd.read_parquet(f, columns=["symbol", "time", "open", "high", "low", "close", "volume", "amount"])
        df = df.drop_duplicates(["symbol", "time"], keep="last")
        hm = df["time"].astype(str).str.slice(11, 16)
        jj = df["symbol"].map(sym_to_j).values
        bb = hm.map(slot_map).values
        ok = np.isfinite(jj) & np.isfinite(bb)
        jj = jj[ok].astype(np.int64)
        bb = bb[ok].astype(np.int64)
        for src, dst in (("open", "open"), ("high", "high"), ("low", "low"), ("close", "close"),
                         ("volume", "vol"), ("amount", "amt")):
            vals = pd.to_numeric(df[src], errors="coerce").values[ok]
            pack[dst][d, bb, jj] = vals

    # 复权因子：后复权收盘 / 未复权收盘，停牌日前向填充
    bc = store.get("daily_backward", "close")[pack["row_idx"]]
    uc = store.get("daily_unadjusted", "close")[pack["row_idx"]]
    with np.errstate(invalid="ignore", divide="ignore"):
        adj = np.where(uc > 0, bc / uc, np.nan)
    adj = pd.DataFrame(adj).ffill().bfill().values.astype(np.float32)[:, None, :]  # (D,1,N)
    for k in ("open", "high", "low", "close"):
        pack[k] *= adj
    with np.errstate(invalid="ignore", divide="ignore"):
        vwap_raw = np.where(pack["vol"] > 0, pack["amt"] * 1e4 / np.maximum(pack["vol"], 1.0), pack["close"])
    pack["vwap"] = (vwap_raw * adj).astype(np.float32)

    # 常用日级锚点（均在分钟网格 D 上）
    pack["day_open"] = pack["open"][:, 0, :]
    pack["am_close"] = pack["close"][:, 23, :]
    pack["day_close"] = pack["close"][:, 47, :]
    # 昨收：用日线后复权收盘在上一交易日的值（精确、不受分钟缺失影响）
    bc_all = store.adj_close
    prev_bc = np.vstack([np.full((1, N), np.nan, np.float32), bc_all[:-1]])
    pack["prev_daily_close"] = prev_bc[pack["row_idx"]]
    pack["adj_factor"] = adj[:, 0, :]
    pack["float_mv"] = store.get("valuation", "float_mv")[pack["row_idx"]]
    store._minute_pack = pack
    return pack


def place_on_store_grid(store, daily_vals, row_idx):
    """把 (D, N) 的日级因子值放回 (T, N) 网格，分钟未覆盖日期为 NaN。"""
    T, N = len(store.dates), len(store.symbols)
    out = np.full((T, N), np.nan, dtype=np.float32)
    out[row_idx] = np.asarray(daily_vals, dtype=np.float32)
    return out
