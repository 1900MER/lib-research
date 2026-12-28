# -*- coding: utf-8 -*-
"""抓取沪深300指数作为回测基准，存成与个股一致的 CSV 格式。"""
import time
from pathlib import Path
import baostock as bs
import pandas as pd

RAW_DIR = Path(__file__).parent / "raw_csv"
RAW_DIR.mkdir(parents=True, exist_ok=True)

FIELDS = "date,code,open,high,low,close,preclose,volume,amount"

def main():
    for attempt in range(5):
        lg = bs.login()
        if lg.error_code == "0":
            break
        time.sleep(1)
    rs = bs.query_history_k_data_plus(
        "sh.000300", FIELDS, start_date="2016-01-01", end_date="2025-12-31",
        frequency="d", adjustflag="3"
    )
    rows = []
    while rs.error_code == "0" and rs.next():
        rows.append(rs.get_row_data())
    if not rows:
        print("FAILED to fetch index:", rs.error_msg)
        return
    df = pd.DataFrame(rows, columns=rs.fields)
    for col in df.columns:
        if col not in ("date", "code"):
            df[col] = pd.to_numeric(df[col], errors="coerce")
    df["symbol"] = "SH000300"
    for col in ["turn", "pctChg", "pe_ttm", "pb"]:
        df[col] = float("nan")
    keep = ["date", "symbol", "open", "high", "low", "close", "preclose",
            "volume", "amount", "turn", "pctChg", "pe_ttm", "pb"]
    out = RAW_DIR / "SH000300.csv"
    df[keep].to_csv(out, index=False)
    print(f"index saved: {len(df)} rows -> {out}")
    try:
        bs.logout()
    except Exception:
        pass

if __name__ == "__main__":
    main()
