# -*- coding: utf-8 -*-
"""用 baostock 拉取 A 股日线数据并保存为 qlib dump_bin 所需的 CSV 格式。
带自动重连：baostock 会话超时后重新登录重试。
"""
import time
import sys
from pathlib import Path

import baostock as bs
import pandas as pd

RAW_DIR = Path(__file__).parent / "raw_csv"
RAW_DIR.mkdir(parents=True, exist_ok=True)

START = "2016-01-01"
END = "2025-12-31"

POOL = [
    "sh.600519", "sh.601318", "sh.600036", "sh.600030", "sh.601899",
    "sz.000858", "sz.000333", "sz.002415", "sz.300750", "sh.601012",
    "sh.600900", "sh.601288", "sh.601398", "sh.601988", "sh.600276",
    "sh.600887", "sh.601888", "sh.600309", "sh.600438", "sh.601138",
    "sz.000001", "sz.000002", "sz.000063", "sz.000065", "sz.000338",
    "sz.000568", "sz.000596", "sz.000725", "sz.000768", "sz.000776",
    "sz.002027", "sz.002230", "sz.002304", "sz.002352", "sz.002460",
    "sz.002475", "sz.002594", "sz.002714", "sz.002812", "sz.300015",
    "sz.300059", "sz.300124", "sz.300760", "sz.300274", "sz.300014",
    "sh.600000", "sh.600009", "sh.600016", "sh.600028", "sh.600050",
    "sh.600104", "sh.600585", "sh.600690", "sh.600703", "sh.600745",
    "sh.600809", "sh.600941", "sh.601166", "sh.601229", "sh.601668",
    "sh.601669", "sh.601766", "sh.601857", "sh.601939", "sh.601995",
    "sz.000157", "sz.000425", "sz.000617", "sz.000625", "sz.000661",
    "sz.000895", "sz.000938", "sz.001979", "sz.002008", "sz.002120",
    "sz.002142", "sz.002241", "sz.002271", "sz.002410", "sz.002456",
    "sz.300122", "sz.300142", "sz.300207", "sz.300408", "sz.300450",
    "sz.300496", "sz.300628", "sz.002428",  # 云南锗业
]
POOL = list(dict.fromkeys(POOL))

FIELDS = "date,code,open,high,low,close,preclose,volume,amount,turn,pctChg,peTTM,pbMRQ"
_session = {"lg": None}


def ensure_login():
    lg = bs.login()
    _session["lg"] = lg
    return lg.error_code == "0"


def fetch_one(code: str, retries: int = 4) -> bool:
    code_file = code.replace(".", "")
    out = RAW_DIR / f"{code_file}.csv"
    if out.exists() and out.stat().st_size > 100:
        return True
    for attempt in range(retries):
        rs = bs.query_history_k_data_plus(
            code, FIELDS, start_date=START, end_date=END, frequency="d", adjustflag="2"
        )
        if rs.error_code != "0" or "登录" in rs.error_msg:
            # 会话失效 -> 重连
            time.sleep(0.5)
            ensure_login()
            continue
        rows = []
        while rs.error_code == "0" and rs.next():
            rows.append(rs.get_row_data())
        if not rows:
            return False
        df = pd.DataFrame(rows, columns=rs.fields)
        for col in df.columns:
            if col not in ("date", "code"):
                df[col] = pd.to_numeric(df[col], errors="coerce")
        df["symbol"] = code_file.upper()
        df = df.rename(columns={"turn": "turn", "peTTM": "pe_ttm", "pbMRQ": "pb"})
        keep = ["date", "symbol", "open", "high", "low", "close", "preclose",
                "volume", "amount", "turn", "pctChg", "pe_ttm", "pb"]
        df[keep].to_csv(out, index=False)
        return True
    print(f"[FAIL] {code} after {retries} retries")
    return False


def main():
    if not ensure_login():
        print("login failed")
        sys.exit(1)
    ok = 0
    for i, code in enumerate(POOL):
        if fetch_one(code):
            ok += 1
        if (i + 1) % 10 == 0:
            print(f"progress {i+1}/{len(POOL)}, ok={ok}", flush=True)
        time.sleep(0.15)
    try:
        bs.logout()
    except Exception:
        pass
    print(f"DONE: {ok}/{len(POOL)} files")


if __name__ == "__main__":
    main()
