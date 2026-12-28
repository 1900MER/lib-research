"""QuantDB 全量日线并发下载（ETag/MD5 与大小校验，跳过已完整落盘文件，零重复计费）。"""
import argparse
import hashlib
import json
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import pyarrow.parquet as pq
from quantdb_sdk import QuantDBClient

ROOT = os.environ.get("QUANTDB_SAVE_DIR", "/workspace/quantdb_data")
# dataset -> (category_id, manifest_layout)
CATALOG = {
    "daily_forward": ("1", "v2"),          # 个股前复权日线
    "daily_backward": ("1", "v2"),         # 个股后复权日线
    "daily_unadjusted": ("1", "v2"),       # 个股不复权日线
    "etf_kline": ("4", "v2"),              # ETF 日线
    "index_daily": ("1", "v1"),            # 指数日线
    "etf_adjust_factors": ("3", "v1"),     # ETF 复权因子
    "valuation": ("5", "v2"),              # 估值指标（PE/PB/PS/市值/股息率）
    "technical_indicators": ("5", "v2"),   # 技术指标（均线/MACD/RSI 等）
    "market_sentiment": ("5", "v2"),       # 市场情绪/舆情衍生指标
    "margin_trading": ("2", "v2"),         # 融资融券
    "min5_kline": ("1", "v2"),             # 5分钟K线（按日分区全市场）
    "balance": ("3", "v1"),                # 资产负债表（逐股全历史）
    "income": ("3", "v1"),                 # 利润表
    "cashflow": ("3", "v1"),               # 现金流量表
    "holder_num": ("3", "v1"),             # 股东户数
    "capital": ("3", "v1"),                # 股本变动
    "pershare_index": ("3", "v1"),         # 每股指标
    "dividend_factors": ("3", "v1"),       # 分红送转因子
}
# 默认全量日线
DATASETS = [
    ("daily_forward", "1", "v2"),
    ("daily_backward", "1", "v2"),
    ("daily_unadjusted", "1", "v2"),
    ("etf_kline", "4", "v2"),
    ("index_daily", "1", "v1"),
    ("etf_adjust_factors", "3", "v1"),
]
# 常用组合别名
ALIASES = {
    "daily": [d[0] for d in DATASETS],
    "technical": ["valuation", "technical_indicators", "market_sentiment"],
    "extra": ["valuation", "technical_indicators", "market_sentiment", "margin_trading"],
    "financial": ["balance", "income", "cashflow", "holder_num", "capital", "pershare_index", "dividend_factors"],
}

_tls = threading.local()

def get_client(key):
    if not hasattr(_tls, "client"):
        _tls.client = QuantDBClient(api_key=key)
    return _tls.client

def md5sum(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

def local_ok(target, expected_size, etag):
    if not os.path.exists(target):
        return False
    if expected_size is not None and os.path.getsize(target) != expected_size:
        return False
    # ETag 为 32 位十六进制时即 COS MD5，可做权威免流量校验
    et = (etag or "").strip('"').lower()
    if len(et) == 32 and all(c in "0123456789abcdef" for c in et):
        return md5sum(target) == et
    try:
        pq.ParquetFile(target).metadata
        return True
    except Exception:
        return False

def fetch_one(key, category_id, dataset, layout, obj):
    client = get_client(key)
    rel = obj.get("relative_path") or obj["key"]
    target = os.path.join(ROOT, rel)
    expected_size = obj.get("size")
    etag = obj.get("etag")
    os.makedirs(os.path.dirname(target), exist_ok=True)
    if local_ok(target, expected_size, etag):
        return ("matched", rel, expected_size or os.path.getsize(target))

    params = {"category_id": category_id, "sub_category": dataset, "layout": layout,
              "object_key": obj["key"]}
    last_err = None
    for attempt in range(4):
        tmp = target + f".part.{os.getpid()}.{threading.get_ident()}"
        written = 0
        def save(resp):
            nonlocal written
            if resp.status_code != 200:
                client._check_response(resp)
            with open(tmp, "wb") as f:
                for chunk in resp.iter_content(1024 * 256):
                    if chunk:
                        f.write(chunk)
                        written += len(chunk)
            if expected_size is not None and written != expected_size:
                raise RuntimeError(f"size mismatch: {written} != {expected_size}")
            # Parquet 页脚可读性校验（失败则绝不覆盖正式文件）
            pq.ParquetFile(tmp).metadata
            os.replace(tmp, target)
            return written
        try:
            n = client._consume_download(params, save)
            return ("downloaded", rel, n)
        except Exception as e:
            last_err = e
            try:
                if os.path.exists(tmp):
                    os.remove(tmp)
            except OSError:
                pass
            time.sleep(min(2 ** attempt, 8))
    return ("failed", rel, f"{type(last_err).__name__}: {last_err}")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0, help="每个数据集最多下前 N 个文件（试跑用）")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--datasets", default="daily", help="逗号分隔的数据集名或别名(technical/extra/daily)")
    ap.add_argument("--summary", default="download_summary.json", help="摘要文件名")
    ap.add_argument("--start-date", default="", help="仅下载该日期(YYYYMMDD)及之后的 v2 分区")
    ap.add_argument("--end-date", default="", help="仅下载该日期(YYYYMMDD)及之前的 v2 分区")
    args = ap.parse_args()

    names = [s.strip() for s in args.datasets.split(",") if s.strip()]
    selected = []
    for n in names:
        for d in ALIASES.get(n, [n]):
            if d not in CATALOG:
                raise SystemExit(f"未知数据集: {d}；可选: {', '.join(sorted(CATALOG))}")
            cid, layout = CATALOG[d]
            selected.append((d, cid, layout))

    key = os.environ["QUANTDB_API_KEY"]
    c = QuantDBClient(api_key=key)
    u0 = c.get_usage()
    print(f"[usage before] used={u0.get('used_gb')} GB, remaining={u0.get('remaining_gb')} GB", flush=True)

    tasks = []
    for ds, cid, layout in selected:
        files = c.query_manifest(cid, ds, layout=layout) or []
        if layout == "v2" and (args.start_date or args.end_date):
            kept = []
            for f in files:
                rel = str(f.get("relative_path") or f.get("key") or "")
                dt = rel.split("dt=")[-1][:8] if "dt=" in rel else ""
                if args.start_date and dt < args.start_date:
                    continue
                if args.end_date and dt > args.end_date:
                    continue
                kept.append(f)
            files = kept
        if args.limit:
            files = files[:args.limit]
        ds_bytes = sum(f.get("size") or 0 for f in files)
        print(f"[manifest] {ds}: {len(files)} files, {ds_bytes/1e9:.3f} GB", flush=True)
        for obj in files:
            tasks.append((cid, ds, layout, obj))

    t0 = time.time()
    counts = {"matched": 0, "downloaded": 0, "failed": 0}
    bytes_done = 0
    failed_items = []
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(fetch_one, key, cid, ds, layout, obj) for cid, ds, layout, obj in tasks]
        for i, fut in enumerate(as_completed(futs), 1):
            status, rel, info = fut.result()
            counts[status] += 1
            if status == "downloaded" and isinstance(info, (int, float)):
                bytes_done += info
            elif status == "failed":
                failed_items.append((rel, info))
                print(f"[FAIL] {rel}: {info}", flush=True)
            if i % 100 == 0 or i == len(tasks):
                el = time.time() - t0
                print(f"[progress] {i}/{len(tasks)} ({i/el:.1f} files/s) "
                      f"matched={counts['matched']} downloaded={counts['downloaded']} failed={counts['failed']} "
                      f"elapsed={el:.0f}s", flush=True)

    u1 = c.get_usage()
    summary = {
        "root": ROOT, "datasets": [d[0] for d in selected], "counts": counts,
        "downloaded_bytes_session": bytes_done,
        "used_gb_before": u0.get("used_gb"), "used_gb_after": u1.get("used_gb"),
        "remaining_gb_after": u1.get("remaining_gb"),
        "elapsed_sec": round(time.time() - t0, 1), "failed": failed_items[:50],
    }
    with open(os.path.join(ROOT, args.summary), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print("[done]", json.dumps(summary, ensure_ascii=False), flush=True)
    if counts["failed"]:
        sys.exit(2)

if __name__ == "__main__":
    main()
