#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""qlib 回测框架统一入口。

用法：
    # 跑 configs 下全部策略并生成汇总报告
    python run.py --all

    # 只跑指定策略（可多个）
    python run.py --name illiq_raw illiq_size_neutral

    # 用自定义 YAML 路径跑（自己写一个新策略配置后直接调用）
    python run.py --config /path/to/my_strategy.yaml
"""
import os
os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")  # 规避本地 mlflow 文件存储限制

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from framework.config import load_config, list_strategy_configs
from framework.data import DataProvider
from framework.pipeline import run_strategy


def main():
    ap = argparse.ArgumentParser(description="qlib 配置驱动回测框架")
    ap.add_argument("--all", action="store_true", help="运行 configs 下全部策略")
    ap.add_argument("--name", nargs="+", help="运行指定策略名（对应 configs/<name>.yaml）")
    ap.add_argument("--config", nargs="+", help="直接指定 YAML 文件路径")
    ap.add_argument("--no-report", action="store_true", help="不生成 HTML 报告")
    args = ap.parse_args()

    cfg_dir = ROOT / "configs"
    paths = []
    if args.all or not (args.name or args.config):
        paths = list_strategy_configs(str(cfg_dir))
    if args.name:
        paths += [str(cfg_dir / f"{n}.yaml") for n in args.name]
    if args.config:
        paths += args.config

    provider = None
    results = []
    for p in paths:
        cfg = load_config(p)
        provider = provider or DataProvider(cfg)  # 复用同一个 qlib 初始化和缓存
        print(f"\n>>> 运行策略: {cfg['name']}  |  {cfg.get('desc', '')}", flush=True)
        res = run_strategy(cfg, provider=provider)
        results.append(res)
        m = res["perf"]
        print(f"    累计收益 {m['累计收益']:.2%} | 年化 {m['年化收益']:.2%} | 超额年化 {m['超额年化']:.2%} | "
              f"夏普 {m['夏普比率']:.2f} | 最大回撤 {m['最大回撤']:.2%} | 年化换手(双边) {m['年化换手率(双边)']:.1f}x", flush=True)

    if not args.no_report:
        from framework.report import generate_html_report
        out = generate_html_report(results, str(ROOT / "outputs"))
        print(f"\nHTML 报告已生成: {out}", flush=True)
        # 同时复制一份到 /workspace 根目录，便于直接查看
        import shutil
        dst = Path("/workspace/qlib回测框架_多策略实测报告.html")
        shutil.copy(out, dst)
        print(f"已同步至: {dst}", flush=True)


if __name__ == "__main__":
    main()
