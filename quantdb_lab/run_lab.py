# -*- coding: utf-8 -*-
"""
quantdb_lab 统一入口 —— 回测全流程固定，唯一变的是因子。

常用命令：
  # 1) 测一个因子（改 --factor 即可换任何已注册因子）
  python run_lab.py --mode single --factor rev20

  # 2) 同时测多个指定因子（走同一套流程，每个各出一份完整报告）
  python run_lab.py --mode single --factor ep_ttm,rev20,dividend_yield

  # 3) 一键批量测配置中的因子池，出多头收益排行榜
  python run_lab.py --mode battery

  # 4) 只跑机器学习流程（Walk-Forward LightGBM，预测分作为合成因子回测）
  python run_lab.py --mode ml

  # 5) 全部跑一遍（因子池排行榜 + ML 对比 + 完整报告）
  python run_lab.py --mode all --out-name full_report.html

  # 6) 外挂自己的因子文件（文件里用 @register 注册）+ 命令行临时改参数
  python run_lab.py --mode single --factor my_factor --plugin my_factors.py --set backtest.topk=50
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from lab.pipeline import load_config, apply_overrides, load_factor_plugin, run_pipeline


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser(description="QuantDB 固定全流程因子回测 + 机器学习框架")
    ap.add_argument("--config", default=os.path.join(here, "configs/config.yaml"))
    ap.add_argument("--mode", choices=["single", "battery", "ml", "all"], default="single")
    ap.add_argument("--factor", default="", help="因子名或逗号分隔列表，如 rev20 或 ep_ttm,bp,rev20")
    ap.add_argument("--plugin", default="", help="自定义因子 .py 文件路径（可选）")
    ap.add_argument("--set", dest="overrides", action="append", default=[], help="覆盖配置项，如 backtest.topk=50")
    ap.add_argument("--out-name", default=None, help="自定义 HTML 报告文件名")
    args = ap.parse_args()

    if args.plugin:
        load_factor_plugin(os.path.abspath(args.plugin))
        print(f"[plugin] 已加载自定义因子文件: {args.plugin}", flush=True)

    cfg = load_config(args.config)
    cfg = apply_overrides(cfg, args.overrides)
    factors = [s.strip() for s in args.factor.split(",") if s.strip()] if args.factor else None
    run_pipeline(cfg, mode=args.mode, factors=factors, out_name=args.out_name)


if __name__ == "__main__":
    main()
