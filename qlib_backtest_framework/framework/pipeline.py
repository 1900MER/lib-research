"""单策略完整流水线：配置 → 数据 → 因子预处理 → 信号模型 → 回测 → 绩效/暴露/IC → 落盘。

这条链路与 qlib 标准分层一一对应：
原始 .bin 数据层 -> 表达式因子层 -> 截面预处理(DataHandler 思想) -> 模型/合成 -> 组合策略 -> 撮合 -> 绩效分析
"""
from pathlib import Path
import json

import numpy as np
import pandas as pd

from .factors import FACTORS
from .data import DataProvider
from .preprocess import process_one_factor
from .models import build_linear_blend, build_lgbm, rank_ic_series
from .engine import run_backtest
from .metrics import calc_performance, nav_frame, yearly_returns


def _resolve_factor_spec(item: dict) -> dict:
    """配置里可以只写 {name: xxx} 引用因子库，也可以直接写 {expr: ..., direction: ...}。"""
    name = item.get("name")
    if "expr" in item and item["expr"]:
        expr = item["expr"]
        default_dir = 1.0
    else:
        if name not in FACTORS:
            raise KeyError(f"因子库中不存在 {name}，可选：{list(FACTORS.keys())}")
        expr = FACTORS[name]["expr"]
        default_dir = FACTORS[name].get("direction", 1.0)
    spec = dict(item)
    spec["expr"] = expr
    spec["direction"] = float(item.get("direction", default_dir))
    spec.setdefault("name", f"custom_{abs(hash(expr)) % 10000}")
    spec.setdefault("preprocess", {})
    return spec


def run_strategy(cfg: dict, provider: DataProvider | None = None, save: bool = True) -> dict:
    name = cfg["name"]
    out_dir = Path(cfg["output_dir"]) / name
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config_used.json").write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")

    provider = provider or DataProvider(cfg)

    specs = [_resolve_factor_spec(x) for x in cfg["factors"]]
    # 判断是否需要 ln 市值暴露（中性化用，同时用于暴露相关性检查）
    need_mktcap_expose = any("mktcap" in s["preprocess"].get("neutralize", []) for s in specs) or True

    expr_map = {s["name"]: s["expr"] for s in specs}
    # 原始因子名若重名（同一因子不同预处理）会自动加后缀区分：配置建议用唯一 key
    if len(expr_map) != len(specs):
        raise ValueError("配置中存在重复的因子 name，请为同一因子的不同处理设置不同的 key")

    expr_map["log_mktcap"] = FACTORS["ln_mktcap"]["expr"]
    df = provider.load(expr_map, start=cfg["data_start"], end=cfg["backtest_end"])

    # ---- 因子预处理（每个因子独立按截面处理）----
    features = []
    ic_rows = []
    for s in specs:
        pre = s["preprocess"]
        col_p = s["name"] + "__p"
        df[col_p] = process_one_factor(
            df, s["name"],
            direction=s["direction"],
            winsorize=pre.get("winsorize", True),
            neutralize=pre.get("neutralize", []),
            standardize=pre.get("standardize", True),
            industry_ridge=cfg.get("industry_ridge", 1.0),
        )
        features.append(col_p)

        # IC 只统计回测区间，衡量因子与未来收益的预测相关性（非收益指标）
        bt_mask = (df.index.get_level_values("datetime") >= cfg["backtest_start"])
        raw_s = df.loc[bt_mask, s["name"]] * s["direction"]
        pro_s = df.loc[bt_mask, col_p]
        ic_raw = rank_ic_series(raw_s, df.loc[bt_mask, "_label"])
        ic_pro = rank_ic_series(pro_s, df.loc[bt_mask, "_label"])
        corr_raw = df.loc[bt_mask, s["name"]].groupby(level="datetime").apply(
            lambda g: g.corr(df.loc[g.index, "log_mktcap"])).mean()
        corr_pro = df.loc[bt_mask, col_p].groupby(level="datetime").apply(
            lambda g: g.corr(df.loc[g.index, "log_mktcap"])).mean()
        ic_rows.append({
            "因子": s["name"],
            "说明": FACTORS.get(s["name"], {}).get("desc", "自定义表达式"),
            "预处理": f"去极值={pre.get('winsorize', True)}, 中性化={pre.get('neutralize', []) or '无'}, 标准化={pre.get('standardize', True)}",
            "原始RankIC": ic_raw.mean(),
            "处理后RankIC": ic_pro.mean(),
            "处理后ICIR": ic_pro.mean() / ic_pro.std() if ic_pro.std() > 0 else np.nan,
            "原始值与ln市值相关": corr_raw,
            "处理后值与ln市值相关": corr_pro,
        })

    # ---- 信号生成 ----
    signal_cfg = cfg.get("signal", {"type": "blend"})
    model_info = ""
    if signal_cfg.get("type", "blend") == "lgbm":
        score, model = build_lgbm(
            df, features,
            cfg["train_start"], cfg["train_end"],
            cfg["valid_start"], cfg["valid_end"],
            cfg["backtest_start"], cfg["backtest_end"],
            params=signal_cfg.get("params"),
        )
        best_iter = getattr(model, "best_iteration_", None) or model.n_estimators
        importance = model.importance
        model_info = f"LightGBM 最佳迭代轮数={best_iter}；特征重要度：" + ", ".join(f"{k}={v}" for k, v in importance.items())
        importance.to_csv(out_dir / "feature_importance.csv")
    else:
        weights = signal_cfg.get("weights")
        score = build_linear_blend(df.loc[(df.index.get_level_values("datetime") >= cfg["backtest_start"])], features, weights)
        # 对齐：非回测区间置空
        score = score.reindex(df.index)
        model_info = "线性合成（权重已归一化）：" + ", ".join(f"{f}={w:.3f}" for f, w in zip(features, weights)) if weights else "线性等权合成（各因子预处理后的 z 值等权平均）"

    # ---- 回测 ----
    report = run_backtest(score, cfg)
    perf = calc_performance(report, cfg.get("account", 10000000))
    navs = nav_frame(report)
    yearly = yearly_returns(report)
    ic_df = pd.DataFrame(ic_rows)

    if save:
        report.to_csv(out_dir / "report.csv")
        navs.to_csv(out_dir / "nav.csv")
        yearly.to_csv(out_dir / "yearly.csv", index=False)
        ic_df.to_csv(out_dir / "ic.csv", index=False)
        (out_dir / "metrics.json").write_text(json.dumps(perf, ensure_ascii=False, indent=2), encoding="utf-8")
        (out_dir / "model_info.txt").write_text(model_info, encoding="utf-8")

    return {"name": name, "desc": cfg.get("desc", ""), "perf": perf, "navs": navs, "yearly": yearly, "ic": ic_df, "model_info": model_info}
