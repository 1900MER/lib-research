# -*- coding: utf-8 -*-
"""全流程编排：数据加载 -> 因子计算 -> 统一回测/IC评价 -> (可选)机器学习 -> 报告落盘。"""
import datetime as dt
import importlib.util
import json
import os

import yaml

from .data import DataStore
from .factors import FACTORY
from .evaluate import run_one_factor
from .ml import run_ml
from . import report as R


def load_config(path):
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def apply_overrides(cfg, overrides):
    """--set backtest.topk=50 形式覆盖。"""
    for item in overrides or []:
        if "=" not in item:
            continue
        k, v = item.split("=", 1)
        node = cfg
        keys = k.strip().split(".")
        for key in keys[:-1]:
            node = node.setdefault(key, {})
        try:
            val = yaml.safe_load(v)
        except Exception:
            val = v
        node[keys[-1]] = val
        # 用户显式指定 --set backtest.buffer=... 时，清空按因子默认缓冲表，统一听命令行
        if k.strip() == "backtest.buffer" and "backtest" in cfg:
            cfg["backtest"]["buffer_by_factor"] = {}
    return cfg


def load_factor_plugin(path):
    spec = importlib.util.spec_from_file_location("user_factor_plugin", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def run_pipeline(cfg, mode="single", factors=None, out_name=None):
    out_dir = cfg.get("output_dir", "/workspace/quantdb_lab/output")
    os.makedirs(out_dir, exist_ok=True)
    uni_desc_map = {"csi800": "逐日历史中证800成分股（000906）", "csi300": "逐日历史沪深300成分股",
                    "csi500": "逐日历史中证500成分股", "csi1000": "逐日历史中证1000成分股", "all_a": "全 A 股"}
    uni = cfg["data"].get("universe", "csi800")
    print(f"[data] 加载数据与构建矩阵面板 (universe={uni}) ...", flush=True)
    store = DataStore(cfg["data"]["dir"], universe=uni, cache_size=int(cfg["data"].get("cache_size", 48)))
    store.init_universe()
    print(f"[data] 交易日 {len(store.dates)} 天，成分并集 {len(store.symbols)} 只，日均有效可投池 {store.elig_base.sum(axis=1).mean():.0f} 只", flush=True)

    factor_results = None
    battery_df, battery_img = None, None
    ml_res, ml_meta, ml_best_single = None, None, None

    def run_names(names):
        res_list = []
        for i, item in enumerate(names, 1):
            name = item["name"] if isinstance(item, dict) else item
            params = item.get("params") if isinstance(item, dict) else None
            d_ov = item.get("direction") if isinstance(item, dict) else None
            label = item.get("label", name) if isinstance(item, dict) else name
            r = run_one_factor(store, cfg, name, params=params, direction_override=d_ov, label=label)
            m = r["metrics"]
            print(f"  [{i}/{len(names)}] {name:18s} IC={r['ic_mean']:+.4f} ICIR={r['icir']:+.2f} "
                  f"扣费年化={m['年化收益']:+.2%} 超额300={m['超额年化_vs沪深300']:+.2%} "
                  f"IR={m['IR_vs沪深300']:+.2f} 回撤={m['最大回撤']:+.1%} 换手={m['年化单边换手']:.1%} ({r['elapsed']}s)", flush=True)
            res_list.append(r)
        return res_list

    if mode == "single":
        names = factors or [cfg.get("factor_test", {}).get("single_factor", "rev20")]
        # 单因子模式同样给出全部明细；若只传1个，也顺带输出
        factor_results = run_names(names)

    elif mode == "battery":
        names = factors or cfg.get("factor_test", {}).get("battery") or list(FACTORY.keys())
        res_list = run_names(names)
        battery_df, battery_img = R.plot_battery(res_list, out_dir)
        factor_results = None
        # 保存表现最好的前 3 个因子的明细供参考
        best3 = sorted(res_list, key=lambda x: x["metrics"]["超额年化_vs沪深300"], reverse=True)[:3]
        for b in best3:
            R.res_detail_html(b, cfg["backtest"], out_dir, f"factor_{b['name']}")
        factor_results = best3

    if mode in ("ml", "all") or (mode == "battery" and cfg.get("ml", {}).get("run_with_battery", False)):
        if mode == "all":
            names = factors or cfg.get("factor_test", {}).get("battery") or list(FACTORY.keys())
            res_list = run_names(names)
            battery_df, battery_img = R.plot_battery(res_list, out_dir)
            factor_results = sorted(res_list, key=lambda x: x["metrics"]["超额年化_vs沪深300"], reverse=True)[:3]
        pred_mat, ml_meta = run_ml(store, cfg, progress=lambda s: print(s, flush=True))
        ml_start = int(ml_meta["predict_start_idx"])
        ml_res = run_one_factor(store, cfg, "ml_prediction", precomputed=pred_mat,
                                label=f"机器学习合成因子({ml_meta['model_type']})", start_idx=ml_start)
        m = ml_res["metrics"]
        print(f"[ML] 预测因子回测：扣费年化={m['年化收益']:+.2%} 超额300={m['超额年化_vs沪深300']:+.2%} "
              f"IR={m['IR_vs沪深300']:+.2f} 最大回撤={m['最大回撤']:+.1%} RankIC={ml_res['ic_mean']:+.4f}", flush=True)
        with open(os.path.join(out_dir, "ml_summary.json"), "w", encoding="utf-8") as f:
            json.dump({"metrics": m, "ic_mean": ml_res["ic_mean"], "icir": ml_res["icir"], **ml_meta}, f, ensure_ascii=False, indent=2)

        # ML vs 最佳单因子对比图与表
        cmp_html = ""
        if battery_df is not None and battery_img is not None or factor_results:
            pass
        # 构造对比：ML vs 沪深300 vs 内置代表因子 rev20 / ep_ttm / corr_pv10
        ref_names = cfg.get("ml", {}).get("compare_factors", ["rev20", "ep_ttm", "corr_pv10", "turnover_chg"])
        ref_res = []
        for rn in ref_names:
            if rn in FACTORY:
                ref_res.append(run_one_factor(store, cfg, rn, start_idx=ml_start))
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(12, 4.6))
        ax.plot(ml_res["nav"].index, ml_res["nav"]["超额_vs300"], color="#d93026", lw=2.2,
                label=f"ML模型 超额vs沪深300 (年化 {ml_res['metrics']['超额年化_vs沪深300']:+.2%})")
        colors = ["#3370ff", "#ff7a45", "#7b61ff", "#2da44e", "#666"]
        for i, rr in enumerate(ref_res):
            ex = rr["nav"]["超额_vs300"]
            ax.plot(ex.index, ex.values, lw=1.2, color=colors[i % len(colors)],
                    label=f"{rr['name']} (年化 {rr['metrics']['超额年化_vs沪深300']:+.2%})")
        ax.axhline(1, color="#999", ls="--", lw=0.8)
        ax.set_title("机器学习预测因子 vs 代表单因子：超额净值对比（同一回测引擎、扣费后）")
        ax.legend(loc="upper left", fontsize=9); ax.grid(alpha=0.25)
        cmp_html += f"<div class='card'><h3>ML vs 代表单因子（同口径）</h3><img src='{R.fig_b64(fig)}'/>"
        rows = [["ML模型", R.pct(ml_res["metrics"]["年化收益"]), R.pct(ml_res["metrics"]["超额年化_vs沪深300"]),
                 R.num(ml_res["metrics"]["IR_vs沪深300"]), R.pct(ml_res["metrics"]["最大回撤"]),
                 R.pct(ml_res["metrics"]["年化单边换手"]), R.num(ml_res["ic_mean"], 3), R.num(ml_res["icir"])]]
        for rr in ref_res:
            rows.append([rr["name"], R.pct(rr["metrics"]["年化收益"]), R.pct(rr["metrics"]["超额年化_vs沪深300"]),
                         R.num(rr["metrics"]["IR_vs沪深300"]), R.pct(rr["metrics"]["最大回撤"]),
                         R.pct(rr["metrics"]["年化单边换手"]), R.num(rr["ic_mean"], 3), R.num(rr["icir"])])
        cmp_html += R.style_table(rows, ["对象", "扣费年化", "超额年化vs300", "IR", "最大回撤", "年化换手", "RankIC", "ICIR"]) + "</div>"
        ml_res["_comparison_html"] = cmp_html

    if factor_results is None and ml_res is None:
        factor_results = []

    titles = {"single": "QuantDB 单因子全流程回测报告", "battery": "QuantDB 因子池批量测试（纯多头）报告",
              "ml": "QuantDB 机器学习多因子回测报告", "all": "QuantDB 因子池 + 机器学习全流程回测报告"}
    meta = {
        "title": titles.get(mode, titles["all"]),
        "subtitle": f"数据区间：{store.dates[0].strftime('%Y-%m-%d')} ~ {store.dates[-1].strftime('%Y-%m-%d')}（因子预热期后回测起点 {cfg['backtest'].get('warmup',160)} 个交易日后） · 标的并集 {len(store.symbols)} 只",
        "bt_cfg": cfg["backtest"], "fc": cfg["factor"], "universe_desc": uni_desc_map.get(uni, uni),
        "out_dir": out_dir, "data_dir": cfg["data"]["dir"],
        "gen_time": dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }
    extra_html = ""
    if mode == "battery":
        if factor_results:
            extra_html += "<h2>二、扣费超额最高 Top3 因子明细</h2>" + "".join(
                R.res_detail_html(r, cfg["backtest"], out_dir, f"factor_{r['name']}") for r in factor_results)
        if ml_res is not None:
            extra_html += "<h2>三、机器学习合成因子（同一回测引擎）</h2>" + ml_res.get("_comparison_html", "") + \
                R.res_detail_html(ml_res, cfg["backtest"], out_dir, "ml_prediction")

    html = R.build_html(meta, factor_results=factor_results if mode != "battery" else None,
                        battery_df=battery_df, battery_img=battery_img,
                        ml_res=ml_res if mode != "battery" else None,
                        ml_meta=ml_meta if mode != "battery" else None, extra_html=extra_html)

    fname = out_name or f"quantdb_lab_{mode}_report.html"
    html_path = os.path.join(out_dir, fname)
    with open(html_path, "w", encoding="utf-8") as f:
        f.write(html)
    print(f"[done] HTML 报告: {html_path}", flush=True)
    return {"html": html_path, "out_dir": out_dir}
