# -*- coding: utf-8 -*-
"""持有缓冲区（buffer）降换手专题实验。

三组实验（因子打分 z 只算一次，回测起点固定 warmup=160，完全可比）：
  S1 纯缓冲区扫描：rebalance_days=20 固定，buffer ∈ {100(无缓冲),150,250(现状),400,600,800,1200,2000}
  S2 联合网格：rebalance_days ∈ {10,20,40,60} × buffer ∈ {100,250,400,600,1000,1500}
  S3 权重微调阈值：weight_band ∈ {0.05(现状),0.2,0.5,1.0} × buffer ∈ {250,600,1000}
"""
import os
import sys
import time
import pickle

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from lab.data import DataStore
from lab.factors import compute_factor
from lab import ops as O
from lab.backtest import run_backtest
from lab.pipeline import load_config

plt.rcParams["font.sans-serif"] = ["Noto Sans CJK SC", "WenQuanYi Zen Hei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

OUT = "/workspace/quantdb_lab/output_buffer"
os.makedirs(OUT, exist_ok=True)

FACTORS = [
    "four_low_corr", "div_lowvol_bp", "dividend_yield", "bp", "nonlinear_mv",
    "vol60", "ivol60", "margin_overheat", "turnover20",
    "corr_pv20", "rev20", "cgo_100",
]
CN = {
    "four_low_corr": "四因子复合(红利+低波+BP+非线性市值)",
    "div_lowvol_bp": "三因子复合(红利+低波+BP)",
    "dividend_yield": "股息率",
    "bp": "市净率倒数BP",
    "nonlinear_mv": "非线性市值",
    "vol60": "低波动vol60",
    "ivol60": "特质波动率ivol60",
    "margin_overheat": "融资买入过热",
    "turnover20": "低换手率turnover20",
    "corr_pv20": "量价背离corr_pv20",
    "rev20": "20日反转rev20",
    "cgo_100": "CGO(100日)",
}


def prep_z(store, cfg, name):
    raw = compute_factor(store._ctx, name, mask_elig=True)
    fc = cfg["factor"]
    z = O.preprocess(raw, store.lnmv, store.ind_codes, method="zscore",
                     neutral_size=fc.get("neutral_size", True),
                     neutral_ind=fc.get("neutral_ind", True))
    return np.where(np.isfinite(z), z, np.nan).astype(np.float32)


def row_of(name, bt, **extra):
    m = bt["metrics"]
    d = {
        "因子": name, "中文名": CN[name],
        "年化单边换手": m["年化单边换手"],
        "其中_换股卖出": m["换手_换股卖出贡献"],
        "其中_权重微调": m["换手_权重微调贡献"],
        "扣费年化": m["年化收益"], "超额vs300": m["超额年化_vs沪深300"],
        "IR_vs300": m["IR_vs沪深300"], "最大回撤": m["最大回撤"],
        "年均成本率": m["年均成本率"], "平均持仓数": m["平均持仓数"],
    }
    d.update(extra)
    return d


def main():
    t0 = time.time()
    cfg = load_config("/workspace/quantdb_lab/configs/config.yaml")
    store = DataStore(cfg["data"]["dir"], universe=cfg["data"]["universe"],
                      cache_size=int(cfg["data"].get("cache_size", 48)))
    store.init_universe()
    warm = int(cfg["backtest"]["warmup"])
    base_bt = dict(cfg["backtest"])
    print(f"[data] T={len(store.dates)} N={len(store.symbols)} 回测起点={store.dates[warm]:%Y-%m-%d}", flush=True)

    zs = {}
    for i, f in enumerate(FACTORS, 1):
        zs[f] = prep_z(store, cfg, f)
        print(f"[prep] {i:2d}/{len(FACTORS)} {f} ({time.time()-t0:.1f}s)", flush=True)

    # ---- S1 纯 buffer 扫描（rebalance_days=20 固定） ----
    s1 = []
    buffers1 = [100, 150, 250, 400, 600, 800, 1200, 2000]
    for f in FACTORS:
        for b in buffers1:
            c = dict(base_bt, buffer=b, rebalance_days=20, weight_band=0.05)
            bt = run_backtest(store, zs[f], c, start_idx=warm)
            s1.append(row_of(f, bt, buffer=b, 缓冲倍数=b / c["topk"], rebalance_days=20))
        print(f"[S1] {f} 完成 ({time.time()-t0:.1f}s)", flush=True)
    df1 = pd.DataFrame(s1)
    df1.to_csv(f"{OUT}/s1_buffer_sweep.csv", index=False, encoding="utf-8-sig")

    # ---- S2 rebalance_days × buffer 联合网格 ----
    s2 = []
    for f in FACTORS:
        for reb in [10, 20, 40, 60]:
            for b in [100, 250, 400, 600, 1000, 1500]:
                c = dict(base_bt, buffer=b, rebalance_days=reb, weight_band=0.05)
                bt = run_backtest(store, zs[f], c, start_idx=warm)
                s2.append(row_of(f, bt, buffer=b, rebalance_days=reb))
        print(f"[S2] {f} 完成 ({time.time()-t0:.1f}s)", flush=True)
    df2 = pd.DataFrame(s2)
    df2.to_csv(f"{OUT}/s2_reb_buffer_grid.csv", index=False, encoding="utf-8-sig")

    # ---- S3 weight_band 微调阈值实验 ----
    s3 = []
    key_f = ["four_low_corr", "dividend_yield", "vol60", "ivol60", "corr_pv20", "cgo_100"]
    for f in key_f:
        for wb in [0.05, 0.2, 0.5, 1.0]:
            for b in [250, 600, 1000]:
                c = dict(base_bt, buffer=b, rebalance_days=20, weight_band=wb)
                bt = run_backtest(store, zs[f], c, start_idx=warm)
                s3.append(row_of(f, bt, buffer=b, weight_band=wb, rebalance_days=20))
        print(f"[S3] {f} 完成 ({time.time()-t0:.1f}s)", flush=True)
    df3 = pd.DataFrame(s3)
    df3.to_csv(f"{OUT}/s3_weight_band.csv", index=False, encoding="utf-8-sig")

    # ---- 保存重点方案净值与对比图（与基线 b=250, reb=20 对比） ----
    rec_map = {
        "four_low_corr": [(250, 20), (600, 20), (1000, 20), (600, 40)],
        "dividend_yield": [(250, 20), (600, 20), (1000, 20), (600, 40)],
        "vol60": [(250, 20), (600, 20), (1000, 20), (600, 40)],
        "ivol60": [(250, 20), (600, 20), (1000, 20), (600, 40)],
        "corr_pv20": [(250, 20), (600, 20), (1000, 20), (600, 40)],
        "cgo_100": [(250, 20), (600, 20), (1000, 20), (600, 40)],
        "rev20": [(250, 20), (600, 20), (1200, 20), (1000, 60)],
    }
    nav_store = {}
    fig, axes = plt.subplots(4, 2, figsize=(16, 18), dpi=110)
    axes = axes.flatten()
    for ax_i, (f, combos) in enumerate(rec_map.items()):
        navs = []
        for (b, reb) in combos:
            c = dict(base_bt, buffer=b, rebalance_days=reb, weight_band=0.05)
            bt = run_backtest(store, zs[f], c, start_idx=warm)
            ex = bt["nav"]["超额_vs300"]
            lbl = f"b={b}, 调仓{reb}日 (换手{bt['metrics']['年化单边换手']:.0%}, 超额{bt['metrics']['超额年化_vs沪深300']:+.2%})"
            navs.append((lbl, ex))
            nav_store[(f, b, reb)] = bt["nav"]
        ax = axes[ax_i]
        for lbl, ex in navs:
            ax.plot(ex.index, ex.values, lw=1.6 if "b=250" not in lbl else 2.4, label=lbl)
        ax.axhline(1.0, color="gray", ls="--", lw=0.8)
        ax.set_title(f"{f}（{CN[f]}）超额沪深300净值：基线 vs 宽缓冲", fontsize=11)
        ax.legend(fontsize=8, loc="best")
        ax.grid(alpha=0.25)
    axes[-1].axis("off")
    fig.tight_layout()
    fig.savefig(f"{OUT}/nav_buffer_compare.png", bbox_inches="tight")
    plt.close(fig)

    # 缓冲区 vs 换手/超额 曲线图（12 个因子分两组）
    fig, axes = plt.subplots(3, 4, figsize=(20, 13), dpi=110)
    for ax, f in zip(axes.flatten(), FACTORS):
        sub = df1[df1["因子"] == f]
        ax2 = ax.twinx()
        ax.bar(sub["buffer"].astype(str), sub["年化单边换手"], color="#9ecae1", alpha=0.75, label="年化单边换手(左)")
        ax2.plot(sub["buffer"].astype(str), sub["超额vs300"] * 100, color="#d62728", marker="o", lw=2, label="扣费超额vs300(右,%)")
        ax2.axhline(0, color="gray", lw=0.6)
        ax.set_title(f"{f}\n{CN[f]}", fontsize=10)
        ax.set_ylabel("年化单边换手", fontsize=8)
        ax2.set_ylabel("超额年化 vs 沪深300 (%)", fontsize=8, color="#d62728")
        ax.tick_params(axis="x", labelsize=8)
        if f == FACTORS[0]:
            ax.legend(loc="upper left", fontsize=7)
            ax2.legend(loc="upper right", fontsize=7)
    fig.suptitle("持有缓冲区 buffer 扫描（Top100、调仓20日不变）：柱子=换手，红线=扣费超额收益", fontsize=14)
    fig.tight_layout()
    fig.savefig(f"{OUT}/buffer_tradeoff_12factors.png", bbox_inches="tight")
    plt.close(fig)

    with open(f"{OUT}/nav_store.pkl", "wb") as fp:
        pickle.dump({f"{k[0]}|b{k[1]}_r{k[2]}": v for k, v in nav_store.items()}, fp)

    print("\n=== S1 汇总（每因子 buffer=100无缓冲 / 250现状 / 600 / 1000? / 最优超额） ===", flush=True)
    for f in FACTORS:
        sub = df1[df1["因子"] == f].set_index("buffer")
        b_best = df1[df1["因子"] == f].sort_values("超额vs300", ascending=False).iloc[0]
        r100, r250 = sub.loc[100], sub.loc[250]
        print(f"{f:18s} b100:换{r100['年化单边换手']:.0%}/超{r100['超额vs300']:+.2%} | "
              f"b250:换{r250['年化单边换手']:.0%}/超{r250['超额vs300']:+.2%} | "
              f"b600:换{sub.loc[600]['年化单边换手']:.0%}/超{sub.loc[600]['超额vs300']:+.2%} | "
              f"b1200:换{sub.loc[1200]['年化单边换手']:.0%}/超{sub.loc[1200]['超额vs300']:+.2%} | "
              f"最高超额: b={int(b_best['buffer'])} {b_best['超额vs300']:+.2%} 换{b_best['年化单边换手']:.0%}", flush=True)
    print(f"\n[done] 总耗时 {time.time()-t0:.1f}s -> {OUT}", flush=True)


if __name__ == "__main__":
    main()
