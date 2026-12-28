# -*- coding: utf-8 -*-
"""绘制 quantdb_lab 回测 + 机器学习全流程方块有向图"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from matplotlib import font_manager

FONT = font_manager.FontProperties(fname="/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
FONT_B = font_manager.FontProperties(fname="/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc")
plt.rcParams["axes.unicode_minus"] = False

C = {
    "data":  ("#2563EB", "#EFF6FF"),
    "pool":  ("#0891B2", "#ECFEFF"),
    "factor":("#EA580C", "#FFF7ED"),
    "ml":    ("#7C3AED", "#F5F3FF"),
    "core":  ("#059669", "#ECFDF5"),
    "out":   ("#475569", "#F1F5F9"),
}

fig, ax = plt.subplots(figsize=(16, 24), dpi=150)
ax.set_xlim(0, 100)
ax.set_ylim(0, 152)
ax.axis("off")
fig.patch.set_facecolor("white")


def band(y0, y1, idx, title, color):
    ax.add_patch(FancyBboxPatch((8.0, y0), 91.5, y1 - y0,
                                boxstyle="round,pad=0.2,rounding_size=1.0",
                                fc="#F8FAFC", ec="#E2E8F0", lw=1.0, zorder=0))
    ax.add_patch(FancyBboxPatch((8.0, y0), 2.2, y1 - y0,
                                boxstyle="round,pad=0.0,rounding_size=0.6",
                                fc=color, ec="none", zorder=1))
    ax.text(4.2, (y0 + y1) / 2, f"{idx}\n{title}", ha="center", va="center",
            fontproperties=FONT_B, fontsize=10.5, color=color, linespacing=1.4)


def box(x, y, w, h, title, body, kind, title_size=10.5, body_size=8.6, bold_body=False):
    ec, fc = C[kind]
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h,
                                boxstyle="round,pad=0.35,rounding_size=1.2",
                                fc=fc, ec=ec, lw=1.6, zorder=3))
    if body:
        ax.text(x, y + h * 0.22, title, ha="center", va="center",
                fontproperties=FONT_B, fontsize=title_size, color=ec, zorder=4)
        ax.text(x, y - h * 0.20, body, ha="center", va="center",
                fontproperties=FONT_B if bold_body else FONT, fontsize=body_size,
                color="#1E293B", linespacing=1.35, zorder=4)
    else:
        ax.text(x, y, title, ha="center", va="center",
                fontproperties=FONT_B, fontsize=title_size, color=ec, zorder=4)


def arrow(p1, p2, label=None, color="#64748B", rad=0.0, lx=None, ly=None,
          ls="-", lw=1.7, fs=8.2, label_color=None, z=5, head=True):
    ax.add_patch(FancyArrowPatch(p1, p2, arrowstyle="-|>" if head else "-", mutation_scale=14,
                                 connectionstyle=f"arc3,rad={rad}",
                                 linewidth=lw, linestyle=ls, color=color, zorder=z))
    if label:
        tx = (p1[0] + p2[0]) / 2 if lx is None else lx
        ty = (p1[1] + p2[1]) / 2 if ly is None else ly
        n = label.count("\n") + 1
        ax.text(tx, ty, label, ha="center", va="center",
                fontproperties=FONT, fontsize=fs,
                color=label_color or color, linespacing=1.2, zorder=z + 1,
                bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="none", alpha=0.94))


# ===== 标题 =====
ax.text(50, 149.3, "QuantDB 多因子回测与机器学习全流程", ha="center", va="center",
        fontproperties=FONT_B, fontsize=18, color="#0F172A")
ax.text(50, 146.6, "方块 = 模块  ·  有向箭头 = 数据流  ·  箭头文字 = 流动内容  ·  全流程固定，唯一可变的是因子",
        ha="center", va="center", fontproperties=FONT, fontsize=9.5, color="#64748B")

# ===== 泳道 =====
band(126.0, 144.5, "①", "数据层", C["data"][0])
band(103.5, 123.5, "②", "矩阵面板 / 可投池", C["pool"][0])
band(29.0, 101.5, "③", "双支路：因子 vs 机器学习", C["ml"][0])
band(9.0, 27.5, "④", "统一评估 / 回测引擎", C["core"][0])
band(0.5, 8.0, "⑤", "输出", C["out"][0])

# ===== ① 数据层：6 类本地 Parquet =====
box(22, 139.5, 27, 7.2, "日线行情", "daily_backward（后复权价）\ndaily_unadjusted（真实价 / 成交额 / 成交量）", "data", body_size=8.2)
box(54, 139.5, 27, 7.2, "估值 + 技术指标", "valuation（PE/PB/股息/市值…）\ntechnical_indicators（剔除 future_return_*）", "data", body_size=8.2)
box(86, 139.5, 27, 7.2, "情绪 + 两融", "market_sentiment（量价衍生情绪）\nmargin_trading（融资买入 / 余额）", "data", body_size=8.2)
box(22, 130.0, 27, 7.2, "指数历史成分", "index_weight_history\n逐日中证800 成分（防幸存者偏差）", "data", body_size=8.2)
box(54, 130.0, 27, 7.2, "证券基础信息", "instrument_detail\n申万一级行业 · 真实上市日 · ST 名称", "data", body_size=8.2)
box(86, 130.0, 27, 7.2, "基准指数", "index_daily\n沪深300 / 中证500 净值基准", "data", body_size=8.2)

# ===== ② DataStore + 可投池 =====
box(50, 118.5, 62, 7.0, "DataStore 统一矩阵面板（float32）",
    "dates(2668) × symbols(1515) · adj_open / adj_close / lnmv / ind_codes / sw_l1",
    "pool", title_size=11, body_size=8.8)
box(50, 107.2, 62, 7.0, "可投池 elig_base  (T, N)  ·  日均 694 只",
    "上市满 1 年 · 收盘价 ≥3 元 · 20 日均成交额 ≥5000 万 · 剔除疑似 ST",
    "pool", title_size=11, body_size=8.8)

# 6 条数据源 → DataStore 的汇聚箭头
for i, (sx, sy) in enumerate([(22, 135.9), (54, 135.9), (86, 135.9),
                               (22, 126.4), (54, 126.4), (86, 126.4)]):
    tx = 26 + i * 9.6
    arrow((sx, sy), (tx, 122.0), color="#93C5FD", lw=1.3, z=2)
arrow((50, 125.2), (50, 122.0), label="Parquet 逐日分区 dt=YYYYMMDD/data.parquet",
      color="#2563EB", lx=50, ly=124.2, fs=8.0)

arrow((50, 115.0), (50, 110.7), label="行情 / 行业 / 上市日期 对齐成 T×N 矩阵",
      color="#0891B2", lx=50, ly=112.9, fs=8.2)

# ===== ③ 左支路：单因子 =====
box(27, 95.0, 36, 8.0, "FACTORY 因子注册表",
    "33 个内置因子 + 外挂插件 @register(name, direction)\n覆盖估值 / 市值 / 动量反转 / 量价 / 技术 / 情绪 / 两融",
    "factor", body_size=8.2)
box(27, 82.0, 36, 8.0, "compute_factor(ctx, name)",
    "取原始因子矩阵 × 先验方向 direction（+1 越大越好 / -1 越小越好）\n先全市场计算，不遮罩可投池",
    "factor", body_size=8.2)
box(27, 69.5, 36, 6.8, "原始因子矩阵  (T, N)", None, "factor", title_size=10.5)
box(27, 55.0, 36, 9.0, "统一预处理 O.preprocess",
    "逐日横截面 2%/98% 去极值 → z-score\n→ ln(总市值) OLS 回归取残差（市值中性化）\n全为横截面操作，不跨时间、无前视",
    "factor", body_size=8.2)

arrow((50, 103.7), (27, 99.0), label="可投池遮罩 elig_base", color="#0891B2", lx=38, ly=102.0, fs=8.0)
arrow((27, 91.0), (27, 86.0), label="因子名 + 先验方向", color="#EA580C", lx=27, ly=88.5, fs=8.0)
arrow((27, 78.0), (27, 72.9), label="原始值 × direction", color="#EA580C", lx=27, ly=75.4, fs=8.0)
arrow((27, 66.1), (27, 59.5), label="原始因子 (T,N)", color="#EA580C", lx=27, ly=62.8, fs=8.0)

# ===== ③ 右支路：机器学习 =====
box(73, 95.0, 36, 8.0, "build_features（28 个特征）",
    "compute_factor → 与单因子同款预处理\n→ NaN 填 0 → 截断 [-5, 5]",
    "ml", body_size=8.4)
box(73, 84.0, 36, 6.6, "特征张量 F  (28, T, N) ≈ 453 MB", None, "ml", title_size=10.0)
box(73, 72.5, 36, 8.4, "make_label  (t 日收盘后确定)",
    "r = adj_open(t+21,s) / adj_open(t+1,s) − 1  （20 日开盘持有）\ny_raw = r − 当日可投池等权均值  →  截面 2%/98% + z-score",
    "ml", body_size=8.1)
box(73, 62.0, 36, 6.0, "标签矩阵 y_all  (T, N)  ·  自算，禁用 future_return_*", None, "ml", title_size=9.6)
box(73, 45.5, 36, 11.5, "Walk-Forward 10 折滚动训练（每 12 个月重训）",
    "4 年滚动窗口每 5 日抽样 → tr_ts 训练 / 末 15% val_ts 早停\n两道隔离带：tr↔val、tr↔预测各留 20+5 天（标签实现后再用）\nLGBMRegressor：400 树 · lr0.05 · leaves15 · sub0.8 · col0.8\nmin_child100 · L2=1 · early_stop50（best<40 轮回退固定 100 轮）",
    "ml", body_size=7.9)
box(73, 33.5, 36, 6.4, "预测矩阵 pred_mat  (T, N)  →  视作合成因子", None, "ml", title_size=9.8)

arrow((50, 103.7), (73, 99.0), label="可投池遮罩 elig_base", color="#0891B2", lx=62, ly=102.0, fs=8.0)
arrow((73, 91.0), (73, 87.3), label="标准化特征", color="#7C3AED", ly=89.1, fs=8.0)
# F 沿中间通道进入训练
arrow((55, 84.0), (50.5, 84.0), color="#7C3AED", lw=1.5, z=2)
arrow((50.5, 84.0), (50.5, 45.5), color="#7C3AED", lw=1.5, z=2)
arrow((50.5, 45.5), (55.0, 45.5), color="#7C3AED", lw=1.5, z=2)
ax.text(50.5, 65.0, "F [:, t, mask]\n(样本数, 28)", ha="center", va="center",
        fontproperties=FONT, fontsize=8.0, color="#7C3AED",
        bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="none", alpha=0.94), zorder=6)
arrow((73, 68.3), (73, 65.0), label="y(t,s) 超额 z-score", color="#7C3AED", ly=66.6, fs=8.0)
# y_all 沿右侧通道进入训练
arrow((91, 62.0), (95.0, 62.0), color="#7C3AED", lw=1.5, z=2)
arrow((95.0, 62.0), (95.0, 45.5), color="#7C3AED", lw=1.5, z=2)
arrow((95.0, 45.5), (91.0, 45.5), color="#7C3AED", lw=1.5, z=2)
ax.text(95.0, 53.7, "y_all\n[t, mask]", ha="center", va="center",
        fontproperties=FONT, fontsize=8.0, color="#7C3AED",
        bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="none", alpha=0.94), zorder=6)
arrow((73, 39.75), (73, 36.7), label="predict(Xte) 逐日全股票打分", color="#7C3AED", ly=38.2, fs=8.0)

# ===== ④ 汇合 → 评估 / 回测 =====
box(50, 24.3, 60, 5.6, "统一打分矩阵 z  (T, N)  ·  elig_base 遮罩",
    "单因子与 ML 预测分走同一入口：z-score + 市值中性化（ML 净值起点对齐首个样本外预测日 2017-12-20）",
    "core", title_size=10.5, body_size=8.0)

# 左支路 L4 → 汇合（折线从上方进入统一打分矩阵）
arrow((27, 50.5), (27, 29.3), color="#EA580C", lw=1.6, z=2, head=False)
arrow((27, 29.3), (36, 29.3), color="#EA580C", lw=1.6, z=2, head=False)
arrow((36, 29.3), (36, 27.2), color="#EA580C", lw=1.6, z=2)
ax.text(27, 38.0, "预处理后\nz (T,N)", ha="center", va="center",
        fontproperties=FONT, fontsize=8.0, color="#EA580C",
        bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="none", alpha=0.94), zorder=6)
# 右支路 R6 → 汇合
arrow((73, 30.3), (73, 29.3), color="#7C3AED", lw=1.6, z=2, head=False)
arrow((73, 29.3), (64, 29.3), color="#7C3AED", lw=1.6, z=2, head=False)
arrow((64, 29.3), (64, 27.2), color="#7C3AED", lw=1.6, z=2)
ax.text(84.0, 29.3, "pred_mat 合成因子", ha="center", va="center",
        fontproperties=FONT, fontsize=8.0, color="#7C3AED",
        bbox=dict(boxstyle="round,pad=0.20", fc="white", ec="none", alpha=0.94), zorder=6)

box(27, 14.8, 36, 7.2, "因子评价（多头端）",
    "RankIC / ICIR · 五分层多头收益单调性\nIC 持有期与调仓周期（20 日）严格对齐",
    "core", body_size=8.2)
box(73, 14.8, 36, 7.2, "纯多头回测引擎（固定不变）",
    "Top100 + 缓冲 250 · 每 20 日调仓 · 次日开盘成交\n涨停不买/跌停不卖 · 佣金万三+滑点千一+印花税",
    "core", body_size=8.2)

arrow((36, 21.5), (27, 18.4), label="z (T,N)", color="#059669", lx=30.5, ly=20.2, fs=8.0)
arrow((64, 21.5), (73, 18.4), label="z (T,N)", color="#059669", lx=69.5, ly=20.2, fs=8.0)

# ===== ⑤ 输出 =====
box(50, 4.2, 66, 5.8, "报告与产出",
    "HTML 全流程报告 · 净值 / 超额 / IC / 分层 / 特征重要性图 · 排行榜 / 持仓 / 分年度绩效 CSV",
    "out", title_size=10.5, body_size=8.4)

arrow((27, 11.2), (38, 7.1), label="IC / 分层统计", color="#475569", lx=29, ly=9.2, fs=7.8)
arrow((73, 11.2), (62, 7.1), label="净值 / 超额 / 回撤", color="#475569", lx=71, ly=9.2, fs=7.8)

plt.subplots_adjust(left=0.01, right=0.99, top=0.99, bottom=0.01)
out = "/workspace/quantdb_lab_全流程流程图.png"
plt.savefig(out, dpi=150, facecolor="white")
print("saved:", out)
