"""BigQuant 首个策略：双均线（MA5 / MA20）择时，等权持有三只蓝筹。

用法：
  1) 在 BigQuant 网页端打开 AIStudio → 新建 Python 文件 → 粘贴运行（平台侧直接读数据，无需数据 SDK 权限）
  2) 或开通「数据 SDK 权限」后，在本机执行：
       source /workspace/bq_env/activate_bq.sh && python bigquant_首个策略_双均线.py

说明：信号在收盘生成，次日开盘成交；无未来函数。
"""

from bigquant import bigtrader
from bigquant.bigtrader import param

INSTRUMENTS = param(["000001.SZ", "600519.SH", "601318.SH"], doc={"zh": "股票池，等权"})
START = param("2024-01-02")
END = param("2024-06-28")
BUDGET = param(0.95, min=0.5, max=1.0, step=0.01, doc={"zh": "单只标的满仓时的资金占比"})
FAST = param(5, min=2, max=60, step=1, doc={"zh": "快线均线窗口"})
SLOW = param(20, min=5, max=250, step=1, doc={"zh": "慢线均线窗口"})


def initialize(context: bigtrader.Context):
    """交易成本：佣金万三（双边，最低 5 元）+ 卖出印花税千一。"""
    context.set_commission(
        buy_ratio=0.0003, sell_ratio=0.0003, min_commission=5, tax_ratio=0.001
    )


def handle_data(context: bigtrader.Context, data: bigtrader.DataReader):
    """快线上穿慢线买入并持有，快线下穿慢线清仓。"""
    for instrument in context.instruments:
        close = data.history(instrument, "close", SLOW + 1, "1d")
        if len(close) < SLOW:
            continue
        ma_fast = close[-FAST:].mean()
        ma_slow = close[-SLOW:].mean()
        pos = context.get_position(instrument).current_qty
        if ma_fast > ma_slow and pos == 0:
            context.order_target_percent(instrument, BUDGET / len(context.instruments))
        elif ma_fast <= ma_slow and pos > 0:
            context.order_target_percent(instrument, 0)


perf = bigtrader.run(
    instruments=INSTRUMENTS,
    start_date=START,
    end_date=END,
    initialize=initialize,
    handle_data=handle_data,
    raise_on_error="warn",
)
