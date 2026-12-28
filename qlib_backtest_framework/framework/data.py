"""数据层：初始化 qlib、读取股票池、批量拉取因子/暴露/标签并缓存。"""
from pathlib import Path
import pickle
import hashlib

import numpy as np
import pandas as pd
import qlib
from qlib.data import D


class DataProvider:
    """把多只股票多个表达式的拉取统一成一张以 (datetime, instrument) 为索引的 DataFrame。

    注意：qlib 的 D.features 返回索引是 (instrument, datetime)，列序与传入表达式一一对应。
    本框架内部统一转成 (datetime, instrument) 方便按交易日做横截面处理。
    """

    def __init__(self, cfg: dict):
        qlib.init(provider_uri=cfg["provider_uri"], region=cfg.get("region", "cn"))
        self.cfg = cfg
        self.cache_dir = Path(cfg["cache_dir"])
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        # 股票池：instruments 里的全部股票，剔除指数（SH000300 只作基准，不参与选股）
        inst_file = Path(cfg["provider_uri"]) / "instruments" / "all.txt"
        codes = []
        for line in open(inst_file, encoding="utf-8"):
            code = line.split()[0]
            if code.upper().startswith("SH000300"):
                continue
            codes.append(code.upper())  # qlib 交易所内部用统一的证券代码大写格式
        self.codes = sorted(set(codes))

    def load(self, expr_map: dict, start: str, end: str, extra_raw: bool = True) -> pd.DataFrame:
        """expr_map: {列名: qlib表达式}，自动附加行业列与标签（若 extra_raw）。

        使用 pickle 缓存（键为代码区间+表达式的哈希），重复回测无需重拉。
        """
        key = hashlib.md5(
            (repr(sorted(expr_map.items())) + str(sorted(self.codes)) + start + end + str(extra_raw)).encode()
        ).hexdigest()[:16]
        cache_file = self.cache_dir / f"data_{key}.pkl"
        if cache_file.exists():
            return pd.read_pickle(cache_file)

        all_exprs = dict(expr_map)
        # 标签：T+1 收盘到 T+2 收盘的收益，与 qlib 标准一致，供模型训练与 IC 评价使用
        horizon = self.cfg.get("label_horizon", 2)
        if horizon == 2:
            all_exprs["_label"] = "Ref($close, -2)/Ref($close, -1) - 1"
        else:
            all_exprs["_label"] = f"Ref($close, -{horizon})/Ref($close, -1) - 1"

        names = list(all_exprs.keys())
        raw = D.features(self.codes, [all_exprs[n] for n in names], start_time=start, end_time=end, freq="day")
        raw.columns = names
        # 转成 (datetime, instrument)
        df = raw.swaplevel().sort_index()
        df.index.names = ["datetime", "instrument"]

        # 行业映射（小写代码与 instruments 一致）
        ind_csv = Path(self.cfg["industry_csv"])
        if ind_csv.exists():
            imap = pd.read_csv(ind_csv).set_index("code")["industry"].to_dict()
            inst = df.index.get_level_values("instrument")
            df["industry"] = pd.Series(inst).str.lower().map(imap).values
        else:
            df["industry"] = "未知"
        df.to_pickle(cache_file)
        return df

    def trading_days(self, start: str, end: str):
        cal = D.calendar(start_time=start, end_time=end, freq="day")
        return pd.DatetimeIndex(cal)
