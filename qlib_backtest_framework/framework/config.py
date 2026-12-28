"""配置加载：支持 YAML 中 extends: base.yaml 的递归继承与深合并。"""
from pathlib import Path
import copy
import yaml


def _deep_merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in override.items():
        if k in out and isinstance(out[k], dict) and isinstance(v, dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def load_config(path: str) -> dict:
    p = Path(path).resolve()
    with open(p, encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    if "extends" in cfg:
        base_path = (p.parent / cfg.pop("extends")).resolve()
        base = load_config(str(base_path))
        cfg = _deep_merge(base, cfg)
    cfg["_config_path"] = str(p)
    return cfg


def list_strategy_configs(config_dir: str) -> list:
    """返回所有非 base.yaml 的策略配置文件路径。"""
    return sorted(str(p) for p in Path(config_dir).glob("*.yaml") if p.name != "base.yaml")
