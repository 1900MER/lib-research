# BigQuant SDK + bq 命令行 · 安装说明

> 安装日期：2026-12-14　环境：Linux x86_64 / Ubuntu 24.04 / Python 3.11

## 一、已安装内容

| 项目 | 版本 / 状态 |
|---|---|
| **bigquant**（Python SDK） | 6.6.0a9.dev20261212120508+gc763862 ✅ |
| **bigtradercpp**（本地回测引擎） | 6.1.0a6.dev20261210121811 ✅ |
| **bq**（命令行工具，随 SDK 安装） | 可用 ✅ |
| 虚拟环境 | `/workspace/bq_env` |
| 依赖包 | 共 28 个（pandas 3.1.2 / numpy 2.4.6 / httpx / typer / pydantic 等）|

## 二、怎么用（每次先激活环境）

```bash
cd /workspace
source bq_env/activate_bq.sh
```

这个脚本会同时设置 Python 虚拟环境和回测引擎需要的共享库路径（`LD_LIBRARY_PATH`）。
激活后可分两种用法：

**命令行**：
```bash
bq --version          # 查看版本
bq --help             # 所有子命令
bq doctor             # 环境自检
bq dai query "SELECT ..."   # 查数据（需先登录）
```

**Python**：
```python
import bigquant
bigquant.init_from_config()   # 从 ~/.bigquant 配置初始化（登录后生成）
```

## 三、bq 命令行主要功能（子命令）

| 子命令 | 作用 |
|---|---|
| `auth` | 认证管理：login / status / whoami / doctor / logout |
| `dai` | 数据查询：query / list / search / fields / categories / docs |
| `trading` | 策略与账户：strategy / account / statement |
| `task` | 平台任务：create / list / trigger / runs / logs |
| `aistudio` | 云端算力：start / stop / ssh / exec / notebook |
| `bigtrader` | 本地交易终端：terminal（账户/持仓/订单）|
| `module` | 模块开发：init / install / publish |
| `docs` | 内置文档阅读 |

## 四、还差什么（需要你操作）

`bq doctor` 当前状态：

- ✅ CLI / BigQuant / Python / **BigTraderEngine（回测引擎）** 全部 ok
- ❌ **Auth: missing** —— 需要你的 API Key
- ⚠️ BigTraderTerminal: missing —— 仅实盘交易需要，回测不影响

**登录步骤**：
1. 打开 https://bigquant.com/aiuser/access_key 创建 API Key
2. 执行：`bq auth login --apikey <你的apikey>`
   （或交互式 `bq auth login`，粘贴密钥，输入不回显）
3. `bq auth status` 确认登录成功

登录后即可用 `bq dai query` 取数、跑回测等。若提示无 SDK 权限，需联系平台（小Q）开通。

## 五、安装过程中踩的坑（供参考）

1. **清华镜像 403**：`/etc/pip.conf` 全局指向腾讯镜像→跳清华→403。解决：加 uv 参数 `--index-strategy unsafe-best-match`，让第三方依赖走官方 PyPI、BigQuant 专属包走私有源 `https://pypi.bigquant.com/simple/`。
2. **同名包依赖混淆**：官方 PyPI 有个无关的 `bigquant==0.1.0`，需 unsafe-best-match 才能选到私有源的 6.6.x。
3. **libpython3.11.so.1.0 缺失**：pyenv 默认静态编译 Python，回测引擎加载失败。解决：用 `PYTHON_CONFIGURE_OPTS="--enable-shared" pyenv install -f 3.11.1` 重编译生成共享库，再设 `LD_LIBRARY_PATH`（已固化进激活脚本）。

## 六、官方参考

- SDK 与 MCP 总览：https://bigquant.com/wiki/doc/Efglwtriu1
- 本地安装指南：https://bigquant.com/wiki/doc/LbcfG7tWkv
- bq CLI 文档：https://bigquant.com/wiki/doc/c00CYNWmYB
- SDK 使用文档：https://bigquant.com/wiki/doc/vac4qwmQr4
