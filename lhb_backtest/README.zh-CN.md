# 安装与命令指南

[English](README.md) · **简体中文** · [仓库首页](../README.zh-CN.md)

命令行工具从当前目录运行。Python 发行包名为 `a-share-quant-research-platform`，历史脚本继续使用 `src.*` 和 `compat.*` 导入路径。

## 从源码安装

下面使用 Python 3.12，从仓库根目录开始操作。Windows PowerShell 可以直接调用虚拟环境里的解释器。

```powershell
py -3.12 -m venv .venv
cd lhb_backtest
..\.venv\Scripts\python.exe -m pip install -e ".[research,dev]"
..\.venv\Scripts\python.exe -X utf8 tools/start.py --list
```

Linux 或 macOS 的终端可使用以下命令。

```sh
python3.12 -m venv .venv
. .venv/bin/activate
cd lhb_backtest
python -m pip install -e ".[research,dev]"
python -X utf8 tools/start.py --list
```

后面的 `python` 指激活后的虚拟环境解释器。Windows 用户也可以继续填写 `..\.venv\Scripts\python.exe`。工具、模板和指南随源码目录提供。[包配置与依赖](pyproject.toml)

## 无需行情就能试用

从源码安装后，下面的命令可在全新目录直接运行。模板会打印 JSON，帮助会列出参数。需要浏览器界面时，运行 `python tools/start.py home` 打开龙虎榜工作台，或用 `python tools/start.py ashare` 打开技术策略工作台。Windows 用户也可以双击仓库根目录的 `开始研究.cmd` 打开龙虎榜工作台。

| 想查看什么 | 命令 | 看输出中的哪些内容 |
| --- | --- | --- |
| 机构净买入事件 | `python -X utf8 tools/start.py home template` | 策略卡列出持有 5 个交易日、最多 10 个持仓、交易成本和选择配对事件的容差。 |
| 定期调仓的选股规则 | `python -X utf8 tools/start.py ashare template` | 默认每月选取排名靠前的最多 20 只股票，回看 252 个交易日，跳过最近 21 个交易日。执行参数另列费用和成交参与率上限。 |
| 拟合前的模型基准 | `python -X utf8 tools/ml_research.py plan` | 查看假设、对照、按时间划分的数据集，以及 5 个交易日的相对收益目标。默认快照编号来自历史开发工作区。 |
| 加密市场委托模拟 | `python -X utf8 tools/start.py crypto` | BTC/USDT 突破策略示例规定了行情何时可见、委托能等待多久，以及费用与滑点怎样计入。 |
| ETF 工具或研究计划的参数 | `python -X utf8 tools/start.py etf` 或 `python -X utf8 tools/start.py execution` | 前者显示采集器的输出目录参数，后者列出登记、查看、接续和核查本地研究的命令。 |

想看 3 种市场规则如何用具体数据验证，可以运行合成测试。

```sh
python -m pytest -q tests/test_intraday_comparison.py tests/test_alpha_dsl.py tests/test_crypto_event_engine.py
```

A 股行情按午休前后分段聚合，60 分钟线依次在北京时间 10:30、11:30、14:00 和 15:00 结束。因子表达式测试会拒绝未来时点和量纲不匹配的表达式。加密回放则检查收盘后生成的委托何时可以成交，以及成交后账本能否对平。

## 接入自己的 A 股数据

先在 `config/config.yaml` 中配置有权使用的数据，并核对证券代码、交易日期、复权口径、公告时点和成交量单位。两个工作台分别回答不同的问题，所需输入也不同。[配置目录](config) · [数据约定](docs/DATA_CONTRACT.md)

**龙虎榜披露。** 事件工作台把清洗后的龙虎榜汇总和营业部席位明细与行情、交易日历、证券元数据关联。默认研究比较机构净买入事件与配对对照事件。盘后公布的信息要到后续可成交时点才能用于下单。已有带标签的事件表时，可以参考示例，用 DuckDB 查询个股上榜记录、比较因子分位数组或按条件汇总结果。[事件策略卡](config/institutional_research.json) · [SQL 事件查询](samples/sample_08_event_query.py) · [因子分位数组](samples/sample_06_factor_quantiles.py) · [分组分析](samples/sample_07_group_analysis.py)

**价量策略。** 技术策略工作台依据历史上市记录和逐日证券状态建立沪深主板股票池。账户模拟考虑 T+1 卖出约束、100 股买入整手、涨跌停检查和成交参与率上限。目标权重未能落实为持仓时，可在订单中对照申请股数、成交股数与未成交原因。配置费用和零费用情景分别维护现金和持仓。[策略配置](config/technical_research.json) · [账户规则](src/technical/portfolio.py)

已有运行结果时，将 `EVENT_RUN_DIR` 或 `TECHNICAL_RUN_DIR` 换成实际的运行目录，并保留对应的冻结输入快照。

```sh
python tools/start.py home verify EVENT_RUN_DIR
python tools/start.py ashare verify TECHNICAL_RUN_DIR
python tools/verify_technical.py TECHNICAL_RUN_DIR
```

前两条核对清单和冻结文件。第三条根据账本重建每日现金、持股数量，再用输入行情核查成交和费用。事件账户对应的命令为 `python tools/verify_workbench.py EVENT_RUN_DIR`。[技术账户核查](tools/verify_technical.py) · [事件账户核查](tools/verify_workbench.py)

## 把特征和模型接入登记实验

因子表达式包含输入量纲、来源版本和所需回看长度。先确定观测何时可用，只用训练日期拟合，评价预测时要等未来收益标签成熟。5 日形态模块提供仅从训练样本提取代表性价量形态的方法。机器学习基准示例将岭回归、受限提升树与固定排序规则比较。准备自己的计划时，可用 `tools/ml_research.py plan --snapshot SNAPSHOT_ID` 指定实际快照编号。[因子表达式](src/alpharesearch/dsl.py) · [5 日形态](src/alpharesearch/multiday_shapes.py) · [模型研究指南](docs/ML_RESEARCH_GUIDE.md)

正式登记研究需要既有任务、对应的会话文件、有限预算的计划和本地输入。将下面的大写参数换成自己的编号或文件。

```sh
python tools/execution.py brief TASK_ID
python tools/execution.py status PLAN_ID
python tools/execution.py run --file PLAN.json --session SESSION.json --steps 1
```

`brief` 读取任务摘要，`status` 读取已保存的计划进度。最后一条命令可以启动工作；接续时沿用同一份计划及已登记的步骤。执行工具也能将已保存的模型分数接入账户提案、读取训练诊断，以及离线核验复制出的证据包。[执行指南](docs/EXECUTION_GUIDE.md) · [任务与会话指南](docs/WORKER_GUIDE.md)

## 回放加密市场事件或整理 ETF 日线

准备带时间标记的加密行情和通过校验的策略定义后，可调用 `replay(bars, design, account_id)`，获取模拟委托、成交、资金费和账户权益历史。每条行情都带有市场时间及信息可用时间。合成测试演示如何构造输入、从保存的状态接续事件流，以及核对现金变动。[回放接口](src/cryptoresearch/engine.py) · [可运行示例](tests/test_crypto_event_engine.py)

要获取 ETF 数据，先安装可选的交易日历依赖，再指定应用目录下的输出位置。下面的示例会访问 Yahoo 行情接口并写入文件。采集器在固定的 2006–2025 年区间内请求 SPY、EFA、IEF、VNQ、DBC、BIL 的日线，输出按标的整理的数据表、交易日历，以及带文件哈希的收据。[ETF 采集器](tools/markets/global_assets/fetch_public_etfs.py)

```sh
python -m pip install -e ".[etf]"
python tools/start.py etf --output data/etf_daily
```

## 完整软件检查

运行 `python -m pytest -q`，可使用本地临时空间执行公开软件测试。部分用例启动数值工作进程。Windows 下会检查系统可承诺内存和空闲物理内存。如果出现 `Insufficient Windows commit headroom`，错误信息会给出观测值及启动所需额度，任务保持 `planned`。复现历史策略结果还需原始输入与运行记录。[工作进程资源检查](src/researchops/resources.py) · [公开源码导览](docs/SOURCE_GUIDE.md)

[项目地图](docs/PROJECT_MAP.html) · [系统蓝图](docs/ML_SYSTEM_BLUEPRINT_20261005.html) · [交付计划](docs/CODEX_PROJECT_DELIVERY_PLAN_20261005.html) · [建设进度](docs/BUILD_PROGRESS_20261006.md)
