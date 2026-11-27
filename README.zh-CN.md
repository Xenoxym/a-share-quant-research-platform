# 多市场量化研究平台

[English](README.md) · **简体中文**

这是一个以中国 A 股为主的本地 Python 研究平台。你可以从决策当时能看到的数据出发，构造信号，再把它放进记录现金、持仓、费用和成交的模拟账户。仓库还提供加密市场的事件回放引擎，以及 6 只美国上市 ETF 的日线数据工具。

## 不下载行情也能试用

建议使用 Python 3.12，先激活虚拟环境，再从仓库根目录运行以下命令。

```sh
cd lhb_backtest
python -m pip install -e ".[research,dev]"
python -X utf8 tools/start.py --list
python -X utf8 tools/start.py ashare template
```

最后一条命令打印一份可以直接阅读的策略定义。默认示例每月给股票排序，回看 252 个交易日，并跳过最近 21 个交易日。输出的 JSON 列出持仓数量、佣金、滑点和成交参与率假设。查看模板无需行情，也不会下单。[安装与命令指南](lhb_backtest/README.zh-CN.md)

## 按研究问题找源码

| 方向 | 可以做什么 | 从哪里看 |
| --- | --- | --- |
| A 股研究 | 研究价格信号和龙虎榜事件，模拟调仓，核查组合账目。 | [技术策略与账户](lhb_backtest/src/technical) · [事件研究示例](lhb_backtest/samples) |
| A 股数据质量 | 将分钟行情与日线对账，按交易时段聚合，追踪财务公告何时可见。 | [分钟行情比较](lhb_backtest/src/data_sources/intraday_comparison.py) · [公告元数据](lhb_backtest/src/ingestion/financial_publications.py) |
| 特征与模型 | 将 5 个交易日的价格和成交量构造成形态，只用训练观测拟合代表性形态，并在评价模型分数前核对标签何时成熟。 | [5 日形态](lhb_backtest/src/alpharesearch/multiday_shapes.py) · [标签时点](lhb_backtest/src/alpharesearch/horizon_clocks.py) · [模型研究指南](lhb_backtest/docs/ML_RESEARCH_GUIDE.md) |
| 加密市场模拟 | 按事件时间回放行情，显式设定委托、延迟和交易成本。 | [事件回放引擎](lhb_backtest/src/cryptoresearch) |
| ETF 数据 | 将 SPY、EFA、IEF、VNQ、DBC、BIL 的日线整理到同一张表。实际获取数据需要单独访问来源。 | [ETF 数据工具](lhb_backtest/tools/markets/global_assets/fetch_public_etfs.py) |
| 实验管理 | 登记有预算上限的计划，接续已存进度，追溯每次运行使用的证据。 | [执行指南](lhb_backtest/docs/EXECUTION_GUIDE.md) · [任务与证据代码](lhb_backtest/src/researchops) |

## 数据与复现

源码交付包含程序、配置模板、合成测试和选定文档。运行历史研究需要自行准备有权使用的数据，并记录覆盖日期、可用时点和版本。比较策略时，两套账户应使用相同日期、费用和交易约束，再看收益和回撤。仅凭模型排序指标无法得出账户收益结论。[数据约定](lhb_backtest/docs/DATA_CONTRACT.md)

原始行情、训练模型、账户记录和原研究任务库保存在私有工作区。带日期的设计和进度文档描述写作当时的版本。项目所有者尚未选定公开软件许可证。[公开源码导览](lhb_backtest/docs/SOURCE_GUIDE.md)

[项目地图](lhb_backtest/docs/PROJECT_MAP.html) · [系统蓝图](lhb_backtest/docs/ML_SYSTEM_BLUEPRINT_20261005.html) · [交付计划](lhb_backtest/docs/CODEX_PROJECT_DELIVERY_PLAN_20261005.html) · [建设进度](lhb_backtest/docs/BUILD_PROGRESS_20261006.md)
