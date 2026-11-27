# 多市场量化研究平台

[English](README.md) · **简体中文**

这是一个以中国 A 股为主的本地 Python 研究平台，也提供加密市场事件模拟和 ETF 日线工具。项目最早研究龙虎榜。交易所披露异常交易之后，等到下一交易日真正可以买入时，信号还剩多少价值？现在可以用同一套工作区研究价量和财务信号、训练模型、模拟持仓，再沿着成交记录追溯结果所用的数据。

## 先看两份策略模板

建议使用 Python 3.12。激活虚拟环境后，从仓库根目录运行以下命令。两份模板都直接打印 JSON，无需下载行情。

```sh
cd lhb_backtest
python -m pip install -e ".[research,dev]"
python -X utf8 tools/start.py --list
python -X utf8 tools/start.py home template
python -X utf8 tools/start.py ashare template
```

第一份模板研究**龙虎榜披露的机构净买额**，默认持有 5 个交易日，最多同时持有 10 只股票。第二份是价格动量策略，每月排序，回看 252 个交易日、跳过最近 21 个交易日，目标最多持有 20 只股票。可以先对照两份模板的入选规则、仓位和费用，再决定要准备哪些数据。[安装与命令指南](lhb_backtest/README.zh-CN.md)

## 龙虎榜事件研究

- **还原一次披露。** 事件管道关联上榜汇总、买卖席位明细和日线行情，分别计算买方与卖方的集中度，并区分单日榜和多日榜。要研究买入是否集中在一个披露席位，可以保留这两层区分，避开重叠报告的重复计数。[龙虎榜特征说明](lhb_backtest/docs/ALPHA_LHB_FEATURES.md)
- **选择对照。** 事件工作台可以在同一天的合格事件中，按流通市值、近期动量和成交额为信号股票寻找对照。10 个编号示例还覆盖自定义筛选、因子分位数、分组统计，以及按训练期结果排名的阈值网格搜索。[匹配方法](lhb_backtest/src/workbench/research.py) · [10 个完整示例](lhb_backtest/samples)
- **读懂结果。** 可以查一条事件，也可以生成带收益分布图的 HTML 报告。事件统计回答这批样本后来表现如何。要看同一天的多笔交易争用一份现金时还能赚多少，需要进入组合账户。[单事件查询](lhb_backtest/samples/sample_08_event_query.py) · [图表与报告](lhb_backtest/samples/sample_09_plots_report.py)

## 从行情到模型分数

| 研究问题 | 公开源码能做什么 | 从哪里看 |
| --- | --- | --- |
| 行情能否用作同一条历史序列？ | 解析通达信日线，规范分钟行情，按上下午交易时段分别聚合，再与日线开高低收、成交量和成交额对账。供应商更新数据后，可以与保留的基准快照逐文件比较。 | [分钟行情比较](lhb_backtest/src/data_sources/intraday_comparison.py) · [快照比较](lhb_backtest/tools/compare_vendor_snapshots.py) |
| 决策当时能知道什么？ | 区分财报期末和公告日期，记录输入可用时间、决策时间和未来收益标签的成熟时间。更正后的财务数值要用于历史决策，还需要核实当时能看到哪个版本。 | [财务公告索引](lhb_backtest/src/ingestion/financial_publications.py) · [标签时点](lhb_backtest/src/alpharesearch/horizon_clocks.py) |
| 如何定义并筛选一个因子？ | 登记特征和单位，用截面排名、滞后、滚动窗口等算子写公式，检查缺失值与因子冗余。表达式库提供 8 组共 64 个预先定义的候选假设。 | [表达式算子](lhb_backtest/docs/ALPHA_NUMERICAL_OPERATORS.md) · [候选公式库](lhb_backtest/src/alpharesearch/meaningful_library.py) · [筛选指南](lhb_backtest/docs/ALPHA_SCREENING.md) |
| 如何表达多日价量形态？ | 将 5 个交易日的价格和成交量组织成路径，只用指定的训练行拟合 8 个代表性形态，并编码其出现顺序。序列工具还可生成滞后输入及其缺失掩码。 | [5 日形态](lhb_backtest/src/alpharesearch/multiday_shapes.py) · [序列输入](lhb_backtest/src/alpharesearch/sequence.py) |
| 可以比较哪些模型？ | 同一接口支持岭回归、弹性网络、Huber 回归、随机森林、极端随机树、直方图梯度提升和多层感知机。训练协议记录时间切分、预处理和目标定义。 | [模型实现](lhb_backtest/src/alpharesearch/models.py) · [训练协议](lhb_backtest/src/alpharesearch/learning.py) |
| 模型分数有什么信息？ | 查看预测覆盖率、按分数分组的收益和逐日 RankIC。RankIC 是预测排名与后来收益排名的相关系数，正值表示当日打分较高的股票后来通常也排得较高。要估计扣费后实际能获得多少收益，还要用账户模拟。 | [预测评价](lhb_backtest/src/mlresearch/evaluation.py) · [从分数到持仓](lhb_backtest/docs/ALPHA_SCORE_TO_ACCOUNT.md) |

## 一只股票入选以后，账户会怎样？

假设一只股票在周五收盘后进入目标组合。下一交易日开盘时，A 股模拟账户会检查现金、整手数量、涨跌停和成交容量。停牌可能让买单无法成交。T+1 约束要求当天买入的股份至少留到下一交易日。订单记录会保留目标股数、实际成交股数和差额原因。技术策略账户采用沪深主板交易规则。[组合账户实现](lhb_backtest/src/technical/portfolio.py)

可以分别查看按配置收费、零滑点、零交易成本三种情形。每个情形都有独立演化的现金和持仓。遇到漏买或回撤，可以定位到某一天、某一只股票，再从成交和流水独立复算现金、股数、逐日权益和费用。[成交与回撤诊断](lhb_backtest/src/technical/diagnostics.py) · [账户核查](lhb_backtest/docs/ALPHA_ACCOUNT_AUDIT.md)

要看看一条交易规则怎样改变结果，可以在 `lhb_backtest/` 运行下面的合成例子。样本中的股票开盘跌停，测试逐项核对当日卖单成交 0 股、股票仍在持仓表，以及下一交易日卖出成功。

```sh
python -m pytest -q tests/test_technical.py::test_unfilled_exit_is_retried_and_does_not_disappear
```

## 加密市场与 ETF 工具

| 市场 | 所含工具 |
| --- | --- |
| 加密市场 | 按行情实际可见时间或设定的延迟回放事件，显式设定委托过期、手续费、滑点与资金费。可把反弹、向上突破和向下跌破规则与现金、买入持有对照。纸面账本分开记录模拟事件和带版本的建议，交易执行采用模拟。 [事件引擎](lhb_backtest/src/cryptoresearch/engine.py) · [纸面账户](lhb_backtest/src/cryptoresearch/paper.py) · [账本](lhb_backtest/src/cryptoresearch/ledger.py) |
| 美国上市 ETF | 为 SPY、EFA、IEF、VNQ、DBC、BIL 建立共同日线面板。获取工具核对标的、币种、交易日和复权价格口径，记录构成面板的来源响应。在启动器里选择 `etf` 可以先查看选项，再决定是否取数。 [ETF 数据工具](lhb_backtest/tools/markets/global_assets/fetch_public_etfs.py) |

## 怎样运行、接续和复查一次研究

正式登记时记录假设、比较基准、数据快照、日期和预算。执行工具能接续同一计划、读取已保存的训练诊断、从已有分数生成账户、比较同条件账户，并离线验证备份。预测封存将保存的预测与内容哈希绑定。需要证明对外发布时间时，还要有独立时间戳。[执行指南](lhb_backtest/docs/EXECUTION_GUIDE.md) · [执行命令](lhb_backtest/tools/execution.py)

公开源码包含配置模板、合成测试、示例和选定指南。历史研究需要自行准备有权使用的行情。完整研究工作区还提供数据更新状态和按市场整理的研究报告目录。原始行情、训练模型、订单记录和原始实验库都保存在那里。详细研究记录多为中文，带日期的文档应按写作时点阅读。项目所有者尚未选定公开软件许可证。[数据约定](lhb_backtest/docs/DATA_CONTRACT.md) · [公开源码导览](lhb_backtest/docs/SOURCE_GUIDE.md)

[项目地图](lhb_backtest/docs/PROJECT_MAP.html) · [系统蓝图](lhb_backtest/docs/ML_SYSTEM_BLUEPRINT_20261005.html) · [交付计划](lhb_backtest/docs/CODEX_PROJECT_DELIVERY_PLAN_20261005.html) · [建设进度](lhb_backtest/docs/BUILD_PROGRESS_20261006.md)
