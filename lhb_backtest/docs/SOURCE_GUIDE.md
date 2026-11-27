# Public source guide · 公开源码导读

## English

Start at the repository README for installation and commands. Within `lhb_backtest/`, `src/technical/` implements A-share strategy and account backtests, `src/mlresearch/` contains model and feature research code, and `src/researchops/` manages registered experiments, budgets and evidence. Run `python tools/execution.py --help` from that directory to see which operations your checkout supports. [Execution guide](EXECUTION_GUIDE.md)

The public repository includes selected source code, tools, tests and documentation. A software test can use synthetic prices to check how the account handles a missing bar. Replaying a historical account also requires the original dated input snapshot, configuration, model or signals, and execution record. The research workspace keeps its market and financial data, databases, trained models, order records and private evidence locally. Check the data contract before connecting a source you have permission to use. The owner has yet to select a public source license. [Data contract](DATA_CONTRACT.md) · [Public delivery policy](PUBLIC_DELIVERY.md)

## 中文

安装和日常命令从仓库首页进入。`lhb_backtest/` 下，`src/technical/` 实现 A 股策略和账户回测，`src/mlresearch/` 提供模型与特征研究代码，`src/researchops/` 管理实验登记、预算和证据。在该目录运行 `python tools/execution.py --help` 可以查看手中这份源码支持的操作。[执行指南](EXECUTION_GUIDE.md)

公开仓库包含选定的源码、工具、测试和文档。软件测试可以用合成价格检查账户怎样处理缺失行情。重放一笔历史账户还需要当时的数据快照、配置、模型或信号，以及执行记录。行情和财务数据、数据库、训练好的模型、订单记录和私有证据由研究工作区本地保管。接入自己有权使用的数据前，请核对数据时间与账户规则。公开源码许可证仍待项目所有者选择。[数据约定](DATA_CONTRACT.md) · [公开交付约定](PUBLIC_DELIVERY.md)

## A-share data example · A 股数据示例

From `lhb_backtest/`, run the example below after installing the development and research dependencies. It creates 5-minute bars in memory and checks that hourly bars end at 10:30, 11:30, 14:00 and 15:00 Shanghai time. Other cases in the same file cover a missing bar, a duplicate timestamp and a disagreement in volume measured in shares. [Session aggregation code](../src/data_sources/intraday_comparison.py) · [Synthetic test cases](../tests/test_intraday_comparison.py)

安装开发与研究依赖后，在 `lhb_backtest/` 运行下面的命令。用例在内存构造 5 分钟行情，并验证上海时间的小时线应在 10:30、11:30、14:00 和 15:00 收盘。可以看到午休如何划分两个交易时段，以及缺失 K 线、重复时点和成交量相差 1 股时程序如何处理。

```sh
python -m pytest -q tests/test_intraday_comparison.py
```

## Reading the project history · 怎样读历史文档

Use the date at the top of a document or section to interpret “current” and “next.” Plans describe intended work. Progress entries record what a particular delivery checked. Some reports cite a local task ID or a path under `research/` or `data/`. The original run evidence for those references lives in the research workspace. On GitHub, the Markdown links below open readable pages. The HTML copies can be opened in a browser after cloning.

阅读历史文档时，请按文首或章节的日期理解“当前”和“下一步”。规划记录当时打算做什么，进度记录该次交付实际核验了什么。部分报告引用本机任务编号、`research/` 或 `data/` 下的路径，对应的原始运行证据保存在研究工作区。下表的 Markdown 适合在 GitHub 阅读，HTML 适合克隆后用浏览器打开。

| Document · 文档 | What it covers · 用途 |
| --- | --- |
| Project map · 项目地图 · [Markdown](PROJECT_MAP.md) · [HTML](PROJECT_MAP.html) | Architecture and work packages at the recorded date · 按记录日期查架构与工作包 |
| System blueprint · 系统蓝图 · [Markdown](ML_SYSTEM_BLUEPRINT_20261005.md) · [HTML](ML_SYSTEM_BLUEPRINT_20261005.html) | Research design first set out on 2026-10-05 · 2026-10-05 提出的研究系统设计 |
| Delivery plan · 交付计划 · [Markdown](CODEX_PROJECT_DELIVERY_PLAN_20261005.md) · [HTML](CODEX_PROJECT_DELIVERY_PLAN_20261005.html) | Planned work, dependencies and acceptance criteria · 工作包、依赖及验收要求 |
| Build progress · 建设进度 · [Markdown](BUILD_PROGRESS_20261006.md) | Dated implementation and verification notes · 按日期排列的实现与核验记录 |
