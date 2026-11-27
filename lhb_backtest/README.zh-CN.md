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

## 首次使用

| 命令 | 输出或行为 |
| --- | --- |
| `python -X utf8 tools/start.py ashare template` | 打印 A 股策略、交易成本与日期设定的 JSON。 |
| `python -X utf8 tools/start.py crypto` | 打印加密市场模拟器的设计示例。 |
| `python -X utf8 tools/start.py etf` | 查看获取 6 只 ETF 日线的命令选项。 |
| `python -X utf8 tools/start.py execution` | 查看管理已登记研究计划的命令。 |
| `python -X utf8 tools/start.py ashare` | 打开本地 A 股策略工作台。 |

Windows 用户完成安装后，也可以双击仓库根目录的 `开始研究.cmd` 打开 A 股事件工作台。

要离线检查一个具体的市场惯例，可以运行分钟行情比较测试。合成样本按上海市场午休分出上下午两个时段，60 分钟线的结束时间依次为北京时间 10:30、11:30、14:00 和 15:00。

```sh
python -m pytest -q tests/test_intraday_comparison.py
```

完整软件回归使用 `python -m pytest -q`，测试会使用本地临时空间。历史模拟需要配置相应的数据。实际获取 ETF 行情还需安装可选的 `etf` 依赖组并访问网络。

部分合成测试会启动数值工作进程。Windows 下，公开版执行器会同时检查空闲物理内存和系统可承诺内存。如果出现 `Insufficient Windows commit headroom`，任务会保持 `planned`。错误信息列出当时可用的额度，以及该任务启动所需的额度。[工作进程资源检查](src/researchops/resources.py)

## 接入自己的数据

1. 在配置模板中填写数据位置，检查标的范围、交易日历和研究区间是否齐全。[配置目录](config) · [数据约定](docs/DATA_CONTRACT.md)
2. 记录每个输入实际可知的时点，分开训练期和评价期，写明信号最早可以成交的时间。[模型研究指南](docs/ML_RESEARCH_GUIDE.md)
3. 约定账户规则、对照策略、费用和预算。正式登记的实验应保存运行 ID，以便接续同一计划、复查结果。[公共执行指南](docs/EXECUTION_GUIDE.md)

公开目录的内容、私有依赖和历史报告的适用范围见[公开源码导览](docs/SOURCE_GUIDE.md)。

[项目地图](docs/PROJECT_MAP.html) · [系统蓝图](docs/ML_SYSTEM_BLUEPRINT_20261005.html) · [交付计划](docs/CODEX_PROJECT_DELIVERY_PLAN_20261005.html) · [建设进度](docs/BUILD_PROGRESS_20261006.md)
