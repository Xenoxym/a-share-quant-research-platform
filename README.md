# Multi-Market Quant Research Platform

**English** · [简体中文](README.zh-CN.md)

A local Python workspace for testing trading ideas in China's A-share market. Follow a signal from the data available on the decision date to a simulated portfolio with cash, positions, fees and fills. The repository also includes a crypto event simulator and a daily-data tool for six US-listed ETFs.

## Try it without market data

Use Python 3.12 in an activated virtual environment. From the root of this checkout, run the following commands.

```sh
cd lhb_backtest
python -m pip install -e ".[research,dev]"
python -X utf8 tools/start.py --list
python -X utf8 tools/start.py ashare template
```

The last command prints a strategy you can inspect. Its default example ranks stocks monthly with a 252-session lookback and skips the most recent 21 sessions. The JSON exposes the portfolio size, commission, slippage and participation assumptions. Printing it requires no quotes and places no orders. [Installation and command guide](lhb_backtest/README.md)

## Explore the source

| Area | What you can do | Start here |
| --- | --- | --- |
| A-share research | Investigate price signals and exchange trading disclosures, simulate rebalancing and check portfolio accounting. | [Technical strategies and accounts](lhb_backtest/src/technical) · [Event examples](lhb_backtest/samples) |
| A-share data quality | Check intraday bars against daily totals, aggregate within trading sessions and track when financial disclosures became available. | [Intraday comparison](lhb_backtest/src/data_sources/intraday_comparison.py) · [Disclosure metadata](lhb_backtest/src/ingestion/financial_publications.py) |
| Features and models | Build five-session price and volume patterns, fit shape prototypes on training observations, and check when labels mature before evaluating scores. | [Five-day shapes](lhb_backtest/src/alpharesearch/multiday_shapes.py) · [Label timing](lhb_backtest/src/alpharesearch/horizon_clocks.py) · [Model research guide](lhb_backtest/docs/ML_RESEARCH_GUIDE.md) |
| Crypto simulation | Replay time-stamped market events under explicit order, latency and cost assumptions. | [Event simulator](lhb_backtest/src/cryptoresearch) |
| ETF data | Prepare a common daily panel for SPY, EFA, IEF, VNQ, DBC and BIL. Acquisition requires separate access to the source. | [ETF acquisition tool](lhb_backtest/tools/markets/global_assets/fetch_public_etfs.py) |
| Experiment management | Register a bounded plan, follow saved progress and inspect evidence tied to each run. | [Execution guide](lhb_backtest/docs/EXECUTION_GUIDE.md) · [Task and evidence code](lhb_backtest/src/researchops) |

## Data and reproducibility

The checkout contains source, configuration templates, synthetic tests and selected documentation. For historical runs, supply data you are authorized to use and record its dates, availability times and version. A useful strategy comparison runs both accounts over the same dates with the same fees and trading constraints, then compares returns and drawdowns. A model's ranking statistic alone cannot establish that result. [Data contract](lhb_backtest/docs/DATA_CONTRACT.md)

Raw market data, trained models, account records and the original research database stay in the private workspace. Dated design and progress documents describe the checkout that existed when they were written. The owner has not selected a public software license. [Guide to the public source](lhb_backtest/docs/SOURCE_GUIDE.md)

[Project map](lhb_backtest/docs/PROJECT_MAP.html) · [ML blueprint](lhb_backtest/docs/ML_SYSTEM_BLUEPRINT_20261005.html) · [Delivery plan](lhb_backtest/docs/CODEX_PROJECT_DELIVERY_PLAN_20261005.html) · [Build history](lhb_backtest/docs/BUILD_PROGRESS_20261006.md)
